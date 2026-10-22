#include "prefill_driver.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <ostream>
#include <stdexcept>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve {

namespace {

void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("V4.1 prefill driver: " + what);
}

using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr const char* phase_names[PrefillTrace::phases] = {
    "embed", "engram", "attention", "route", "io_wait", "expert", "combine", "checkpoint", "decode", "other"};

}  // namespace

void PrefillTrace::reset() noexcept {
  for (auto& row : ms) row.fill(0.0);
}

void PrefillTrace::add(std::uint32_t layer, TracePhase phase, double milliseconds) noexcept {
  if (layer < ms.size()) ms[layer][static_cast<std::size_t>(phase)] += milliseconds;
}

void PrefillTrace::print(std::ostream& out, std::uint32_t rank, std::uint64_t rows, double wall_ms) const {
  std::array<double, phases> total{};
  for (const auto& row : ms)
    for (std::size_t phase = 0; phase < phases; ++phase) total[phase] += row[phase];
  out << "v41_prefill_trace rank=" << rank << " rows=" << rows << " wall_ms=" << wall_ms;
  for (std::size_t phase = 0; phase < phases; ++phase) out << ' ' << phase_names[phase] << "_ms=" << total[phase];
  out << '\n';
  for (std::size_t layer = 0; layer < ms.size(); ++layer) {
    double sum = 0;
    for (const auto value : ms[layer]) sum += value;
    if (sum == 0) continue;
    out << "v41_prefill_trace_layer rank=" << rank << " layer=";
    if (layer + 1 == ms.size())
      out << "request";
    else
      out << layer;
    for (std::size_t phase = 0; phase < phases; ++phase)
      if (ms[layer][phase] != 0) out << ' ' << phase_names[phase] << "_ms=" << ms[layer][phase];
    out << '\n';
  }
  out.flush();
}

PrefillDriver::PrefillDriver(PrefillConfig config, ModelPort& model, ExpertStorePort& store,
                             CollectivePort& collective, CheckpointPort& checkpoints, std::uint64_t max_tokens,
                             std::size_t max_checkpoints)
    : config_(std::move(config)),
      model_(model),
      store_(store),
      collective_(collective),
      checkpoints_(checkpoints) {
  check(collective_.world() == config_.world && collective_.rank() < config_.world,
        "the collective's ranks differ from the Expert owners");
  // EP: the rank's own experts / world (EP2: 192, EP4: 96); column split: all
  // of them (each rank computes its column slice of every Expert, so every
  // rank prefetches the full set).
  owned_ = config_.local_experts();
  first_owned_ = config_.first_local_expert(collective_.rank());
  owned_ids_.resize(owned_);
  for (std::uint32_t index = 0; index < owned_; ++index) owned_ids_[index] = first_owned_ + index;
  counts_.resize(owned_);
  touched_.reserve(owned_);
  pending_.reserve(owned_);
  predicted_counts_.resize(owned_);
  predicted_.reserve(owned_);
  span_ids_.reserve(max_span_rows * 6);
  span_keys_.reserve(owned_);
  span_blocks_.reserve(owned_);
  // Rule H: at most one set per layer and never more than the store allows.
  live_sets_.reserve(std::min<std::size_t>(store_.max_sets(), config_.layers));
  live_layers_.reserve(4);
  reserve_plan(config_, max_tokens, max_checkpoints, plan_);
}

PrefillResult PrefillDriver::run(const PrefillRequest& request, std::span<const std::int64_t> tokens) {
  check(config_.boundary_role != BoundaryRole::consumer, "consumer requires token-free execution");
  check(!span_verify_, "a verify span was not rolled back (rollback_span is mandatory)");
  plan_prefill(config_, request, plan_);
  return execute(plan_, tokens);
}

PrefillResult PrefillDriver::run_consumer(std::uint64_t position, std::uint64_t rows,
                                          std::span<const CheckpointTarget> checkpoints) {
  check(config_.boundary_role == BoundaryRole::consumer, "token-free execution requires consumer role");
  check(!span_verify_, "a verify span was not rolled back");
  plan_prefill(config_, {position, rows, false, checkpoints}, plan_);
  return execute(plan_, {});
}

PrefillResult PrefillDriver::execute(const PrefillPlan& plan, std::span<const std::int64_t> tokens) {
  check(binding_ready(), "prefill transaction is incomplete or failed");
  const auto& shape = plan.config;
  check(shape.layers == config_.layers && shape.layer_begin == config_.layer_begin &&
            shape.execution_layer_end() == config_.execution_layer_end() &&
            shape.boundary_role == config_.boundary_role && shape.super_chunk_rows <= config_.super_chunk_rows &&
            shape.sub_chunk_rows <= config_.sub_chunk_rows && shape.experts == config_.experts &&
            shape.world == config_.world && shape.max_positions <= config_.max_positions &&
            shape.max_ffn_intervals <= config_.max_ffn_intervals,
        "the plan exceeds the driver's configuration");
  const bool consumer = shape.boundary_role == BoundaryRole::consumer;
  check(consumer ? tokens.empty() && !plan.decode_last : tokens.size() == plan.tokens,
        "tokens differ from the plan");
  check(!consumer || bool(boundary_import_), "consumer boundary import callback missing");
  check(shape.boundary_role != BoundaryRole::producer || bool(boundary_export_),
        "producer boundary export callback missing");
  check(model_.position() == plan.position, "the session position differs from the plan");
  if (validate_) {
    const auto error = validate(plan);
    check(error.empty(), "invalid plan: " + error);
  }
  const auto started = std::chrono::steady_clock::now();
  running_ = true;
  PrefillResult result{};
  live_layers_.clear();
  if (trace_) {
    check(trace_->ms.size() == config_.layers + 1U, "the trace's layer count differs");
    trace_->reset();
    model_.synchronize();
  }
  const std::uint32_t request_row = config_.layers;
  // M6: the run exports its last min(rows, main_hidden_rows, W) rows [tail,
  // end): the CED cone computes exactly the last W rows at the last layer, so
  // older rows have no layer-39 input to export (V4.1: W = main_hidden_rows).
  // The plan's W: its cones decide which rows reach the last layers.
  const std::uint64_t keep = std::min<std::uint64_t>(
      plan.end - plan.position, std::min<std::uint64_t>(main_hidden_rows, shape.window));
  const std::uint64_t tail = plan.end - keep;
  std::array<std::uint64_t, 3> exported{};
  try {
    bool positioned = false;
    for (const auto& step : plan.steps) {
      const auto start = mark();
      switch (step.kind) {
        case StepKind::engram_prefetch:
          model_.engram_prefetch(step.begin, tokens);
          if (trace_) book(request_row, TracePhase::other, start);
          break;
        case StepKind::expert_prefetch:
          store_.prefetch(step.layer, owned_ids_);
          live_layers_.push_back(step.layer);
          ++result.prefetched_layers;
          if (trace_) book(request_row, TracePhase::other, start);
          break;
        case StepKind::chunk:
          if (!consumer) model_.begin_chunk(step.rows());
          if (trace_) book(request_row, TracePhase::other, start);
          break;
        case StepKind::boundary_import:
          model_.begin_boundary_chunk(step.rows());
          boundary_import_(step.rows(), model_);
          break;
        case StepKind::boundary_export:
          model_.synchronize();
          boundary_export_(step.rows(), model_);
          break;
        case StepKind::embed:
          model_.embed(step.rows(), tokens.subspan(step.begin - plan.position, step.end - step.begin), collective_);
          if (trace_) book(request_row, TracePhase::embed, start);
          break;
        case StepKind::engram:
          model_.engram(step.layer, step.rows(), collective_);
          if (trace_) book(step.layer, TracePhase::engram, start);
          break;
        case StepKind::attention:
          export_tail(step, tail, exported);
          model_.attention(step.layer, step.span(), collective_);
          ++result.spans;
          if (trace_) book(step.layer, TracePhase::attention, start);
          break;
        case StepKind::open:
          checkpoints_.open(step.begin, step.aux);
          if (trace_) book(request_row, TracePhase::checkpoint, start);
          break;
        case StepKind::capture:
          checkpoints_.capture(step.begin, step.layer);
          if (trace_) book(request_row, TracePhase::checkpoint, start);
          break;
        case StepKind::close:
          checkpoints_.close(step.begin);
          ++result.checkpoints;
          if (trace_) book(request_row, TracePhase::checkpoint, start);
          break;
        case StepKind::ffn:
          run_ffn(plan, step, result);
          break;
        case StepKind::decode:
          check(shape.boundary_role == BoundaryRole::full_model && !tokens.empty(),
                "pipeline stages cannot scalar-decode");
          model_.set_position(plan.end);
          positioned = true;
          result.logits = model_.decode(tokens.back(), collective_);
          if (trace_) book(request_row, TracePhase::decode, start);
          break;
      }
    }
    model_.synchronize();
    if (!positioned) model_.set_position(plan.end);
    result.position = model_.position();
    check(result.position == plan.position + plan.tokens, "the session position after the prefill differs");
    result.main_hidden = model_.main_hidden();
    if (result.main_hidden.data != nullptr) {
      // Every target layer this stage runs must have exported the whole tail
      // (the CED cones keep the last window rows computed at layers 37..39).
      for (std::size_t third = 0; third < exported.size(); ++third) {
        const auto layer = main_hidden_layers[third];
        const bool runs = layer >= shape.layer_begin && layer < shape.execution_layer_end();
        check(exported[third] == (runs ? keep : 0), "the main_hidden export misses tail rows");
      }
      result.main_hidden.rows = static_cast<std::size_t>(keep);
      result.main_hidden.first_position = tail;
    }
  } catch (...) {
    failed_ = true;
    checkpoints_.discard();
    release_live_layers();
    collective_.abort();
    throw;
  }
  running_ = false;
  result.milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  return result;
}

// M6: before a target layer's attention call, the tail rows among the rows
// whose hc holds this layer's input. Those are [span.window, span.end): the
// full rows of the previous layer (its cone start equals this layer's window
// start), so the window-KV rows of the last layer (no full rows in a state-only
// run) are exported too. Project-only rows [begin, window) carry no input here.
void PrefillDriver::export_tail(const Step& step, std::uint64_t tail,
                                std::array<std::uint64_t, 3>& exported) {
  for (std::size_t third = 0; third < exported.size(); ++third) {
    if (step.layer != main_hidden_layers[third]) continue;
    const auto begin = std::max(step.window, tail);
    if (begin >= step.end) return;
    model_.export_main_hidden(step.layer, {begin, step.end}, static_cast<std::size_t>(begin - tail), third);
    exported[third] += step.end - begin;
    return;
  }
}

// Router, then this rank's owned Experts in arrival order (each read once per
// super-chunk), the owner all-reduce with the shared Expert, and the release of
// the layer's Expert blocks once its device work is complete.
void PrefillDriver::run_ffn(const PrefillPlan& plan, const Step& step, PrefillResult& result) {
  const auto rows = plan.ffn_rows(step);
  const auto layer = static_cast<std::uint32_t>(step.layer);
  auto start = mark();
  std::fill(counts_.begin(), counts_.end(), 0U);
  model_.route(layer, rows, counts_);
  touched_.clear();
  for (std::uint32_t index = 0; index < owned_; ++index)
    if (counts_[index] != 0) touched_.push_back(first_owned_ + index);
  const bool on_demand = static_cast<ExpertPolicy>(step.aux) == ExpertPolicy::on_demand;
  if (route_observer_) route_observer_(layer, first_owned_, counts_, on_demand);
  if (on_demand) {
    // Only this rank's routed Experts, all requested at once; a rank that owns
    // none of them has nothing to read (and nothing to release).
    if (!touched_.empty()) {
      store_.prefetch(layer, touched_);
      live_layers_.push_back(layer);
    }
    ++result.on_demand_layers;
    if (lookahead_) speculate_next(plan, step, result);
  }
  if (trace_) book(layer, TracePhase::route, start);
  if (!overlap_) {
    // Ascending ids, each acquire blocking for its own block (the pre-lever-1
    // order; the model port's waves launch on their own).
    for (const auto expert : touched_) {
      start = mark();
      const void* weights = store_.acquire(layer, expert);
      if (trace_) trace_->add(layer, TracePhase::io_wait, since(start));
      start = mark();
      model_.expert(layer, expert, weights);
      if (trace_) book(layer, TracePhase::expert, start);
      ++result.expert_calls;
    }
  } else {
    run_arrivals(layer, result);
  }
  start = mark();
  model_.combine(layer, rows, collective_);
  model_.synchronize();
  if (trace_) book(layer, TracePhase::combine, start);
  if (const auto found = std::find(live_layers_.begin(), live_layers_.end(), layer); found != live_layers_.end()) {
    live_layers_.erase(found);
    store_.release_layer(layer);
  }
}

// Arrival order (lever 1, MIRAGE_V41_PREFILL_OVERLAP=1): the blocks ready now
// first, so their GEMMs run while the misses are read, then each miss as its
// read completes, launched in about 8 batches. The model port keeps y in
// ascending Expert id, so the bits do not depend on this order (nor on the
// store's timing).
void PrefillDriver::run_arrivals(std::uint32_t layer, PrefillResult& result) {
  pending_.clear();
  auto start = mark();
  for (const auto expert : touched_) {
    if (const void* weights = store_.try_acquire(layer, expert)) {
      model_.expert(layer, expert, weights);
      ++result.expert_calls;
    } else {
      pending_.push_back(expert);
    }
  }
  if (pending_.size() != touched_.size()) model_.launch(layer);
  if (trace_) book(layer, TracePhase::expert, start);
  const std::size_t misses = pending_.size(), batch = std::max<std::size_t>(1, (misses + 7) / 8);
  for (std::size_t left = misses; left != 0;) {
    start = mark();
    const auto arrival = store_.acquire_any(layer, std::span<const std::uint32_t>(pending_.data(), left));
    check(arrival.index < left && arrival.weights != nullptr, "the store's arrival differs");
    if (trace_) trace_->add(layer, TracePhase::io_wait, since(start));
    start = mark();
    model_.expert(layer, pending_[arrival.index], arrival.weights);
    ++result.expert_calls;
    pending_[arrival.index] = pending_[--left];
    if ((misses - left) % batch == 0 || left == 0) model_.launch(layer);
    if (trace_) book(layer, TracePhase::expert, start);
  }
}

// Prefill lookahead (step 2): layer L+1's Router over layer L's FFN rows,
// right after L's demand reads were requested, so the drive keeps reading
// across the layer boundary (attention(L+1) and route(L+1) no longer leave it
// idle). Only when L+1 is on demand in this super-chunk: a prefetched layer
// already reads its whole set ahead. (Traced as part of the layer's route.)
void PrefillDriver::speculate_next(const PrefillPlan& plan, const Step& step, PrefillResult& result) {
  const auto next_layer = static_cast<std::uint32_t>(step.layer) + 1;
  if (next_layer >= plan.config.execution_layer_end()) return;
  const Step* next = nullptr;
  for (auto it = plan.steps.begin() + (&step - plan.steps.data()) + 1; it != plan.steps.end(); ++it) {
    if (it->kind == StepKind::chunk) break;  // the next layer's FFN is in this super-chunk or not at all
    if (it->kind == StepKind::ffn && it->layer == next_layer) {
      next = &*it;
      break;
    }
  }
  if (next == nullptr || static_cast<ExpertPolicy>(next->aux) != ExpertPolicy::on_demand) return;
  std::fill(predicted_counts_.begin(), predicted_counts_.end(), 0U);
  if (model_.predict(step.layer, plan.ffn_rows(step), predicted_counts_)) {
    predicted_.clear();
    for (std::uint32_t index = 0; index < owned_; ++index)
      if (predicted_counts_[index] != 0) predicted_.push_back(first_owned_ + index);
    store_.speculate(next_layer, predicted_);
    ++result.speculated_layers;
    result.speculated_experts += predicted_.size();
  }
}

// ---- small-span mode ---------------------------------------------------------

SpanResult PrefillDriver::run_span(const SpanRequest& request, std::span<const std::int64_t> tokens) {
  check(config_.boundary_role == BoundaryRole::full_model, "pipeline stages do not support small-span execution");
  check(binding_ready(), "span transaction is incomplete or failed");
  const std::size_t w = request.rows;
  check(w >= 1 && w <= max_span_rows && tokens.size() == w, "span rows differ");
  check(model_.position() == request.position && request.position + w <= config_.max_positions,
        "the span position differs from the session's");
  check(live_sets_.empty(), "Expert sets left live by an earlier span");
  const auto started = Clock::now();
  const RowInterval rows{request.position, request.position + w};
  const AttentionSpan span{request.position, request.position, request.position, request.position + w};
  check(!span_verify_, "a verify span was not rolled back (rollback_span is mandatory)");
  running_ = true;
  span_position_ = request.position;
  span_rows_ = w;
  span_usable_ = 0;
  span_verify_ = request.verify;
  span_budget_ = spec_fault_cap_;
  span_extra_required_ = span_cap_misses_ = 0;
  if (trace_) {
    check(trace_->ms.size() == config_.layers + 1U, "the trace's layer count differs");
    trace_->reset();
    model_.synchronize();
  }
  SpanResult result{};
  std::size_t valid = w;
  try {
    auto start = mark();
    if (request.verify) model_.begin_verify(request.position, w);
    model_.engram_prefetch(request.position, tokens);
    model_.begin_chunk(rows);
    model_.embed(rows, tokens, collective_);
    if (trace_) book(config_.layers, TracePhase::embed, start);
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
      if (std::find(config_.engram_layers.begin(), config_.engram_layers.end(), layer) !=
          config_.engram_layers.end()) {
        start = mark();
        model_.engram(layer, rows, collective_);
        if (trace_) book(layer, TracePhase::engram, start);
      }
      start = mark();
      // M6: every span row is a full row, so its hc is this layer's input here.
      for (std::size_t third = 0; third < 3; ++third)
        if (layer == main_hidden_layers[third]) model_.export_main_hidden(layer, rows, 0, third);
      model_.attention(layer, span, collective_);
      if (trace_) book(layer, TracePhase::attention, start);
      span_ffn(layer, rows, request.verify, valid);
    }
    start = mark();
    const auto head = model_.span_head(rows, valid, collective_);
    if (trace_) book(config_.layers, TracePhase::decode, start);
    release_sets(0);
    model_.synchronize();
    model_.end_span();  // M10: the Windows' status word (throws: fail closed)
    model_.set_position(request.position + w);
    check(head.usable_rows >= 1 && head.usable_rows <= valid && head.logits.data != nullptr,
          "the span head's usable rows differ");
    result.valid_rows = valid;
    result.usable_rows = head.usable_rows;
    span_usable_ = head.usable_rows;
    result.extra_required_keys = span_extra_required_;
    result.cap_misses = span_cap_misses_;
    result.logits = head.logits;
    result.row_stride_bytes = head.row_stride_bytes;
    result.main_hidden = model_.main_hidden();
    if (result.main_hidden.data != nullptr) {
      result.main_hidden.rows = w;
      result.main_hidden.first_position = request.position;
    }
  } catch (...) {
    failed_ = true;
    try {
      model_.synchronize();
    } catch (...) {
    }
    for (const auto layer : live_sets_) {
      try {
        store_.release_set(layer);
      } catch (...) {
      }
    }
    live_sets_.clear();
    span_rows_ = span_usable_ = 0;
    span_verify_ = false;
    collective_.abort();
    throw;
  }
  running_ = false;
  result.milliseconds = since(started);
  return result;
}

// One layer's FFN of a span: Router (+ the routes of the <= 8 rows on the host),
// ONE set (the owned Experts in row order; for verify, row 0's required and the
// other rows' per SpecFault: resident-only, required, or required up to the
// cap), the Experts in set order (V6 any order; an absent one is skipped and
// every row routed to it is invalid from here on), combine and a fence instead
// of a synchronize.
void PrefillDriver::span_ffn(std::uint32_t layer, RowInterval rows, bool verify, std::size_t& valid) {
  const std::size_t w = rows.size();
  auto start = mark();
  if (model_.window_layer(layer)) {
    // M10: the layer through the serve's prepared Window. Router on the
    // device, the w-row device-routed Expert launch (every block pinned: no
    // set, no miss, no fence), the decode's finish. Three stream enqueues.
    model_.route_device(layer, rows);
    if (trace_) book(layer, TracePhase::route, start);
    start = mark();
    model_.window(layer, rows);
    if (trace_) book(layer, TracePhase::expert, start);
    start = mark();
    model_.finish_window(layer, rows);
    if (trace_) book(layer, TracePhase::combine, start);
    return;
  }
  const RowInterval interval[1] = {rows};
  std::fill(counts_.begin(), counts_.end(), 0U);
  span_ids_.resize(w * 6);
  model_.route_span(layer, rows, counts_, span_ids_);
  if (trace_) book(layer, TracePhase::route, start);
  const auto owned = [&](std::int32_t expert) {
    return expert >= static_cast<std::int32_t>(first_owned_) &&
           expert < static_cast<std::int32_t>(first_owned_ + owned_);
  };
  const auto listed = [&](std::uint32_t expert) {
    return std::find(span_keys_.begin(), span_keys_.end(), expert) != span_keys_.end();
  };
  span_keys_.clear();
  for (std::size_t row = 0; row < w; ++row) {
    for (std::size_t slot = 0; slot < 6; ++slot) {
      const auto expert = span_ids_[row * 6 + slot];
      if (owned(expert) && !listed(static_cast<std::uint32_t>(expert)))
        span_keys_.push_back(static_cast<std::uint32_t>(expert));
    }
    span_row_end_[row] = span_keys_.size();
  }
  std::size_t routed = 0;
  for (std::uint32_t index = 0; index < owned_; ++index) routed += counts_[index] != 0 ? 1 : 0;
  for (const auto expert : span_keys_)
    check(counts_[expert - first_owned_] != 0, "a routed Expert without rows");
  check(routed == span_keys_.size(), "the Router's counts and route ids differ");
  const bool capped = verify && spec_fault_ == SpecFault::all && spec_fault_cap_ != spec_fault_unlimited;
  std::size_t required = !verify || (spec_fault_ == SpecFault::all && !capped) ? span_keys_.size() : span_row_end_[0];
  if (span_keys_.empty()) {
    // This rank owns none of the span's routes: nothing to read; y is +0.
    start = mark();
    model_.combine(layer, std::span<const RowInterval>(interval, 1), collective_);
    model_.fence(layer);
    if (trace_) book(layer, TracePhase::combine, start);
    return;
  }
  // A free set slot: the oldest live set is released once its fence passed.
  while (live_sets_.size() >= store_.max_sets()) {
    model_.wait_fence(live_sets_.front());
    store_.release_set(live_sets_.front());
    live_sets_.erase(live_sets_.begin());
  }
  span_blocks_.assign(span_keys_.size(), nullptr);
  start = mark();
  store_.acquire_set(layer, span_keys_, required, span_blocks_);
  if (capped) {
    // Rows 1, 2, ... (only rows still valid) while their misses fit the span's
    // budget; then the set again with those rows' keys required. Nothing of
    // this layer is queued yet, so the first set goes back at once.
    std::size_t extend = required, misses = 0;
    for (std::size_t row = 1; row < std::min(w, valid); ++row) {
      std::size_t row_misses = 0;
      for (auto index = span_row_end_[row - 1]; index < span_row_end_[row]; ++index)
        row_misses += span_blocks_[index] == nullptr ? 1 : 0;
      if (row_misses > span_budget_ - misses) break;
      misses += row_misses;
      extend = span_row_end_[row];
    }
    if (misses != 0) {
      store_.release_set(layer);
      span_blocks_.assign(span_keys_.size(), nullptr);
      store_.acquire_set(layer, span_keys_, extend, span_blocks_);
      required = extend;
      span_budget_ -= misses;
      span_cap_misses_ += misses;
    }
  }
  live_sets_.push_back(layer);
  if (verify) span_extra_required_ += required - span_row_end_[0];
  if (trace_) trace_->add(layer, TracePhase::io_wait, since(start));
  start = mark();
  for (std::size_t index = 0; index < span_keys_.size(); ++index) {
    const auto expert = span_keys_[index];
    if (span_blocks_[index] == nullptr) {
      check(verify && index >= required, "a required Expert block is missing");
      for (std::size_t row = 1; row < w; ++row)
        for (std::size_t slot = 0; slot < 6; ++slot)
          if (span_ids_[row * 6 + slot] == static_cast<std::int32_t>(expert)) valid = std::min(valid, row);
    }
    model_.expert(layer, expert, span_blocks_[index]);  // nullptr: skipped
  }
  model_.launch(layer);
  if (trace_) book(layer, TracePhase::expert, start);
  start = mark();
  model_.combine(layer, std::span<const RowInterval>(interval, 1), collective_);
  model_.fence(layer);
  if (trace_) book(layer, TracePhase::combine, start);
}

void PrefillDriver::release_sets(std::size_t keep) {
  while (live_sets_.size() > keep) {
    model_.wait_fence(live_sets_.front());
    store_.release_set(live_sets_.front());
    live_sets_.erase(live_sets_.begin());
  }
}

void PrefillDriver::rollback_span(std::size_t accepted) {
  check(span_verify_ && span_rows_ != 0, "rollback without a verify span");
  check(accepted >= 1 && accepted <= span_usable_, "accepted rows exceed the span's usable rows");
  check(model_.position() == span_position_ + span_rows_, "the session moved since the verify span");
  try {
    model_.rollback_verify(accepted);
    model_.synchronize();
    model_.set_position(span_position_ + accepted);
  } catch (...) {
    failed_ = true;
    collective_.abort();
    throw;
  }
  span_verify_ = false;
  span_rows_ = span_usable_ = 0;
}

void PrefillDriver::book(std::uint32_t layer, TracePhase phase, Clock::time_point start) {
  model_.synchronize();
  trace_->add(layer, phase, since(start));
}

void PrefillDriver::release_live_layers() noexcept {
  try {
    model_.synchronize();
  } catch (...) {
  }
  for (const auto layer : live_layers_) {
    try {
      store_.release_layer(layer);
    } catch (...) {
    }
  }
  live_layers_.clear();
}

// ---- gate probe -------------------------------------------------------------

namespace {

std::uint64_t mix(std::uint64_t hash, std::uint64_t value) {
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

// Unsigned numbers separated by ',' or ':' from the environment (else `fallback`).
std::vector<std::uint64_t> environment_numbers(const char* name, std::string_view fallback,
                                               const char* legacy = nullptr) {
  const char* text = std::getenv(name);
  if ((!text || !*text) && legacy) text = std::getenv(legacy);
  std::string_view rest = text ? std::string_view(text) : fallback;
  std::vector<std::uint64_t> values;
  while (!rest.empty()) {
    const auto end = rest.find_first_of(",:");
    const auto item = rest.substr(0, end);
    std::uint64_t value{};
    const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
    check(parsed.ec == std::errc{} && parsed.ptr == item.data() + item.size(), std::string(name) + " differs");
    values.push_back(value);
    if (end == std::string_view::npos) break;
    rest.remove_prefix(end + 1);
  }
  return values;
}

const char* mode_name(ProbeMode mode) {
  switch (mode) {
    case ProbeMode::scalar: return "scalar";
    case ProbeMode::layer: return "layer";
    case ProbeMode::ced: return "ced";
    case ProbeMode::span: return "span";
    case ProbeMode::verify: return "verify";
  }
  return "?";
}

struct ProbeRun final {
  std::uint64_t logits{}, state{}, generated_state{};
  std::vector<std::uint64_t> checkpoint_digests, step_digests;
  std::vector<std::int64_t> tokens;
  double prefill_ms{};

  [[nodiscard]] bool same(const ProbeRun& other) const {
    return logits == other.logits && state == other.state && generated_state == other.generated_state &&
           checkpoint_digests == other.checkpoint_digests && step_digests == other.step_digests &&
           tokens == other.tokens;
  }
};

}  // namespace

std::vector<CheckpointTarget> default_checkpoints(std::uint64_t prefix, std::uint64_t tokens, std::uint64_t interval) {
  std::vector<CheckpointTarget> result;
  if (tokens < 2) return result;
  const auto end = prefix + tokens - 1;  // E: the last token runs as a decode step
  const auto add = [&](std::uint64_t position, std::uint8_t kind) {
    if (position <= prefix || position > end) return;
    for (auto& item : result)
      if (item.position == position) {
        item.kind = std::max(item.kind, kind);
        return;
      }
    result.push_back({position, kind});
  };
  if (interval != 0)
    for (auto position = (prefix / interval + 1) * interval; position <= end; position += interval) add(position, 0);
  add((prefix + tokens / 3) | 1ULL, 2);            // an odd shared-prefix boundary
  add((prefix + 2 * tokens / 3) & ~1ULL, 2);       // an even one
  add(end, 1);                                     // the turn checkpoint (state before the decode step)
  std::sort(result.begin(), result.end(),
            [](const CheckpointTarget& x, const CheckpointTarget& y) { return x.position < y.position; });
  return result;
}

std::vector<std::int64_t> synthetic_tokens(std::int64_t seed, std::size_t length, std::uint64_t vocab) {
  std::vector<std::int64_t> tokens(length);
  std::uint64_t state = static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ULL + 0x632be59bd9b4e019ULL;
  for (auto& token : tokens) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    token = static_cast<std::int64_t>((z ^ (z >> 31)) % vocab);
  }
  return tokens;
}

std::vector<ProbeCase> probe_cases_from_environment() {
  const auto numbers = environment_numbers("MIRAGE_V41_PREFILL_GATE_CASES", "0:300,0:3000,0:20000,3000:300");
  check(!numbers.empty() && numbers.size() % 2 == 0, "MIRAGE_V41_PREFILL_GATE_CASES must list P:N pairs");
  const auto generate = environment_numbers("MIRAGE_V41_PREFILL_GATE_GENERATE", "16");
  const auto interval = environment_numbers("MIRAGE_SESSION_CHECKPOINT_INTERVAL", "8192",
                                            "MIRAGE_V41_CHECKPOINT_INTERVAL");
  check(generate.size() == 1 && interval.size() == 1, "gate settings differ");
  std::vector<ProbeCase> cases;
  for (std::size_t index = 0; index < numbers.size(); index += 2) {
    ProbeCase item;
    item.prefix = numbers[index];
    item.tokens = numbers[index + 1];
    check(item.tokens >= 2, "a gate case needs at least two tokens");
    item.checkpoints = default_checkpoints(item.prefix, item.tokens, interval[0]);
    item.generate = generate[0];
    item.seed = 671 + static_cast<std::int64_t>(index);
    cases.push_back(std::move(item));
  }
  return cases;
}

std::vector<ProbeMode> probe_modes_from_environment() {
  const char* text = std::getenv("MIRAGE_V41_PREFILL_GATE_MODES");
  std::string_view rest = text ? std::string_view(text) : std::string_view("scalar,layer,ced");
  std::vector<ProbeMode> modes;
  while (!rest.empty()) {
    const auto comma = rest.find(',');
    const auto item = rest.substr(0, comma);
    if (item == "scalar") modes.push_back(ProbeMode::scalar);
    else if (item == "layer") modes.push_back(ProbeMode::layer);
    else if (item == "ced") modes.push_back(ProbeMode::ced);
    else if (item == "span") modes.push_back(ProbeMode::span);
    else if (item == "verify") modes.push_back(ProbeMode::verify);
    else check(false, "MIRAGE_V41_PREFILL_GATE_MODES differs");
    if (comma == std::string_view::npos) break;
    rest.remove_prefix(comma + 1);
  }
  check(!modes.empty(), "no gate modes");
  return modes;
}

bool run_prefill_probe(ProbeHooks& hooks, PrefillDriver& driver, std::span<const ProbeCase> cases,
                       std::span<const ProbeMode> modes, std::ostream& out) {
  check(hooks.reset && hooks.step && hooks.checkpoint && hooks.state_digest && hooks.checkpoint_digest &&
            hooks.logits && hooks.synchronize,
        "gate hooks are missing");
  std::size_t runs = 0, mismatches = 0;
  const bool ced_before = driver.config().ced;
  for (const auto& probe : cases) {
    const auto all = synthetic_tokens(probe.seed, probe.prefix + probe.tokens);
    const auto prefix = std::span<const std::int64_t>(all).first(probe.prefix);
    const auto prompt = std::span<const std::int64_t>(all).subspan(probe.prefix);
    const auto end = probe.prefix + probe.tokens - 1;
    ProbeRun reference;
    for (std::size_t index = 0; index < modes.size(); ++index) {
      const auto mode = modes[index];
      ProbeRun run;
      hooks.reset();
      if (!prefix.empty()) {
        // A state-only run (decode_last = false, serving's PrefillSession
        // mode): layer-major in the scalar and layer modes, CED in the ced
        // mode, so a continuation case also gates CED's state-only end.
        driver.set_ced(mode == ProbeMode::ced);
        const PrefillRequest request{0, prefix.size(), false, {}};
        driver.run(request, prefix);
      }
      hooks.synchronize();
      const auto started = std::chrono::steady_clock::now();
      std::int64_t next{};
      if (mode == ProbeMode::scalar) {
        std::size_t checkpoint = 0;
        for (std::size_t offset = 0; offset < prompt.size(); ++offset) {
          const auto position = probe.prefix + offset;
          if (checkpoint < probe.checkpoints.size() && probe.checkpoints[checkpoint].position == position)
            hooks.checkpoint(probe.checkpoints[checkpoint++].kind);
          const bool want = offset + 1 == prompt.size();
          const auto token = hooks.step(prompt[offset], want, want ? &run.logits : nullptr);
          if (want) next = token;
        }
      } else if (mode == ProbeMode::span) {
        // Spans of <= 8 rows, each ending at the next checkpoint position; the
        // last row's logits come from the last span's head (no decode step).
        std::size_t checkpoint = 0, offset = 0;
        SpanResult last{};
        std::size_t last_rows = 0;
        while (offset < prompt.size()) {
          const auto position = probe.prefix + offset;
          if (checkpoint < probe.checkpoints.size() && probe.checkpoints[checkpoint].position == position)
            hooks.checkpoint(probe.checkpoints[checkpoint++].kind);
          std::size_t rows = std::min<std::size_t>(max_span_rows, prompt.size() - offset);
          if (checkpoint < probe.checkpoints.size())
            rows = std::min<std::size_t>(rows, probe.checkpoints[checkpoint].position - position);
          last = driver.run_span({position, rows, false}, prompt.subspan(offset, rows));
          check(last.valid_rows == rows && last.usable_rows == rows, "a non-verify span lost rows");
          last_rows = rows;
          offset += rows;
        }
        next = hooks.logits(last.row(last_rows - 1, last_rows), &run.logits);
      } else if (mode == ProbeMode::verify) {
        // Verify spans committed with rollback_span(usable rows); the next span
        // starts at the first rolled-back row. The last prompt row's logits are
        // read before its span's commit.
        std::size_t checkpoint = 0, offset = 0;
        while (offset < prompt.size()) {
          const auto position = probe.prefix + offset;
          if (checkpoint < probe.checkpoints.size() && probe.checkpoints[checkpoint].position == position)
            hooks.checkpoint(probe.checkpoints[checkpoint++].kind);
          std::size_t rows = std::min<std::size_t>(max_span_rows, prompt.size() - offset);
          if (checkpoint < probe.checkpoints.size())
            rows = std::min<std::size_t>(rows, probe.checkpoints[checkpoint].position - position);
          const auto result = driver.run_span({position, rows, true}, prompt.subspan(offset, rows));
          const auto accepted = result.usable_rows;
          if (offset + accepted == prompt.size()) next = hooks.logits(result.row(accepted - 1, rows), &run.logits);
          driver.rollback_span(accepted);
          offset += accepted;
        }
      } else {
        driver.set_ced(mode == ProbeMode::ced);
        const PrefillRequest request{probe.prefix, probe.tokens, true, probe.checkpoints};
        const auto result = driver.run(request, prompt);
        next = hooks.logits(result.logits, &run.logits);
      }
      hooks.synchronize();
      run.prefill_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      run.state = hooks.state_digest();
      for (const auto& checkpoint : probe.checkpoints)
        run.checkpoint_digests.push_back(hooks.checkpoint_digest(checkpoint.position));
      for (std::size_t step = 0; step < probe.generate; ++step) {
        run.tokens.push_back(next);
        std::uint64_t digest{};
        next = hooks.step(next, true, &digest);
        run.step_digests.push_back(digest);
      }
      run.generated_state = hooks.state_digest();
      const bool same = index == 0 || run.same(reference);
      if (index == 0) reference = run;
      ++runs;
      mismatches += same ? 0 : 1;
      std::uint64_t checkpoints_hash = 1469598103934665603ULL;
      for (const auto value : run.checkpoint_digests) checkpoints_hash = mix(checkpoints_hash, value);
      std::uint64_t steps_hash = 1469598103934665603ULL;
      for (const auto value : run.step_digests) steps_hash = mix(steps_hash, value);
      out << "v41_prefill_gate prefix=" << probe.prefix << " length=" << probe.tokens << " mode=" << mode_name(mode)
          << " end=" << end << " checkpoints=";
      for (std::size_t item = 0; item < probe.checkpoints.size(); ++item)
        out << (item ? "," : "") << probe.checkpoints[item].position;
      out << std::hex << " logits=" << run.logits << " state=" << run.state << " ckpt=" << checkpoints_hash
          << " steps=" << steps_hash << " final_state=" << run.generated_state << std::dec
          << " prefill_ms=" << run.prefill_ms << " prefill_tok_s=" << probe.tokens * 1000.0 / run.prefill_ms
          << " match=" << (same ? "yes" : "NO") << " tokens=";
      for (std::size_t item = 0; item < run.tokens.size(); ++item) out << (item ? "," : "") << run.tokens[item];
      out << std::endl;
    }
  }
  driver.set_ced(ced_before);
  const bool passed = mismatches == 0;
  out << "v41_prefill_gate_result=" << (passed ? "PASS" : "FAIL") << " runs=" << runs << " mismatches=" << mismatches
      << std::endl;
  return passed;
}

}  // namespace mirage::experiments::deepseek_v41::serve
