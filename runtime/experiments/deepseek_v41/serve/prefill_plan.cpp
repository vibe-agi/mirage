#include "prefill_plan.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace mirage::experiments::deepseek_v41::serve {

namespace {

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("V4.1 prefill plan: ") + what);
}

void check_config(const PrefillConfig& config) {
  require(config.layers >= 1 && config.first_decoder_layer <= config.layers, "layer counts differ");
  require(config.layer_begin < config.execution_layer_end() && config.execution_layer_end() <= config.layers,
          "execution layer range differs");
  // Pipeline stages (TP2 x PP2, and module A2's TP4 stages): the 40-layer
  // model at TP world 2 or 4, producer [0, b) and consumer [b, 40). Only the
  // producer embeds and runs Engram, so every Engram layer must lie below b.
  // Which b the serve may use (a KV source layer) is pipeline_stage.hpp's
  // validate_pipeline_placement; the plan composes for any such b.
  const auto stage_model = [&] {
    if (config.layers != 40 || config.first_decoder_layer != 20 || (config.world != 2 && config.world != 4))
      return false;
    const auto boundary = config.boundary_role == BoundaryRole::producer ? config.execution_layer_end() : config.layer_begin;
    for (const auto layer : config.engram_layers)
      if (layer >= boundary) return false;
    return true;
  };
  switch (config.boundary_role) {
    case BoundaryRole::full_model:
      require(config.layer_begin == 0 && config.execution_layer_end() == config.layers, "full-model range differs");
      break;
    case BoundaryRole::producer:
      require(stage_model() && config.layer_begin == 0 && config.execution_layer_end() < 40, "producer range differs");
      break;
    case BoundaryRole::consumer:
      require(stage_model() && config.layer_begin > 0 && config.execution_layer_end() == 40, "consumer range differs");
      break;
    default: require(false, "boundary role differs");
  }
  require(config.window >= 1, "window must be >= 1");
  require(config.super_chunk_rows >= 1 && config.sub_chunk_rows >= 1, "chunk sizes must be >= 1");
  require(config.world >= 1 && config.experts >= config.world && config.experts % config.world == 0,
          "Expert owners differ");
  require(config.layers <= std::numeric_limits<std::uint16_t>::max(), "too many layers");
  require(config.max_ffn_intervals >= 1, "an FFN call must accept an interval");
  for (std::size_t index = 0; index < config.engram_layers.size(); ++index)
    require(config.engram_layers[index] < config.layers &&
                (index == 0 || config.engram_layers[index - 1] < config.engram_layers[index]),
            "Engram layers must be increasing layer ids");
}

bool is_engram_layer(const PrefillConfig& config, std::uint32_t layer) {
  return config.boundary_role != BoundaryRole::consumer &&
         std::find(config.engram_layers.begin(), config.engram_layers.end(), layer) !=
         config.engram_layers.end();
}

std::uint64_t clamp_start(std::int64_t start, std::uint64_t low, std::uint64_t high) {
  if (start <= static_cast<std::int64_t>(low)) return low;
  return std::min<std::uint64_t>(static_cast<std::uint64_t>(start), high);
}

// Start of the window (output = false) or output rows of `target`'s cone at
// decoder layer `layer`, as a signed position (may precede 0). Output rows of
// the last layer: none (start = target).
std::int64_t cone_start(const PrefillConfig& config, std::uint64_t target, std::uint32_t layer, bool output) {
  const auto last = static_cast<std::int64_t>(config.layers) - 1;
  const auto hops = last - static_cast<std::int64_t>(layer) - (output ? 1 : 0);
  if (hops < 0) return static_cast<std::int64_t>(target);
  const auto w = static_cast<std::int64_t>(config.window);
  return static_cast<std::int64_t>(target) - w - (w - 1) * hops;
}

bool ced_layer(const PrefillConfig& config, std::uint32_t layer) {
  return config.ced && layer >= config.first_decoder_layer;
}

// The work rows of one layer between two consecutive split points [s0, s1),
// with `next` the first target >= s1 (later targets' cones start later, so the
// union over all targets is the suffix `next` needs): project [begin, window),
// window [window, full), full [full, s1). `begin` is s0 when the layer projects
// every row (first decoder layer), else the first window row (begin == s1:
// nothing to do in this segment).
AttentionSpan segment_span(const PrefillConfig& config, std::uint32_t layer, std::uint64_t s0,
                           std::uint64_t s1, std::uint64_t next) {
  if (!ced_layer(config, layer)) return {s0, s0, s0, s1};
  const auto window = clamp_start(cone_start(config, next, layer, false), s0, s1);
  const auto full = clamp_start(cone_start(config, next, layer, true), s0, s1);
  const auto begin = layer == config.first_decoder_layer ? s0 : window;
  return {begin, window, std::max(full, window), s1};
}

class Builder final {
 public:
  Builder(const PrefillConfig& config, PrefillPlan& plan) : config_(config), plan_(plan) {}

  void build() {
    const auto begin = plan_.position, end = plan_.end;
    chunks_ = end > begin ? (end - begin + config_.super_chunk_rows - 1) / config_.super_chunk_rows : 0;
    // Request start, in NVMe order: layer 0's cold Experts, then the Engram rows
    // of every token (V9 issues table 0 before table 1), then layer 1's Experts
    // (announced while layer 0 computes).
    prefetch_if_needed(0, config_.layer_begin);
    if (config_.boundary_role != BoundaryRole::consumer)
      push({StepKind::engram_prefetch, 0, 0, begin, begin, begin, plan_.position + plan_.tokens});
    for (std::uint64_t chunk = 0; chunk < chunks_; ++chunk) emit_chunk(chunk);
    if (plan_.decode_last) push({StepKind::decode, 0, 0, end, end, end, end + 1});
  }

 private:
  [[nodiscard]] RowInterval chunk_rows(std::uint64_t chunk) const {
    const auto a = plan_.position + chunk * config_.super_chunk_rows;
    return {a, std::min(a + config_.super_chunk_rows, plan_.end)};
  }

  // First target >= position (the end E is always a target).
  [[nodiscard]] std::uint64_t next_target(std::uint64_t position) const {
    for (const auto& checkpoint : plan_.checkpoints)
      if (checkpoint.position >= position) return checkpoint.position;
    return plan_.end;
  }
  [[nodiscard]] const CheckpointTarget* checkpoint_at(std::uint64_t position) const {
    for (const auto& checkpoint : plan_.checkpoints)
      if (checkpoint.position == position) return &checkpoint;
    return nullptr;
  }

  // Calls visit(span, s1) for every split segment [s0, s1) of the chunk.
  template <typename Visit>
  void segments(RowInterval rows, std::uint32_t layer, Visit&& visit) const {
    auto s0 = rows.begin;
    while (s0 < rows.end) {
      auto s1 = rows.end;
      for (const auto& checkpoint : plan_.checkpoints)
        if (checkpoint.position > s0 && checkpoint.position < s1) {
          s1 = checkpoint.position;
          break;
        }
      visit(segment_span(config_, layer, s0, s1, next_target(s1)), s1);
      s0 = s1;
    }
  }

  [[nodiscard]] std::uint64_t ffn_row_count(std::uint64_t chunk, std::uint32_t layer) const {
    std::uint64_t rows = 0;
    segments(chunk_rows(chunk), layer, [&](const AttentionSpan& span, std::uint64_t) {
      rows += span.end - span.full;
    });
    return rows;
  }

  void prefetch_if_needed(std::uint64_t chunk, std::uint32_t layer) {
    if (chunk >= chunks_) return;
    const auto rows = ffn_row_count(chunk, layer);
    if (rows == 0 || rows < config_.prefetch_min_rows) return;
    push({StepKind::expert_prefetch, 0, static_cast<std::uint16_t>(layer), 0, 0, 0, 0});
    ++plan_.stats.prefetched_layers;
  }

  void emit_chunk(std::uint64_t chunk) {
    const auto rows = chunk_rows(chunk);
    ++plan_.stats.super_chunks;
    plan_.stats.max_chunk_rows = std::max(plan_.stats.max_chunk_rows, rows.size());
    push({StepKind::chunk, 0, 0, rows.begin, rows.begin, rows.begin, rows.end});
    push({config_.boundary_role == BoundaryRole::consumer ? StepKind::boundary_import : StepKind::embed,
          0, 0, rows.begin, rows.begin, rows.begin, rows.end});
    for (std::uint32_t layer = config_.layer_begin; layer < config_.execution_layer_end(); ++layer) {
      // While this layer computes, the next pass (possibly the next chunk's
      // layer 0) streams its owned Experts in.
      if (layer + 1 < config_.execution_layer_end())
        prefetch_if_needed(chunk, layer + 1);
      else
        prefetch_if_needed(chunk + 1, config_.layer_begin);
      emit_layer(rows, layer);
    }
    if (config_.boundary_role == BoundaryRole::producer)
      push({StepKind::boundary_export, 0, 0, rows.begin, rows.begin, rows.begin, rows.end});
  }

  void emit_layer(RowInterval rows, std::uint32_t layer) {
    const auto first_interval = plan_.intervals.size();
    std::uint64_t ffn_rows = 0;
    segments(rows, layer, [&](const AttentionSpan& span, std::uint64_t s1) {
      if (span.begin < span.end) emit_span(layer, span);
      if (span.full < span.end) {
        if (plan_.intervals.size() > first_interval && plan_.intervals.back().end == span.full)
          plan_.intervals.back().end = span.end;
        else
          plan_.intervals.push_back({span.full, span.end});
        ffn_rows += span.end - span.full;
      }
      const auto* checkpoint = checkpoint_at(s1);
      if (checkpoint == nullptr) return;
      if (layer == config_.layer_begin) push({StepKind::open, checkpoint->kind, 0, s1, s1, s1, s1});
      push({StepKind::capture, 0, static_cast<std::uint16_t>(layer), s1, s1, s1, s1});
      if (layer + 1 == config_.execution_layer_end()) {
        push({StepKind::close, 0, 0, s1, s1, s1, s1});
        ++plan_.stats.checkpoints;
      }
    });
    if (ffn_rows == 0) return;
    require(plan_.intervals.size() - first_interval <= config_.max_ffn_intervals,
            "an FFN row set has more intervals than one FFN call accepts");
    const auto prefetched = ffn_rows >= config_.prefetch_min_rows;
    push({StepKind::ffn,
          static_cast<std::uint8_t>(prefetched ? ExpertPolicy::prefetched : ExpertPolicy::on_demand),
          static_cast<std::uint16_t>(layer), first_interval, first_interval, first_interval,
          plan_.intervals.size()});
    plan_.stats.ffn_row_layers += ffn_rows;
    if (!prefetched) ++plan_.stats.on_demand_layers;
  }

  // One segment's span cut into balanced sub-chunks of <= sub_chunk_rows rows;
  // at Engram layers each piece's rows are gated right before its attention.
  void emit_span(std::uint32_t layer, const AttentionSpan& span) {
    const auto rows = span.end - span.begin;
    const auto pieces = (rows + config_.sub_chunk_rows - 1) / config_.sub_chunk_rows;
    const auto base = rows / pieces, extra = rows % pieces;
    const bool engram = is_engram_layer(config_, layer);
    auto at = span.begin;
    for (std::uint64_t piece = 0; piece < pieces; ++piece) {
      const auto next = at + base + (piece < extra ? 1 : 0);
      const auto window = std::clamp(span.window, at, next);
      const auto full = std::clamp(span.full, at, next);
      if (engram) push({StepKind::engram, 0, static_cast<std::uint16_t>(layer), at, at, at, next});
      push({StepKind::attention, 0, static_cast<std::uint16_t>(layer), at, window, full, next});
      ++plan_.stats.spans;
      plan_.stats.max_span_rows = std::max(plan_.stats.max_span_rows, next - at);
      plan_.stats.project_row_layers += window - at;
      plan_.stats.window_row_layers += full - window;
      plan_.stats.full_row_layers += next - full;
      at = next;
    }
  }

  void push(const Step& step) { plan_.steps.push_back(step); }

  const PrefillConfig& config_;
  PrefillPlan& plan_;
  std::uint64_t chunks_{};
};

// ---- validation helpers -------------------------------------------------------

using Intervals = std::vector<RowInterval>;

void add(Intervals& set, RowInterval item) {
  if (item.begin < item.end) set.push_back(item);
}

Intervals merged(Intervals set) {
  std::sort(set.begin(), set.end(),
            [](const RowInterval& x, const RowInterval& y) { return x.begin < y.begin; });
  Intervals result;
  for (const auto& item : set) {
    if (!result.empty() && item.begin <= result.back().end)
      result.back().end = std::max(result.back().end, item.end);
    else
      result.push_back(item);
  }
  return result;
}

Intervals intersect(const Intervals& set, RowInterval rows) {
  Intervals result;
  for (const auto& item : set) add(result, {std::max(item.begin, rows.begin), std::min(item.end, rows.end)});
  return result;
}

// rows minus the union of `set`.
Intervals subtract(RowInterval rows, const Intervals& set) {
  Intervals result;
  auto at = rows.begin;
  for (const auto& item : merged(set)) {
    if (item.end <= at || item.begin >= rows.end) continue;
    add(result, {at, std::max(at, item.begin)});
    at = std::max(at, item.end);
  }
  add(result, {at, rows.end});
  return result;
}

bool same(const Intervals& x, const Intervals& y) {
  if (x.size() != y.size()) return false;
  for (std::size_t index = 0; index < x.size(); ++index)
    if (x[index].begin != y[index].begin || x[index].end != y[index].end) return false;
  return true;
}

std::string describe(const Intervals& set) {
  std::ostringstream out;
  out << "{";
  for (std::size_t index = 0; index < set.size(); ++index)
    out << (index ? " " : "") << "[" << set[index].begin << "," << set[index].end << ")";
  out << "}";
  return out.str();
}

std::uint64_t total(const Intervals& set) {
  std::uint64_t rows = 0;
  for (const auto& item : set) rows += item.size();
  return rows;
}

}  // namespace

RowInterval ced_cone(const PrefillConfig& config, std::uint64_t target, std::uint32_t layer, bool output) {
  const auto start = cone_start(config, target, layer, output);
  return {start <= 0 ? 0 : static_cast<std::uint64_t>(start), target};
}

std::size_t PrefillPlan::bytes() const noexcept {
  return steps.capacity() * sizeof(Step) + intervals.capacity() * sizeof(RowInterval) +
         checkpoints.capacity() * sizeof(CheckpointTarget) +
         config.engram_layers.capacity() * sizeof(std::uint32_t);
}

void plan_prefill(const PrefillConfig& config, const PrefillRequest& request, PrefillPlan& plan) {
  check_config(config);
  require(config.boundary_role == BoundaryRole::full_model || !request.decode_last,
          "pipeline prefill cannot scalar-decode the last token");
  require(request.tokens >= 1, "a request has at least one token");
  require(request.position <= config.max_positions && request.tokens <= config.max_positions - request.position,
          "request exceeds the session capacity");
  const auto end = request.position + request.tokens - (request.decode_last ? 1 : 0);
  for (std::size_t index = 0; index < request.checkpoints.size(); ++index) {
    const auto position = request.checkpoints[index].position;
    require(position > request.position && position <= end, "checkpoint outside (P, E]");
    require(index == 0 || request.checkpoints[index - 1].position < position,
            "checkpoints must be strictly increasing");
    require(request.checkpoints[index].kind <= 2, "checkpoint kind differs");
  }
  plan.config = config;
  plan.position = request.position;
  plan.tokens = request.tokens;
  plan.end = end;
  plan.decode_last = request.decode_last;
  plan.checkpoints.assign(request.checkpoints.begin(), request.checkpoints.end());
  plan.steps.clear();
  plan.intervals.clear();
  plan.stats = {};
  Builder(config, plan).build();
}

PrefillPlan plan_prefill(const PrefillConfig& config, const PrefillRequest& request) {
  PrefillPlan plan;
  plan_prefill(config, request, plan);
  return plan;
}

std::size_t max_plan_steps(const PrefillConfig& config, std::uint64_t max_tokens, std::size_t max_checkpoints) {
  check_config(config);
  const std::uint64_t chunks = (max_tokens + config.super_chunk_rows - 1) / config.super_chunk_rows;
  const std::uint64_t layers = config.layers, checkpoints = max_checkpoints;
  // Spans per (chunk, layer) <= ceil(rows / M) + segments; segments <= targets
  // in the chunk + 1; each span may carry one Engram step.
  const auto rows_per_span = config.sub_chunk_rows;
  const std::uint64_t spans = layers * (chunks * ((std::min(max_tokens, config.super_chunk_rows) +
                                                   rows_per_span - 1) / rows_per_span + 1) +
                                        checkpoints + 1);
  const std::uint64_t engram_spans = config.engram_layers.size() * (spans / std::max<std::uint64_t>(layers, 1) + 1);
  const std::uint64_t per_chunk = 2 + 2 * layers +
      (config.boundary_role == BoundaryRole::producer ? 1 : 0);  // chunk, embed/import, optional export
  return static_cast<std::size_t>(3 + chunks * per_chunk + spans + engram_spans + checkpoints * (layers + 2));
}

std::size_t max_plan_intervals(const PrefillConfig& config, std::uint64_t max_tokens,
                               std::size_t max_checkpoints) {
  check_config(config);
  const std::uint64_t chunks = (max_tokens + config.super_chunk_rows - 1) / config.super_chunk_rows;
  return static_cast<std::size_t>(config.layers * (chunks + max_checkpoints + 1));
}

void reserve_plan(const PrefillConfig& config, std::uint64_t max_tokens, std::size_t max_checkpoints,
                  PrefillPlan& plan) {
  plan.steps.reserve(max_plan_steps(config, max_tokens, max_checkpoints));
  plan.intervals.reserve(max_plan_intervals(config, max_tokens, max_checkpoints));
  plan.checkpoints.reserve(max_checkpoints);
  plan.config.engram_layers.reserve(config.engram_layers.size());
}

std::string validate(const PrefillPlan& plan) {
  std::string error;
  const auto fail = [&](const std::string& what) {
    if (error.empty()) error = what;
  };
  const auto& config = plan.config;
  try {
    check_config(config);
  } catch (const std::exception& failure) {
    return failure.what();
  }
  if (config.boundary_role != BoundaryRole::full_model && plan.decode_last)
    return "pipeline prefill cannot scalar-decode the last token";
  const auto P = plan.position, E = plan.end;
  const std::uint32_t L = config.layers;
  if (plan.tokens == 0 || E != P + plan.tokens - (plan.decode_last ? 1 : 0)) return "P, N and E differ";
  if (P + plan.tokens > config.max_positions) return "plan exceeds the session capacity";
  for (std::size_t index = 0; index < plan.checkpoints.size(); ++index) {
    const auto position = plan.checkpoints[index].position;
    if (position <= P || position > E || (index && plan.checkpoints[index - 1].position >= position))
      return "checkpoint list differs";
  }
  const auto& steps = plan.steps;
  const bool decode_step = !steps.empty() && steps.back().kind == StepKind::decode;
  if (decode_step != plan.decode_last || (decode_step && steps.back().begin != E))
    return "the decode step differs";
  const std::size_t last = steps.size() - (decode_step ? 1 : 0);

  // Targets: every checkpoint and E. Expected CED rows are recomputed as
  // interval unions over all targets (not the builder's per-segment suffixes).
  std::vector<std::uint64_t> targets;
  for (const auto& checkpoint : plan.checkpoints) targets.push_back(checkpoint.position);
  if (targets.empty() || targets.back() != E) targets.push_back(E);
  const auto cone = [&](std::uint32_t layer, bool output, RowInterval rows) {
    Intervals set;
    for (const auto target : targets) {
      if (output && layer + 1 >= L) continue;
      const auto start = std::max<std::int64_t>(cone_start(config, target, layer, output),
                                                static_cast<std::int64_t>(P));
      add(set, {static_cast<std::uint64_t>(start), target});
    }
    return intersect(merged(set), rows);
  };
  const auto target_inside = [&](std::uint64_t begin, std::uint64_t end) {
    return std::any_of(targets.begin(), targets.end(),
                       [&](std::uint64_t target) { return target > begin && target < end; });
  };
  const auto checkpoint_at = [&](std::uint64_t position) -> const CheckpointTarget* {
    for (const auto& checkpoint : plan.checkpoints)
      if (checkpoint.position == position) return &checkpoint;
    return nullptr;
  };

  // Prefetch announcements (chunk, layer) in execution order; each must be
  // matched by the prefetched FFN of that pass.
  std::vector<std::pair<std::uint64_t, std::uint32_t>> announced;
  std::size_t matched = 0, index = 0;
  std::uint64_t chunk = 0, chunk_begin = P, closed = 0;
  std::vector<std::uint64_t> open;
  PlanStats stats{};
  while (index < last && steps[index].kind == StepKind::expert_prefetch) {
    if (steps[index].layer != config.layer_begin) fail("the request-start prefetch must name the first selected layer");
    announced.push_back({0, config.layer_begin});
    ++index;
  }
  if (config.boundary_role != BoundaryRole::consumer) {
    if (index >= last || steps[index].kind != StepKind::engram_prefetch || steps[index].begin != P ||
        steps[index].end != P + plan.tokens)
      return "the plan must request every token's Engram rows at request start";
    ++index;
  }
  while (index < last && error.empty()) {
    const auto& head = steps[index];
    if (head.kind != StepKind::chunk) {
      fail("expected a super-chunk at step " + std::to_string(index));
      break;
    }
    const RowInterval rows{head.begin, head.end};
    if (rows.begin != chunk_begin || rows.end <= rows.begin || rows.size() > config.super_chunk_rows ||
        rows.end > E)
      fail("super-chunk bounds differ at " + std::to_string(rows.begin));
    chunk_begin = rows.end;
    ++stats.super_chunks;
    stats.max_chunk_rows = std::max(stats.max_chunk_rows, rows.size());
    ++index;
    const auto chunk_input = config.boundary_role == BoundaryRole::consumer ?
        StepKind::boundary_import : StepKind::embed;
    if (index >= last || steps[index].kind != chunk_input || steps[index].begin != rows.begin ||
        steps[index].end != rows.end)
      fail("the chunk input must follow the super-chunk");
    ++index;
    for (std::uint32_t layer = config.layer_begin; layer < config.execution_layer_end() && error.empty(); ++layer) {
      // At most one announcement per layer, naming the next pass. Layers
      // without work emit no steps, so an announcement naming a later pass
      // belongs to a later layer of this chunk (a misplaced one is left over
      // and fails as an unexpected step).
      const auto next_layer = layer + 1 < config.execution_layer_end() ? layer + 1 : config.layer_begin;
      if (index < last && steps[index].kind == StepKind::expert_prefetch && steps[index].layer == next_layer) {
        announced.push_back({layer + 1 < config.execution_layer_end() ? chunk : chunk + 1, next_layer});
        ++index;
      }
      const bool engram_layer = is_engram_layer(config, layer);
      Intervals project, window, full, ffn_rows, engram_rows, span_rows;
      std::uint64_t cursor = rows.begin, previous_end = 0;
      bool have_ffn = false;
      while (index < last && error.empty()) {
        const auto& step = steps[index];
        if (step.kind == StepKind::engram) {
          if (step.layer > layer) break;  // a later layer's first span
          const bool paired = index + 1 < last && steps[index + 1].kind == StepKind::attention &&
                              steps[index + 1].layer == step.layer && steps[index + 1].begin == step.begin &&
                              steps[index + 1].end == step.end;
          if (!engram_layer || step.layer != layer || !paired)
            fail("an Engram step must precede its own span at an Engram layer");
          add(engram_rows, {step.begin, step.end});
          ++index;
        } else if (step.kind == StepKind::attention) {
          if (step.layer != layer) break;
          if (step.begin < cursor || step.end > rows.end || step.begin >= step.end ||
              step.end - step.begin > config.sub_chunk_rows || step.window < step.begin ||
              step.full < step.window || step.end < step.full)
            fail("span bounds differ at layer " + std::to_string(layer) + " row " + std::to_string(step.begin));
          if (target_inside(step.begin, step.end)) fail("a span crosses a target");
          if (engram_layer && steps[index - 1].kind != StepKind::engram)
            fail("a span at an Engram layer lacks its Engram step");
          add(project, {step.begin, step.window});
          add(window, {step.window, step.full});
          add(full, {step.full, step.end});
          add(span_rows, {step.begin, step.end});
          ++stats.spans;
          stats.max_span_rows = std::max(stats.max_span_rows, step.end - step.begin);
          stats.project_row_layers += step.window - step.begin;
          stats.window_row_layers += step.full - step.window;
          stats.full_row_layers += step.end - step.full;
          cursor = previous_end = step.end;
          ++index;
        } else if (step.kind == StepKind::open) {
          const auto* checkpoint = checkpoint_at(step.begin);
          if (layer != config.layer_begin || checkpoint == nullptr || checkpoint->kind != step.aux || step.begin != previous_end ||
              steps[index - 1].kind != StepKind::attention ||
              std::find(open.begin(), open.end(), step.begin) != open.end())
            fail("checkpoint open differs at " + std::to_string(step.begin));
          open.push_back(step.begin);
          ++index;
        } else if (step.kind == StepKind::capture) {
          // Directly after the span of this layer that ends at the position (at
          // layer 0 the open sits in between).
          const auto& before = steps[index - 1];
          const auto& span = before.kind == StepKind::open && index >= 2 ? steps[index - 2] : before;
          if (step.layer != layer || step.begin != previous_end || checkpoint_at(step.begin) == nullptr ||
              std::find(open.begin(), open.end(), step.begin) == open.end() || span.kind != StepKind::attention ||
              span.layer != layer || span.end != step.begin)
            fail("capture differs at layer " + std::to_string(layer) + " position " + std::to_string(step.begin));
          ++index;
        } else if (step.kind == StepKind::close) {
          if (layer + 1 != config.execution_layer_end() || steps[index - 1].kind != StepKind::capture || steps[index - 1].begin != step.begin ||
              std::find(open.begin(), open.end(), step.begin) == open.end())
            fail("checkpoint close differs");
          std::erase(open, step.begin);
          ++closed;
          ++index;
        } else if (step.kind == StepKind::ffn) {
          if (step.layer != layer || step.begin > step.end || step.end > plan.intervals.size() ||
              step.end - step.begin > config.max_ffn_intervals) {
            fail("FFN step differs");
            break;
          }
          for (const auto& item : plan.ffn_rows(step)) add(ffn_rows, item);
          const auto count = total(merged(ffn_rows));
          const auto policy =
              count >= config.prefetch_min_rows ? ExpertPolicy::prefetched : ExpertPolicy::on_demand;
          if (step.aux != static_cast<std::uint8_t>(policy)) fail("Expert policy differs");
          const std::pair<std::uint64_t, std::uint32_t> pass{chunk, layer};
          const bool was_announced = std::find(announced.begin(), announced.end(), pass) != announced.end();
          if ((policy == ExpertPolicy::prefetched) != was_announced)
            fail("prefetch announcement differs at layer " + std::to_string(layer));
          matched += was_announced ? 1 : 0;
          if (policy == ExpertPolicy::prefetched)
            ++stats.prefetched_layers;
          else
            ++stats.on_demand_layers;
          stats.ffn_row_layers += count;
          have_ffn = true;
          ++index;
          break;
        } else {
          break;
        }
      }
      if (!error.empty()) break;
      // Rows this layer must process in this chunk.
      Intervals expect_full, expect_window, expect_project;
      if (!ced_layer(config, layer)) {
        add(expect_full, rows);
      } else {
        const auto kv = cone(layer, false, rows);
        expect_full = cone(layer, true, rows);
        for (const auto& item : kv)
          for (const auto& piece : subtract(item, expect_full)) expect_window.push_back(piece);
        expect_window = merged(expect_window);
        if (layer == config.first_decoder_layer) expect_project = subtract(rows, kv);
      }
      const auto name = " rows of layer " + std::to_string(layer) + " in [" + std::to_string(rows.begin) + "," +
                        std::to_string(rows.end) + ")";
      if (!same(merged(full), merged(expect_full)))
        fail("full" + name + ": " + describe(merged(full)) + " vs " + describe(merged(expect_full)));
      if (!same(merged(window), expect_window))
        fail("window" + name + ": " + describe(merged(window)) + " vs " + describe(expect_window));
      if (!same(merged(project), merged(expect_project)))
        fail("projection" + name + ": " + describe(merged(project)) + " vs " + describe(merged(expect_project)));
      if (engram_layer && !same(merged(engram_rows), merged(span_rows))) fail("Engram" + name + " differ");
      if (have_ffn != !expect_full.empty() || (have_ffn && !same(merged(ffn_rows), merged(expect_full))))
        fail("FFN" + name + " differ");
      for (const auto& checkpoint : plan.checkpoints) {
        if (checkpoint.position <= rows.begin || checkpoint.position > rows.end) continue;
        bool captured = false;
        for (std::size_t back = index; back-- > 0 && !captured;) {
          const auto& step = steps[back];
          if (step.kind == StepKind::chunk) break;
          captured = step.kind == StepKind::capture && step.layer == layer && step.begin == checkpoint.position;
        }
        if (!captured)
          fail("checkpoint " + std::to_string(checkpoint.position) + " not captured at layer " +
               std::to_string(layer));
      }
    }
    if (config.boundary_role == BoundaryRole::producer) {
      if (index >= last || steps[index].kind != StepKind::boundary_export ||
          steps[index].begin != rows.begin || steps[index].end != rows.end)
        fail("boundary export must follow the stage's last FFN");
      else ++index;
    }
    ++chunk;
  }
  if (!error.empty()) return error;
  if (index != last) return "trailing steps";
  if (chunk_begin != E) return "super-chunks do not cover [P, E)";
  if (!open.empty()) return "a checkpoint stayed open";
  if (closed != plan.checkpoints.size()) return "checkpoint count differs";
  if (matched != announced.size()) return "a prefetch announces a pass without a prefetched FFN";
  stats.checkpoints = closed;
  const auto& s = plan.stats;
  if (s.super_chunks != stats.super_chunks || s.spans != stats.spans || s.checkpoints != stats.checkpoints ||
      s.full_row_layers != stats.full_row_layers || s.window_row_layers != stats.window_row_layers ||
      s.project_row_layers != stats.project_row_layers || s.ffn_row_layers != stats.ffn_row_layers ||
      s.prefetched_layers != stats.prefetched_layers || s.on_demand_layers != stats.on_demand_layers ||
      s.max_chunk_rows != stats.max_chunk_rows || s.max_span_rows != stats.max_span_rows)
    return "plan statistics differ";
  return {};
}

ChunkLayout chunk_layout(const PrefillConfig& config, const WorkspaceModel& model) {
  check_config(config);
  constexpr std::uint64_t hidden = 5120, copies = 4, alignment = 256;
  ChunkLayout layout;
  layout.rows = config.super_chunk_rows;
  std::uint64_t at = 0;
  const auto align = [&](std::uint64_t value) { return (value + alignment - 1) / alignment * alignment; };
  const auto array = [&](ChunkArray& item, std::uint64_t row_bytes) {
    item = {at, row_bytes};
    at = align(at + row_bytes * layout.rows);
  };
  array(layout.hc, copies * hidden * 2);
  array(layout.pre, copies * 4);
  array(layout.ffn_input, hidden * 2);
  array(layout.ffn_post, copies * 4);
  array(layout.ffn_comb, copies * copies * 4);
  array(layout.route_ids, 6 * 4);
  array(layout.route_weights, 6 * 4);
  array(layout.topk_lists, 512 * 4);
  array(layout.candidates, 2048 * 4);
  layout.phase = at;
  layout.attention_scratch_bytes = align(config.sub_chunk_rows * model.per_span_row + model.attention_fixed);
  layout.y = {layout.phase, hidden * 4};
  layout.ffn_scratch = align(layout.phase + hidden * 4 * layout.rows);
  auto ffn_per_row = model.ffn_per_row;
  auto ffn_fixed = model.ffn_fixed;
  if (model.expert_backend == mirage::backends::deepseek_v41_ffn::V41ExpertBackend::nvfp4_v1) {
    // Keep the planner's estimate structurally identical to the CUDA layout:
    // one BF16 source row plus three BF16 projection staging views per wave,
    // followed by the measured native projection scratch.
    ffn_per_row += hidden * 2;
    ffn_fixed += 16'384ULL * 3 * 2'304 * 2 + model.nvfp4_projection_scratch;
  }
  layout.ffn_scratch_bytes = align(layout.rows * ffn_per_row + ffn_fixed);
  // P1a: the deferred tail's buffer right behind the attention scratch.
  if (config.deferred_tail) {
    layout.defer = layout.phase + layout.attention_scratch_bytes;
    layout.defer_bytes = align(deferred_tail_bytes(config.sub_chunk_rows));
  }
  layout.phase_bytes = std::max({layout.attention_scratch_bytes + layout.defer_bytes,
                                 layout.ffn_scratch + layout.ffn_scratch_bytes - layout.phase,
                                 align(config.ffn_workspace_floor)});
  layout.bytes = layout.phase + layout.phase_bytes;
  return layout;
}

std::uint64_t workspace_bytes(const PrefillConfig& config, const WorkspaceModel& model) {
  return chunk_layout(config, model).bytes;
}

void check_workspace(const PrefillConfig& config, const WorkspaceModel& model, std::uint64_t budget) {
  const auto bytes = workspace_bytes(config, model);
  if (bytes > budget)
    throw std::runtime_error("V4.1 prefill workspace " + std::to_string(bytes) + " B exceeds the Rule H budget " +
                             std::to_string(budget) + " B");
}

}  // namespace mirage::experiments::deepseek_v41::serve
