// Host test of the V4.1 layer-major prefill planner (serve/prefill_plan.hpp):
// CED cones against the design's numbers and against an independent backward
// dependency propagation, unions of cones, checkpoint splits and capture
// placement, sub-chunk and super-chunk bounds, the Expert prefetch policy, the
// Engram steps, validate() on every plan (and on mutated plans, which it must
// reject), and Memory Rule H: the workspace is O(1) in context (H3) and the plan
// of a 1M-token request stays under 1 MiB of host memory without reallocation
// once reserved (H2).
#include "prefill_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sv = mirage::experiments::deepseek_v41::serve;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

template <typename F>
bool throws(F&& call) {
  try {
    call();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

sv::PrefillPlan make(const sv::PrefillConfig& config, std::uint64_t position, std::uint64_t tokens,
                     bool decode_last, const std::vector<sv::CheckpointTarget>& checkpoints) {
  const sv::PrefillRequest request{position, tokens, decode_last, checkpoints};
  auto plan = sv::plan_prefill(config, request);
  const auto error = sv::validate(plan);
  expect(error.empty(), "validate: " + error);
  expect(plan.steps.size() <= sv::max_plan_steps(config, tokens, checkpoints.size()), "step bound");
  expect(plan.intervals.size() <= sv::max_plan_intervals(config, tokens, checkpoints.size()), "interval bound");
  return plan;
}

// Row classes per layer from the plan's spans: 0 none, 1 project, 2 window, 3 full.
std::vector<std::vector<std::uint8_t>> classes(const sv::PrefillPlan& plan) {
  const auto rows = plan.end - plan.position;
  std::vector<std::vector<std::uint8_t>> result(plan.config.layers, std::vector<std::uint8_t>(rows, 0));
  for (const auto& step : plan.steps) {
    if (step.kind != sv::StepKind::attention) continue;
    for (auto p = step.begin; p < step.end; ++p) {
      auto& cell = result[step.layer][p - plan.position];
      expect(cell == 0, "a row is processed twice at one layer");
      cell = p < step.window ? 1 : p < step.full ? 2 : 3;
    }
  }
  return result;
}

// Independent derivation of the rows every layer must compute, straight from
// the dependency rules (not the planner's closed form): the state at a target C
// needs ring rows [C - W, C) at every decoder layer; a layer's output at row r
// needs its window KV over [r - W + 1, r]; a layer's window KV at r needs the
// previous layer's output at r; the first decoder layer projects every row.
std::vector<std::vector<std::uint8_t>> brute(const sv::PrefillConfig& config, std::uint64_t P, std::uint64_t E,
                                             const std::vector<std::uint64_t>& targets) {
  const auto rows = E - P;
  const auto L = config.layers, W = config.window;
  std::vector<std::vector<std::uint8_t>> result(L, std::vector<std::uint8_t>(rows, 0));
  std::vector<std::uint8_t> out(rows, 0);  // output rows needed at the current layer
  for (std::uint32_t d = L; d-- > 0;) {
    if (!config.ced || d < config.first_decoder_layer) {
      for (auto& cell : result[d]) cell = 3;
      continue;
    }
    std::vector<std::uint8_t> kv(rows, 0);
    for (const auto C : targets)
      for (auto r = C > W ? C - W : 0; r < C; ++r)
        if (r >= P) kv[r - P] = 1;
    for (std::uint64_t i = 0; i < rows; ++i)
      if (out[i])
        for (std::uint64_t back = 0; back < W && back <= i + P; ++back)
          if (i + P - back >= P) kv[i - back] = 1;
    for (std::uint64_t i = 0; i < rows; ++i)
      result[d][i] = out[i] ? 3 : kv[i] ? 2 : d == config.first_decoder_layer ? 1 : 0;
    out = kv;  // layer d's window rows are layer d-1's output rows
  }
  return result;
}

std::vector<std::uint64_t> targets_of(const sv::PrefillPlan& plan) {
  std::vector<std::uint64_t> targets;
  for (const auto& item : plan.checkpoints) targets.push_back(item.position);
  if (targets.empty() || targets.back() != plan.end) targets.push_back(plan.end);
  return targets;
}

void test_design_numbers() {
  sv::PrefillConfig config;
  config.ced = true;
  const std::uint64_t N = 10'000;
  const auto plan = make(config, 0, N, true, {});
  const auto E = N - 1;
  // One isolated cone: 2,414 output rows at layer 20, 128 at layer 38, none at 39.
  expect(sv::ced_cone(config, E, 20, true).size() == 2414, "layer-20 cone");
  expect(sv::ced_cone(config, E, 38, true).size() == 128, "layer-38 cone");
  expect(sv::ced_cone(config, E, 39, true).size() == 0, "layer-39 cone");
  expect(sv::ced_cone(config, E, 39, false).size() == 128, "layer-39 ring rows");
  expect(sv::ced_cone(config, E, 20, false).size() == 2541, "layer-20 window rows");
  std::uint64_t cone = 0;
  for (std::uint32_t d = 20; d < 40; ++d) cone += sv::ced_cone(config, E, d, true).size();
  expect(cone == 24'149, "24,149 output row-layers per cone (design: 24,150 incl. layer 39's row)");
  expect(plan.stats.full_row_layers == 20 * E + 24'149, "full row-layers with CED");
  expect(plan.stats.window_row_layers == 19 * 127 + 128, "window-only row-layers with CED");
  expect(plan.stats.project_row_layers == E - 2541, "projection-only rows at layer 20");
  const auto off = [&] {
    auto c = config;
    c.ced = false;
    return make(c, 0, N, true, {});
  }();
  expect(off.stats.full_row_layers == 40 * E && off.stats.window_row_layers == 0 &&
             off.stats.project_row_layers == 0,
         "CED off computes every row of every layer");
  // Design §3.4: 15K prompt, CED roughly halves the row-layers.
  const auto p15 = make(config, 0, 15'000, true, {});
  std::printf("CED at N=15000: %llu full row-layers (off: %llu), %llu window-only, %llu projection-only\n",
              static_cast<unsigned long long>(p15.stats.full_row_layers),
              static_cast<unsigned long long>(40ULL * 14'999),
              static_cast<unsigned long long>(p15.stats.window_row_layers),
              static_cast<unsigned long long>(p15.stats.project_row_layers));
}

void compare_with_brute(const sv::PrefillPlan& plan, const std::string& name) {
  const auto got = classes(plan);
  const auto want = brute(plan.config, plan.position, plan.end, targets_of(plan));
  for (std::uint32_t d = 0; d < plan.config.layers; ++d)
    if (got[d] != want[d]) {
      std::uint64_t row = 0;
      while (row < got[d].size() && got[d][row] == want[d][row]) ++row;
      expect(false, name + ": layer " + std::to_string(d) + " row " + std::to_string(plan.position + row) +
                        " class " + std::to_string(got[d][row]) + " vs " + std::to_string(want[d][row]));
      return;
    }
}

void test_unions_and_splits() {
  sv::PrefillConfig config;
  config.ced = true;
  config.super_chunk_rows = 4096;
  config.sub_chunk_rows = 1000;
  // Overlapping cones (checkpoints 1,000 apart), a distant one, an odd and an
  // even position, one on a super-chunk boundary and one right after it.
  const std::vector<sv::CheckpointTarget> checkpoints{
      {3001, 2}, {4096, 0}, {4097, 2}, {6000, 1}, {7000, 0}, {9999, 1}};
  const auto plan = make(config, 0, 10'000, false, checkpoints);  // E = 10,000
  compare_with_brute(plan, "unions");
  // Spans never cross a target; a capture follows the span ending there.
  for (const auto& step : plan.steps) {
    if (step.kind != sv::StepKind::attention) continue;
    for (const auto& checkpoint : checkpoints)
      expect(!(step.begin < checkpoint.position && checkpoint.position < step.end), "span crosses a checkpoint");
    expect(step.end - step.begin <= config.sub_chunk_rows, "span exceeds M");
  }
  std::size_t captures = 0;
  for (const auto& step : plan.steps) captures += step.kind == sv::StepKind::capture;
  expect(captures == checkpoints.size() * config.layers, "one capture per checkpoint and layer");
  // Balanced sub-chunks: pieces of one segment differ by at most one row.
  const auto plan2 = make(config, 0, 4097 + 1, true, {});  // one chunk of 4096, one of 1
  std::vector<std::uint64_t> sizes;
  for (const auto& step : plan2.steps)
    if (step.kind == sv::StepKind::attention && step.layer == 0) sizes.push_back(step.end - step.begin);
  expect(sizes == std::vector<std::uint64_t>({820, 819, 819, 819, 819, 1}), "balanced sub-chunks");
}

void test_random(std::uint32_t seed_count) {
  std::mt19937_64 random(20260930);
  for (std::uint32_t seed = 0; seed < seed_count; ++seed) {
    sv::PrefillConfig config;
    config.window = 1 + static_cast<std::uint32_t>(random() % 16);
    config.ced = random() % 4 != 0;
    config.super_chunk_rows = 1 + random() % 300;
    config.sub_chunk_rows = 1 + random() % 90;
    config.prefetch_min_rows = random() % 64;
    config.max_positions = 4096;
    const auto P = random() % 700;
    const auto N = 1 + random() % 900;
    const bool decode_last = random() % 3 != 0;
    const auto E = P + N - (decode_last ? 1 : 0);
    std::vector<sv::CheckpointTarget> checkpoints;
    if (E > P) {
      const auto count = random() % 6;
      for (std::uint64_t i = 0; i < count; ++i)
        checkpoints.push_back({P + 1 + random() % (E - P), static_cast<std::uint8_t>(random() % 3)});
      std::sort(checkpoints.begin(), checkpoints.end(),
                [](const auto& x, const auto& y) { return x.position < y.position; });
      checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end(),
                                    [](const auto& x, const auto& y) { return x.position == y.position; }),
                        checkpoints.end());
    }
    const auto plan = make(config, P, N, decode_last, checkpoints);
    if (E > P) compare_with_brute(plan, "random case " + std::to_string(seed));
    expect(plan.stats.max_span_rows <= config.sub_chunk_rows && plan.stats.max_chunk_rows <= config.super_chunk_rows,
           "caps");
  }
}

void test_policy_and_order() {
  sv::PrefillConfig config;
  expect(config.prefetch_min_rows == 3072, "the measured break-even threshold");
  // 3,101 rows (E = 3,100 >= 3,072): every layer prefetched, while its predecessor runs.
  auto plan = make(config, 0, 3'101, true, {});
  expect(plan.stats.prefetched_layers == 40 && plan.stats.on_demand_layers == 0, "prefetch at >= 3,072 rows");
  expect(plan.steps[0].kind == sv::StepKind::expert_prefetch && plan.steps[0].layer == 0 &&
             plan.steps[1].kind == sv::StepKind::engram_prefetch && plan.steps[1].end == 3'101,
         "request start: layer 0 Experts, then the Engram rows of every token");
  expect(plan.steps.back().kind == sv::StepKind::decode && plan.steps.back().begin == 3'100, "decode last");
  // 3,000 rows: on demand (its routed Experts after each Router), also the
  // request start (no layer-0 prefetch, the Engram rows first).
  plan = make(config, 0, 3'000, true, {});
  expect(plan.stats.prefetched_layers == 0 && plan.stats.on_demand_layers == 40, "on demand below 3,072");
  expect(plan.steps[0].kind == sv::StepKind::engram_prefetch, "on demand: no Expert prefetch at request start");
  // CED: layers 0..19 keep every row (prefetched); the decoder cones shrink below
  // 3,072 rows (on demand there); layer 38 has 128 FFN rows, layer 39 none.
  config.ced = true;
  plan = make(config, 0, 20'000, true, {});
  bool layer38 = false, layer39 = false, encoder_prefetched = true, decoder_on_demand = true;
  for (const auto& step : plan.steps) {
    if (step.kind != sv::StepKind::ffn) continue;
    const bool on_demand = static_cast<sv::ExpertPolicy>(step.aux) == sv::ExpertPolicy::on_demand;
    if (step.layer < 20) encoder_prefetched = encoder_prefetched && !on_demand;
    if (step.layer >= 21) decoder_on_demand = decoder_on_demand && on_demand;
    if (step.layer == 38) layer38 = on_demand;
    if (step.layer == 39) layer39 = true;
  }
  expect(layer38 && !layer39, "CED FFN policy at layers 38/39");
  expect(encoder_prefetched && decoder_on_demand, "CED: whole sets before layer 20, routed Experts in the cones");
  // Engram steps: before every span of layers 1 and 14 only.
  std::size_t engram = 0;
  for (std::size_t i = 0; i < plan.steps.size(); ++i)
    if (plan.steps[i].kind == sv::StepKind::engram) {
      ++engram;
      expect(plan.steps[i].layer == 1 || plan.steps[i].layer == 14, "Engram layer");
      expect(plan.steps[i + 1].kind == sv::StepKind::attention && plan.steps[i + 1].begin == plan.steps[i].begin,
             "Engram precedes its span");
    }
  expect(engram == 2 * 5, "Engram per span (19,999 rows = 5 spans of <= 4,096)");
  // Super-chunks: 70,000 rows -> 3 passes, the last with 4,464 rows.
  config.ced = false;
  config.max_positions = 1 << 20;
  plan = make(config, 5, 70'000, false, {});
  expect(plan.stats.super_chunks == 3 && plan.stats.max_chunk_rows == 32768, "super-chunks");
}

// Contract R at TP-N: the plan is a pure function of the request and is the
// same at world 2 and world 4 (every rank of either layout issues the same
// steps; only the Expert ownership in the driver depends on the world). A
// world that does not divide the Experts is refused.
void test_world_independent_plan() {
  const auto same = [](const sv::PrefillPlan& a, const sv::PrefillPlan& b) {
    if (a.steps.size() != b.steps.size() || a.intervals.size() != b.intervals.size()) return false;
    for (std::size_t i = 0; i < a.steps.size(); ++i) {
      const auto& x = a.steps[i];
      const auto& y = b.steps[i];
      if (x.kind != y.kind || x.aux != y.aux || x.layer != y.layer || x.begin != y.begin || x.window != y.window ||
          x.full != y.full || x.end != y.end)
        return false;
    }
    for (std::size_t i = 0; i < a.intervals.size(); ++i)
      if (a.intervals[i].begin != b.intervals[i].begin || a.intervals[i].end != b.intervals[i].end) return false;
    return true;
  };
  for (const bool ced : {false, true})
    for (const std::uint64_t tokens : {300ULL, 3'000ULL, 20'000ULL}) {
      sv::PrefillConfig two;
      two.ced = ced;
      auto four = two;
      four.world = 4;
      const std::vector<sv::CheckpointTarget> checkpoints{{tokens / 2, 0}, {tokens - 1, 1}};
      expect(same(make(two, 0, tokens, true, checkpoints), make(four, 0, tokens, true, checkpoints)),
             "world 4 plan differs from world 2 (N=" + std::to_string(tokens) + " ced=" + std::to_string(ced) + ")");
    }
  sv::PrefillConfig odd;
  odd.world = 5;
  bool refused = false;
  try {
    static_cast<void>(make(odd, 0, 300, true, {}));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  expect(refused, "a world that does not divide the Experts is refused");
}

void test_errors() {
  sv::PrefillConfig config;
  const auto request = [&](std::uint64_t P, std::uint64_t N, std::vector<sv::CheckpointTarget> checkpoints) {
    return [=] { static_cast<void>(sv::plan_prefill(config, {P, N, true, checkpoints})); };
  };
  expect(throws(request(0, 0, {})), "no tokens");
  expect(throws(request(10, 10, {{10, 0}})), "checkpoint at P");
  expect(throws(request(10, 10, {{19, 0}, {20, 0}})), "checkpoint past E");
  expect(throws(request(10, 10, {{15, 0}, {12, 0}})), "unsorted checkpoints");
  expect(throws(request(10, 10, {{15, 3}})), "checkpoint kind");
  expect(throws(request(131'000, 100, {})), "capacity");
  // More FFN intervals than one FFN call accepts: 70 far-apart targets in one chunk.
  sv::PrefillConfig ced = config;
  ced.ced = true;
  std::vector<sv::CheckpointTarget> many;
  for (std::uint64_t i = 1; i <= 70; ++i) many.push_back({i * 400, 0});
  expect(throws([&] { static_cast<void>(sv::plan_prefill(ced, {0, 28'100, true, many})); }), "interval cap");
  ced.max_ffn_intervals = 128;
  const auto ok = make(ced, 0, 28'100, true, many);
  expect(!ok.steps.empty(), "raised interval cap");
}

void test_validate_rejects() {
  sv::PrefillConfig config;
  config.ced = true;
  config.super_chunk_rows = 2048;
  config.sub_chunk_rows = 512;
  const auto good = make(config, 100, 5000, true, {{1001, 2}, {4000, 0}, {5099, 1}});
  const auto find = [&](sv::StepKind kind, std::uint32_t layer) {
    for (std::size_t i = 0; i < good.steps.size(); ++i)
      if (good.steps[i].kind == kind && good.steps[i].layer == layer) return i;
    return good.steps.size();
  };
  auto mutate = [&](auto change, const char* what) {
    auto plan = good;
    change(plan);
    expect(!sv::validate(plan).empty(), std::string("validate accepts: ") + what);
  };
  mutate([&](sv::PrefillPlan& p) { p.steps.erase(p.steps.begin() + static_cast<long>(find(sv::StepKind::capture, 7))); },
         "a missing capture");
  mutate([&](sv::PrefillPlan& p) { p.steps[find(sv::StepKind::attention, 25)].window += 1; }, "a shrunk window");
  mutate([&](sv::PrefillPlan& p) { p.steps[find(sv::StepKind::attention, 3)].end += 600; }, "an oversized span");
  mutate([&](sv::PrefillPlan& p) { p.steps[find(sv::StepKind::ffn, 30)].aux ^= 1; }, "a wrong Expert policy");
  mutate([&](sv::PrefillPlan& p) { p.steps.erase(p.steps.begin() + static_cast<long>(find(sv::StepKind::engram, 14))); },
         "a missing Engram step");
  mutate([&](sv::PrefillPlan& p) { p.intervals.front().end -= 1; }, "wrong FFN rows");
  mutate([&](sv::PrefillPlan& p) { std::swap(p.steps[find(sv::StepKind::attention, 0)], p.steps[find(sv::StepKind::attention, 0) + 1]); },
         "spans out of order");
  mutate([&](sv::PrefillPlan& p) { p.steps.pop_back(); }, "no decode step");
  mutate([&](sv::PrefillPlan& p) { p.steps.erase(p.steps.begin()); }, "no request-start prefetch");
  mutate([&](sv::PrefillPlan& p) { p.stats.full_row_layers += 1; }, "wrong statistics");
}

void test_rule_h() {
  sv::PrefillConfig config;
  const sv::WorkspaceModel model;
  const auto layout = sv::chunk_layout(config, model);
  // Arrays are disjoint, 256-byte aligned and inside the allocation; the phase
  // region holds both the attention scratch and y + the FFN scratch.
  const std::vector<sv::ChunkArray> arrays{layout.hc,        layout.pre,           layout.ffn_input,
                                           layout.ffn_post,  layout.ffn_comb,      layout.route_ids,
                                           layout.route_weights, layout.topk_lists, layout.candidates};
  std::uint64_t end = 0;
  for (const auto& array : arrays) {
    expect(array.offset % 256 == 0 && array.offset >= end, "array alignment and order");
    end = array.offset + array.row_bytes * layout.rows;
  }
  expect(layout.phase >= end && layout.phase % 256 == 0, "phase after the arrays");
  expect(layout.phase_bytes >= layout.attention_scratch_bytes &&
             layout.ffn_scratch + layout.ffn_scratch_bytes <= layout.phase + layout.phase_bytes &&
             layout.y.offset == layout.phase && layout.ffn_scratch >= layout.phase + layout.y.row_bytes * layout.rows,
         "phase region");
  expect(layout.bytes == sv::workspace_bytes(config, model), "workspace bytes");
  std::printf("prefill workspace per rank: %.3f GB (per-row arrays %.3f GB, phase %.3f GB)\n",
              static_cast<double>(layout.bytes) / 1e9, static_cast<double>(layout.phase) / 1e9,
              static_cast<double>(layout.phase_bytes) / 1e9);
  expect(layout.bytes <= 4'200'000'000ULL, "within design §3.2's 4.2 GB");
  expect(!throws([&] { sv::check_workspace(config, model, 4'200'000'000ULL); }), "budget check passes");
  expect(throws([&] { sv::check_workspace(config, model, layout.bytes - 1); }), "budget check fails closed");
  const sv::WorkspaceModel native_model(
      mirage::backends::deepseek_v41_ffn::V41ExpertBackend::nvfp4_v1);
  const auto native_layout = sv::chunk_layout(config, native_model);
  expect(native_layout.ffn_scratch_bytes > layout.ffn_scratch_bytes,
         "NVFP4 planner includes native scratch and staging");
  expect(native_model.nvfp4_projection_scratch == 11'149'568,
         "NVFP4 planner scratch is the measured Task 2 floor");
  // H3: independent of the context length.
  for (const std::uint64_t positions : {65'536ULL, 131'072ULL, 1'048'576ULL}) {
    auto c = config;
    c.max_positions = positions;
    expect(sv::workspace_bytes(c, model) == layout.bytes, "workspace independent of max_positions");
  }
  // H2: the plan storage is reserved at activation for the largest run (the
  // serving replica's runs are <= 32,768 tokens with <= 16 checkpoints): under
  // 1 MiB, and every request reuses it without allocating.
  auto serving = config;
  serving.ced = true;
  sv::PrefillPlan small;
  sv::reserve_plan(serving, 32'768, 16, small);
  expect(small.bytes() <= (1U << 20), "serving plan reservation under 1 MiB, got " + std::to_string(small.bytes()));
  const auto* small_steps = small.steps.data();
  const auto small_capacity = small.bytes();
  std::vector<sv::CheckpointTarget> sixteen;
  for (std::uint64_t c = 1; c <= 16; ++c) sixteen.push_back({c * 2000 + (c % 2), static_cast<std::uint8_t>(c % 3)});
  for (const std::uint64_t n : {1ULL, 2ULL, 300ULL, 4097ULL, 32'768ULL}) {
    const auto keep = n == 32'768 ? std::vector<sv::CheckpointTarget>(sixteen) : std::vector<sv::CheckpointTarget>{};
    sv::plan_prefill(serving, {100, n, true, keep}, small);
    expect(sv::validate(small).empty(), "serving plan validates");
    expect(small.steps.data() == small_steps && small.bytes() == small_capacity, "serving plans reuse the storage");
  }
  std::printf("serving plan reservation (32,768 tokens, 16 checkpoints): %zu B\n", small_capacity);
  // A 1M-token plan in one request (not a serving run; planner stress test):
  // reserved once, then reused by any smaller request.
  auto big = config;
  big.max_positions = 1 << 20;
  big.ced = true;
  std::vector<sv::CheckpointTarget> periodic;
  for (std::uint64_t c = 8192; c < (1 << 20) - 1; c += 8192) periodic.push_back({c, 0});
  sv::PrefillPlan plan;
  sv::reserve_plan(big, 1 << 20, periodic.size(), plan);
  const auto* steps = plan.steps.data();
  const auto capacity = plan.bytes();
  sv::plan_prefill(big, {0, 1 << 20, true, periodic}, plan);
  expect(sv::validate(plan).empty(), "1M plan validates");
  expect(plan.steps.data() == steps && plan.bytes() == capacity, "1M plan reuses the reserved storage");
  std::printf("1M-token plan: %zu steps, %zu B reserved; %llu super-chunks, %llu spans, %llu checkpoints\n",
              plan.steps.size(), plan.bytes(), static_cast<unsigned long long>(plan.stats.super_chunks),
              static_cast<unsigned long long>(plan.stats.spans),
              static_cast<unsigned long long>(plan.stats.checkpoints));
  for (const std::uint64_t n : {1ULL, 2ULL, 300ULL, 32'769ULL, 500'000ULL}) {
    sv::plan_prefill(big, {7, n, true, {}}, plan);
    expect(plan.steps.data() == steps && plan.bytes() == capacity, "smaller plans reuse the storage");
  }
}

// P1a (MIRAGE_V41_PREFILL_SUBCHUNKS = N): the serving configuration's spans cut
// at sub_chunk_rows / N. The rows every layer computes (and their class), the
// FFN row sets, the checkpoint captures and the Expert policy stay those of
// N = 1; only the attention calls are smaller (disjoint, ascending, <= the cut).
// With deferred tails the layout reserves the tail's buffer behind the
// attention scratch inside the phase region, and the workspace does not grow.
void test_subchunks() {
  struct Request {
    std::uint64_t position, tokens;
    bool decode_last;
    std::vector<sv::CheckpointTarget> checkpoints;
  };
  const std::vector<Request> requests{
      {0, 16839, true, {{8192, 0}, {16384, 0}, {16838, 1}}},
      {0, 4239, true, {{4238, 1}}},
      {16839, 752, true, {{17590, 1}}},
      {0, 32768, false, {{8192, 0}, {16384, 0}, {24576, 0}, {32768, 1}}},
      {100, 3001, true, {{1101, 2}, {2048, 0}, {3100, 1}}}};
  for (const bool ced : {true, false})
    for (const auto& request : requests) {
      sv::PrefillConfig base;
      base.world = 4;
      base.ced = ced;
      base.colsplit = true;
      const auto reference = make(base, request.position, request.tokens, request.decode_last, request.checkpoints);
      const auto reference_classes = classes(reference);
      const auto ffn_rows = [](const sv::PrefillPlan& plan) {
        std::vector<std::vector<sv::RowInterval>> rows(plan.config.layers);
        for (const auto& step : plan.steps)
          if (step.kind == sv::StepKind::ffn)
            for (const auto& interval : plan.ffn_rows(step)) rows[step.layer].push_back(interval);
        return rows;
      };
      const auto captures = [](const sv::PrefillPlan& plan) {
        std::vector<std::pair<std::uint64_t, std::uint32_t>> result;
        for (const auto& step : plan.steps)
          if (step.kind == sv::StepKind::capture) result.emplace_back(step.begin, step.layer);
        return result;
      };
      const auto name = "P=" + std::to_string(request.position) + " N=" + std::to_string(request.tokens) +
                        (ced ? " ced" : "");
      for (const std::uint64_t n : {2ULL, 4ULL, 8ULL}) {
        auto config = base;
        config.sub_chunk_rows /= n;
        config.deferred_tail = true;
        const auto plan = make(config, request.position, request.tokens, request.decode_last, request.checkpoints);
        const auto label = name + " subchunks=" + std::to_string(n);
        expect(classes(plan) == reference_classes, label + ": every layer computes the same rows in the same class");
        const auto a = ffn_rows(plan), b = ffn_rows(reference);
        bool same_ffn = a.size() == b.size();
        for (std::size_t layer = 0; same_ffn && layer < a.size(); ++layer) {
          same_ffn = a[layer].size() == b[layer].size();
          for (std::size_t i = 0; same_ffn && i < a[layer].size(); ++i)
            same_ffn = a[layer][i].begin == b[layer][i].begin && a[layer][i].end == b[layer][i].end;
        }
        expect(same_ffn, label + ": the FFN row sets per layer are N = 1's");
        expect(captures(plan) == captures(reference), label + ": the same checkpoint captures");
        expect(plan.stats.prefetched_layers == reference.stats.prefetched_layers &&
                   plan.stats.on_demand_layers == reference.stats.on_demand_layers &&
                   plan.stats.full_row_layers == reference.stats.full_row_layers,
               label + ": the same Expert policy and full row-layers");
        // Spans of a layer within a super-chunk: ascending, disjoint, <= the cut.
        std::vector<std::uint64_t> last_end(config.layers, 0);
        bool ordered = true;
        for (const auto& step : plan.steps) {
          if (step.kind == sv::StepKind::chunk) std::fill(last_end.begin(), last_end.end(), step.begin);
          if (step.kind != sv::StepKind::attention) continue;
          ordered = ordered && step.begin >= last_end[step.layer] && step.end - step.begin <= config.sub_chunk_rows;
          last_end[step.layer] = step.end;
        }
        expect(ordered, label + ": spans ascend, are disjoint and fit the cut");
        expect(plan.stats.spans >= reference.stats.spans, label + ": at least as many spans");
      }
    }
  // Layout: N = 1 has no tail buffer (the layout without P1a); N >= 2 places
  // it behind the attention scratch inside the phase region, and the
  // workspace shrinks (the span scratch is per span row).
  const sv::WorkspaceModel model;
  sv::PrefillConfig one;
  one.world = 4;
  one.colsplit = true;
  const auto plain = sv::chunk_layout(one, model);
  expect(plain.defer == 0 && plain.defer_bytes == 0, "no tail buffer without deferred tails");
  for (const std::uint64_t n : {2ULL, 4ULL, 8ULL}) {
    auto config = one;
    config.sub_chunk_rows /= n;
    config.deferred_tail = true;
    const auto layout = sv::chunk_layout(config, model);
    const auto label = "layout subchunks=" + std::to_string(n);
    expect(layout.defer == layout.phase + layout.attention_scratch_bytes && layout.defer % 256 == 0,
           label + ": the tail buffer follows the attention scratch");
    expect(layout.defer_bytes >= sv::deferred_tail_bytes(config.sub_chunk_rows) &&
               layout.defer + layout.defer_bytes <= layout.phase + layout.phase_bytes,
           label + ": the tail buffer is inside the phase region");
    expect(layout.bytes <= plain.bytes, label + ": the workspace does not grow");
    // V5's exact carve (prefill_attention_v41.cu defer_layout) fits the bound.
    const auto align = [](std::uint64_t v) { return (v + 255) / 256 * 256; };
    const auto r = config.sub_chunk_rows;
    std::uint64_t exact = 0;
    for (const std::uint64_t piece : {4 * r * 5120 * 2, r * 5120 * 2, r * 16, r * 16, r * 64, r * 24 * 19 * 4})
      exact = align(exact + piece);
    expect(exact <= sv::deferred_tail_bytes(r), label + ": the bound covers V5's carve");
    std::printf("subchunks=%llu: span rows %llu, tail buffer %.1f MB, workspace %.3f GB (N=1: %.3f GB)\n",
                static_cast<unsigned long long>(n), static_cast<unsigned long long>(r),
                static_cast<double>(layout.defer_bytes) / 1e6, static_cast<double>(layout.bytes) / 1e9,
                static_cast<double>(plain.bytes) / 1e9);
  }
  // The V6 floor (PrefillConfig::ffn_workspace_floor, window 7): below the
  // other terms the layout is unchanged (N = 1 today), above them the phase
  // region is exactly the floor (aligned), so V6's create check holds with
  // deferred tails; the defer buffer stays inside.
  for (const std::uint64_t n : {1ULL, 2ULL, 4ULL}) {
    auto config = one;
    config.sub_chunk_rows /= n;
    config.deferred_tail = n > 1;
    const auto base_layout = sv::chunk_layout(config, model);
    const auto label = "ffn floor subchunks=" + std::to_string(n);
    auto low = config;
    low.ffn_workspace_floor = base_layout.phase_bytes - 1000;
    const auto low_layout = sv::chunk_layout(low, model);
    expect(low_layout.phase_bytes == base_layout.phase_bytes && low_layout.bytes == base_layout.bytes &&
               low_layout.defer == base_layout.defer,
           label + ": a floor below the other terms changes nothing");
    auto high = config;
    high.ffn_workspace_floor = base_layout.phase_bytes + 12345;
    const auto high_layout = sv::chunk_layout(high, model);
    expect(high_layout.phase_bytes == (high.ffn_workspace_floor + 255) / 256 * 256 &&
               high_layout.phase_bytes >= high.ffn_workspace_floor &&
               high_layout.defer == base_layout.defer && high_layout.phase == base_layout.phase,
           label + ": a floor above them is the phase region");
  }
}

}  // namespace

int main() {
  try {
    test_subchunks();
    test_design_numbers();
    test_unions_and_splits();
    test_random(3000);
    test_policy_and_order();
    test_world_independent_plan();
    test_errors();
    test_validate_rejects();
    test_rule_h();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: exception %s\n", error.what());
    return 1;
  }
  if (failures) {
    std::fprintf(stderr, "mirage_deepseek_v41_prefill_plan_test: %d failures\n", failures);
    return 1;
  }
  std::printf("mirage_deepseek_v41_prefill_plan_test: PASS\n");
  return 0;
}
