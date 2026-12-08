// The DSpark drafter replay/record driver on the CPU (module M9a): the flat
// trace and drafts files round-trip, the step sequence equals the reference
// recorder's (seed of min(L, W) rows at anchor L-1 from tokens[L], then one row
// per anchor q from tokens[q+1]; anchors L-1 .. N-1), the acceptance summary
// matches dspark_reference.summarize() on known drafts, the confidence cap,
// the environment switch and the {rank} placeholder.
#include "dspark_replay.hpp"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dspark = mirage::experiments::deepseek_v41::serve::dspark;
namespace fs = std::filesystem;

namespace {

void check(const bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
template <class F>
void rejects(F f, const char* what) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(what);
}

fs::path scratch() {
  const char* base = std::getenv("TMPDIR");
  auto dir = fs::path(base != nullptr && *base != '\0' ? base : "/tmp") /
             ("mirage-dspark-replay-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  return dir;
}

// A trace of N positions, prefill L, width w: tokens[q] = 1000 + q,
// main_hidden[q][j] = q * 7 + j (BF16 bit patterns are opaque here).
dspark::ReplayTrace make_trace(const std::uint64_t n, const std::uint64_t l, const std::size_t w) {
  dspark::ReplayTrace trace;
  trace.positions = n;
  trace.prefill = l;
  trace.width = w;
  for (std::uint64_t q = 0; q <= n; ++q) trace.tokens.push_back(static_cast<std::int64_t>(1000 + q));
  trace.main_hidden.resize(static_cast<std::size_t>(n) * w);
  for (std::size_t q = 0; q < n; ++q)
    for (std::size_t j = 0; j < w; ++j) trace.main_hidden[q * w + j] = static_cast<std::uint16_t>(q * 7 + j);
  return trace;
}

// The mock drafter: records every request; drafts[i] = tokens[P + 2 + i] for
// i < hits(P) (so the acceptance count is known), then an unrelated token;
// confidence[i] = c (a constant logit) so the cap's k is known too.
struct MockDrafter {
  std::vector<dspark::DraftStepRequest> requests;
  std::vector<std::int64_t> tokens;
  float logit{2.0F};
  std::size_t hits(const std::uint64_t anchor) const { return anchor % 4; }  // 0..3 accepted drafts
  dspark::DraftStepResult operator()(const dspark::DraftStepRequest& request, dspark::DraftStepTiming* timing) {
    requests.push_back(request);
    dspark::DraftStepResult result;
    result.count = 5;
    const auto accepted = hits(request.anchor);
    for (std::size_t i = 0; i < 5; ++i) {
      const auto position = request.anchor + 2 + i;
      result.drafts[i] = i < accepted && position < tokens.size() ? tokens[position] : -1;
      result.confidence[i] = logit;
    }
    if (timing != nullptr) *timing = {0.25, 1.5, 0.125};
    return result;
  }
};

void test_trace_round_trip() {
  const auto dir = scratch();
  const auto trace = make_trace(13, 5, 6);
  dspark::write_replay_trace(dir / "t.bin", trace);
  const auto back = dspark::read_replay_trace(dir / "t.bin");
  check(back.positions == 13 && back.prefill == 5 && back.width == 6 && back.tokens == trace.tokens &&
            back.main_hidden == trace.main_hidden,
        "trace round trip differs");
  check(fs::file_size(dir / "t.bin") == 64 + 14 * 8 + 13 * 6 * 2, "trace file size differs from the layout");
  // Malformed files fail closed: a short file, a wrong magic, trailing bytes.
  {
    std::ofstream f(dir / "short.bin", std::ios::binary);
    f << "MIRDSRP1";
  }
  rejects([&] { static_cast<void>(dspark::read_replay_trace(dir / "short.bin")); }, "short trace accepted");
  {
    std::ofstream f(dir / "trail.bin", std::ios::binary | std::ios::app);
    std::ifstream in(dir / "t.bin", std::ios::binary);
    f << in.rdbuf() << "x";
  }
  rejects([&] { static_cast<void>(dspark::read_replay_trace(dir / "trail.bin")); }, "trailing bytes accepted");
  rejects([&] { static_cast<void>(dspark::read_replay_trace(dir / "missing.bin")); }, "missing trace accepted");
  dspark::ReplayTrace bad = trace;
  bad.prefill = 14;
  rejects([&] { dspark::write_replay_trace(dir / "bad.bin", bad); }, "prefill > positions written");
}

void test_replay_follows_the_recorder() {
  // N = 13, L = 5, W = 8: the seed appends 5 rows (min(5, 8)) at P = 4, then
  // one row at P = 5 .. 12: anchors 4 .. 12 (9 steps).
  auto trace = make_trace(13, 5, 6);
  MockDrafter mock;
  mock.tokens = trace.tokens;
  const auto result = dspark::replay_trace(trace, 8, 5, std::ref(mock));
  check(result.block == 5 && result.prefill == 5 && result.positions == 13 && result.steps.size() == 9,
        "step count differs from the recorder's anchors");
  check(mock.requests.size() == 9, "step calls differ");
  for (std::size_t s = 0; s < 9; ++s) {
    const auto& request = mock.requests[s];
    const auto anchor = 4 + s;
    check(request.anchor == anchor && request.anchor_token == trace.tokens[anchor + 1] && request.on_host &&
              request.row_stride == 6 && request.rows == (s == 0 ? 5 : 1),
          "request shape differs");
    // The rows are positions anchor - E + 1 .. anchor of the trace.
    const auto* rows = static_cast<const std::uint16_t*>(request.main_hidden);
    check(rows == trace.main_hidden.data() + (anchor + 1 - request.rows) * 6, "rows pointer differs");
    check(result.steps[s].anchor == static_cast<std::int64_t>(anchor) &&
              result.steps[s].input == trace.tokens[anchor + 1] && result.steps[s].rows == request.rows,
          "recorded step differs");
    check(std::abs(result.steps[s].timing.total_ms() - 1.875) < 1e-9, "timing not recorded");
  }
  // W smaller than L: the seed keeps the last W rows (the recorder's keep = min(n, window)).
  MockDrafter small;
  small.tokens = trace.tokens;
  const auto clipped = dspark::replay_trace(trace, 3, 5, std::ref(small));
  check(clipped.steps.front().rows == 3 && small.requests.front().rows == 3 &&
            static_cast<const std::uint16_t*>(small.requests.front().main_hidden) == trace.main_hidden.data() + 2 * 6,
        "seed clipping to the window differs");
  // A limit caps the steps; L = N gives the seed step only.
  MockDrafter limited;
  limited.tokens = trace.tokens;
  check(dspark::replay_trace(trace, 8, 5, std::ref(limited), 3).steps.size() == 3, "limit differs");
  trace.prefill = 13;
  MockDrafter seed_only;
  seed_only.tokens = trace.tokens;
  const auto only = dspark::replay_trace(trace, 8, 5, std::ref(seed_only));
  check(only.steps.size() == 1 && only.steps[0].anchor == 12 && only.steps[0].rows == 8, "L = N differs");
  // A step returning another block size fails closed.
  rejects([&] {
    static_cast<void>(dspark::replay_trace(trace, 8, 5, [](const dspark::DraftStepRequest&, dspark::DraftStepTiming*) {
      dspark::DraftStepResult r;
      r.count = 4;
      return r;
    }));
  }, "a step of another block size accepted");
}

void test_summary_and_cap() {
  const auto trace = make_trace(40, 5, 2);
  MockDrafter mock;
  mock.tokens = trace.tokens;
  mock.logit = 2.0F;  // sigmoid 0.8808: survival 0.88, 0.776, 0.683, 0.602, 0.530 -> k = 5
  const auto result = dspark::replay_trace(trace, 8, 5, std::ref(mock));
  check(result.steps.size() == 36, "steps differ");
  // accepted_drafts per step = anchor % 4 (the mock), except where the trace ends.
  double expected_accepted = 0, expected_hits = 0;
  for (const auto& step : result.steps) {
    const auto a = dspark::accepted_drafts(step, trace.tokens);
    std::size_t truth = static_cast<std::size_t>(step.anchor) % 4;
    for (std::size_t i = 0; i < truth; ++i)
      if (static_cast<std::uint64_t>(step.anchor) + 2 + i >= trace.tokens.size()) truth = i;
    check(a == truth, "accepted_drafts differs from the mock's construction");
    expected_accepted += static_cast<double>(a);
    expected_hits += a > 0 ? 1.0 : 0.0;
  }
  const auto summary = dspark::summarize_replay(result, trace.tokens);
  check(summary.steps == 36 && std::abs(summary.mean_accepted_drafts_k5 - expected_accepted / 36) < 1e-12 &&
            std::abs(summary.mean_tokens_per_verify_k5 - (1 + expected_accepted / 36)) < 1e-12 &&
            std::abs(summary.first_draft_hit_rate - expected_hits / 36) < 1e-12,
        "acceptance summary differs");
  check(summary.mean_k_confidence_cap == 5.0 && summary.invalid_drafts > 0, "cap / invalid counts differ");
  check(std::abs(summary.seed_step_ms - 1.875) < 1e-9 && std::abs(summary.mean_step_ms - 1.875) < 1e-9 &&
            std::abs(summary.median_step_ms - 1.875) < 1e-9 && std::abs(summary.mean_run_ms - 1.5) < 1e-9 &&
            std::abs(summary.mean_upload_ms - 0.25) < 1e-9 && std::abs(summary.mean_readback_ms - 0.125) < 1e-9,
        "timing summary differs");
  // The cap: logits -3 (sigmoid 0.047) -> k = 0; the reference's rule prod >= 0.1.
  std::array<float, dspark::max_block_rows> low{};
  low.fill(-3.0F);
  check(dspark::confidence_k(low, 5) == 0, "cap at low confidence differs");
  std::array<float, dspark::max_block_rows> mixed{3.0F, 3.0F, -1.0F, 3.0F, 3.0F};
  // 0.9526, 0.9075, x 0.2689 = 0.244, x 0.9526 = 0.2325, x 0.9526 = 0.2215 -> 5
  check(dspark::confidence_k(mixed, 5) == 5, "cap with a dip differs");
  mixed[2] = -3.0F;  // 0.9075 x 0.0474 = 0.043 -> k = 2
  check(dspark::confidence_k(mixed, 5) == 2, "cap crossing differs");
  check(dspark::confidence_k(mixed, 2) == 2, "cap bounded by the block differs");
}

void test_drafts_round_trip_and_json() {
  const auto dir = scratch();
  const auto trace = make_trace(13, 5, 2);
  MockDrafter mock;
  mock.tokens = trace.tokens;
  const auto result = dspark::replay_trace(trace, 8, 5, std::ref(mock));
  dspark::write_replay_drafts(dir / "d.bin", result, 2);
  const auto back = dspark::read_replay_drafts(dir / "d.bin");
  check(back.rank == 2 && back.block == 5 && back.prefill == 5 && back.positions == 13 && back.anchors.size() == 9 &&
            back.drafts.size() == 45 && back.confidence.size() == 45 && back.step_ms.size() == 9,
        "drafts round trip shape differs");
  for (std::size_t s = 0; s < 9; ++s) {
    check(back.anchors[s] == result.steps[s].anchor && back.inputs[s] == result.steps[s].input, "anchors differ");
    for (std::size_t i = 0; i < 5; ++i)
      check(back.drafts[s * 5 + i] == result.steps[s].drafts[i] && back.confidence[s * 5 + i] == 2.0F,
            "drafts/confidence differ");
    check(std::abs(back.step_ms[s] - 1.875) < 1e-9, "step ms differ");
  }
  check(fs::file_size(dir / "d.bin") == 64 + 9 * 8 * 2 + 45 * 8 + 45 * 4 + 9 * 8, "drafts file size differs");
  const auto summary = dspark::summarize_replay(result, trace.tokens);
  dspark::write_replay_summary(dir / "d.json", result, summary, 2, "/traces/code.bin", "code");
  std::ifstream in(dir / "d.json");
  const auto json = nlohmann::json::parse(in);
  check(json.at("rank") == 2 && json.at("steps") == 9 && json.at("first_anchor") == 4 && json.at("last_anchor") == 12 &&
            json.at("seed_rows") == 5 && json.at("trace") == "/traces/code.bin" && json.at("label") == "code" &&
            json.at("summary").at("steps") == 9 && json.at("step_ms").at("one_row_steps") == 8,
        "summary JSON differs");
  rejects([&] { static_cast<void>(dspark::read_replay_drafts(dir / "t.bin")); }, "a trace read as drafts");
  rejects([&] { static_cast<void>(dspark::read_replay_drafts(dir / "d.json")); }, "JSON read as drafts");
}

void test_environment_switch() {
  unsetenv("MIRAGE_V41_DSPARK_REPLAY");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_OUT");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_LIMIT");
  check(!dspark::replay_switch_from_environment(1).on, "replay on by default");
  setenv("MIRAGE_V41_DSPARK_REPLAY", "/traces/code.bin:/traces/prose.bin", 1);
  rejects([] { static_cast<void>(dspark::replay_switch_from_environment(1)); }, "replay without an output dir");
  setenv("MIRAGE_V41_DSPARK_REPLAY_OUT", "/out/rank{rank}", 1);
  auto value = dspark::replay_switch_from_environment(3);
  check(value.on && value.traces.size() == 2 && value.traces[0] == "/traces/code.bin" &&
            value.traces[1] == "/traces/prose.bin" && value.output_dir == "/out/rank3" && value.limit == 0,
        "replay switch values differ");
  rejects([] { static_cast<void>(dspark::replay_switch_from_environment()); }, "{rank} expanded without a rank");
  setenv("MIRAGE_V41_DSPARK_REPLAY_LIMIT", "12", 1);
  check(dspark::replay_switch_from_environment(0).limit == 12, "limit differs");
  setenv("MIRAGE_V41_DSPARK_REPLAY_LIMIT", "many", 1);
  rejects([] { static_cast<void>(dspark::replay_switch_from_environment(0)); }, "malformed limit accepted");
  setenv("MIRAGE_V41_DSPARK_REPLAY", "/a.bin::/b.bin", 1);
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_LIMIT");
  rejects([] { static_cast<void>(dspark::replay_switch_from_environment(0)); }, "empty trace path accepted");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_OUT");
  // The drafter switch expands {rank} in the activation path.
  setenv("MIRAGE_V41_DSPARK", "1", 1);
  setenv("MIRAGE_V41_DSPARK_ACTIVATION", "/home/mirage/tp4-dspark/rank{rank}/dspark/activation.json", 1);
  unsetenv("MIRAGE_V41_DSPARK_BANK_BYTES");
  check(dspark::drafter_switch_from_environment(2).activation == "/home/mirage/tp4-dspark/rank2/dspark/activation.json",
        "{rank} expansion differs");
  rejects([] { static_cast<void>(dspark::drafter_switch_from_environment()); }, "{rank} without a rank accepted");
  check(dspark::expand_rank_placeholder("a{rank}b{rank}", 10) == "a10b10" &&
            dspark::expand_rank_placeholder("plain", std::nullopt) == "plain",
        "placeholder expansion differs");
  unsetenv("MIRAGE_V41_DSPARK");
  unsetenv("MIRAGE_V41_DSPARK_ACTIVATION");
}

// V2: MIRAGE_V41_DSPARK_REPLAY_SAMPLING=<temperature>,<top_p>,<top_k>,<seed>, and a
// sampled replay without the coupled drafter's channel fails closed.
void test_replay_sampling() {
  check(!dspark::parse_replay_sampling("").has_value(), "empty sampling parsed");
  const auto value = dspark::parse_replay_sampling("1,0.95,0,77");
  check(value && value->temperature == 1.0F && value->top_p == 0.95F && value->top_k == 0 && value->seed == 77,
        "sampling fields differ");
  const auto big = dspark::parse_replay_sampling("0.6,1,40,18446744073709551615");
  check(big && big->top_k == 40 && big->seed == 18446744073709551615ULL, "seed / top_k fields differ");
  for (const char* bad : {"1,0.95,0", "1,0.95,0,7,1", "0,0.95,0,7", "1,0,0,7", "1,1.5,0,7", "x,1,0,7", "1,1,-1,7",
                          "1,1,0,", "inf,1,0,7"})
    rejects([bad] { static_cast<void>(dspark::parse_replay_sampling(bad)); }, bad);
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_SAMPLING");
  setenv("MIRAGE_V41_DSPARK_REPLAY", "/traces/code.bin", 1);
  setenv("MIRAGE_V41_DSPARK_REPLAY_OUT", "/out", 1);
  check(!dspark::replay_switch_from_environment(0).sampling, "sampling on by default");
  setenv("MIRAGE_V41_DSPARK_REPLAY_SAMPLING", "1,0.95,0,5", 1);
  const auto replay = dspark::replay_switch_from_environment(0);
  check(replay.sampling && replay.sampling->seed == 5, "the switch carries the sampling");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_SAMPLING");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY");
  unsetenv("MIRAGE_V41_DSPARK_REPLAY_OUT");
}

}  // namespace

int main() {
  try {
    test_trace_round_trip();
    test_replay_follows_the_recorder();
    test_summary_and_cap();
    test_drafts_round_trip_and_json();
    test_environment_switch();
    test_replay_sampling();
    std::cout << "dspark replay tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "dspark replay test failed: " << error.what() << '\n';
    return 1;
  }
}
