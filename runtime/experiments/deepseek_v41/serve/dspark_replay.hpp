#pragma once

// M9a: the DSpark drafter's replay/record mode (plan docs/plans/deepseek-v41-
// dspark-drafter.md §6 gate 1). The serve runs the drafter along a recorded
// target trace (the M1 trace: tokens + main_hidden rows) exactly as the
// reference recorder does (official_reference/dspark_reference.py record()):
//   seed   : append main_hidden[0 .. L-1] (the recorder keeps its last
//            min(L, W) rows) and draft from tokens[L]   -> the step at anchor L-1
//   q >= L : append row q, draft from tokens[q+1]       -> the step at anchor q
// Every step is one DsparkDrafter::draft_step (append + draft in one Plan
// execution), so step 0 runs E = min(L, W) rows at P = L-1 and every later
// step E = 1 at P = q. The anchors are L-1 .. N-1, as the recorder's; the
// drafts/confidence of every step go to a flat file that
// official_reference/dspark_replay.py turns into the recorder's drafts.pt
// (anchors, inputs, drafts, confidence) for `dspark_reference.py compare`.
//
// Files (little-endian, 64-byte headers; the GB10 hosts):
//   trace  .bin  MIRDSRP1 | u32 schema=1 | u32 header_bytes=64 | u64 positions N
//                | u64 prefill L | u32 width | u32 dtype (1 = bf16) | u64 tokens_offset
//                | u64 hidden_offset | u64 0; tokens int64 [N+1]; main_hidden bf16 [N, width]
//                (dspark_replay.py export, from trace.pt)
//   drafts .bin  MIRDSDR1 | u32 schema=1 | u32 header_bytes=64 | u64 steps S | u32 block B
//                | u32 rank | u64 prefill L | u64 positions N | u64 0 | u64 0;
//                anchors int64 [S]; inputs int64 [S]; drafts int64 [S, B]; confidence f32 [S, B];
//                step_ms f64 [S] (host wall of each draft_step)
//   drafts .json the summary (timing split, acceptance against the trace's own
//                tokens, the confidence cap's k) and the provenance
// Host-only (no CUDA): the driver takes a step function, so the CPU test
// drives it with a mock and the serve with DsparkDrafter::draft_step. The
// drafter is TP4-local with collectives, so the serve runs the replay on all
// four ranks (each reads the same trace file and writes its own drafts file;
// rank identity of the drafts is a free check). Everything fails closed.

#include "dspark_drafter.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve::dspark {

inline constexpr std::array<char, 8> replay_trace_magic{'M', 'I', 'R', 'D', 'S', 'R', 'P', '1'};
inline constexpr std::array<char, 8> replay_drafts_magic{'M', 'I', 'R', 'D', 'S', 'D', 'R', '1'};
inline constexpr std::uint32_t replay_schema = 1;
inline constexpr std::size_t replay_header_bytes = 64;
inline constexpr std::uint32_t replay_dtype_bf16 = 1;

// The recorder's trace.pt as flat arrays: tokens[q] is the token fed at
// position q (q < N) and tokens[N] the token the last step produced;
// main_hidden[q] the target's row at q (BF16 bit patterns, `width` per row).
struct ReplayTrace {
  std::uint64_t positions{};  // N
  std::uint64_t prefill{};    // L, 1 <= L <= N
  std::size_t width{};        // 3 x 5120 for the 1017 drafter
  std::vector<std::int64_t> tokens;        // N + 1
  std::vector<std::uint16_t> main_hidden;  // N x width
};
[[nodiscard]] ReplayTrace read_replay_trace(const std::filesystem::path& path);
void write_replay_trace(const std::filesystem::path& path, const ReplayTrace& trace);

// One recorded draft step (the recorder's DraftStep without the logits).
struct ReplayStep {
  std::int64_t anchor{};  // P
  std::int64_t input{};   // tokens[P + 1]: block row 0
  std::size_t rows{};     // E of this step (min(L, W) for the seed, else 1)
  std::array<std::int64_t, max_block_rows> drafts{};
  std::array<float, max_block_rows> confidence{};
  DraftStepTiming timing{};
};

struct ReplayResult {
  std::size_t block{};  // B
  std::uint64_t prefill{}, positions{};
  std::vector<ReplayStep> steps;  // anchors L-1 .. N-1 (or fewer with a limit)
};

// The step function: DsparkDrafter::draft_step or a mock. Rows are host
// pointers (DraftStepRequest::on_host = true).
using ReplayStepFunction = std::function<DraftStepResult(const DraftStepRequest&, DraftStepTiming*)>;

// Runs the trace: `window` = W (the drafter's main_hidden capacity), `block`
// = B (the result rows); `limit` (0 = all) caps the number of steps.
// `progress` (optional) is called after every step with its index.
[[nodiscard]] ReplayResult replay_trace(const ReplayTrace& trace, std::size_t window, std::size_t block,
                                        const ReplayStepFunction& step, std::size_t limit = 0,
                                        const std::function<void(std::size_t)>& progress = {});

// Acceptance statistics against the trace's own tokens, as the recorder's
// summarize(): mean accepted drafts at k = 5, first-draft hit rate, the mean k
// of the 0.1 confidence cap (prod sigmoid(c_i) >= 0.1), and the number of
// invalid (-1) drafts.
struct ReplaySummary {
  std::size_t steps{};
  double mean_accepted_drafts_k5{};
  double mean_tokens_per_verify_k5{};
  double first_draft_hit_rate{};
  double mean_k_confidence_cap{};
  double mean_tokens_per_verify_capped{};
  std::size_t invalid_drafts{};
  // Host wall per draft step: the seed step (E = min(L, W) rows) alone, then
  // the one-row steps (mean / median / min / max of total, mean of the split).
  double seed_step_ms{};
  double mean_step_ms{}, median_step_ms{}, min_step_ms{}, max_step_ms{};
  double mean_upload_ms{}, mean_run_ms{}, mean_readback_ms{};
};
[[nodiscard]] std::size_t accepted_drafts(const ReplayStep& step, const std::vector<std::int64_t>& tokens);
[[nodiscard]] std::size_t confidence_k(const std::array<float, max_block_rows>& confidence, std::size_t block,
                                       double threshold = 0.1);
[[nodiscard]] ReplaySummary summarize_replay(const ReplayResult& result, const std::vector<std::int64_t>& tokens);

// The drafts file (above) and its JSON sidecar (`summary` + `provenance`
// fields, plain JSON values: dspark_replay.py import copies them into the .pt).
void write_replay_drafts(const std::filesystem::path& bin, const ReplayResult& result, std::uint32_t rank);
void write_replay_summary(const std::filesystem::path& json, const ReplayResult& result, const ReplaySummary& summary,
                          std::uint32_t rank, std::string_view trace_path, std::string_view label);
// Reads a drafts file back (tests; the Python importer reads it too).
struct ReplayDrafts {
  std::uint32_t rank{};
  std::size_t block{};
  std::uint64_t prefill{}, positions{};
  std::vector<std::int64_t> anchors, inputs, drafts;  // drafts: S x B
  std::vector<float> confidence;                      // S x B
  std::vector<double> step_ms;                        // S
};
[[nodiscard]] ReplayDrafts read_replay_drafts(const std::filesystem::path& path);

// MIRAGE_V41_DSPARK_REPLAY=<trace.bin>[:<trace.bin>...] (with MIRAGE_V41_DSPARK=1):
// after the drafter is activated and before serving, every rank replays each
// trace and writes <MIRAGE_V41_DSPARK_REPLAY_OUT>/<stem>.native-rank<r>.bin
// + .json (the directory must be writable on every host: a bind mount, as the
// M1 trace sink's). MIRAGE_V41_DSPARK_REPLAY_LIMIT (optional) caps the steps per
// trace (smoke runs). Paths may hold `{rank}`. Unset: nothing runs.
// V2: MIRAGE_V41_DSPARK_REPLAY_SAMPLING=<temperature>,<top_p>,<top_k>,<seed>
// (optional, with MIRAGE_V41_DSPARK_COUPLED=1 on every rank) replays with
// coupled drafts: every draft step draws with these parameters at the draft's
// absolute position, so on a trace recorded from a request sampled with the
// same parameters and seed the acceptance summary is the coupled acceptance of
// that request exactly (without it: greedy drafts against the sampled stream).
struct ReplaySampling {
  float temperature{};
  float top_p{1.0F};
  std::uint32_t top_k{};
  std::uint64_t seed{};
};
[[nodiscard]] std::optional<ReplaySampling> parse_replay_sampling(std::string_view text);

struct ReplaySwitch {
  bool on{false};
  std::vector<std::filesystem::path> traces;
  std::filesystem::path output_dir;
  std::size_t limit{0};
  std::optional<ReplaySampling> sampling;
};
[[nodiscard]] ReplaySwitch replay_switch_from_environment(std::optional<std::uint32_t> rank = std::nullopt);

// The serve's replay: for each trace, bind drafter state 0, clear it, run the
// trace (DsparkDrafter::draft_step with timing), write the files, log the
// summary line `[v41-dspark-replay] ...` to `log`. `mem_available` (optional)
// reports MemAvailable before the first step and after the first and last
// steps (the drafter's lazy allocations). Throws on any failure.
// `set_sampling` (V2): sets the drafter's coupled-draft sampling (nullopt: back
// to greedy); required when the switch carries MIRAGE_V41_DSPARK_REPLAY_SAMPLING
// (the outputs are then <stem>.coupled.native-rank<r>.*).
using ReplaySetSampling = std::function<void(const std::optional<ReplaySampling>&)>;
void run_drafter_replay(DsparkDrafter& drafter, const ReplaySwitch& replay, std::uint32_t rank, std::ostream& log,
                        const std::function<std::uint64_t()>& mem_available = {},
                        const ReplaySetSampling& set_sampling = {});

}  // namespace mirage::experiments::deepseek_v41::serve::dspark
