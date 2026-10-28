#include "prefill_bindings.hpp"
#include "prefill_backend_selection.hpp"
#include "prefill_state_binding.hpp"
#include "speculation_policy.hpp"

#include "prefill_checkpoints.hpp"
#include "v41_session_state.hpp"

#include "model_runtime.hpp"
#include "mirage/package_runtime.hpp"
#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"
#include "mirage/backends/deepseek_v41_ffn/indexer_score_v41.h"
#include "mirage/backends/deepseek_v41_ffn/long_context_v41.h"
#include "mirage/backends/deepseek_v41_ffn/main_hidden_v41.h"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/prefill_engram_v41.h"
#include "prefill_ffn_v41.cuh"
#include "prefill_v41.hpp"
#include "span_head.hpp"

static_assert(mirage::experiments::deepseek_v41::serve::max_span_rows == MIRAGE_V41_PREFILL_SPAN_ROWS,
              "the driver's span rows differ from V6's route-poll rows");
static_assert(mirage::experiments::deepseek_v41::serve::SpanHeadLayout::max_rows ==
                  mirage::experiments::deepseek_v41::serve::max_span_rows,
              "the span head's rows differ from the driver's span rows (D2)");

#include <cuda.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <iostream>
#include <ostream>
#include <span>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

extern "C" cudaError_t mirage_v41_bindings_embed_rows(const long long* tokens, int rows, const void* table,
                                                      long long vocab_begin, long long vocab_rows, void* out,
                                                      cudaStream_t stream);
extern "C" cudaError_t mirage_v41_bindings_expand_rows(const void* in, int rows, void* hc, float* pre,
                                                       cudaStream_t stream);
extern "C" cudaError_t mirage_v41_bindings_r4_single_bf16(void* data, long long n, cudaStream_t stream);
extern "C" cudaError_t mirage_v41_span_router_rows(const void* x, const void* weight, const float* bias, int rows,
                                                   float* logits, std::int32_t* route_ids, float* route_weights,
                                                   cudaStream_t stream);
// D2: the row capacities of the span kernels whose callers have no fallback
// (a refusal there fails the verify): checked against max_span_rows at start.
extern "C" int mirage_v41_span_router_max_rows();
extern "C" int mirage_v41_bindings_finite_head_max_rows();

namespace mirage::experiments::deepseek_v41::serve {

namespace {

namespace model = mirage::model_runtime_candidate;
namespace native = mirage::backends::deepseek_v41_ffn;
namespace v4st = mirage::experiments::deepseek_v4_state;

constexpr std::uint32_t layer_count = 40;
constexpr std::size_t hidden = 5120;
constexpr std::size_t vocab = 129280;
constexpr std::size_t engram_elements = 24 * 256;      // BF16 row elements per token (6144)
constexpr std::size_t engram_raw_bytes = 24 * (256 + 8);  // e4m3 weight + ue8m0 scale per token
constexpr int wave_pairs = 16384;                      // V6 max_wave_pairs (V6 default)

mirage::backends::deepseek_v41_ffn::V41ExpertBackend selected_expert_backend() {
  return expert_backend_from_environment(std::getenv("MIRAGE_V41_EXPERT_BACKEND"));
}

void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("V4.1 prefill binding: " + what);
}
void cu(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS)
    throw std::runtime_error(std::string("V4.1 prefill binding: ") + what + " (CUDA driver error " +
                             std::to_string(static_cast<int>(status)) + ")");
}
void rt(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("V4.1 prefill binding: ") + what + ": " + cudaGetErrorString(status));
}

// V4b: MIRAGE_V41_FOLLOWER_LOOKBACK (unset or 0: ranks without the Engram
// service skip the span's look-back download; 1: every rank downloads it).
bool follower_look_back() {
  static const bool on = [] {
    const char* text = std::getenv("MIRAGE_V41_FOLLOWER_LOOKBACK");
    const std::string_view value = text ? text : "";
    check(value.empty() || value == "0" || value == "1", "MIRAGE_V41_FOLLOWER_LOOKBACK must be 0 or 1");
    return value == "1";
  }();
  return on;
}

// P1: MIRAGE_V41_PREFILL_ENGRAM_BROADCAST (unset or 1: prefill Engram rows
// reach the ranks by broadcast at world > 2; 0: the R4 all-reduce).
bool engram_broadcast() {
  static const bool on = [] {
    const char* text = std::getenv("MIRAGE_V41_PREFILL_ENGRAM_BROADCAST");
    const std::string_view value = text ? text : "";
    check(value.empty() || value == "0" || value == "1", "MIRAGE_V41_PREFILL_ENGRAM_BROADCAST must be 0 or 1");
    return value != "0";
  }();
  return on;
}

// M10: MIRAGE_V41_SPAN_WINDOWS (unset or 1: the span's FFN runs through the
// serve's prepared Windows where the serve offers them; 0: the Lease-set path
// unchanged); anything else fails closed.
bool span_windows_from_environment() {
  const char* text = std::getenv("MIRAGE_V41_SPAN_WINDOWS");
  const std::string_view value = text ? text : "";
  check(value.empty() || value == "0" || value == "1", "MIRAGE_V41_SPAN_WINDOWS must be 0 or 1");
  return value != "0";
}

// V3: MIRAGE_V41_SPAN_ROUTER_ROWS (unset or 1: the span Router's logits on the
// few-row gemvx twin, span_router_kernels.cu; 0: mirage_v41_prefill_router_rows);
// anything else fails closed. Same bits either way.
bool span_router_rows() {
  static const bool on = [] {
    const char* text = std::getenv("MIRAGE_V41_SPAN_ROUTER_ROWS");
    const std::string_view value = text ? text : "";
    check(value.empty() || value == "0" || value == "1", "MIRAGE_V41_SPAN_ROUTER_ROWS must be 0 or 1");
    return value != "0";
  }();
  return on;
}

// J2: MIRAGE_V41_JOINT_ATTENTION_BANKS (unset or 1: a joint verify span's
// attention is one call over every bank; 0: one call per bank, J1); anything
// else fails closed.
bool joint_attention_banks_from_environment() {
  const char* text = std::getenv("MIRAGE_V41_JOINT_ATTENTION_BANKS");
  const std::string_view value = text ? text : "";
  check(value.empty() || value == "0" || value == "1", "MIRAGE_V41_JOINT_ATTENTION_BANKS must be 0 or 1");
  return value != "0";
}

int ratio_of(std::uint32_t layer) { return layer < 2 ? 0 : layer < 20 ? 2 : 1; }
bool kv_source(std::uint32_t layer) { return layer == 2 || layer == 8 || layer == 14 || layer == 20; }
bool index_source(std::uint32_t layer) {
  return kv_source(layer) || layer == 24 || layer == 28 || layer == 32 || layer == 36;
}
std::uint32_t kv_source_of(std::uint32_t layer) {
  std::uint32_t source = 0;
  for (const std::uint32_t item : {2U, 8U, 14U, 20U})
    if (item <= layer) source = item;
  return source;
}

// This rank's slice of the attention side at TP world N (the official
// world_size = N): 64 / N query heads of 512 (wq_b rows, attn_sink), 8 / N wo_a
// groups of 1,024 rows, wo_b K columns [8,192 / N r, +8,192 / N). World 2: 32
// heads, 4 groups, K 4,096 (the TP2 Resident shapes).
struct AttentionSlice final {
  explicit AttentionSlice(std::uint32_t world) : heads(64 / world), groups(8 / world), k(8192 / world) {
    check(world >= 1 && 64 % world == 0 && 8 % world == 0, "attention slices need a world dividing 8");
  }
  std::size_t heads, groups, k;
  [[nodiscard]] std::size_t wq_b_bytes() const { return heads * 512 * 1280; }       // fp8 [heads * 512][1280]
  [[nodiscard]] std::size_t wq_b_scale_bytes() const { return heads * 16 * 40; }    // ue8m0 [heads * 512 / 32][40]
  [[nodiscard]] std::size_t sink_bytes() const { return heads * 4; }                // fp32 [heads]
  [[nodiscard]] std::size_t wo_a_bytes() const { return groups * 1024 * 4096; }     // e4m3 [groups * 1024][4096]
  [[nodiscard]] std::size_t wo_a_scale_bytes() const { return groups * 32 * 128; }  // ue8m0 [groups * 32][128]
  [[nodiscard]] std::size_t wo_b_bytes() const { return hidden * k; }               // fp8 [5120][k]
  [[nodiscard]] std::size_t wo_b_scale_bytes() const { return 160 * (k / 32); }     // ue8m0 [160][k / 32]
};

// ---- P1 collective timing (MIRAGE_V41_PREFILL_COLLECTIVE_TRACE=1) -----------
// CUDA events around every prefill collective of a run (attention WO-B
// reductions, the S5 list gathers, embedding / Engram reductions, the FFN's
// wave and output gathers), recorded on the collective's stream: nothing in the
// run waits on the host, so the run keeps its overlap (unlike
// MIRAGE_V41_PREFILL_TRACE). Time inside a collective includes waiting for the
// slowest peer. One "v41_prefill_collectives" line per run on stderr. The event
// pool is created once (activation); records past it are counted as dropped.
class CollectiveTrace final {
 public:
  enum Kind : std::uint8_t { reduce_fp32, reduce_bf16, gather_attention, gather_ffn, broadcast, kinds };
  CollectiveTrace() {
    events_.resize(2 * capacity);
    for (auto& event : events_) cu(cuEventCreate(&event, CU_EVENT_DEFAULT), "collective trace event failed");
    records_.reserve(capacity);
  }
  ~CollectiveTrace() {
    for (auto event : events_) static_cast<void>(cuEventDestroy(event));
  }
  CollectiveTrace(const CollectiveTrace&) = delete;
  CollectiveTrace& operator=(const CollectiveTrace&) = delete;
  static CollectiveTrace* instance() {
    static const bool on = [] {
      const char* text = std::getenv("MIRAGE_V41_PREFILL_COLLECTIVE_TRACE");
      const std::string_view value = text ? text : "";
      check(value.empty() || value == "0" || value == "1",
            "MIRAGE_V41_PREFILL_COLLECTIVE_TRACE must be 0 or 1");
      return value == "1";
    }();
    if (!on) return nullptr;
    static CollectiveTrace trace;
    return &trace;
  }
  void reset() {
    const std::lock_guard lock(mutex_);
    records_.clear();
    dropped_ = 0;
  }
  // Returns the record index (or -1 when the pool is exhausted).
  long begin(Kind kind, std::size_t bytes, CUstream stream) {
    const std::lock_guard lock(mutex_);
    if (records_.size() == capacity) {
      ++dropped_;
      return -1;
    }
    const auto index = records_.size();
    records_.push_back({kind, bytes, events_[2 * index], events_[2 * index + 1]});
    cu(cuEventRecord(records_.back().begin, stream), "collective trace record failed");
    return static_cast<long>(index);
  }
  void end(long index, CUstream stream) {
    if (index < 0) return;
    const std::lock_guard lock(mutex_);
    cu(cuEventRecord(records_[static_cast<std::size_t>(index)].end, stream), "collective trace record failed");
  }
  void print(std::ostream& out, std::uint32_t rank, std::uint64_t rows, double wall_ms) {
    const std::lock_guard lock(mutex_);
    static constexpr const char* names[kinds] = {"reduce_fp32", "reduce_bf16", "gather_attention", "gather_ffn",
                                                 "broadcast"};
    std::array<double, kinds> ms{}, megabytes{};
    std::array<std::size_t, kinds> calls{};
    double total = 0;
    for (const auto& record : records_) {
      cu(cuEventSynchronize(record.end), "collective trace wait failed");
      float elapsed = 0;
      cu(cuEventElapsedTime(&elapsed, record.begin, record.end), "collective trace time failed");
      ms[record.kind] += elapsed;
      megabytes[record.kind] += static_cast<double>(record.bytes) / 1e6;
      ++calls[record.kind];
      total += elapsed;
    }
    out << "v41_prefill_collectives rank=" << rank << " rows=" << rows << " wall_ms=" << wall_ms
        << " collective_ms=" << total << " calls=" << records_.size() << " dropped=" << dropped_;
    for (std::size_t kind = 0; kind < kinds; ++kind)
      if (calls[kind] != 0)
        out << ' ' << names[kind] << "_calls=" << calls[kind] << ' ' << names[kind] << "_mb=" << megabytes[kind]
            << ' ' << names[kind] << "_ms=" << ms[kind];
    out << '\n';
    out.flush();
  }
  // A1b: spans (verify / small) fold their records into per-row-count sums
  // instead of one line per run; every 64 spans of a count, one
  // "[v41-span-collectives]" line with the cumulative means per span (ms and
  // calls per kind; a reduce's ms includes waiting for the slowest peer, so the
  // spread across ranks is the skew). Called after the span's synchronize.
  void fold_span(std::uint32_t rank, std::size_t rows) {
    const std::lock_guard lock(mutex_);
    if (rows != 0 && rows < spans_.size()) {
      auto& sums = spans_[rows];
      for (const auto& record : records_) {
        float elapsed = 0;
        cu(cuEventElapsedTime(&elapsed, record.begin, record.end), "collective trace time failed");
        sums.ms[record.kind] += elapsed;
        ++sums.calls[record.kind];
      }
      sums.dropped += dropped_;
      if (++sums.spans % 64 == 0) {
        static constexpr const char* names[kinds] = {"reduce_fp32", "reduce_bf16", "gather_attention", "gather_ffn",
                                                     "broadcast"};
        const auto n = static_cast<double>(sums.spans);
        double total = 0;
        for (const double ms : sums.ms) total += ms;
        std::fprintf(stderr, "[v41-span-collectives] rank=%u rows=%zu n=%llu collective_ms=%.3f dropped=%llu", rank,
                     rows, static_cast<unsigned long long>(sums.spans), total / n,
                     static_cast<unsigned long long>(sums.dropped));
        for (std::size_t kind = 0; kind < kinds; ++kind)
          if (sums.calls[kind] != 0)
            std::fprintf(stderr, " %s=%.3f/%.1f", names[kind], sums.ms[kind] / n,
                         static_cast<double>(sums.calls[kind]) / n);
        std::fprintf(stderr, " (kind=ms/calls per span, cumulative mean)\n");
      }
    }
    records_.clear();
    dropped_ = 0;
  }

 private:
  static constexpr std::size_t capacity = 16384;
  struct SpanSums {
    std::uint64_t spans{}, dropped{};
    std::array<double, kinds> ms{};
    std::array<std::uint64_t, kinds> calls{};
  };
  std::array<SpanSums, 17> spans_{};
  struct Record {
    Kind kind;
    std::size_t bytes;
    CUevent begin, end;
  };
  std::mutex mutex_;
  std::vector<CUevent> events_;
  std::vector<Record> records_;
  std::size_t dropped_{};
};

// ---- V3 span timing (profiling; /dev/shm/mirage-span-trace) ------------------
// While the file exists (checked every 64 spans) every verify / small span
// records CUDA events at its phase boundaries on the span stream, plus the host
// time of each record: no host wait inside the span (unlike
// MIRAGE_V41_PREFILL_TRACE), so the span keeps its overlap; the elapsed times
// are read after the span's own synchronize. Each mark closes one phase: its
// GPU time is the interval from the previous mark's event (device time incl.
// waiting for the slowest peer in a collective), its host time the interval
// from the previous mark's record (issue time incl. host blocking: Engram fill,
// look-back download). starved = sum of max(0, host(i) - gpu(i-1)): an upper
// bound of the GPU time spent waiting for the host to issue. The first event is
// recorded on an idle stream (PrefillSession::span synchronizes first), so GPU
// and host times share the origin. inter = host time from the previous span's
// end to this span's start (draft step, commit, protocol). One line per row
// count every 64 spans of that count (cumulative means since the switch flipped).
class SpanTiming final {
 public:
  enum Phase : std::uint8_t {
    prefetch, embed_local, embed_reduce, embed_expand, engram_fill, engram_reduce, engram_wkv, engram_gather,
    engram_gate, attention, route, expert, finish, head, phases
  };
  SpanTiming() = default;
  ~SpanTiming() {
    for (auto event : events_)
      if (event != nullptr) static_cast<void>(cuEventDestroy(event));
  }
  SpanTiming(const SpanTiming&) = delete;
  SpanTiming& operator=(const SpanTiming&) = delete;

  void begin(CUstream stream) {
    active_ = false;
    if (checks_++ % 64 == 0) {
      const bool now = ::access("/dev/shm/mirage-span-trace", F_OK) == 0;
      if (now != on_) {
        rows_ = {};
        last_end_ = {};
      }
      on_ = now;
    }
    if (!on_) return;
    if (events_[0] == nullptr)
      for (auto& event : events_) cu(cuEventCreate(&event, CU_EVENT_DEFAULT), "span timing event failed");
    stream_ = stream;
    marks_ = 0;
    origin_ = Clock::now();
    cu(cuEventRecord(events_[0], stream_), "span timing record failed");
    host_[0] = 0;
    active_ = true;
  }
  void mark(Phase phase) {
    if (!active_ || marks_ + 1 >= capacity) return;
    ++marks_;
    cu(cuEventRecord(events_[marks_], stream_), "span timing record failed");
    host_[marks_] = ms_since(origin_);
    phase_[marks_] = phase;
  }
  // After the span's synchronize. `rows` 1..8.
  void end(std::uint32_t rank, std::size_t rows) {
    if (!active_) return;
    active_ = false;
    const auto now = Clock::now();
    if (rows == 0 || rows >= rows_.size()) return;
    auto& r = rows_[rows];
    const double host_wall = std::chrono::duration<double, std::milli>(now - origin_).count();
    double previous_gpu = 0;
    for (std::size_t i = 1; i <= marks_; ++i) {
      float gpu = 0;
      cu(cuEventElapsedTime(&gpu, events_[0], events_[i]), "span timing elapsed failed");
      const auto p = phase_[i];
      r.gpu[p] += gpu - previous_gpu;
      r.host[p] += host_[i] - host_[i - 1];
      r.starved[p] += std::max(0.0, host_[i] - previous_gpu);
      previous_gpu = gpu;
    }
    r.gpu_wall += previous_gpu;
    r.host_wall += host_wall;
    if (last_end_ != Clock::time_point{}) {
      r.inter += std::chrono::duration<double, std::milli>(origin_ - last_end_).count();
      ++r.inter_n;
    }
    last_end_ = now;
    if (++r.n % 64 != 0) return;
    static constexpr const char* names[phases] = {"prefetch", "embed_local", "embed_reduce", "embed_expand",
                                                  "engram_fill", "engram_reduce", "engram_wkv", "engram_gather",
                                                  "engram_gate", "attention", "route", "expert", "finish", "head"};
    const auto n = static_cast<double>(r.n);
    std::fprintf(stderr, "[v41-span-timing] rank=%u rows=%zu n=%llu gpu_wall_ms=%.3f host_wall_ms=%.3f inter_ms=%.3f",
                 rank, rows, static_cast<unsigned long long>(r.n), r.gpu_wall / n, r.host_wall / n,
                 r.inter_n ? r.inter / static_cast<double>(r.inter_n) : 0.0);
    for (std::size_t p = 0; p < phases; ++p)
      if (r.gpu[p] != 0 || r.host[p] != 0)
        std::fprintf(stderr, " %s=%.3f/%.3f/%.3f", names[p], r.gpu[p] / n, r.host[p] / n, r.starved[p] / n);
    std::fprintf(stderr, " (phase=gpu/host/starved ms per span, cumulative mean)\n");
  }

 private:
  using Clock = std::chrono::steady_clock;
  static double ms_since(Clock::time_point origin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - origin).count();
  }
  static constexpr std::size_t capacity = 256;  // 4 marks x 40 layers + the span's own
  struct Sums {
    std::uint64_t n{}, inter_n{};
    double gpu_wall{}, host_wall{}, inter{};
    std::array<double, phases> gpu{}, host{}, starved{};
  };
  std::array<CUevent, capacity> events_{};
  std::array<double, capacity> host_{};
  std::array<std::uint8_t, capacity> phase_{};
  std::array<Sums, 9> rows_{};
  std::size_t marks_{};
  std::uint64_t checks_{};
  bool on_{}, active_{};
  CUstream stream_{};
  Clock::time_point origin_{}, last_end_{};
};

// ---- P1a: one GPU-side order of the prefill's collectives across streams ------
// With deferred tails (MIRAGE_V41_PREFILL_SUBCHUNKS >= 2) a span's WO-B gather
// runs on the tail stream while the next span's collectives (S5 lists, the
// Engram rows) are issued on the prefill stream. Every rank issues the same
// calls in the same host order; this object makes the GPUs run them in that
// order too: a call on another stream than the previous collective's waits for
// that collective's event, and every call records it. (NCCL on one
// communicator from two unordered streams can deadlock; the RDMA rings order
// their own calls too.) Shared by the driver's and the FFN's HookCollective;
// absent (nullptr) without deferred tails, so nothing changes then. Active
// only while a tail is in flight (enable() right before a deferring attention
// call, disable() at the join): a tail's gather already follows every earlier
// collective through the tail's `ready` event, so the order only has to hold
// the prefill stream's later collectives behind it; outside that window (the
// FFN's own side-stream gathers, verify spans, decode) nothing is added.
class CollectiveOrder final {
 public:
  CollectiveOrder() { cu(cuEventCreate(&event_, CU_EVENT_DISABLE_TIMING), "collective order event failed"); }
  ~CollectiveOrder() {
    if (event_) static_cast<void>(cuEventDestroy(event_));
  }
  CollectiveOrder(const CollectiveOrder&) = delete;
  CollectiveOrder& operator=(const CollectiveOrder&) = delete;
  void enable() noexcept {
    if (enabled_) return;
    enabled_ = true;
    recorded_ = false;
  }
  void disable() noexcept { enabled_ = false; }
  void before(CUstream stream) {
    if (enabled_ && recorded_ && stream != last_)
      cu(cuStreamWaitEvent(stream, event_, 0), "collective order wait failed");
  }
  void after(CUstream stream) {
    if (!enabled_) return;
    cu(cuEventRecord(event_, stream), "collective order record failed");
    last_ = stream;
    recorded_ = true;
  }

 private:
  CUevent event_{};
  CUstream last_{};
  bool enabled_{}, recorded_{};
};

// ---- TP-N collective over the harness's C hooks -----------------------------
// all_reduce_* are the hooks' rank-ordered reductions (world 2: x0 + x1; world
// 4: R4, ((x0 + x1) + x2) + x3); all_gather is rank-ordered and in place.
class HookCollective final : public CollectivePort {
 public:
  HookCollective(const CollectiveHooks& hooks, std::uint32_t rank, CUstream stream, bool ffn = false)
      : hooks_(hooks), rank_(rank), world_(hooks.world ? hooks.world : 2), stream_(stream), ffn_(ffn),
        trace_(CollectiveTrace::instance()) {
    check(hooks_.all_reduce_bf16 && hooks_.all_reduce_fp32 && hooks_.all_gather_fp32 &&
              world_ >= 2 && rank_ < world_,
          "collective hooks are missing");
  }
  // G1: the harness provided the broadcast (P1), so the go word can ride on it.
  [[nodiscard]] bool can_broadcast() const noexcept { return hooks_.broadcast != nullptr; }
  // P1a: the GPU-side order shared with the other prefill collectives (nullptr: none).
  void set_order(std::shared_ptr<CollectiveOrder> order) noexcept { order_ = std::move(order); }
  [[nodiscard]] std::uint32_t rank() const override { return rank_; }
  [[nodiscard]] std::uint32_t world() const override { return world_; }
  void all_reduce_fp32(void* data, std::size_t count) override {
    reduce(hooks_.all_reduce_fp32, data, count, 4, "FP32 all-reduce", stream_);
  }
  void all_reduce_bf16(void* data, std::size_t count) override {
    reduce(hooks_.all_reduce_bf16, data, count, 2, "BF16 all-reduce", stream_);
  }
  void all_reduce_fp32_on(void* data, std::size_t count, void* stream) override {
    const CUstream s = stream != nullptr ? static_cast<CUstream>(stream) : stream_;
    reduce(hooks_.all_reduce_fp32, data, count, 4, "FP32 all-reduce", s);
  }
  void all_reduce_bf16_on(void* data, std::size_t count, void* stream) override {
    const CUstream s = stream != nullptr ? static_cast<CUstream>(stream) : stream_;
    reduce(hooks_.all_reduce_bf16, data, count, 2, "BF16 all-reduce", s);
  }
  // In place: this rank's part at data + rank * bytes; afterwards all world
  // parts on every rank, in rank order. The FP32 hook only copies words, so any
  // 4-byte data (the S5 int32 top-k lists) arrives byte for byte.
  void all_gather(void* data, std::size_t bytes) override { all_gather_on(data, bytes, stream_); }
  void all_gather_on_stream(void* data, std::size_t bytes, void* stream) override {
    all_gather_on(data, bytes, stream != nullptr ? static_cast<CUstream>(stream) : stream_);
  }
  // Same in-place contract on an explicit stream (FFN colsplit waves / span
  // AG pipeline pass the launch or side stream).
  void all_gather_on(void* data, std::size_t bytes, CUstream stream) {
    check(bytes % 4 == 0 && (hooks_.max_words == 0 || bytes / 4 <= hooks_.max_words),
          "all-gather exceeds the collective's capacity");
    if (bytes == 0) return;
    auto* output = static_cast<unsigned char*>(data);
    const CUstream s = stream != nullptr ? stream : stream_;
    if (order_) order_->before(s);
    const long mark = trace_ ? trace_->begin(ffn_ ? CollectiveTrace::gather_ffn : CollectiveTrace::gather_attention,
                                            bytes * world_, s)
                             : -1;
    check(hooks_.all_gather_fp32(hooks_.opaque, output + rank_ * bytes, output, bytes / 4, s),
          "TP2 all-gather failed");
    if (trace_) trace_->end(mark, s);
    if (order_) order_->after(s);
  }
  // P1: root's `bytes` at data to every rank, bit-preserving (false: no
  // broadcast hook, the caller reduces instead).
  bool broadcast_on(void* data, std::size_t bytes, std::uint32_t root, CUstream stream) {
    if (hooks_.broadcast == nullptr || bytes == 0 || root >= world_) return false;
    const CUstream s = stream != nullptr ? stream : stream_;
    if (order_) order_->before(s);
    const long mark = trace_ ? trace_->begin(CollectiveTrace::broadcast, bytes, s) : -1;
    check(hooks_.broadcast(hooks_.opaque, rank_ == root ? data : nullptr, data, bytes, root, s),
          "TP broadcast failed");
    if (trace_) trace_->end(mark, s);
    if (order_) order_->after(s);
    return true;
  }
  // Grouped in-place gathers on the side communicator when the harness
  // provided side_gather_fp32 (MIRAGE_V41_SHARED_SPLIT=1).
  bool side_gather_on(void* const* rows, const std::size_t* words, std::size_t count, CUstream stream) {
    if (hooks_.side_gather_fp32 == nullptr || rows == nullptr || words == nullptr || count == 0)
      return false;
    const CUstream s = stream != nullptr ? stream : stream_;
    if (order_) order_->before(s);
    const bool ok = hooks_.side_gather_fp32(hooks_.opaque, rows, words, count, s);
    if (order_) order_->after(s);
    return ok;
  }
  void abort() noexcept override {
    if (!hooks_.abort) return;
    try {
      hooks_.abort();
    } catch (...) {
    }
  }

 private:
  // Element-wise sums split exactly; both ranks split identically (equal
  // counts). `max_words` bounds the element count of one call for every kind:
  // LoopbackCollective rejects count > capacity_words for BF16 too.
  void reduce(bool (*function)(void*, const void*, void*, std::size_t, void*) noexcept, void* data,
              std::size_t count, std::size_t element, const char* what, CUstream stream) {
    if (count == 0) return;
    const std::size_t step = hooks_.max_words ? hooks_.max_words : count;
    auto* bytes = static_cast<unsigned char*>(data);
    const CUstream s = stream != nullptr ? stream : stream_;
    if (order_) order_->before(s);
    const long mark =
        trace_ ? trace_->begin(element == 4 ? CollectiveTrace::reduce_fp32 : CollectiveTrace::reduce_bf16,
                               count * element * world_, s)
               : -1;
    for (std::size_t at = 0; at < count; at += step) {
      auto* piece = bytes + at * element;
      check(function(hooks_.opaque, piece, piece, std::min(step, count - at), s),
            std::string("TP2 ") + what + " failed");
    }
    if (trace_) trace_->end(mark, s);
    if (order_) order_->after(s);
  }

  CollectiveHooks hooks_;
  std::uint32_t rank_;
  std::uint32_t world_;
  CUstream stream_;
  bool ffn_{};
  CollectiveTrace* trace_{};
  std::shared_ptr<CollectiveOrder> order_;
};

// V5's collective hooks: honor the caller's stream (WO-B / list AG on the
// attention launch stream), matching ffn_gather.
bool attention_reduce(void* opaque, void* data, std::size_t count, int dtype, cudaStream_t stream) {
  try {
    auto& collective = *static_cast<CollectivePort*>(opaque);
    if (dtype == 0)
      collective.all_reduce_bf16_on(data, count, stream);
    else
      collective.all_reduce_fp32_on(data, count, stream);
    return true;
  } catch (...) {
    return false;
  }
}
// S5 query split: in place, rank r's part at data + r * part_bytes (its owned
// rows' int32 top-k lists; owner(p) = (p / 2048) % world); afterwards all world
// parts on every rank in rank order, byte-exact.
bool attention_gather(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream) {
  try {
    static_cast<CollectivePort*>(opaque)->all_gather_on_stream(data, part_bytes, stream);
    return true;
  } catch (...) {
    return false;
  }
}
// V6 column split: each wave's SwiGLU slices and the layer's output slices, in
// place (this rank's `words` FP32 words at data + rank * words). Honors
// `stream` so the FFN can pipeline AG on its side stream (contract in
// prefill_ffn_v41.cuh); both ranks still issue the same gathers in order.
int ffn_gather(void* opaque, void* data, std::size_t words, cudaStream_t stream) {
  try {
    static_cast<HookCollective*>(opaque)->all_gather_on(data, words * 4, stream);
    return 1;
  } catch (...) {
    return 0;
  }
}
// Optional grouped gathers for small-span M1 (one NCCL group on the side comm).
int ffn_side_gather(void* opaque, void* const* rows, const size_t* words, size_t count,
                    cudaStream_t stream) {
  try {
    return static_cast<HookCollective*>(opaque)->side_gather_on(rows, words, count, stream) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

// Column-split Expert packages (every rank holds its column slice of every
// Expert: colsplit2 at world 2, colsplit4 at world 4) run the V6 column split;
// the package decides, the same on every rank.
bool colsplit_pool(const PrefillGateInputs& inputs, const WorkspaceModel& model, std::uint32_t world) {
  check(inputs.pool != nullptr, "prefill needs the rank's Expert pool");
  const auto contract = inputs.pool->contract();
  namespace cs = native::colsplit;
  namespace mx = native::mxfp4_colsplit4;
  if (world == 2) {
    if (contract.kernel_id != cs::kernel_id) return false;
    check(contract.block_bytes == cs::slot_bytes && model.expert_backend == native::V41ExpertBackend::nvfp4_v1,
          "colsplit2 Experts need colsplit2 blocks and the NVFP4 backend");
    return true;
  }
  check(contract.kernel_id != cs::kernel_id, "colsplit2 Experts need world 2");
  // World 4 serves the official MXFP4 Experts in the colsplit4 cut.
  check(world == 4 && contract.kernel_id == mx::kernel_id && contract.block_bytes == mx::slot_bytes &&
            model.expert_backend == native::V41ExpertBackend::mxfp4_v1,
        "world 4 needs MXFP4 colsplit4 Experts (" + std::string(mx::kernel_id) + ", " +
            std::to_string(mx::slot_bytes) + " B blocks)");
  return true;
}

// The Expert block of the column split at `world` (world 2: colsplit2 NVFP4;
// world 4: the served MXFP4 colsplit4).
std::size_t colsplit_block_bytes(std::uint32_t world) {
  return world == 2 ? native::colsplit::slot_bytes : native::mxfp4_colsplit4::slot_bytes;
}

// The V6 workspace V41Model creates over the phase region (the same call as its
// create check), so chunk_layout sizes the phase region for it; with deferred
// tails the attention scratch no longer covers it. Call after colsplit and
// expert_backend are final, before check_workspace.
void apply_ffn_workspace_floor(PrefillConfig& config) {
  const auto rows = static_cast<int>(config.super_chunk_rows);
  config.ffn_workspace_floor =
      config.colsplit ? mirage_v41_prefill_ffn_workspace_bytes_colsplit(static_cast<int>(config.world),
                                                                        colsplit_block_bytes(config.world), rows,
                                                                        wave_pairs)
                      : mirage_v41_prefill_ffn_workspace_bytes_for(config.expert_backend, rows, wave_pairs);
  check(config.ffn_workspace_floor != 0, "V6 FFN workspace size unavailable for this configuration");
}

// ---- Resident views and session state by id ----------------------------------
class Views final {
 public:
  Views(const model::ModelRuntime& runtime, model::ModelSession& session, std::uint32_t rank)
      : runtime_(runtime), rank_(rank) {
    for (std::size_t index = 0; index < session.state_count(); ++index)
      states_.emplace(session.state_id(index), session.state(index));
  }
  // A Resident view of exactly `bytes` bytes (0: any size).
  [[nodiscard]] const void* resident(const std::string& id, std::size_t bytes) const {
    const auto view = runtime_.resident_view(id);
    check(view.device != nullptr && (bytes == 0 || view.bytes == bytes),
          "Resident view " + id + " differs (" + std::to_string(view.bytes) + " B, expected " +
              std::to_string(bytes) + ")");
    return view.device;
  }
  [[nodiscard]] model::BufferView resident_view(const std::string& id) const { return runtime_.resident_view(id); }
  // "resident.layers.<index>.<name>"
  [[nodiscard]] const void* layer(std::uint32_t index, const std::string& name, std::size_t bytes) const {
    return resident("resident.layers." + std::to_string(index) + "." + name, bytes);
  }
  // This rank's slice ("resident.layers.<index>.<name>.rank<r>").
  [[nodiscard]] const void* local(std::uint32_t index, const std::string& name, std::size_t bytes) const {
    return layer(index, name + ".rank" + std::to_string(rank_), bytes);
  }
  [[nodiscard]] const model::BufferView* state(const std::string& id) const {
    const auto found = states_.find(id);
    return found == states_.end() || found->second.device == nullptr ? nullptr : &found->second;
  }
  [[nodiscard]] const model::BufferView& required_state(const std::string& id) const {
    const auto* view = state(id);
    check(view != nullptr, "session state " + id + " is missing");
    return *view;
  }

 private:
  const model::ModelRuntime& runtime_;
  std::uint32_t rank_;
  std::map<std::string, model::BufferView> states_;
};

// ---- opt-in Indexer selection dump (P1b attention bench; every rank) ----------
// Off unless MIRAGE_V41_INDEXER_DUMP=DIR (an existing directory). Then, after
// each prefill attention call (spans of > max_span_rows rows, never a verify
// span) at a dumped index source (MIRAGE_V41_INDEXER_DUMP_LAYERS, default
// "20,24"; any of 2,8,14,20,24,28,32,36), this rank synchronizes its stream and
// writes DIR/indexer_r{rank}_l{layer}_p{position}_n{rows}.bin:
//   header (little-endian): char[8] "MV41IDX1", u32 world, rank, layer, rows,
//          u64 position (of the first full row), u32 owner_block, has_candidates
//   int32 lists[rows][512]        every full row's top-512 (after the gather:
//                                 identical on every rank), -1 padded
//   int32 candidates[rows][2048]  layer 20 only; valid for the rows this rank
//                                 owns (owner(p) = (p / owner_block) % world),
//                                 other rows hold whatever the buffer held
// position/rows cover the span's full rows only (CED project/window rows are
// skipped). A later request at the same position overwrites the file (move DIR
// between requests). MIRAGE_V41_INDEXER_DUMP_MAX_MB (default 4096) caps the
// bytes per process; past it the dump stops with one stderr line. Measurement
// only: the arithmetic and every output byte are unchanged (a stream
// synchronize and device-to-host copies of buffers the call already wrote).
class IndexerDump final {
 public:
  static std::unique_ptr<IndexerDump> from_env(std::uint32_t rank, std::uint32_t world) {
    const char* dir = std::getenv("MIRAGE_V41_INDEXER_DUMP");
    if (dir == nullptr || *dir == '\0') return nullptr;
    check(std::filesystem::is_directory(dir), "MIRAGE_V41_INDEXER_DUMP must name an existing directory");
    auto dump = std::unique_ptr<IndexerDump>(new IndexerDump(dir, rank, world));
    const char* layers = std::getenv("MIRAGE_V41_INDEXER_DUMP_LAYERS");
    const std::string_view list = layers != nullptr && *layers != '\0' ? layers : "20,24";
    for (std::size_t at = 0; at <= list.size();) {
      const std::size_t end = std::min(list.find(',', at), list.size());
      std::uint32_t layer = 0;
      const auto [stop, error] = std::from_chars(list.data() + at, list.data() + end, layer);
      check(error == std::errc{} && stop == list.data() + end && layer < layer_count && index_source(layer),
            "MIRAGE_V41_INDEXER_DUMP_LAYERS must list index sources (2,8,14,20,24,28,32,36)");
      dump->layers_[layer] = true;
      at = end + 1;
    }
    if (const char* text = std::getenv("MIRAGE_V41_INDEXER_DUMP_MAX_MB"); text != nullptr && *text != '\0') {
      const std::string_view value(text);
      std::uint64_t mb = 0;
      const auto [stop, error] = std::from_chars(value.data(), value.data() + value.size(), mb);
      check(error == std::errc{} && stop == value.data() + value.size() && mb > 0 && mb <= (1ULL << 20),
            "MIRAGE_V41_INDEXER_DUMP_MAX_MB must be a positive integer");
      dump->cap_bytes_ = mb << 20;
    }
    // The prefill Indexer's owner rule (prefill_indexer_v41.cu owner_block).
    dump->owner_block_ = world == 4 ? 1024U : 2048U;
    if (const char* text = std::getenv("MIRAGE_V41_PREFILL_INDEXER_BLOCK"); world == 4 && text && *text)
      dump->owner_block_ = static_cast<std::uint32_t>(std::atoi(text));
    std::cerr << "V4.1 Indexer dump: " << dir << " rank=" << rank << " layers=" << list
              << " cap_mb=" << (dump->cap_bytes_ >> 20) << std::endl;
    return dump;
  }
  [[nodiscard]] bool wants(std::uint32_t layer) const noexcept { return layer < layer_count && layers_[layer]; }
  // After the call on `stream` (args: the call's arguments).
  void write(CUstream stream, const MirageV41PrefillAttentionV1& args) {
    const int full = args.rows - args.window_end;
    if (stopped_ || full <= 0 || args.lists == nullptr) return;
    const bool with_candidates = args.layer == 20 && args.candidates != nullptr;
    const std::size_t rows = static_cast<std::size_t>(full);
    const std::size_t bytes = rows * 512 * 4 + (with_candidates ? rows * 2048 * 4 : 0);
    if (written_ + bytes > cap_bytes_) {
      std::cerr << "V4.1 Indexer dump: cap reached after " << written_ << " bytes; stopped" << std::endl;
      stopped_ = true;
      return;
    }
    cu(cuStreamSynchronize(stream), "Indexer dump synchronization failed");
    host_.resize(bytes / 4);
    const std::size_t w = static_cast<std::size_t>(args.window_end);
    cu(cuMemcpyDtoH(host_.data(), reinterpret_cast<CUdeviceptr>(args.lists + w * 512), rows * 512 * 4),
       "Indexer dump lists copy failed");
    if (with_candidates)
      cu(cuMemcpyDtoH(host_.data() + rows * 512, reinterpret_cast<CUdeviceptr>(args.candidates + w * 2048),
                      rows * 2048 * 4),
         "Indexer dump candidates copy failed");
    const std::uint64_t position = static_cast<std::uint64_t>(args.position) + w;
    const std::string name = "indexer_r" + std::to_string(rank_) + "_l" + std::to_string(args.layer) + "_p" +
                             std::to_string(position) + "_n" + std::to_string(rows) + ".bin";
    std::ofstream out(dir_ / name, std::ios::binary | std::ios::trunc);
    const std::uint32_t head[4] = {world_, rank_, static_cast<std::uint32_t>(args.layer),
                                   static_cast<std::uint32_t>(rows)};
    const std::uint32_t tail[2] = {owner_block_, with_candidates ? 1U : 0U};
    out.write("MV41IDX1", 8);
    out.write(reinterpret_cast<const char*>(head), sizeof(head));
    out.write(reinterpret_cast<const char*>(&position), sizeof(position));
    out.write(reinterpret_cast<const char*>(tail), sizeof(tail));
    out.write(reinterpret_cast<const char*>(host_.data()), static_cast<std::streamsize>(bytes));
    if (!out) {
      std::cerr << "V4.1 Indexer dump: write of " << name << " failed; stopped" << std::endl;
      stopped_ = true;
      return;
    }
    written_ += bytes;
  }

 private:
  IndexerDump(std::filesystem::path dir, std::uint32_t rank, std::uint32_t world)
      : dir_(std::move(dir)), rank_(rank), world_(world) {}
  std::filesystem::path dir_;
  std::uint32_t rank_, world_, owner_block_{};
  std::array<bool, layer_count> layers_{};
  std::uint64_t cap_bytes_{4096ULL << 20}, written_{};
  bool stopped_{};
  std::vector<std::int32_t> host_;
};

// ---- the ModelPort of one rank -------------------------------------------------
class V41Model final : public JointModelPort {
 public:
  void begin_boundary_chunk(RowInterval rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(config_.boundary_role==BoundaryRole::consumer, "boundary import role differs");
    begin_chunk(rows);
  }
  void read_boundary_rows(RowInterval rows, std::span<std::byte> hc, std::span<std::byte> pre) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(config_.boundary_role==BoundaryRole::producer, "boundary export role differs");
    boundary_range(rows,hc.size(),pre.size());
    cu(cuStreamSynchronize(stream_), "boundary export dependency failed");
    cu(cuMemcpyDtoH(hc.data(),reinterpret_cast<CUdeviceptr>(array(layout_.hc,rows.begin-chunk_.begin)),hc.size()),"boundary hidden export failed");
    cu(cuMemcpyDtoH(pre.data(),reinterpret_cast<CUdeviceptr>(array(layout_.pre,rows.begin-chunk_.begin)),pre.size()),"boundary pre-mix export failed");
  }
  void write_boundary_rows(RowInterval rows, std::span<const std::byte> hc, std::span<const std::byte> pre) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(config_.boundary_role==BoundaryRole::consumer, "boundary import role differs");
    boundary_range(rows,hc.size(),pre.size());
    cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(array(layout_.hc,rows.begin-chunk_.begin)),hc.data(),hc.size(),stream_),"boundary hidden import failed");
    cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(array(layout_.pre,rows.begin-chunk_.begin)),pre.data(),pre.size(),stream_),"boundary pre-mix import failed");
    cu(cuStreamSynchronize(stream_), "boundary import completion failed");
  }
  void boundary_range(RowInterval rows,std::size_t hc,std::size_t pre) const {
    check(rows.begin>=chunk_.begin && rows.end<=chunk_.end && rows.end>rows.begin && rows.size()<=256 &&
          hc==rows.size()*40960 && pre==rows.size()*16,"boundary row range/bytes differ");
  }
  V41Model(const PrefillGateInputs& inputs, model::ModelSession& session, const PrefillConfig& config,
           const WorkspaceModel& workspace_model, CUstream stream)
      : session_(session),
        rank_(inputs.rank),
        world_(config.world),
        stream_(stream),
        config_(config),
        layout_(chunk_layout(config, workspace_model)),
        // P1: a gathered WO-B chunk's per-rank part must fit one call of the
        // collective (max_words, 0 = unbounded: the whole span at once).
        wo_gather_rows_(inputs.collectives.max_words == 0
                            ? 0
                            : static_cast<int>(std::max<std::size_t>(
                                  32, inputs.collectives.max_words * 4 / (hidden * 2) / 32 * 32))),
        indexer_dump_(IndexerDump::from_env(inputs.rank, config.world)) {
    check(config_.layers == layer_count && config_.super_chunk_rows <= MIRAGE_V41_PREFILL_MAX_ROWS &&
              config_.sub_chunk_rows <= config_.super_chunk_rows && world_ >= 1 && vocab % world_ == 0 &&
              rank_ < world_,
          "prefill configuration differs from V4.1's");
    const Views views(*inputs.runtime, session_, rank_);
    check(inputs.activation != nullptr && native::valid_attention_profile(inputs.activation->attention_profile),
          "prefill attention profile differs");
    bind_layers(views, inputs.activation->attention_profile);
    // M10: the span mode's FFN through the serve's TP4 Windows (full-model
    // colsplit4 ranks only; MIRAGE_V41_SPAN_WINDOWS=0 keeps the set path).
    if (inputs.span_windows != nullptr && config_.boundary_role == BoundaryRole::full_model && world_ == 4 &&
        config_.colsplit && span_windows_from_environment()) {
      span_windows_ = inputs.span_windows;
      bind_span_windows(views);
    }
    // J1 (MIRAGE_V41_JOINT_VERIFY=2|3): joint verify spans need the span
    // Windows (full-model colsplit4 ranks); their extra journal sets come
    // from allocate(). Without the Windows the switch fails closed here.
    joint_verify_banks_ = joint_verify_configuration(session_.conversation_state_count());
    check(joint_verify_banks_ == 0 || span_windows_ != nullptr,
          "MIRAGE_V41_JOINT_VERIFY needs the span Windows (TP4 colsplit4, MIRAGE_V41_SPAN_WINDOWS != 0)");
    // J2: the joint span's attention as one call over every bank (world 4;
    // MIRAGE_V41_JOINT_ATTENTION_BANKS=0: J1's call per bank). It changes the
    // span's collective sequence: every rank must use the same value.
    joint_attention_banks_ = joint_verify_banks_ >= 2 && world_ == 4 && joint_attention_banks_from_environment();
    if(config_.boundary_role!=BoundaryRole::consumer) {
    embed_table_ = views.resident("resident.embed.weight.rank" + std::to_string(rank_), local_vocab() * hidden * 2);
    token_map_.resize(vocab);
    const auto map_view = views.resident_view("resident.engram.token_map");
    check(map_view.bytes == vocab * sizeof(std::int32_t), "resident.engram.token_map differs");
    cu(cuMemcpyDtoH(token_map_.data(), reinterpret_cast<CUdeviceptr>(map_view.device), map_view.bytes),
       "token map download failed");
    if (const auto* cache = views.state("state.engram.token_cache")) {
      check(cache->bytes >= config_.max_positions * sizeof(std::int64_t), "state.engram.token_cache differs");
      token_cache_ = static_cast<std::int64_t*>(cache->device);
    }
    }
    allocate();
    create_modules(inputs);
    setup_deferred_tails();
    // V3's span head (§8.1 (B)/(C)): final rows, the w-row LM head over this
    // rank's BF16 vocab slice, one all-gather with the ranks' valid rows.
    if(config_.boundary_role!=BoundaryRole::producer) span_head_ = std::make_unique<SpanHeadStage>(
        attention_module_, views.resident("resident.norm.weight", hidden * 2),
        views.resident("resident.head.weight.rank" + std::to_string(rank_),
                       local_vocab() * hidden * (world_ == 4 ? 4 : 2)), rank_,
        world_, stream_, world_ == 4 ? inputs.span_head_bf16 : nullptr,
        world_ == 4 ? inputs.span_head_bf16_owner : nullptr);
    if (span_head_ && inputs.head_shared) span_head_->set_shared(true);
  }

  void publish_state(const PrefillStateBinding& record) noexcept {
    for(std::size_t layer=0;layer<attention_.size();++layer) {
      auto& a=attention_[layer]; const auto& r=record.layers[layer];
      a.window=r.window; a.kv_cache=r.kv_cache; a.index_cache=r.index_cache;
      a.kv_tail=r.kv_tail; a.score_tail=r.score_tail; a.capacity=r.capacity;
    }
    token_cache_=record.token_cache;
  }

  void cache_joint_bindings(std::span<const PrefillStateBinding> bindings) {
    joint_bindings_=bindings;
    check(config_.sub_chunk_rows*engram_raw_bytes >= 2*max_span_rows*6336,
          "joint both-table Engram staging exceeds existing allocation");
    for(std::uint32_t layer=0;layer<layer_count;++layer)
      check(mirage_v41_prefill_attention_workspace(static_cast<int>(layer),1)<=layout_.phase_bytes,
            "joint one-row attention exceeds shared phase workspace");
    const auto compact_bytes=layout_.hc.row_bytes+layout_.pre.row_bytes+layout_.ffn_input.row_bytes+
        layout_.ffn_post.row_bytes+layout_.ffn_comb.row_bytes+layout_.route_ids.row_bytes+
        layout_.route_weights.row_bytes+layout_.topk_lists.row_bytes+layout_.candidates.row_bytes;
    check(compact_bytes==61584,"joint compact workspace ledger differs");
    std::cerr << "v41_joint_memory rank=" << rank_ << " descriptor_bytes=" << sizeof(JointModelRow)
              << " descriptors_max_bytes=" << sizeof(JointModelRow)*max_span_rows
              << " driver_bytes=" << sizeof(JointDecodeDriver) << " result_bytes=" << sizeof(SpanHead)
              << " binding_span_bytes=" << sizeof(joint_bindings_)
              << " compact_payload_per_row=" << compact_bytes << " compact_payload_max=" << compact_bytes*8
              << " engram_existing_pinned_bytes=" << config_.sub_chunk_rows*engram_raw_bytes
              << " engram_joint_required_bytes=" << 2*max_span_rows*6336
              << " lookback_stack_bytes=" << 3*sizeof(std::int64_t)
              << " prefill_workspace=" << layout_.bytes
              << " head_gpu_bytes=" << SpanHeadLayout(world_).device_bytes()
              << " head_pinned_bytes=" << SpanHeadLayout(world_).pinned_bytes()
              << " gpu_allocation_delta=0 pinned_allocation_delta=0"
              << std::endl;
  }
  void joint_prepare(std::span<const JointModelRow> rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    joint_head_=true;
    check(!rows.empty() && rows.size()<=max_span_rows,"joint preparation width differs");
    for(const auto& row:rows) {
      check(row.slot<joint_bindings_.size(),"joint bank missing");
      const auto native=session_.conversation_state(row.slot);
      check(native.handle.generation==row.generation && native.position==row.position &&
            row.position<joint_bindings_[row.slot].max_positions && row.token>=0 &&
            static_cast<std::size_t>(row.token)<vocab,"joint bank descriptor stale or invalid");
    }
    if(engram_staged_pending_) cu(cuEventSynchronize(engram_staged_),"joint staging still in use");
    for(std::size_t i=0;i<rows.size();++i) {
      const auto& row=rows[i];
      const auto& bank=joint_bindings_[row.slot]; // immutable record, never copied
      std::array<std::int64_t,3> context{};
      const auto n=std::min<std::uint64_t>(row.position,3);
      if(n) cu(cuMemcpyDtoH(context.data(),reinterpret_cast<CUdeviceptr>(bank.token_cache+row.position-n),
                           n*sizeof(std::int64_t)),"joint token-cache look-back failed");
      pinned_cache_[i]=token_map_[static_cast<std::size_t>(row.token)];
      cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(bank.token_cache+row.position),pinned_cache_+i,
                           sizeof(std::int64_t),stream_),"joint token-cache upload failed");
      if(service_) stage_joint_engram(*service_,row,i,rows.size(),{context.data(),n},
                                     static_cast<std::int32_t>(row.token),pinned_engram_);
    }
  }
  void joint_engram(std::uint32_t layer, RowInterval rows, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check((layer==1 || layer==14) && rows.begin==0 && rows.end==chunk_.end,"joint Engram rows differ");
    const auto count=rows.size();
    const auto table=layer==1?0:1;
    auto* phase=static_cast<std::byte*>(array_base(layout_.phase));
    auto* table_rows=phase+engram_rows_at_;
    if(service_) {
      auto* staged=pinned_engram_+table*count*engram_raw_bytes;
      cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(phase+engram_staging_at_),staged,
                           count*engram_raw_bytes,stream_),"joint Engram staging upload failed");
      cu(cuEventRecord(engram_staged_,stream_),"joint Engram staging event failed");
      engram_staged_pending_=true;
      rt(mirage_v41_prefill_engram_rows(engram_module_,phase+engram_staging_at_,
          phase+engram_staging_at_+count*engram_elements,static_cast<int>(count),table_rows,stream_),
          "joint Engram rows failed");
    } else cu(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(table_rows),0,count*engram_elements*2,stream_),
              "joint Engram zero rows failed");
    collective.all_reduce_bf16(table_rows,count*engram_elements);
    auto args=engram_[table];
    args.rows=static_cast<int>(count); args.table_rows=table_rows; args.hc=array(layout_.hc,0);
    args.workspace=phase+engram_workspace_at_; args.workspace_bytes=engram_workspace_bytes_;
    engram_gate(args,collective,"joint Engram gate failed");
  }
  // V3 (<= 8 rows, world >= 2): the wkv GEMM split by output columns over the
  // ranks (each reads 157 MB / world instead of all of it) + one rank-ordered
  // all-gather of the parts (a copy): kv, gates and hc keep their bits
  // (prefill_engram_v41.h; gates: prefill_engram_gate, v41_span_v1_bench).
  // Not admitted (MIRAGE_V41_SPAN_ENGRAM_SPLIT=0, the twin off, > 8 rows):
  // nothing launched, the replicated gate. The deciding inputs are equal on
  // every rank, so all ranks take the same branch (same collectives).
  void engram_gate(MirageV41PrefillEngramV1& args, CollectivePort& collective, const char* what) {
    if (world_ >= 2 && args.rows >= 1 && static_cast<std::size_t>(args.rows) <= max_span_rows) {
      const auto status = mirage_v41_prefill_engram_wkv_part(engram_module_, &args, static_cast<int>(rank_),
                                                             static_cast<int>(world_), stream_);
      if (status == cudaSuccess) {
        span_timing_.mark(SpanTiming::engram_wkv);
        collective.all_gather(mirage_v41_prefill_engram_parts(args.workspace, args.rows),
                              static_cast<std::size_t>(args.rows) * (25600 / world_) * 2);
        span_timing_.mark(SpanTiming::engram_gather);
        rt(mirage_v41_prefill_engram_gate_parts(engram_module_, &args, static_cast<int>(world_), stream_), what);
        span_timing_.mark(SpanTiming::engram_gate);
        return;
      }
      if (status != cudaErrorInvalidValue) rt(status, what);
    }
    rt(mirage_v41_prefill_engram_gate(engram_module_, &args, stream_), what);
    span_timing_.mark(SpanTiming::engram_wkv);
  }
  void joint_attention(std::uint32_t layer, std::size_t compact_row, const JointModelRow& row,
                       CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(layer<layer_count && compact_row<chunk_.size(),"joint attention row differs");
    const auto& state=joint_bindings_[row.slot].layers[layer];
    auto args=attention_[layer];
    args.window=state.window; args.kv_cache=state.kv_cache; args.index_cache=state.index_cache;
    args.kv_tail=state.kv_tail; args.score_tail=state.score_tail; args.capacity=state.capacity;
    args.position=static_cast<int>(row.position); // query owner derives from absolute P
    args.rows=1; args.project_rows=0; args.window_end=0;
    args=prepare_attention_rows(args,compact_row,collective);
    launch_attention(args);
  }

  // ---- J1: the joint verify span (JointVerifyDriver) ----
  [[nodiscard]] std::size_t joint_verify_banks() const noexcept { return joint_verify_banks_; }
  void joint_span_prepare(std::span<const JointSpanBank> banks, std::span<const std::int64_t> tokens) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    joint_head_ = false;
    check(joint_verify_banks_ >= 2 && banks.size() >= 2 && banks.size() <= joint_verify_banks_ &&
              !tokens.empty() && tokens.size() <= max_span_rows && !joint_journaling_ && !journaling_ &&
              !verify_armed_,
          "joint verify span differs from the configured banks");
    std::size_t total = 0;
    for (const auto& bank : banks) {
      check(bank.slot < joint_bindings_.size() && bank.offset == total && bank.rows >= 1, "joint verify bank missing");
      const auto native = session_.conversation_state(bank.slot);
      check(native.handle.generation == bank.generation && native.position == bank.position &&
                bank.position + bank.rows <= joint_bindings_[bank.slot].max_positions,
            "joint verify bank descriptor stale or invalid");
      total += bank.rows;
    }
    check(total == tokens.size(), "joint verify rows differ");
    for (const auto token : tokens)
      check(token >= 0 && static_cast<std::size_t>(token) < vocab, "token outside the vocabulary");
    // The pinned staging (token cache, Engram) is reused: its last uploads landed.
    if (engram_staged_pending_) cu(cuEventSynchronize(engram_staged_), "joint verify staging still in use");
    cu(cuStreamSynchronize(stream_), "prefill stream failed");
    for (std::size_t b = 0; b < banks.size(); ++b) {
      const auto& bank = banks[b];
      const auto& record = joint_bindings_[bank.slot];  // immutable record, never copied
      for (std::size_t j = 0; j < bank.rows; ++j) {
        const auto token = tokens[bank.offset + j];
        pinned_cache_[bank.offset + j] = token_map_[static_cast<std::size_t>(token)];
        tokens32_[bank.offset + j] = static_cast<std::int32_t>(token);
      }
      std::array<std::int64_t, 3> context{};
      const auto look_back = static_cast<std::size_t>(std::min<std::uint64_t>(bank.position, 3));
      if (record.token_cache != nullptr) {
        if (look_back != 0)
          cu(cuMemcpyDtoH(context.data(), reinterpret_cast<CUdeviceptr>(record.token_cache + (bank.position - look_back)),
                          look_back * sizeof(std::int64_t)),
             "joint verify token-cache look-back failed");
        // The verify journal of the bank's token-cache entries, then the span's.
        cu(cuMemcpyDtoDAsync(token_cache_save_ + bank.offset * sizeof(std::int64_t),
                             reinterpret_cast<CUdeviceptr>(record.token_cache + bank.position),
                             bank.rows * sizeof(std::int64_t), stream_),
           "joint verify token-cache save failed");
        cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(record.token_cache + bank.position),
                             pinned_cache_ + bank.offset, bank.rows * sizeof(std::int64_t), stream_),
           "joint verify token-cache upload failed");
      }
      if (service_ == nullptr) continue;  // ranks other than 0 add +0 to the rows
      warm_.valid = false;
      // Rank 0: the bank's Engram rows of both tables into the joint staging
      // ([table][total weights | total scales]); the service holds one
      // mutable sequence, so both tables are copied and released before the
      // next bank's history is submitted.
      std::string reason;
      const std::span<const std::int32_t> ids(tokens32_.data() + bank.offset, bank.rows);
      check(record.token_cache != nullptr
                ? service_->submit_compressed(bank.position, std::span<const std::int64_t>(context).first(look_back),
                                              ids, &reason)
                : service_->submit(bank.position, {}, ids, &reason),
            "joint verify Engram submit failed: " + reason);
      for (std::size_t table = 0; table < 2; ++table) {
        auto* base = pinned_engram_ + table * total * engram_raw_bytes;
        check(service_->fill(table, bank.position, bank.rows, base + bank.offset * 6144,
                             base + total * 6144 + bank.offset * 192, &reason),
              "joint verify Engram fill failed: " + reason);
        service_->release(table, bank.position + bank.rows);
      }
    }
    begin_chunk({0, total});
    std::copy(banks.begin(), banks.end(), joint_span_banks_.begin());
    joint_span_count_ = banks.size();
    joint_journaling_ = true;
  }
  void joint_span_attention(std::uint32_t layer, std::size_t index, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(joint_journaling_ && index < joint_span_count_ && layer < layer_count, "joint verify attention differs");
    const auto& bank = joint_span_banks_[index];
    const auto& state = joint_bindings_[bank.slot].layers[layer];
    auto args = attention_[layer];
    args.window = state.window; args.kv_cache = state.kv_cache; args.index_cache = state.index_cache;
    args.kv_tail = state.kv_tail; args.score_tail = state.score_tail; args.capacity = state.capacity;
    args.position = static_cast<int>(bank.position);  // query owners derive from absolute P
    args.rows = static_cast<int>(bank.rows);
    args.project_rows = 0;
    args.window_end = 0;
    args = prepare_attention_rows(args, bank.offset, collective);
    // V5 v5c: the call saves what the bank's rows overwrite; the same args roll it back.
    args.journal = reinterpret_cast<void*>(joint_journal(index) + journal_at_[layer]);
    args.journal_bytes = journal_bytes_[layer];
    joint_verify_args_.at(index)[layer] = args;
    launch_attention(args);
  }
  [[nodiscard]] bool joint_attention_banks() const noexcept { return joint_attention_banks_; }
  bool joint_span_attention_banks(std::uint32_t layer, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    if (!joint_attention_banks_) return false;
    check(joint_journaling_ && joint_span_count_ >= 2 && joint_span_count_ <= kMirageV41AttentionMaxBanks &&
              layer < layer_count,
          "joint verify attention differs");
    std::array<MirageV41PrefillAttentionBank, kMirageV41AttentionMaxBanks> banks{};
    std::size_t total = 0;
    for (std::size_t index = 0; index < joint_span_count_; ++index) {
      const auto& bank = joint_span_banks_[index];
      check(bank.offset == total, "joint verify bank rows differ");
      const auto& state = joint_bindings_[bank.slot].layers[layer];
      // The bank's single-bank arguments (joint_span_attention's), kept for its rollback.
      auto args = attention_[layer];
      args.window = state.window; args.kv_cache = state.kv_cache; args.index_cache = state.index_cache;
      args.kv_tail = state.kv_tail; args.score_tail = state.score_tail; args.capacity = state.capacity;
      args.position = static_cast<int>(bank.position);
      args.rows = static_cast<int>(bank.rows);
      args.project_rows = 0;
      args.window_end = 0;
      args = prepare_attention_rows(args, bank.offset, collective);
      args.journal = reinterpret_cast<void*>(joint_journal(index) + journal_at_[layer]);
      args.journal_bytes = journal_bytes_[layer];
      joint_verify_args_.at(index)[layer] = args;
      banks[index] = MirageV41PrefillAttentionBank{args.position, args.rows, args.window, args.kv_cache,
                                                   args.index_cache, args.capacity, args.kv_tail, args.score_tail,
                                                   args.journal, args.journal_bytes};
      total += bank.rows;
    }
    // Shared: the weights and the compact rows [0, total) of every bank.
    auto shared = attention_[layer];
    shared.position = 0;
    shared.rows = static_cast<int>(total);
    shared.project_rows = 0;
    shared.window_end = 0;
    shared = prepare_attention_rows(shared, 0, collective);
    shared.window = shared.kv_cache = shared.index_cache = nullptr;
    shared.kv_tail = shared.score_tail = nullptr;
    shared.capacity = 0;
    shared.journal = nullptr;
    shared.journal_bytes = 0;
    rt(mirage_v41_prefill_attention_banks(attention_module_, &shared, banks.data(), static_cast<int>(joint_span_count_),
                                          stream_),
       "J2 joint verify attention failed");
    return true;
  }
  void joint_span_rollback(std::span<const std::size_t> accepted) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(joint_journaling_ && accepted.size() == joint_span_count_, "joint verify rollback without its span");
    for (std::size_t b = 0; b < joint_span_count_; ++b) {
      const auto& bank = joint_span_banks_[b];
      const auto kept = accepted[b];
      check(kept >= 1 && kept <= bank.rows, "joint verify kept rows differ");
      for (std::uint32_t layer = 0; layer < layer_count; ++layer)
        rt(mirage_v41_prefill_journal_restore(&joint_verify_args_[b][layer], static_cast<int>(kept), stream_),
           "V5 joint verify journal restore failed");
      const auto& record = joint_bindings_[bank.slot];
      if (record.token_cache != nullptr && kept < bank.rows)
        cu(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(record.token_cache + bank.position + kept),
                             token_cache_save_ + (bank.offset + kept) * sizeof(std::int64_t),
                             (bank.rows - kept) * sizeof(std::int64_t), stream_),
           "joint verify token-cache restore failed");
    }
    joint_journaling_ = false;
    joint_span_count_ = 0;
  }
  // V3 span timing (/dev/shm/mirage-span-trace): PrefillSession::span brackets run_span.
  void span_timing_begin() { span_timing_.begin(stream_); }
  // D2: the next span heads in the decode order (sampled verifies); no-op without a head.
  void set_exact_head(bool exact) noexcept {
    if (span_head_) span_head_->set_exact(exact);
  }
  void span_timing_end(std::size_t rows) { span_timing_.end(rank_, rows); }
  [[nodiscard]] CUdeviceptr joint_journal(std::size_t index) const {
    check(index < joint_verify_banks_ && (index == 0 || index - 1 < joint_journals_.size()),
          "joint verify journal differs");
    return index == 0 ? journal_ : joint_journals_[index - 1];
  }

  ~V41Model() override {
    if (defer_stream_) static_cast<void>(cuStreamSynchronize(defer_stream_));
    if (stream_) static_cast<void>(cuStreamSynchronize(stream_));
    if (defer_ready_) static_cast<void>(cuEventDestroy(defer_ready_));
    if (defer_done_) static_cast<void>(cuEventDestroy(defer_done_));
    if (defer_stream_) static_cast<void>(cuStreamDestroy(defer_stream_));
    for (auto* event : fences_)
      if (event) static_cast<void>(cuEventDestroy(event));
    if (engram_staged_) static_cast<void>(cuEventDestroy(engram_staged_));
    if (ffn_) mirage_v41_prefill_ffn_destroy(ffn_);
    if (attention_module_) mirage_v41_prefill_destroy(attention_module_);
    if (engram_module_) mirage_v41_prefill_engram_destroy(engram_module_);
    for (auto* host : {static_cast<void*>(pinned_tokens_), static_cast<void*>(pinned_cache_),
                       static_cast<void*>(pinned_engram_)})
      if (host) static_cast<void>(cuMemFreeHost(host));
    if (tokens_device_) static_cast<void>(cuMemFree(tokens_device_));
    if (journal_) static_cast<void>(cuMemFree(journal_));
    for (const auto set : joint_journals_) static_cast<void>(cuMemFree(set));
    if (main_hidden_) static_cast<void>(cuMemFree(main_hidden_));
    if (span_scratch_) static_cast<void>(cuMemFree(span_scratch_));
    if (workspace_) static_cast<void>(cuMemFree(workspace_));
  }
  V41Model(const V41Model&) = delete;
  V41Model& operator=(const V41Model&) = delete;

  // ---- ModelPort ----
  void engram_prefetch(std::uint64_t position, std::span<const std::int64_t> tokens) override {
    joint_head_=false;
    check(tokens.size() <= config_.super_chunk_rows && position + tokens.size() <= config_.max_positions,
          "request exceeds the binding's token staging");
    // The session's n-gram token cache holds compressed ids (token_map[id]), as
    // the decode's engram.hash node writes them.
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      check(tokens[index] >= 0 && static_cast<std::size_t>(tokens[index]) < vocab, "token outside the vocabulary");
      pinned_cache_[index] = token_map_[static_cast<std::size_t>(tokens[index])];
      tokens32_[index] = static_cast<std::int32_t>(tokens[index]);
    }
    std::array<std::int64_t, 3> context{};
    const auto look_back = static_cast<std::size_t>(std::min<std::uint64_t>(position, 3));
    // V4b: only rank 0 submits (the look-back feeds its Engram service); the
    // other ranks skip the stream synchronize and the 3-word download.
    // MIRAGE_V41_FOLLOWER_LOOKBACK=1 restores them (opt-out).
    if (token_cache_ != nullptr && look_back != 0 && (service_ != nullptr || follower_look_back())) {
      cu(cuStreamSynchronize(stream_), "prefill stream failed");
      cu(cuMemcpyDtoH(context.data(), reinterpret_cast<CUdeviceptr>(token_cache_ + (position - look_back)),
                      look_back * sizeof(std::int64_t)),
         "token-cache look-back download failed");
    }
    if (token_cache_ != nullptr && !tokens.empty())
      cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(token_cache_ + position), pinned_cache_,
                           tokens.size() * sizeof(std::int64_t), stream_),
         "token-cache upload failed");
    if (service_ == nullptr) {  // ranks other than 0 add +0 to the rows
      span_timing_.mark(SpanTiming::prefetch);
      return;
    }
    // V4b: a warm-up (engram_warm) that planned this very span (the same
    // position, look-back and token prefix: the same hashes, the same rows)
    // stays in place, so the rows are read or in flight and the fill needs no
    // restart of the service's sequence (a submit at a position below the
    // sequence's end restarts it: unpin, re-plan, and the fill waits for the
    // planner). Anything else submits as before.
    const bool warmed = warm_.valid && warm_.position == position && warm_.look_back == look_back &&
                        std::equal(context.begin(), context.begin() + static_cast<std::ptrdiff_t>(look_back),
                                   warm_.context.begin()) &&
                        tokens.size() <= warm_.tokens.size() &&
                        std::equal(tokens.begin(), tokens.end(), warm_.tokens.begin());
    warm_.valid = false;
    if (warmed) {
      ++warm_.hits;
    } else {
      std::string reason;
      const std::span<const std::int32_t> ids(tokens32_.data(), tokens.size());
      const bool ok = token_cache_ != nullptr
                          ? service_->submit_compressed(position, std::span<const std::int64_t>(context).first(look_back),
                                                        ids, &reason)
                          : service_->submit(position, {}, ids, &reason);
      check(ok, "Engram submit failed: " + reason);
      ++warm_.submits;
    }
    warm_.report();
    span_timing_.mark(SpanTiming::prefetch);
  }

  // V4b (rank 0): warm the Engram row cache for a span expected at `position`
  // with (a superset of) `tokens` (PrefillSession::engram_warm). Only a
  // service submit: no staging, token cache or span state changes. The span's
  // own engram_prefetch then restarts the sequence at its position and finds
  // the rows ready or in flight (cache hits); its results never depend on this.
  void engram_warm(std::uint64_t position, std::span<const std::int64_t> tokens) {
    warm_.valid = false;
    if (service_ == nullptr || tokens.empty() || tokens.size() > tokens32_.size() ||
        position + tokens.size() > config_.max_positions)
      return;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      check(tokens[index] >= 0 && static_cast<std::size_t>(tokens[index]) < vocab, "token outside the vocabulary");
      tokens32_[index] = static_cast<std::int32_t>(tokens[index]);
    }
    std::array<std::int64_t, 3> context{};
    const auto look_back = static_cast<std::size_t>(std::min<std::uint64_t>(position, 3));
    if (token_cache_ != nullptr && look_back != 0) {
      // Positions below `position` hold the committed inputs (the last span's
      // rows below its kept count, a decode step's hash node, or older ones).
      // No synchronize: the replica warms only right after a draft step, whose
      // bridge fence (cuCtxSynchronize) followed every target write; and a
      // stale look-back would only warm other rows (results never read them).
      cu(cuMemcpyDtoH(context.data(), reinterpret_cast<CUdeviceptr>(token_cache_ + (position - look_back)),
                      look_back * sizeof(std::int64_t)),
         "token-cache look-back download failed");
    }
    std::string reason;
    const std::span<const std::int32_t> ids(tokens32_.data(), tokens.size());
    const bool ok = token_cache_ != nullptr
                        ? service_->submit_compressed(position, std::span<const std::int64_t>(context).first(look_back),
                                                      ids, &reason)
                        : service_->submit(position, {}, ids, &reason);
    check(ok, "Engram warm submit failed: " + reason);
    warm_.valid = true;
    warm_.position = position;
    warm_.look_back = look_back;
    warm_.context = context;
    warm_.tokens.assign(tokens.begin(), tokens.end());
    ++warm_.warms;
  }

  void begin_chunk(RowInterval rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(rows.size() >= 1 && rows.size() <= config_.super_chunk_rows, "super-chunk exceeds the workspace");
    chunk_ = rows;
    span_status_armed_ = false;   // a new span zeroes the Windows' status word at its first layer
    journaling_ = verify_armed_;  // only the verify span begin_verify announced
    verify_armed_ = false;
    check(!journaling_ || (rows.begin == verify_position_ && rows.size() == verify_rows_), "verify span rows differ");
  }

  // The decode's embedding node for many rows: this rank's vocab-slice row or
  // +0, the BF16 all-reduce (one non-zero term), four identical HC copies and
  // pre {1, 0, 0, 0}.
  void embed(RowInterval rows, std::span<const std::int64_t> tokens, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    const auto count = rows.size();
    check(rows.begin == chunk_.begin && rows.end == chunk_.end && tokens.size() == count, "embedding rows differ");
    std::copy(tokens.begin(), tokens.end(), pinned_tokens_);
    cu(cuMemcpyHtoDAsync(tokens_device_, pinned_tokens_, count * sizeof(std::int64_t), stream_),
       "token upload failed");
    auto* scratch = array(layout_.ffn_input, 0);  // free until layer 0's attention writes it
    rt(mirage_v41_bindings_embed_rows(reinterpret_cast<const long long*>(tokens_device_), static_cast<int>(count),
                                      embed_table_, static_cast<long long>(rank_ * local_vocab()),
                                      static_cast<long long>(local_vocab()), scratch, stream_),
       "embedding launch failed");
    span_timing_.mark(SpanTiming::embed_local);
    collective.all_reduce_bf16(scratch, count * hidden);
    span_timing_.mark(SpanTiming::embed_reduce);
    rt(mirage_v41_bindings_expand_rows(scratch, static_cast<int>(count), array(layout_.hc, 0),
                                       static_cast<float*>(array(layout_.pre, 0)), stream_),
       "embedding expand failed");
    span_timing_.mark(SpanTiming::embed_expand);
  }

  void engram(std::uint32_t layer, RowInterval rows, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(layer == 1 || layer == 14, "Engram at a layer without Engram");
    const auto table = layer == 1 ? 0 : 1;
    const auto count = rows.size();
    check(count >= 1 && count <= config_.sub_chunk_rows && rows.begin >= chunk_.begin && rows.end <= chunk_.end,
          "Engram rows differ");
    auto* phase = static_cast<std::byte*>(array_base(layout_.phase));
    void* table_rows = phase + engram_rows_at_;
    if (service_ != nullptr) {
      // The single pinned staging must not be refilled before its last upload
      // landed (an event after that upload, not a stream synchronize: the
      // fill's reads overlap the queued GPU work).
      if (engram_staged_pending_) cu(cuEventSynchronize(engram_staged_), "Engram staging upload failed");
      std::string reason;
      check(service_->fill(table, rows.begin, count, pinned_engram_, pinned_engram_ + count * engram_elements,
                           &reason),
            "Engram fill failed: " + reason);
      service_->release(table, rows.end);
      cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(phase + engram_staging_at_), pinned_engram_,
                           count * engram_raw_bytes, stream_),
         "Engram staging upload failed");
      cu(cuEventRecord(engram_staged_, stream_), "Engram staging event failed");
      engram_staged_pending_ = true;
      rt(mirage_v41_prefill_engram_rows(engram_module_, phase + engram_staging_at_,
                                        phase + engram_staging_at_ + count * engram_elements, static_cast<int>(count),
                                        table_rows, stream_),
         "Engram rows failed");
    } else {
      cu(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(table_rows), 0, count * engram_elements * 2, stream_),
         "Engram +0 rows failed");
    }
    span_timing_.mark(SpanTiming::engram_fill);
    // P1 (world > 2, prefill spans of > 8 rows; verify spans unchanged): only
    // rank 0 has rows (the others +0), so the R4 sum is
    // rank 0's rows with -0 -> +0 and NaN -> 0x7fff: a broadcast (a third of
    // the ring bytes of the R4 all-gather) and that canonicalization.
    // MIRAGE_V41_PREFILL_ENGRAM_BROADCAST=0: the R4 all-reduce.
    auto* hooks = dynamic_cast<HookCollective*>(&collective);
    if (world_ > 2 && count > max_span_rows && engram_broadcast() && hooks != nullptr &&
        hooks->broadcast_on(table_rows, count * engram_elements * 2, 0, stream_))
      rt(mirage_v41_bindings_r4_single_bf16(table_rows, static_cast<long long>(count * engram_elements), stream_),
         "Engram rows canonicalization failed");
    else
      collective.all_reduce_bf16(table_rows, count * engram_elements);
    span_timing_.mark(SpanTiming::engram_reduce);
    auto args = engram_[static_cast<std::size_t>(table)];
    args.rows = static_cast<int>(count);
    args.table_rows = table_rows;
    args.hc = array(layout_.hc, rows.begin - chunk_.begin);
    args.workspace = phase + engram_workspace_at_;
    args.workspace_bytes = engram_workspace_bytes_;
    engram_gate(args, collective, "Engram gate failed");
  }

  void attention(std::uint32_t layer, const AttentionSpan& span, CollectivePort& collective) override {
    check(layer < layer_count && span.begin >= chunk_.begin && span.end <= chunk_.end && span.begin < span.end,
          "attention span differs");
    auto args = attention_[layer];
    const auto row = span.begin - chunk_.begin;
    args.position = static_cast<int>(span.begin);
    args.rows = static_cast<int>(span.end - span.begin);
    args.project_rows = static_cast<int>(span.window - span.begin);
    args.window_end = static_cast<int>(span.full - span.begin);
    args = prepare_attention_rows(args, row, collective);
    if (journaling_) {
      // V5 v5c: the call first saves what the span overwrites; the same args
      // roll it back in rollback_verify.
      check(span.begin == chunk_.begin && span.end == chunk_.end, "a verify span is one attention call per layer");
      args.journal = reinterpret_cast<void*>(journal_ + journal_at_[layer]);
      args.journal_bytes = journal_bytes_[layer];
      verify_args_[layer] = args;
    }
    // P1a (MIRAGE_V41_PREFILL_SUBCHUNKS >= 2): the span's WO-B gather and
    // FFN-side tail go to the tail stream when V5 accepts (full rows, the BF16
    // partial gather, the whole span in one gather); this call's attention
    // then stays inside the attention scratch (the tail's buffer follows it).
    // Anything else waits for a pending tail first and runs as before.
    if (defer_stream_ != nullptr && !journaling_ && wo_gather_rows_ == 0 &&
        mirage_v41_prefill_attention_workspace(static_cast<int>(layer), args.rows) <= layout_.attention_scratch_bytes) {
      args.defer = &defer_;
      args.workspace_bytes = layout_.attention_scratch_bytes;
      if (mirage_v41_prefill_attention_can_defer(&args) == 0) {
        args.defer = nullptr;
        args.workspace_bytes = layout_.phase_bytes;
      }
    }
    if (args.defer == nullptr) join_deferred();
    else if (order_) order_->enable();  // the tail's gather is issued inside this call
    launch_attention(args);
    if (args.defer != nullptr) {
      defer_pending_ = true;
      ++deferred_tails_;
    }
    // P1b: opt-in Indexer selection dump (MIRAGE_V41_INDEXER_DUMP; prefill spans only).
    if (indexer_dump_ != nullptr && !journaling_ && span.end - span.begin > max_span_rows &&
        indexer_dump_->wants(layer))
      indexer_dump_->write(stream_, args);
    span_timing_.mark(SpanTiming::attention);
  }

  // P1a: the prefill stream waits for the last deferred tail (no host wait).
  void join_deferred() {
    if (!defer_pending_) return;
    cu(cuStreamWaitEvent(stream_, defer_done_, 0), "deferred tail join failed");
    defer_pending_ = false;
    if (order_) order_->disable();
  }
  [[nodiscard]] std::shared_ptr<CollectiveOrder> collective_order() const noexcept { return order_; }
  [[nodiscard]] std::uint64_t deferred_tails() const noexcept { return deferred_tails_; }

  MirageV41PrefillAttentionV1 prepare_attention_rows(MirageV41PrefillAttentionV1 args,
                                                    std::size_t row, CollectivePort& collective) {
    args.hc = array(layout_.hc, row);
    args.pre = static_cast<float*>(array(layout_.pre, row));
    args.ffn_input = array(layout_.ffn_input, row);
    args.ffn_fp8 = nullptr;  // V6 quantizes the FFN input itself
    args.ffn_scale = nullptr;
    args.ffn_post = static_cast<float*>(array(layout_.ffn_post, row));
    args.ffn_comb = static_cast<float*>(array(layout_.ffn_comb, row));
    args.lists = static_cast<int*>(array(layout_.topk_lists, row));
    args.candidates = static_cast<int*>(array(layout_.candidates, row));
    args.workspace = array_base(layout_.phase);
    args.workspace_bytes = layout_.phase_bytes;
    args.all_reduce = attention_reduce;  // WO-B partials
    args.all_gather = attention_gather;  // S5: the owned rows' top-k lists
    args.collective = &collective;
    args.indexer = &indexer_;
    args.indexer_world = world_ == 2 ? nullptr : &indexer_world_;
    args.wo_gather_rows = wo_gather_rows_;
    return args;
  }

  void launch_attention(const MirageV41PrefillAttentionV1& args) {
    rt(mirage_v41_prefill_attention(attention_module_, &args, stream_), "V5 attention failed");
  }

  void route(std::uint32_t layer, std::span<const RowInterval> rows, std::span<std::uint32_t> counts) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(layer < layer_count && rows.size() <= intervals_.size() && counts.size() == local_experts_,
          "FFN rows differ");
    for (std::size_t index = 0; index < rows.size(); ++index) {
      check(rows[index].begin >= chunk_.begin && rows[index].end <= chunk_.end, "FFN rows outside the super-chunk");
      intervals_[index] = {static_cast<std::int32_t>(rows[index].begin - chunk_.begin),
                           static_cast<std::int32_t>(rows[index].end - chunk_.begin)};
    }
    rt(mirage_v41_prefill_ffn_route(ffn_, &ffn_weights_[layer], array(layout_.ffn_input, 0), intervals_.data(),
                                    static_cast<int>(rows.size()), counts.data(), stream_),
       "V6 route failed");
  }

  // Small-span Router (V6 route_async + route_poll): the counts and the
  // [rows][6] ids come through the mapped publication; the host spins on the
  // flag (no stream synchronize, no D2H copies).
  void route_span(std::uint32_t layer, RowInterval rows, std::span<std::uint32_t> counts,
                  std::span<std::int32_t> ids) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(layer < layer_count && rows.begin == chunk_.begin && rows.end == chunk_.end &&
              rows.size() <= MIRAGE_V41_PREFILL_SPAN_ROWS && counts.size() == local_experts_ &&
              ids.size() == rows.size() * 6,
          "span route rows differ");
    intervals_[0] = {0, static_cast<std::int32_t>(rows.size())};
    rt(mirage_v41_prefill_ffn_route_async(ffn_, &ffn_weights_[layer], array(layout_.ffn_input, 0), intervals_.data(),
                                          1, stream_),
       "V6 route_async failed");
    int ready = 0;
    for (;;) {
      rt(mirage_v41_prefill_ffn_route_poll(ffn_, counts.data(), ids.data(), &ready), "V6 route_poll failed");
      if (ready) return;
      std::this_thread::yield();
    }
  }

  // Verify spans: V5's per-layer journal (armed here, written by the span's
  // attention calls) and the span's Engram token-cache entries.
  void begin_verify(std::uint64_t position, std::size_t rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(rows >= 1 && rows <= max_span_rows && position + rows <= config_.max_positions, "verify span differs");
    verify_armed_ = true;
    verify_position_ = position;
    verify_rows_ = rows;
    if (token_cache_ != nullptr)
      cu(cuMemcpyDtoDAsync(token_cache_save_, reinterpret_cast<CUdeviceptr>(token_cache_ + position),
                           rows * sizeof(std::int64_t), stream_),
         "token-cache save failed");
  }
  void rollback_verify(std::size_t accepted) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(journaling_ && accepted >= 1 && accepted <= verify_rows_, "rollback without a journaled verify span");
    for (std::uint32_t layer = 0; layer < layer_count; ++layer)
      rt(mirage_v41_prefill_journal_restore(&verify_args_[layer], static_cast<int>(accepted), stream_),
         "V5 journal restore failed");
    if (token_cache_ != nullptr && accepted < verify_rows_)
      cu(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(token_cache_ + verify_position_ + accepted),
                           token_cache_save_ + accepted * sizeof(std::int64_t),
                           (verify_rows_ - accepted) * sizeof(std::int64_t), stream_),
         "token-cache restore failed");
    journaling_ = false;
  }

  // The span's end-of-layer point: the layer's Expert blocks are free for
  // their set's release once the event passed.
  void fence(std::uint32_t layer) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(layer < layer_count, "fence layer differs");
    cu(cuEventRecord(fences_[layer], stream_), "fence record failed");
  }
  void wait_fence(std::uint32_t layer) override {
    check(layer < layer_count, "fence layer differs");
    cu(cuEventSynchronize(fences_[layer]), "fence wait failed (the layer's device work failed)");
  }

  // ---- M10: the span's FFN through the serve's prepared TP4 Windows ----
  // route_device: the decode Router (V6's router_rows: the same gemvx twin and
  // top-6 kernel as route_span) into device [w][6] ids / weights, no
  // publication, no host wait; window: the w-row device-routed Expert launch
  // of the layer's Window (the decode's kernels: union of the rows' blocks
  // read once, two gathers) into partial FP32 [w][5120] + shared BF16
  // [w][5120]; finish_window: V6's finish over those rows (bf16(partial +
  // shared), hc_post). The span's status word is zeroed at its first layer
  // and read by end_span after the driver's synchronize.
  [[nodiscard]] bool window_layer(std::uint32_t layer) const override {
    return span_windows_ != nullptr && layer < layer_count && span_nodes_[layer] != nullptr;
  }
  void route_device(std::uint32_t layer, RowInterval rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(window_layer(layer) && rows.begin == chunk_.begin && rows.end == chunk_.end &&
              rows.size() <= max_span_rows,
          "span Window route rows differ");
    if (!span_status_armed_) {
      cu(cuMemsetD8Async(span_scratch_ + span_status_at_, 0, sizeof(std::uint32_t), stream_),
         "span Window status clear failed");
      span_status_armed_ = true;
    }
    const auto& f = ffn_weights_[layer];
    const auto router = span_router_rows() ? mirage_v41_span_router_rows : mirage_v41_prefill_router_rows;
    rt(router(array(layout_.ffn_input, 0), f.router_weight, f.router_bias, static_cast<int>(rows.size()),
              span_ptr<float>(span_logits_at_), span_ptr<std::int32_t>(span_ids_at_),
              span_ptr<float>(span_weights_at_), stream_),
       "span Router failed");
    span_timing_.mark(SpanTiming::route);
  }
  void window(std::uint32_t layer, RowInterval rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(window_layer(layer) && rows.begin == chunk_.begin && rows.end == chunk_.end &&
              rows.size() <= max_span_rows && span_status_armed_,
          "span Window rows differ");
    const void* inputs[3] = {array(layout_.ffn_input, 0), span_ptr<const void>(span_ids_at_),
                             span_ptr<const void>(span_weights_at_)};
    void* outputs[2] = {span_ptr<void>(span_partial_at_), span_ptr<void>(span_shared_at_)};
    mirage::ResidentLaunchV1 launch{};
    launch.descriptor = span_nodes_[layer];
    launch.inputs = inputs;
    launch.outputs = outputs;
    launch.mutable_state = nullptr;
    launch.resident_operands = span_operands_[layer].data();
    launch.workspace = span_ptr<void>(span_workspace_at_);
    launch.tokens = rows.size();
    launch.session_id = 0;
    launch.position = rows.begin;
    launch.stream = stream_;
    launch.device_position = nullptr;
    span_windows_->launch(layer, launch, span_ptr<void>(span_status_at_));
    span_timing_.mark(SpanTiming::expert);
  }
  void finish_window(std::uint32_t layer, RowInterval rows) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(window_layer(layer) && rows.begin == chunk_.begin && rows.end == chunk_.end &&
              rows.size() <= max_span_rows,
          "span Window finish rows differ");
    const MirageV41PrefillHc hc{array(layout_.hc, 0), static_cast<const float*>(array(layout_.ffn_post, 0)),
                                static_cast<const float*>(array(layout_.ffn_comb, 0)), array(layout_.hc, 0)};
    rt(mirage_v41_prefill_ffn_finish_rows(span_ptr<const float>(span_partial_at_), span_ptr<const void>(span_shared_at_),
                                          static_cast<int>(rows.size()), &hc, stream_),
       "span Window finish failed");
    span_timing_.mark(SpanTiming::finish);
  }
  void end_span() override {
    join_deferred();  // P1a: a deferred attention tail completes first
    if (!span_status_armed_) return;  // no Window layer ran in this span
    span_status_armed_ = false;
    std::uint32_t observed{};
    // After the driver's synchronize of the span's stream.
    cu(cuMemcpyDtoH(&observed, span_scratch_ + span_status_at_, sizeof(observed)), "span Window status read failed");
    check((observed & 1U) == 0, "span Window saw an invalid device route");
    check(observed == 0, "span Window produced a nonfinite routed partial");
  }

  // V3 (§8.1 (B)/(C)): final_rows + the w-row LM head + the one all-gather with
  // the world ranks' valid rows. Until V3's span-head stage is linked, spans fail
  // closed here (after their layers; the driver unwinds the sets).
  SpanHead span_head(RowInterval rows, std::size_t valid_rows, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(span_head_ != nullptr && rows.begin >= chunk_.begin && rows.end <= chunk_.end && rows.end > rows.begin,
          "span head rows differ");
    const auto row = rows.begin - chunk_.begin;
    const auto result = span_head_->run(array(layout_.hc, row), static_cast<const float*>(array(layout_.pre, row)),
                                        static_cast<std::size_t>(rows.end - rows.begin), valid_rows, collective,
                                        joint_head_);
    span_timing_.mark(SpanTiming::head);
    return {result.logits, result.usable_rows, SpanHeadStage::vocab * sizeof(float)};
  }

  // M6: the DSpark target export (prefill_driver.hpp MainHiddenView). The
  // driver names chunk rows whose hc holds layer `layer`'s attention input;
  // the decode Plan's main_hidden node runs the same kernel on its own buffers.
  void export_main_hidden(std::uint32_t layer, RowInterval rows, std::size_t export_row,
                          std::size_t third) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    check(main_hidden_ != 0 && third < 3 && layer == main_hidden_layers[third] && rows.begin >= chunk_.begin &&
              rows.end <= chunk_.end && rows.begin < rows.end && export_row + rows.size() <= main_hidden_rows,
          "main_hidden export rows differ");
    rt(mirage_v41_main_hidden_mean(array(layout_.hc, rows.begin - chunk_.begin),
                                   static_cast<long long>(layout_.hc.row_bytes), static_cast<int>(rows.size()),
                                   reinterpret_cast<std::byte*>(main_hidden_) + export_row * main_hidden_row_bytes,
                                   static_cast<long long>(main_hidden_row_bytes), static_cast<int>(third), stream_),
       "main_hidden export failed");
  }
  [[nodiscard]] MainHiddenView main_hidden() const override {
    if (main_hidden_ == 0) return {};
    return {reinterpret_cast<const void*>(main_hidden_), main_hidden_rows, 0, main_hidden_row_bytes};
  }

  // Prefill lookahead (speculative only): layer + 1's Router over this layer's
  // FFN input and rows (V6 predict: its own stream, one host wait on its Router
  // work; valid between route() and partial(); never touches the layer's state).
  bool predict(std::uint32_t layer, std::span<const RowInterval> rows, std::span<std::uint32_t> counts) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    if (layer + 1 >= layer_count) return false;
    check(rows.size() <= intervals_.size() && counts.size() == local_experts_, "predicted rows differ");
    for (std::size_t index = 0; index < rows.size(); ++index) {
      check(rows[index].begin >= chunk_.begin && rows[index].end <= chunk_.end, "predicted rows outside the chunk");
      intervals_[index] = {static_cast<std::int32_t>(rows[index].begin - chunk_.begin),
                           static_cast<std::int32_t>(rows[index].end - chunk_.begin)};
    }
    rt(mirage_v41_prefill_ffn_predict(ffn_, &ffn_weights_[layer + 1], array(layout_.ffn_input, 0), intervals_.data(),
                                      static_cast<int>(rows.size()), counts.data()),
       "V6 predict failed");
    return true;
  }

  // Any order (V6 arrival-order ABI); y stays in ascending Expert id.
  void expert(std::uint32_t, std::uint32_t expert, const void* weights) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    rt(mirage_v41_prefill_ffn_expert(ffn_, expert, weights, stream_), "V6 Expert failed");
  }
  void launch(std::uint32_t) override { rt(mirage_v41_prefill_ffn_launch(ffn_, stream_), "V6 launch failed"); }

  void combine(std::uint32_t, std::span<const RowInterval>, CollectivePort& collective) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    float* y{};
    std::size_t count{};
    rt(mirage_v41_prefill_ffn_partial(ffn_, &y, &count, stream_), "V6 partial failed");
    // EP: the owners' partials (rank-ordered sum); the column split gathered y in partial().
    if (!config_.colsplit) collective.all_reduce_fp32(y, count);
    const MirageV41PrefillHc hc{array(layout_.hc, 0), static_cast<const float*>(array(layout_.ffn_post, 0)),
                                static_cast<const float*>(array(layout_.ffn_comb, 0)), array(layout_.hc, 0)};
    rt(mirage_v41_prefill_ffn_finish(ffn_, &hc, nullptr, stream_), "V6 finish failed");
  }

  void synchronize() override {
    join_deferred();  // P1a: the tail's stream is part of the prefill stream's work
    cu(cuStreamSynchronize(stream_), "prefill stream failed");
  }
  [[nodiscard]] std::uint64_t position() const override { return session_.snapshot().position; }
  void set_position(std::uint64_t position) override {
    synchronize();
    session_.set_position(position);
  }
  // The last prompt token as an ordinary decode step of the rank-local Plan
  // (its collectives run through the Plugin's hooks, in the same order on both
  // ranks); the logits are output(1), fp32 [129280] after the all-gather.
  LogitsView decode(std::int64_t token, CollectivePort&) override {
    join_deferred();  // P1a: a deferred attention tail completes first
    synchronize();
    step(token);
    const auto logits = session_.output(1);
    check(logits.device != nullptr && logits.bytes >= vocab * sizeof(float), "logits port differs");
    return {logits.device, vocab};
  }

  // One decode step at the session position (the harness's session_step).
  void step(std::int64_t token) {
    const auto port = session_.input(0);
    check(port.device != nullptr && port.bytes >= sizeof(token), "token port differs");
    cu(cuCtxSynchronize(), "previous step failed");
    cu(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(port.device), &token, sizeof(token)), "token upload failed");
    cu(cuCtxSynchronize(), "token upload failed");
    session_.run(1);
    cu(cuCtxSynchronize(), "decode step failed");
  }

 private:
  [[nodiscard]] std::size_t local_vocab() const noexcept { return vocab / world_; }
  [[nodiscard]] void* array_base(std::uint64_t offset) const {
    return reinterpret_cast<std::byte*>(workspace_) + offset;
  }
  [[nodiscard]] void* array(const ChunkArray& item, std::uint64_t row) const {
    return reinterpret_cast<std::byte*>(workspace_) + item.offset + row * item.row_bytes;
  }
  template <typename T>
  [[nodiscard]] T* span_ptr(std::uint64_t offset) const {
    return reinterpret_cast<T*>(reinterpret_cast<std::byte*>(span_scratch_) + offset);
  }

  // M10: the serve's span node of every target layer this rank runs, and its
  // six shared-Expert operand pointers from the node's Resident view ids (the
  // same views bind_layers read; the Plugin validated their shapes).
  void bind_span_windows(const Views& views) {
    const auto cap = max_span_rows;
    std::size_t layers = 0;
    for (std::uint32_t layer = config_.layer_begin; layer < config_.execution_layer_end(); ++layer) {
      const auto* node = span_windows_->span_node(layer);
      if (node == nullptr) continue;
      check(node->input_count == 3 && node->inputs != nullptr && node->output_count == 2 &&
                node->resident_operand_count == 6 && node->resident_operands != nullptr &&
                node->inputs[0].rank == 2 && node->inputs[0].shape[0] == static_cast<std::int64_t>(cap) &&
                node->inputs[0].shape[1] == static_cast<std::int64_t>(hidden) &&
                node->inputs[0].bytes == cap * hidden * 2 && node->inputs[1].bytes == cap * 6 * sizeof(std::int32_t) &&
                node->inputs[2].bytes == cap * 6 * sizeof(float) && node->outputs[0].bytes == cap * hidden * sizeof(float) &&
                node->outputs[1].bytes == cap * hidden * 2 &&
                node->workspace_bytes == cap * native::mxfp4_colsplit4_workspace_bytes_per_token &&
                node->workspace_alignment == 256,
            "span Window node of layer " + std::to_string(layer) + " differs");
      for (std::size_t i = 0; i < 6; ++i) {
        const auto& operand = node->resident_operands[i];
        check(operand.view_id != nullptr, "span Window operand without a view id");
        const auto view = views.resident_view(operand.view_id);
        check(view.device != nullptr && view.bytes == operand.bytes,
              std::string("span Window operand ") + operand.view_id + " differs from its Resident view");
        span_operands_[layer][i] = view.device;
      }
      span_nodes_[layer] = node;
      ++layers;
    }
    check(layers != 0, "the span Windows offer no layer");
  }

  void bind_layers(const Views& views, native::V41AttentionProfile attention_profile) {
    const AttentionSlice slice(world_);
    const auto rope = views.resident_view("resident.rope.compressed");
    check(rope.bytes >= config_.max_positions * 32 * 2 * sizeof(float), "resident.rope.compressed is too short");
    for (std::uint32_t layer = config_.layer_begin; layer < config_.execution_layer_end(); ++layer) {
      auto& a = attention_[layer];
      a = MirageV41PrefillAttentionV1{};
      a.attention_profile = attention_profile;
      a.layer = static_cast<int>(layer);
      a.rank = static_cast<int>(rank_);  // S5: scores the full rows p with (p / 2048) % world == rank
      a.world = static_cast<int>(world_);
      a.hc_attn_fn = static_cast<const float*>(views.layer(layer, "hc_attn_fn", 24 * 20480 * 4));
      a.hc_attn_scale = static_cast<const float*>(views.layer(layer, "hc_attn_scale", 3 * 4));
      a.hc_attn_base = static_cast<const float*>(views.layer(layer, "hc_attn_base", 24 * 4));
      a.attn_norm = views.layer(layer, "attn_norm.weight", hidden * 2);
      a.wq_a = views.layer(layer, "attn.wq_a.weight", 1280 * hidden);
      a.wq_a_scale = views.layer(layer, "attn.wq_a.scale", 40 * 160);
      a.q_norm = views.layer(layer, "attn.q_norm.weight", 1280 * 2);
      a.wkv = views.layer(layer, "attn.wkv.weight", 512 * hidden);
      a.wkv_scale = views.layer(layer, "attn.wkv.scale", 16 * 160);
      a.kv_norm = views.layer(layer, "attn.kv_norm.weight", 512 * 2);
      a.rope = ratio_of(layer) > 0 ? static_cast<const float*>(rope.device) : nullptr;
      if (kv_source(layer)) {
        const bool pooled = ratio_of(layer) == 2;
        a.compressor_wkv = views.layer(layer, "attn.compressor.wkv.weight", 512 * hidden * (pooled ? 4 : 2));
        a.compressor_wgate = pooled ? views.layer(layer, "attn.compressor.wgate.weight", 512 * hidden * 4) : nullptr;
        a.compressor_norm = views.layer(layer, "attn.compressor.norm.weight", 512 * 2);
        a.index_wk = views.layer(layer, "attn.indexer.wk.weight", 128 * 512 * 2);
        a.index_k_norm = views.layer(layer, "attn.indexer.k_norm.weight", 128 * 2);
      }
      a.hc_ffn_fn = static_cast<const float*>(views.layer(layer, "hc_ffn_fn", 24 * 20480 * 4));
      a.hc_ffn_scale = static_cast<const float*>(views.layer(layer, "hc_ffn_scale", 3 * 4));
      a.hc_ffn_base = static_cast<const float*>(views.layer(layer, "hc_ffn_base", 24 * 4));
      a.ffn_norm = views.layer(layer, "ffn_norm.weight", hidden * 2);
      a.wq_b = views.local(layer, "attn.wq_b.weight", slice.wq_b_bytes());
      a.wq_b_scale = views.local(layer, "attn.wq_b.scale", slice.wq_b_scale_bytes());
      a.attn_sink = static_cast<const float*>(views.local(layer, "attn.attn_sink", slice.sink_bytes()));
      a.wo_a = views.local(layer, "attn.wo_a.weight", slice.wo_a_bytes());  // E4M3 (S5 storage)
      a.wo_a_scale = views.local(layer, "attn.wo_a.scale", slice.wo_a_scale_bytes());
      a.wo_b = views.local(layer, "attn.wo_b.weight", slice.wo_b_bytes());
      a.wo_b_scale = views.local(layer, "attn.wo_b.scale", slice.wo_b_scale_bytes());
      if (index_source(layer)) {
        // S5 (Plan v2d): every rank holds the whole Indexer query projection,
        // all 32 index heads in the official order, so either rank scores a
        // row completely (fused scorer) and only the lists cross the link.
        a.index_wq_b = views.layer(layer, "attn.indexer.wq_b.weight", 4096 * 1280);
        a.index_wq_b_scale = views.layer(layer, "attn.indexer.wq_b.scale", 128 * 40);
        a.weights_proj = views.layer(layer, "attn.indexer.weights_proj.weight", 32 * hidden * 2);
      }
      // Session state: this layer's ring; its KV source's compressed KV and
      // index keys (own at 2/8/14/20: R-own); ratio-2 tails of 2/8/14.
      const auto prefix = "state.layer." + std::to_string(layer) + ".";
      const auto& window = views.required_state(prefix + "window_kv");
      check(window.bytes == 128 * 512 * 2, prefix + "window_kv differs");
      a.window = window.device;
      if (ratio_of(layer) > 0) {
        const auto source = "state.layer." + std::to_string(kv_source_of(layer)) + ".";
        const auto& kv = views.required_state(source + "compressed_kv");
        const auto& keys = views.required_state(source + "index_k");
        const auto rows = kv.bytes / (512 * 2);
        check(rows * 512 * 2 == kv.bytes && keys.bytes == rows * 128 * 2 &&
                  rows * static_cast<std::uint64_t>(ratio_of(layer)) >= config_.max_positions,
              source + "compressed_kv / index_k differ");
        a.kv_cache = kv.device;
        a.index_cache = keys.device;
        a.capacity = static_cast<int>(rows);
        if (kv_source(layer) && ratio_of(layer) == 2) {
          const auto& kv_tail = views.required_state(prefix + "compressor_kv_tail");
          const auto& score_tail = views.required_state(prefix + "compressor_score_tail");
          check(kv_tail.bytes == 2 * 512 * 4 && score_tail.bytes == 2 * 512 * 4, prefix + "compressor tails differ");
          a.kv_tail = static_cast<float*>(kv_tail.device);
          a.score_tail = static_cast<float*>(score_tail.device);
        }
      }
      auto& f = ffn_weights_[layer];
      f.router_weight = views.layer(layer, "ffn.gate.weight", 384 * hidden * 2);
      f.router_bias = static_cast<const float*>(views.layer(layer, "ffn.gate.bias", 384 * 4));
      f.shared_w1 = views.layer(layer, "ffn.shared_experts.w1.weight", 2304 * hidden);
      f.shared_w1_scale = views.layer(layer, "ffn.shared_experts.w1.scale", 72 * 160);
      f.shared_w3 = views.layer(layer, "ffn.shared_experts.w3.weight", 2304 * hidden);
      f.shared_w3_scale = views.layer(layer, "ffn.shared_experts.w3.scale", 72 * 160);
      f.shared_w2 = views.layer(layer, "ffn.shared_experts.w2.weight", hidden * 2304);
      f.shared_w2_scale = views.layer(layer, "ffn.shared_experts.w2.scale", 160 * 72);
    }
    for (std::size_t table = 0; config_.boundary_role!=BoundaryRole::consumer && table < 2; ++table) {
      const std::uint32_t layer = table == 0 ? 1 : 14;
      auto& e = engram_[table];
      e = MirageV41PrefillEngramV1{};
      e.wkv = views.layer(layer, "engram.wkv.weight", 25600ULL * 6144);
      e.wkv_scale = views.layer(layer, "engram.wkv.scale", 800 * 192);
      e.q_weight = views.layer(layer, "engram.q_weight", 4 * hidden * 2);
      e.k_weight = views.layer(layer, "engram.k_weight", 4 * hidden * 2);
    }
    indexer_ = MirageV41IndexerOps{mirage_v41_indexer_scores,           mirage_v41_indexer_scores_candidates,
                                   mirage_v41_candidate_scratch_bytes,  mirage_v41_candidate_blocks,
                                   mirage_v41_index_topk_scratch_bytes, mirage_v41_index_topk};
  }

  // Everything request paths use, sized for the configuration's caps.
  void allocate() {
    const auto align = [](std::uint64_t value) { return (value + 255) / 256 * 256; };
    CUdeviceptr base{};
    cu(cuMemAlloc(&base, layout_.bytes), "prefill workspace allocation failed");
    workspace_ = base;
    cu(cuMemsetD8(base, 0, layout_.bytes), "prefill workspace initialization failed");
    if(config_.boundary_role!=BoundaryRole::consumer) {
    const auto rows = config_.super_chunk_rows;
    cu(cuMemAlloc(&tokens_device_, rows * sizeof(std::int64_t)), "token buffer allocation failed");
    void* host{};
    cu(cuMemHostAlloc(&host, rows * sizeof(std::int64_t), 0), "pinned token staging failed");
    pinned_tokens_ = static_cast<std::int64_t*>(host);
    cu(cuMemHostAlloc(&host, rows * sizeof(std::int64_t), 0), "pinned token-cache staging failed");
    pinned_cache_ = static_cast<std::int64_t*>(host);
    tokens32_.resize(rows);
    // Engram per span in the phase region (dead once the span's attention
    // starts): BF16 table rows, raw device staging, then V9's gate workspace.
    const auto span = config_.sub_chunk_rows;
    engram_rows_at_ = 0;
    engram_staging_at_ = align(span * engram_elements * 2);
    engram_workspace_at_ = align(engram_staging_at_ + span * engram_raw_bytes);
    engram_workspace_bytes_ = mirage_v41_prefill_engram_workspace(static_cast<int>(span));
    check(engram_workspace_bytes_ != 0 && engram_workspace_at_ + engram_workspace_bytes_ <= layout_.phase_bytes,
          "Engram buffers exceed the phase region");
    }
    // M6: the target export of the last main_hidden_rows rows (3.9 MB, outside
    // the Package's prefill_workspace term; M5 books it), wherever a target
    // layer runs on this stage.
    if (config_.execution_layer_end() > main_hidden_layers[0] && config_.layer_begin <= main_hidden_layers[2]) {
      cu(cuMemAlloc(&main_hidden_, main_hidden_rows * main_hidden_row_bytes), "main_hidden export allocation failed");
      cu(cuMemsetD8(main_hidden_, 0, main_hidden_rows * main_hidden_row_bytes),
         "main_hidden export initialization failed");
    }
    if(config_.boundary_role!=BoundaryRole::full_model) return;
    // Verify spans: V5's journals of <= max_span_rows rows (one per layer) and
    // the token-cache entries of the span (outside the Rule-H prefill term:
    // ~KB per layer).
    std::uint64_t journal_total = 0;
    for (std::uint32_t layer = config_.layer_begin; layer < config_.execution_layer_end(); ++layer) {
      journal_bytes_[layer] = mirage_v41_prefill_journal_bytes(static_cast<int>(layer), static_cast<int>(max_span_rows));
      check(journal_bytes_[layer] != 0, "V5 journal size differs");
      journal_at_[layer] = journal_total;
      journal_total = align(journal_total + journal_bytes_[layer]);
    }
    const auto save_at = journal_total;
    cu(cuMemAlloc(&journal_, save_at + max_span_rows * sizeof(std::int64_t)), "verify journal allocation failed");
    token_cache_save_ = journal_ + save_at;
    // J1: one more journal set per joint verify bank beyond the first (bank 0
    // uses journal_; a joint span never overlaps a single verify span). The
    // token-cache save above holds the joint span's <= max_span_rows rows.
    joint_verify_args_.resize(joint_verify_banks_);
    for (std::size_t bank = 1; bank < joint_verify_banks_; ++bank) {
      CUdeviceptr set{};
      cu(cuMemAlloc(&set, save_at), "joint verify journal allocation failed");
      joint_journals_.push_back(set);
    }
    if (joint_verify_banks_ != 0)
      std::cerr << "v41_joint_verify_memory rank=" << rank_ << " banks=" << joint_verify_banks_
                << " journal_set_bytes=" << save_at << " extra_device_bytes=" << save_at * joint_journals_.size()
                << std::endl;
    // M10: the span Window path's device scratch (Router logits, ids and
    // weights, the Window's two outputs, its status word, the node's
    // workspace): ~1.0 MB, outside the Package's prefill_workspace term like
    // the journal above.
    if (span_windows_ != nullptr) {
      const auto rows = max_span_rows;
      span_logits_at_ = 0;
      span_ids_at_ = align(span_logits_at_ + rows * 384 * sizeof(float));
      span_weights_at_ = align(span_ids_at_ + rows * 6 * sizeof(std::int32_t));
      span_partial_at_ = align(span_weights_at_ + rows * 6 * sizeof(float));
      span_shared_at_ = align(span_partial_at_ + rows * hidden * sizeof(float));
      span_status_at_ = align(span_shared_at_ + rows * hidden * 2);
      span_workspace_at_ = align(span_status_at_ + 256);
      const auto total = span_workspace_at_ + rows * native::mxfp4_colsplit4_workspace_bytes_per_token;
      cu(cuMemAlloc(&span_scratch_, total), "span Window scratch allocation failed");
      cu(cuMemsetD8(span_scratch_, 0, total), "span Window scratch initialization failed");
    }
  }

  // P1a: the tail stream, its events and buffer, and the collectives' order,
  // when serving_config / the gate set PrefillConfig::deferred_tail (world 4,
  // full model, MIRAGE_V41_PREFILL_SUBCHUNKS >= 2). Fail closed at start when
  // V5's span workspace or tail buffer outgrow the layout (Rule H: everything
  // inside the prefill workspace, nothing allocated later).
  void setup_deferred_tails() {
    if (!config_.deferred_tail) return;
    check(world_ == 4 && config_.boundary_role == BoundaryRole::full_model && layout_.defer_bytes != 0,
          "deferred tails need a world-4 full-model prefill");
    const auto rows = static_cast<int>(config_.sub_chunk_rows);
    check(mirage_v41_prefill_attention_defer_bytes(rows) != 0 &&
              mirage_v41_prefill_attention_defer_bytes(rows) <= layout_.defer_bytes,
          "V5's deferred tail buffer exceeds the layout's");
    for (std::uint32_t layer = config_.layer_begin; layer < config_.execution_layer_end(); ++layer)
      check(mirage_v41_prefill_attention_workspace(static_cast<int>(layer), rows) <= layout_.attention_scratch_bytes,
            "V5 span workspace exceeds the attention scratch (deferred tails) at layer " + std::to_string(layer));
    cu(cuStreamCreate(&defer_stream_, CU_STREAM_NON_BLOCKING), "deferred tail stream creation failed");
    cu(cuEventCreate(&defer_ready_, CU_EVENT_DISABLE_TIMING), "deferred tail event creation failed");
    cu(cuEventCreate(&defer_done_, CU_EVENT_DISABLE_TIMING), "deferred tail event creation failed");
    defer_.stream = defer_stream_;
    defer_.ready = defer_ready_;
    defer_.done = defer_done_;
    defer_.buffer = reinterpret_cast<void*>(workspace_ + layout_.defer);
    defer_.bytes = layout_.defer_bytes;
    order_ = std::make_shared<CollectiveOrder>();
    if (ffn_collective_) ffn_collective_->set_order(order_);
    std::cerr << "v41_prefill_subchunks rank=" << rank_ << " span_rows=" << config_.sub_chunk_rows
              << " deferred_tail=1 defer_bytes=" << layout_.defer_bytes
              << " attention_scratch_bytes=" << layout_.attention_scratch_bytes
              << " prefill_workspace=" << layout_.bytes << std::endl;
  }

  void create_modules(const PrefillGateInputs& inputs) {
    const char* reason = nullptr;
    attention_module_ = mirage_v41_prefill_create(&reason);
    check(attention_module_ != nullptr, std::string("V5 create failed: ") + (reason ? reason : "?"));
    for (std::uint32_t layer = config_.layer_begin; layer < config_.execution_layer_end(); ++layer) {
      check(mirage_v41_prefill_attention_workspace(static_cast<int>(layer), static_cast<int>(config_.sub_chunk_rows)) <=
                layout_.phase_bytes,
            "V5 span workspace exceeds the phase region at layer " + std::to_string(layer));
      // Verify spans (<= max_span_rows rows) carve extra scratch for the few-row
      // kernels (the sparse twin's scores): fail at start, not at the first verify.
      for (std::size_t rows = 1; rows <= max_span_rows; ++rows)
        check(mirage_v41_prefill_attention_workspace(static_cast<int>(layer), static_cast<int>(rows)) <=
                  layout_.phase_bytes,
              "V5 verify-span workspace exceeds the phase region at layer " + std::to_string(layer));
      // J2: a banks call of up to joint_verify_banks_ banks and max_span_rows
      // rows (the bound covers every split and grows with both).
      if (joint_attention_banks_)
        for (std::size_t banks = 2; banks <= joint_verify_banks_; ++banks) {
          const auto bytes = mirage_v41_prefill_attention_banks_workspace(
              static_cast<int>(layer), static_cast<int>(max_span_rows), static_cast<int>(banks));
          check(bytes != 0 && bytes <= layout_.phase_bytes,
                "J2 joint attention workspace exceeds the phase region at layer " + std::to_string(layer));
        }
    }
    const auto ffn_bytes =
        config_.colsplit
            ? mirage_v41_prefill_ffn_workspace_bytes_colsplit(static_cast<int>(world_), colsplit_block_bytes(world_),
                                                              static_cast<int>(config_.super_chunk_rows), wave_pairs)
            : mirage_v41_prefill_ffn_workspace_bytes_for(config_.expert_backend,
                                                         static_cast<int>(config_.super_chunk_rows), wave_pairs);
    check(ffn_bytes != 0 && ffn_bytes <= layout_.phase_bytes, "V6 FFN workspace exceeds the phase region");
    if (config_.colsplit) {
      // The FFN's own TP-N gathers, bound to the prefill stream as the driver's.
      check(config_.expert_backend == (world_ == 2 ? native::V41ExpertBackend::nvfp4_v1
                                                   : native::V41ExpertBackend::mxfp4_v1),
            "the column split's Expert backend differs from its world");
      ffn_collective_ = std::make_unique<HookCollective>(inputs.collectives, rank_, stream_, true);
      MirageV41PrefillColsplit split{};
      split.rank = static_cast<int>(rank_);
      split.opaque = static_cast<CollectivePort*>(ffn_collective_.get());
      split.all_gather = ffn_gather;
      split.side_gather = inputs.collectives.side_gather_fp32 != nullptr ? ffn_side_gather : nullptr;
      split.world = static_cast<int>(world_);
      split.block_bytes = colsplit_block_bytes(world_);
      rt(mirage_v41_prefill_ffn_create_colsplit(static_cast<int>(config_.super_chunk_rows), wave_pairs, 0, &split,
                                                array_base(layout_.phase), layout_.phase_bytes, &ffn_),
         "V6 create failed");
      // P1 (world 4): the shared Expert's column split and the BF16 branch
      // gather (same bits; MIRAGE_V41_PREFILL_BRANCH_GATHER=0: the replicated
      // shared Expert and the FP32 y gather).
      if (world_ == 4) {
        const char* text = std::getenv("MIRAGE_V41_PREFILL_BRANCH_GATHER");
        const std::string_view value = text ? text : "";
        check(value.empty() || value == "0" || value == "1", "MIRAGE_V41_PREFILL_BRANCH_GATHER must be 0 or 1");
        rt(mirage_v41_prefill_ffn_branch_gather(ffn_, value != "0" ? 1 : 0), "V6 branch gather failed");
        // P1: E4M3 wave parts (same h bytes; MIRAGE_V41_PREFILL_PARTS_FP8=0:
        // the BF16 parts quantized after the gather).
        const char* parts_text = std::getenv("MIRAGE_V41_PREFILL_PARTS_FP8");
        const std::string_view parts = parts_text ? parts_text : "";
        check(parts.empty() || parts == "0" || parts == "1", "MIRAGE_V41_PREFILL_PARTS_FP8 must be 0 or 1");
        rt(mirage_v41_prefill_ffn_parts_fp8(ffn_, parts != "0" ? 1 : 0), "V6 E4M3 parts failed");
      }
    } else {
      rt(mirage_v41_prefill_ffn_create_for(
             config_.expert_backend, static_cast<int>(config_.super_chunk_rows), wave_pairs, 0,
             static_cast<int>(rank_), array_base(layout_.phase), layout_.phase_bytes, &ffn_),
         "V6 create failed");
    }
    local_experts_ = config_.local_experts();
    check(mirage_v41_prefill_ffn_owned(ffn_) == static_cast<int>(local_experts_),
          "V6 local Experts differ from the prefill configuration");
    for (auto& event : fences_) cu(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING), "fence event creation failed");
    if(config_.boundary_role==BoundaryRole::consumer) return;
    cu(cuEventCreate(&engram_staged_, CU_EVENT_DISABLE_TIMING), "Engram staging event creation failed");
    engram_module_ = mirage_v41_prefill_engram_create(&reason);
    check(engram_module_ != nullptr, std::string("V9 Engram create failed: ") + (reason ? reason : "?"));
    if (rank_ != 0) return;
    // Rank 0 reads the rows of both tables (P1) through the one Engram row
    // service of the process (v41_serve opens it at activation, with the NVMe
    // pressure hook): prefill and decode share its row cache (the Rule-H
    // engram_row_cache term) and its token sequence.
    check(inputs.activation != nullptr && inputs.activation->engram_rows != nullptr,
          "rank 0 needs the activation's Engram row service");
    service_ = inputs.activation->engram_rows;
    void* host{};
    cu(cuMemHostAlloc(&host, config_.sub_chunk_rows * engram_raw_bytes, 0), "pinned Engram staging failed");
    pinned_engram_ = static_cast<std::byte*>(host);
  }

  model::ModelSession& session_;
  std::span<const PrefillStateBinding> joint_bindings_;
  std::uint32_t rank_;
  std::uint32_t world_;  // TP world (PrefillConfig::world = the collective hooks' world)
  CUstream stream_;
  PrefillConfig config_;
  ChunkLayout layout_;
  int wo_gather_rows_{};
  // P1a deferred tails (PrefillConfig::deferred_tail): the tail stream, its
  // events and buffer (ChunkLayout::defer), whether a tail is in flight, the
  // collectives' cross-stream order (shared with ffn_collective_ and the
  // driver's collective), and a count for the start-up / run log.
  CUstream defer_stream_{};
  CUevent defer_ready_{}, defer_done_{};
  MirageV41AttentionDefer defer_{};
  bool defer_pending_{};
  std::uint64_t deferred_tails_{};
  std::shared_ptr<CollectiveOrder> order_;
  std::unique_ptr<IndexerDump> indexer_dump_;  // P1b (MIRAGE_V41_INDEXER_DUMP; null: off)
  RowInterval chunk_{};
  CUdeviceptr workspace_{}, tokens_device_{};
  std::int64_t* pinned_tokens_{};
  std::int64_t* pinned_cache_{};
  std::byte* pinned_engram_{};
  std::vector<std::int32_t> tokens32_, token_map_;
  std::int64_t* token_cache_{};
  const void* embed_table_{};
  std::array<MirageV41PrefillAttentionV1, layer_count> attention_{};
  std::array<MirageV41PrefillFfnWeights, layer_count> ffn_weights_{};
  std::array<MirageV41PrefillEngramV1, 2> engram_{};
  std::array<MirageV41RowInterval, MIRAGE_V41_PREFILL_MAX_INTERVALS> intervals_{};
  MirageV41IndexerOps indexer_{};
  // World 4: the fused four-rank scorers (8 index heads per rank).
  MirageV41IndexerWorldOps indexer_world_{mirage_v41_indexer_scores_world,
                                          mirage_v41_indexer_scores_candidates_world};
  MirageV41Prefill* attention_module_{};
  std::unique_ptr<SpanHeadStage> span_head_;
  MirageV41PrefillFfn* ffn_{};
  std::unique_ptr<HookCollective> ffn_collective_;  // column split: the FFN's gathers
  std::size_t local_experts_{};                     // counts arrays: experts / world (EP) or 384
  MirageV41PrefillEngram* engram_module_{};
  std::shared_ptr<native::EngramRowService> service_;
  SpanTiming span_timing_;
  std::uint64_t engram_rows_at_{}, engram_staging_at_{}, engram_workspace_at_{}, engram_workspace_bytes_{};
  // V4b: the last Engram warm-up (engram_warm) and whether a span may ride on
  // it (engram_prefetch); counters printed every 256 spans / prefills.
  struct Warm final {
    bool valid{};
    std::uint64_t position{};
    std::size_t look_back{};
    std::array<std::int64_t, 3> context{};
    std::vector<std::int64_t> tokens;
    std::uint64_t warms{}, hits{}, submits{};
    void report() const {
      if (warms == 0 || (hits + submits) % 256 != 0) return;
      std::fprintf(stderr, "[v41-engram-warm] warms=%llu span_hits=%llu span_submits=%llu\n",
                   static_cast<unsigned long long>(warms), static_cast<unsigned long long>(hits),
                   static_cast<unsigned long long>(submits));
    }
  } warm_;
  // Small-span mode.
  std::array<CUevent, layer_count> fences_{};
  CUevent engram_staged_{};
  bool engram_staged_pending_{};
  CUdeviceptr journal_{}, token_cache_save_{};
  // M6: [main_hidden_rows][15360] BF16 export rows (prefill_driver.hpp).
  static constexpr std::size_t main_hidden_row_bytes = main_hidden_width * 2;
  CUdeviceptr main_hidden_{};
  std::array<std::uint64_t, layer_count> journal_at_{}, journal_bytes_{};
  std::array<MirageV41PrefillAttentionV1, layer_count> verify_args_{};
  std::uint64_t verify_position_{};
  std::size_t verify_rows_{};
  bool verify_armed_{}, journaling_{}, joint_head_{};
  // J1: the joint verify span's banks, their attention args per layer (the
  // rollback's) and the journal sets of banks 1.. (bank 0: journal_).
  std::size_t joint_verify_banks_{};
  bool joint_attention_banks_{};  // J2 (MIRAGE_V41_JOINT_ATTENTION_BANKS, default on)
  std::vector<CUdeviceptr> joint_journals_;
  std::vector<std::array<MirageV41PrefillAttentionV1, layer_count>> joint_verify_args_;
  std::array<JointSpanBank, max_span_rows> joint_span_banks_{};
  std::size_t joint_span_count_{};
  bool joint_journaling_{};
  // M10: the span's FFN through the serve's Windows (SpanWindowPort; null: the
  // set path). Per target layer the admitted span node and its operand
  // pointers; one device scratch (allocate()).
  SpanWindowPort* span_windows_{};
  std::array<const mirage::ResidentNodeDescriptorV1*, layer_count> span_nodes_{};
  std::array<std::array<const void*, 6>, layer_count> span_operands_{};
  CUdeviceptr span_scratch_{};
  std::uint64_t span_logits_at_{}, span_ids_at_{}, span_weights_at_{}, span_partial_at_{}, span_shared_at_{},
      span_status_at_{}, span_workspace_at_{};
  bool span_status_armed_{};
};

// Lease sets the span mode may hold at once: the Activation's Demand slots
// minus those the decode's prepared Windows hold and the decode's own (>= 1;
// with 1 every acquire first waits for the previous layer's fence, the
// ring-budget fallback).
std::size_t span_sets(const mirage::PackageRuntime& pool, std::size_t reserved) {
  const auto slots = pool.snapshot().demand_slots;
  const auto free = slots > reserved ? slots - reserved : 1;
  return free > 2 ? free - 1 : 1;
}

// ---- M8 store over the session ---------------------------------------------------
class StatePort final : public v4st::SessionPort {
 public:
  explicit StatePort(model::ModelSession& session) : session_(session) {}
  [[nodiscard]] std::uint64_t position() const override { return session_.snapshot().position; }
  [[nodiscard]] std::uint64_t max_positions() const override { return session_.snapshot().max_positions; }
  [[nodiscard]] bool poisoned() const override { return session_.snapshot().poisoned; }
  void set_position(std::uint64_t position) override { session_.set_position(position); }
  void reset() override { session_.reset(); }
  [[nodiscard]] std::vector<v4st::StateView> states() const override {
    std::vector<v4st::StateView> views;
    for (std::size_t index = 0; index < session_.state_count(); ++index) {
      const auto view = session_.state(index);
      check(view.device && view.rank >= 1 && view.shape[0] > 0, "session-state view differs");
      views.push_back({session_.state_id(index), view.device, view.bytes, static_cast<std::size_t>(view.shape[0])});
    }
    return views;
  }

 private:
  model::ModelSession& session_;
};

v4st::DeviceOps state_ops() {
  v4st::DeviceOps ops;
  ops.allocate = [](std::size_t bytes) {
    const auto size = std::max<std::size_t>(bytes, 256);
    CUdeviceptr pointer{};
    cu(cuMemAlloc(&pointer, size), "checkpoint allocation failed");
    cu(cuMemsetD8(pointer, 0, size), "checkpoint initialization failed");
    return reinterpret_cast<void*>(pointer);
  };
  ops.release = [](void* pointer) { static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer))); };
  ops.copy = [](void* to, const void* from, std::size_t bytes) {
    cu(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(to), reinterpret_cast<CUdeviceptr>(from), bytes, nullptr),
       "checkpoint copy failed");
  };
  ops.zero = [](void* to, std::size_t bytes) {
    cu(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(to), 0, bytes, nullptr), "checkpoint zeroing failed");
  };
  ops.fence = [] { cu(cuCtxSynchronize(), "checkpoint synchronization failed"); };
  return ops;
}

// ---- digests (FNV-1a over device bytes, through one pinned chunk) -------------
class Digest final {
 public:
  Digest() {
    void* host{};
    cu(cuMemHostAlloc(&host, chunk_bytes, 0), "pinned digest staging failed");
    staging_ = static_cast<unsigned char*>(host);
  }
  ~Digest() {
    if (staging_) static_cast<void>(cuMemFreeHost(staging_));
  }
  Digest(const Digest&) = delete;
  Digest& operator=(const Digest&) = delete;
  std::uint64_t add(std::uint64_t hash, const void* device, std::size_t bytes) {
    for (std::size_t at = 0; at < bytes; at += chunk_bytes) {
      const auto count = std::min(chunk_bytes, bytes - at);
      cu(cuMemcpyDtoH(staging_, reinterpret_cast<CUdeviceptr>(device) + at, count), "digest download failed");
      for (std::size_t index = 0; index < count; ++index) {
        hash ^= staging_[index];
        hash *= 1099511628211ULL;
      }
    }
    return hash;
  }
  // Greedy (lowest index on ties) and the digest of fp32 [vocab] logits.
  std::int64_t logits(const void* device, std::size_t count, std::uint64_t* digest) {
    check(count * sizeof(float) <= chunk_bytes, "logits exceed the digest staging");
    cu(cuMemcpyDtoH(staging_, reinterpret_cast<CUdeviceptr>(device), count * sizeof(float)), "logits download failed");
    const auto* values = reinterpret_cast<const float*>(staging_);
    std::size_t best = 0;
    for (std::size_t index = 1; index < count; ++index)
      if (values[index] > values[best]) best = index;
    if (digest) {
      std::uint64_t hash = 1469598103934665603ULL;
      for (std::size_t index = 0; index < count * sizeof(float); ++index) {
        hash ^= staging_[index];
        hash *= 1099511628211ULL;
      }
      *digest = hash;
    }
    return static_cast<std::int64_t>(best);
  }

 private:
  static constexpr std::size_t chunk_bytes = 16ULL << 20;
  unsigned char* staging_{};
};

// Whole lines to `target` under one process-wide lock: in loopback both ranks
// are threads writing to the same std::cout, and a gate line must not
// interleave with the other rank's.
class LineBuffer final : public std::streambuf {
 public:
  explicit LineBuffer(std::ostream& target) : target_(target) {}
  ~LineBuffer() override { flush_line(); }
  LineBuffer(const LineBuffer&) = delete;
  LineBuffer& operator=(const LineBuffer&) = delete;

 protected:
  int_type overflow(int_type value) override {
    if (traits_type::eq_int_type(value, traits_type::eof())) return traits_type::not_eof(value);
    line_.push_back(traits_type::to_char_type(value));
    if (line_.back() == '\n') flush_line();
    return value;
  }
  std::streamsize xsputn(const char* data, std::streamsize count) override {
    for (std::streamsize index = 0; index < count; ++index) overflow(traits_type::to_int_type(data[index]));
    return count;
  }
  int sync() override {
    flush_line();
    return 0;
  }

 private:
  void flush_line() {
    if (line_.empty()) return;
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    target_ << line_ << std::flush;
    line_.clear();
  }
  std::ostream& target_;
  std::string line_;
};

std::uint64_t budget_term(const std::filesystem::path& manifest, const std::string& name) {
  const auto path = manifest.parent_path() / "memory-budget.json";
  std::ifstream input(path);
  check(input.good(), "Rule H budget " + path.string() + " is missing");
  const auto document = nlohmann::json::parse(input);
  for (const auto& term : document.at("terms"))
    if (term.at("name") == name) return term.at("bytes").get<std::uint64_t>();
  throw std::runtime_error("V4.1 prefill binding: Rule H budget has no term " + name);
}

// MIRAGE_V41_PREFETCH_MIN_ROWS: the whole-set Expert prefetch threshold in FFN
// rows (PrefillConfig::prefetch_min_rows, measured break-even 3,072) for
// serving and the gate, so the store stats can tune it without a rebuild. A
// malformed value fails closed.
void apply_prefetch_environment(PrefillConfig& config) {
  const char* text = std::getenv("MIRAGE_V41_PREFETCH_MIN_ROWS");
  if (text == nullptr) return;
  const std::string_view value(text);
  std::uint64_t rows = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), rows);
  check(!value.empty() && error == std::errc{} && end == value.data() + value.size() && rows >= 1 &&
            rows <= (std::uint64_t{1} << 20),
        "MIRAGE_V41_PREFETCH_MIN_ROWS must be a row count in [1, 1048576]");
  config.prefetch_min_rows = rows;
}

// P1a: MIRAGE_V41_PREFILL_SUBCHUNKS=N (1, 2, 4 or 8; unset: 1, today's
// behaviour byte for byte): the attention spans are cut at sub_chunk_rows / N
// rows (row-exact by construction: the S3 gate's layer / ced modes against the
// scalar reference cover any span cut), and at N >= 2 on a world-4 full model
// each span's WO-B gather and FFN-side tail run on a second stream while the
// next span computes (PrefillConfig::deferred_tail, V5's
// MirageV41AttentionDefer). Every rank must use the same N (the span cut
// decides the collective sequence). A malformed value fails closed.
std::uint64_t prefill_subchunks() {
  const char* text = std::getenv("MIRAGE_V41_PREFILL_SUBCHUNKS");
  const std::string_view value = text ? text : "";
  if (value.empty()) return 1;
  check(value == "1" || value == "2" || value == "4" || value == "8",
        "MIRAGE_V41_PREFILL_SUBCHUNKS must be 1, 2, 4 or 8");
  return static_cast<std::uint64_t>(value[0] - '0');
}
void apply_subchunks_environment(PrefillConfig& config) {
  const auto n = prefill_subchunks();
  if (n == 1) return;
  check(config.sub_chunk_rows % n == 0 && config.sub_chunk_rows / n >= 256,
        "MIRAGE_V41_PREFILL_SUBCHUNKS leaves spans below 256 rows");
  config.sub_chunk_rows /= n;
  config.deferred_tail = config.world == 4 && config.boundary_role == BoundaryRole::full_model;
}

// A 0/1 switch from the environment (unset: off); anything else fails closed.
bool environment_switch(const char* name) {
  const char* text = std::getenv(name);
  const std::string_view value = text ? text : "";
  check(value.empty() || value == "0" || value == "1", std::string(name) + " must be 0 or 1");
  return value == "1";
}

// Verify spans' Expert misses: MIRAGE_V41_SPEC_FAULT=row0 (default: rows >= 1
// resident-only) or all (every row's misses read in the layer's one set);
// MIRAGE_V41_SPEC_FAULT_MAX=N (all only): at most N misses of rows >= 1 per
// verify span. Never changes the bits of a usable row.
void apply_spec_fault_environment(PrefillDriver& driver) {
  const auto fault = spec_fault_from_environment();
  driver.set_spec_fault(fault.all ? SpecFault::all : SpecFault::row0, fault.cap);
}

// MIRAGE_V41_VERIFY_BENCH (speculative decoding P0 harness, V3; design
// docs/plans/deepseek-v41-speculative-decode.md §5): "C,C,.../W,W,.../R", e.g.
// "0,16384,65536/1,3,5/5". Per context C (a state-only layer-major prefill of C
// synthetic tokens; 0 = empty), at p0 = C:
//   1. the w_max tokens as ordinary one-row decode steps, twice (the second pass is
//      all-hit: decode admission is the Expert cache): per-step time;
//   2. for every W: R runs of one layer-major span of W full rows at p0
//      (decode_last = false). Every pass and every run starts from an exact rollback
//      to p0: a SessionStates checkpoint (window rings + tails) taken after the
//      context prefill, restored before each (reset for p0 = 0). A bare
//      set_position(p0) is not a rollback: each pass overwrites ring slots
//      (p0 + i) % 128, which the next pass reads as positions p0 + i - 128. Expert
//      blocks come from the cache warmed in 1 (the span's acquire finds them
//      resident), i.e. all-hit. Self-check: the state digests after the two
//      stepwise passes are equal (v41_verify_bench_rewind line);
//   3. after the W = w_max runs: the state digest (scratch excluded) equals the one
//      after the stepwise pass (row identity of the span at mid-session p0).
//   4. with MIRAGE_V41_VERIFY_BENCH_SPAN=1 (needs V3's span head), for W <= 8:
//      R runs of the small-span mode (run_span, non-verify) and R verify spans
//      rolled back to 1 row (run_span verify + rollback_span(1)); after the last
//      non-verify W = w_max run the state digest equals the stepwise one.
// Both ranks run it (identical collectives). One line per (C, W) on `out`.
std::vector<std::uint64_t> bench_numbers(std::string_view text) {
  std::vector<std::uint64_t> values;
  while (!text.empty()) {
    const auto comma = text.find(',');
    const auto item = text.substr(0, comma);
    std::uint64_t value{};
    const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
    check(parsed.ec == std::errc{} && parsed.ptr == item.data() + item.size(), "MIRAGE_V41_VERIFY_BENCH differs");
    values.push_back(value);
    if (comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
  }
  return values;
}

}  // namespace

static bool run_verify_bench(const char* spec, PrefillDriver& driver, V41Model& model, v4st::SessionStates& states,
                      std::uint64_t max_positions, std::ostream& out, PrefillTrace* trace = nullptr) {
  const std::string_view text(spec);
  const auto first = text.find('/'), second = text.rfind('/');
  check(first != std::string_view::npos && second != first, "MIRAGE_V41_VERIFY_BENCH must be \"C,../W,../R\"");
  const auto contexts = bench_numbers(text.substr(0, first));
  const auto widths = bench_numbers(text.substr(first + 1, second - first - 1));
  const auto reps = bench_numbers(text.substr(second + 1));
  check(!contexts.empty() && !widths.empty() && reps.size() == 1 && reps[0] >= 1 && reps[0] <= 100,
        "MIRAGE_V41_VERIFY_BENCH differs");
  const auto w_max = *std::max_element(widths.begin(), widths.end());
  check(w_max >= 1 && w_max <= 16, "verify widths must be 1..16");
  Digest digest;
  const auto state_digest = [&]() -> std::uint64_t {
    cu(cuCtxSynchronize(), "digest synchronization failed");
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& region : states.regions())
      if (region.role != v4st::Role::scratch) hash = digest.add(hash, region.device, region.bytes);
    return hash;
  };
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  const auto median = [](std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  };
  bool all_match = true;
  const bool span_mode = environment_switch("MIRAGE_V41_VERIFY_BENCH_SPAN");
  for (const auto context : contexts) {
    check(context + w_max <= max_positions, "verify bench context exceeds the session capacity");
    cu(cuCtxSynchronize(), "bench reset synchronization failed");
    states.reset(0, true);
    const auto tokens = synthetic_tokens(static_cast<std::int64_t>(4711 + context), context + w_max);
    double prefill_ms = 0;
    if (context != 0) {
      const auto started = now();
      driver.run(PrefillRequest{0, context, false, {}}, std::span<const std::int64_t>(tokens).first(context));
      cu(cuCtxSynchronize(), "bench context prefill failed");
      prefill_ms = ms(started, now());
    }
    const auto rows = std::span<const std::int64_t>(tokens).subspan(context, w_max);
    if (context != 0) states.checkpoint(v4st::CheckpointKind::periodic);
    const auto rewind = [&] {
      cu(cuCtxSynchronize(), "bench rewind synchronization failed");
      if (context == 0) states.reset(0, true);
      else states.restore(context);
      check(model.position() == context, "bench rewind position differs");
    };
    std::vector<double> step_ms;
    std::uint64_t first_pass = 0;
    for (int pass = 0; pass < 2; ++pass) {
      rewind();
      for (const auto token : rows) {
        const auto started = now();
        model.step(token);
        if (pass == 1) step_ms.push_back(ms(started, now()));
      }
      if (pass == 0) first_pass = state_digest();
    }
    const auto stepwise = state_digest();
    all_match = all_match && first_pass == stepwise;
    out << "v41_verify_bench_rewind context=" << context << " w=" << w_max
        << " passes_match=" << (first_pass == stepwise ? "yes" : "NO") << std::endl;
    for (const auto w : widths) {
      std::vector<double> span_ms;
      for (std::uint64_t rep = 0; rep < reps[0]; ++rep) {
        rewind();
        const auto started = now();
        driver.run(PrefillRequest{context, w, false, {}}, rows.first(w));
        cu(cuCtxSynchronize(), "bench span failed");
        span_ms.push_back(ms(started, now()));
      }
      std::string match = "-";
      if (w == w_max) {
        const bool same = state_digest() == stepwise;
        all_match = all_match && same;
        match = same ? "yes" : "NO";
      }
      out << "v41_verify_bench context=" << context << " w=" << w << " reps=" << reps[0]
          << " span_ms_median=" << median(span_ms) << " span_ms_min=" << *std::min_element(span_ms.begin(), span_ms.end())
          << " decode_step_ms_median=" << median(step_ms) << " span_per_row_ms=" << median(span_ms) / w
          << " context_prefill_ms=" << prefill_ms << " state_matches_stepwise=" << match << std::endl;
      if (!span_mode || w > max_span_rows) continue;
      std::vector<double> small_ms, verify_ms;
      std::size_t usable_min = w;
      for (std::uint64_t rep = 0; rep < reps[0]; ++rep) {
        rewind();
        const auto started = now();
        const auto result = driver.run_span({context, w, true}, rows.first(w));
        verify_ms.push_back(ms(started, now()));
        usable_min = std::min(usable_min, result.usable_rows);
        driver.rollback_span(1);
      }
      for (std::uint64_t rep = 0; rep < reps[0]; ++rep) {
        rewind();
        const auto started = now();
        static_cast<void>(driver.run_span({context, w, false}, rows.first(w)));
        small_ms.push_back(ms(started, now()));
      }
      std::string small_match = "-";
      if (w == w_max) {
        const bool same = state_digest() == stepwise;
        all_match = all_match && same;
        small_match = same ? "yes" : "NO";
      }
      out << "v41_verify_bench_span context=" << context << " w=" << w << " reps=" << reps[0]
          << " small_span_ms_median=" << median(small_ms)
          << " small_span_ms_min=" << *std::min_element(small_ms.begin(), small_ms.end())
          << " verify_span_ms_median=" << median(verify_ms) << " verify_usable_rows_min=" << usable_min
          << " decode_step_ms_median=" << median(step_ms) << " state_matches_stepwise=" << small_match << std::endl;
      // One traced verify span + layer-major after the timed reps (not in median).
      if (trace != nullptr && w == w_max) {
        rewind();
        const auto started = now();
        static_cast<void>(driver.run_span({context, w, true}, rows.first(w)));
        const auto wall = ms(started, now());
        driver.rollback_span(1);
        out << "v41_verify_bench_trace kind=run_span_verify" << std::endl;
        trace->print(out, 0, w, wall);
        rewind();
        const auto started_lm = now();
        driver.run(PrefillRequest{context, w, false, {}}, rows.first(w));
        cu(cuCtxSynchronize(), "bench traced layer-major failed");
        out << "v41_verify_bench_trace kind=layer_major" << std::endl;
        trace->print(out, 0, w, ms(started_lm, now()));
      }
    }
  }
  out << "v41_verify_bench_result=" << (all_match ? "PASS" : "FAIL") << std::endl;
  return all_match;
}

int run_prefill_gate_main(const PrefillGateInputs& inputs, std::ostream& out) {
  const auto world = inputs.collectives.world ? inputs.collectives.world : 2U;
  check(inputs.runtime != nullptr && inputs.pool != nullptr && inputs.rank < world,
        "gate inputs are missing");
  auto session = inputs.runtime->open_session();
  CUstream stream{};
  cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "prefill stream creation failed");
  struct StreamOwner {
    CUstream stream;
    ~StreamOwner() { static_cast<void>(cuStreamDestroy(stream)); }
  } stream_owner{stream};

  PrefillConfig config;
  config.world = world;
  config.max_positions = session.snapshot().max_positions;
  apply_prefetch_environment(config);  // the same Expert policy as serving
  apply_subchunks_environment(config);  // P1a: the same span cut and deferred tails as serving
  const WorkspaceModel workspace_model(selected_expert_backend());
  // A column-split pool runs the V6 column split (NVFP4), as in serving.
  config.colsplit = colsplit_pool(inputs, workspace_model, config.world);
  config.expert_backend = workspace_model.expert_backend;  // as serving (NVFP4 for an NVFP4 pool)
  apply_ffn_workspace_floor(config);
  check_workspace(config, workspace_model, budget_term(inputs.activation_manifest, "prefill_workspace"));

  HookCollective collective(inputs.collectives, inputs.rank, stream);
  V41Model model(inputs, session, config, workspace_model, stream);
  collective.set_order(model.collective_order());  // P1a (nullptr without deferred tails)
  PackageStore<mirage::PackageRuntime, mirage::ExpertKey, mirage::ExpertAdmission> store(
      *inputs.pool, MIRAGE_V41_PREFILL_EXPERTS, span_sets(*inputs.pool, inputs.reserved_demand_slots));
  StatePort state_port(session);
  v4st::Config state_config;
  state_config.aux_positions = 0;
  state_config.checkpoints = 16;
  state_config.aux_checkpoints = 0;
  state_config.interval = 0;  // the probe names every checkpoint
  state_config.layout = mirage::experiments::deepseek_v41_state::layout_v41;
  v4st::SessionStates states(state_port, state_ops(), state_config);
  SessionCheckpoints checkpoints(states, config.layers);
  PrefillDriver driver(config, model, store, collective, checkpoints, config.super_chunk_rows, 16);
  driver.set_validate(true);
  driver.set_overlap(environment_switch("MIRAGE_V41_PREFILL_OVERLAP"));  // lever 1, as in serving
  driver.set_lookahead(environment_switch("MIRAGE_V41_PREFILL_LOOKAHEAD"));  // step 2, as in serving
  apply_spec_fault_environment(driver);  // verify spans' Expert misses, as in serving
  // Measurement: MIRAGE_V41_PREFILL_TRACE=1 books phases inside run/run_span;
  // verify_bench prints one summary after the last W=w_max verify span.
  std::unique_ptr<PrefillTrace> bench_trace;
  if (environment_switch("MIRAGE_V41_PREFILL_TRACE")) {
    bench_trace = std::make_unique<PrefillTrace>(config.layers);
    driver.set_trace(bench_trace.get());
  }

  Digest digest;
  ProbeHooks hooks;
  hooks.reset = [&] {
    cu(cuCtxSynchronize(), "reset synchronization failed");
    states.reset(0, true);
  };
  hooks.step = [&](std::int64_t token, bool want, std::uint64_t* value) -> std::int64_t {
    model.step(token);
    if (!want) return -1;
    const auto logits = session.output(1);
    return digest.logits(logits.device, vocab, value);
  };
  hooks.checkpoint = [&](std::uint8_t kind) {
    cu(cuCtxSynchronize(), "checkpoint synchronization failed");
    states.checkpoint(static_cast<v4st::CheckpointKind>(kind));
  };
  // Every session-state region except per-step scratch (index_topk,
  // candidates: rewritten partially per step, so the paths differ there).
  hooks.state_digest = [&]() -> std::uint64_t {
    cu(cuCtxSynchronize(), "digest synchronization failed");
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& region : states.regions())
      if (region.role != v4st::Role::scratch) hash = digest.add(hash, region.device, region.bytes);
    return hash;
  };
  hooks.checkpoint_digest = [&](std::uint64_t position) -> std::uint64_t {
    const auto* buffer = static_cast<const std::byte*>(states.checkpoint_buffer(0, position));
    if (buffer == nullptr) return 0;
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& [offset, bytes] : states.checkpoint_ranges(position)) hash = digest.add(hash, buffer + offset, bytes);
    return hash;
  };
  hooks.logits = [&](const LogitsView& view, std::uint64_t* value) {
    return digest.logits(view.data, view.count, value);
  };
  hooks.synchronize = [] { cu(cuCtxSynchronize(), "synchronization failed"); };

  LineBuffer lines_buffer(out);
  std::ostream lines(&lines_buffer);
  bool passed = false;
  if (const char* bench = std::getenv("MIRAGE_V41_VERIFY_BENCH"); bench != nullptr && *bench != '\0') {
    driver.set_validate(false);
    passed = run_verify_bench(bench, driver, model, states, config.max_positions, lines, bench_trace.get());
  } else {
    const auto cases = probe_cases_from_environment();
    const auto modes = probe_modes_from_environment();
    passed = run_prefill_probe(hooks, driver, cases, modes, lines);
  }
  lines.flush();
  cu(cuCtxSynchronize(), "final synchronization failed");
  return passed ? 0 : 1;
}

// ---- serving -------------------------------------------------------------------
namespace {

// The binding's prefill stream (the ModelRuntime's decode stream is separate).
class OwnedStream final {
 public:
  OwnedStream() { cu(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "prefill stream creation failed"); }
  ~OwnedStream() { static_cast<void>(cuStreamDestroy(stream_)); }
  OwnedStream(const OwnedStream&) = delete;
  OwnedStream& operator=(const OwnedStream&) = delete;
  [[nodiscard]] CUstream get() const noexcept { return stream_; }

 private:
  CUstream stream_{};
};

// The serving configuration: the session's capacity, the default caps, CED
// (exact decoder-cone skipping, bit-exact per the S3 gate; MIRAGE_V41_CED=0
// turns it off), the Expert prefetch threshold (MIRAGE_V41_PREFETCH_MIN_ROWS),
// the workspace checked against the Package's Rule-H term before anything is
// allocated.
PrefillConfig serving_config(const PrefillGateInputs& inputs, model::ModelSession& session,
                             const WorkspaceModel& workspace_model) {
  PrefillConfig config;
  config.world = inputs.collectives.world ? inputs.collectives.world : 2U;
  config.max_positions = session.snapshot().max_positions;
  if(inputs.pipeline) {
    const auto& admitted=*inputs.pipeline;
    const auto& projection=admitted.activation();
    check(inputs.rank==admitted.spec.tp_rank && config.world==2,"prefill admitted rank differs");
    config.layer_begin=admitted.spec.layer_begin; config.layer_end=admitted.spec.layer_end;
    config.boundary_role=admitted.spec.stage==0?BoundaryRole::producer:BoundaryRole::consumer;
    config.ced=true;
    config.expert_backend=native::V41ExpertBackend::mxfp4_v1;
    config.colsplit=false;
    apply_ffn_workspace_floor(config);
    check_workspace(config,workspace_model,projection.budget_term("prefill_workspace"));
    return config;
  }
  // Module A2: a TP4 group pipeline stage keeps the TP4 configuration below
  // (CED, colsplit4 pool, prefetch, Rule H workspace) and runs only its
  // layer range as the producer (stage 0) or the consumer (the last stage).
  if (inputs.stage) {
    const auto& stage = *inputs.stage;
    validate_pipeline_placement(stage);
    check(stage.pipelined() && inputs.rank == stage.tp_rank && config.world == stage.tp_world,
          "prefill stage placement differs from the rank");
    config.layer_begin = stage.layer_begin;
    config.layer_end = stage.layer_end;
    config.boundary_role = stage.first() ? BoundaryRole::producer : BoundaryRole::consumer;
  }
  const char* ced_env = std::getenv("MIRAGE_V41_CED");
  const std::string_view ced = ced_env ? ced_env : "";
  check(ced.empty() || ced == "0" || ced == "1", "MIRAGE_V41_CED must be 0 or 1");
  config.ced = ced != "0";
  config.expert_backend = workspace_model.expert_backend;
  config.colsplit = colsplit_pool(inputs, workspace_model, config.world);
  apply_prefetch_environment(config);
  apply_subchunks_environment(config);  // P1a (MIRAGE_V41_PREFILL_SUBCHUNKS)
  apply_ffn_workspace_floor(config);
  check_workspace(config, workspace_model, budget_term(inputs.activation_manifest, "prefill_workspace"));
  return config;
}

// Largest checkpoint count one run leaves behind: the periodic positions of a
// super-chunk, the turn point and the frontend's shared-prefix points.
constexpr std::size_t max_run_checkpoints = 32;

}  // namespace

struct PrefillSession::Impl final {
  Impl(const PrefillGateInputs& inputs, model::ModelSession& session, v4st::SessionStates& states)
      : workspace_model(inputs.pipeline?native::V41ExpertBackend::mxfp4_v1:selected_expert_backend()),
        config(serving_config(inputs, session, workspace_model)),
        collective(inputs.collectives, inputs.rank, stream.get()),
        port(inputs, session, config, workspace_model, stream.get()),
        store(*checked_pool(inputs), MIRAGE_V41_PREFILL_EXPERTS,
              span_sets(*checked_pool(inputs), inputs.reserved_demand_slots)),
        present_layers(selected_layers(config)),
        checkpoints(states, config.layers,present_layers),
        driver(config, port, store, collective, checkpoints, config.super_chunk_rows, max_run_checkpoints),
        joint_driver(config, port, store, collective),
        rank(inputs.rank), session(session), states(states) {
    // P1a: the driver's collective joins the deferred tails' GPU-side order.
    collective.set_order(port.collective_order());
    // Startup only. No callback is installed yet, so bind native handles
    // directly while gathering all immutable records, then restore slot zero.
    bindings.reserve(session.conversation_state_count());
    for(std::size_t slot=0;slot<session.conversation_state_count();++slot) {
      session.bind_state(session.conversation_state(slot).handle);
      std::vector<v4st::StateView> views;
      for(std::size_t i=0;i<session.state_count();++i) {
        const auto view=session.state(i);
        check(view.rank>=1 && view.shape[0]>0,"resident prefill state rank invalid");
        views.push_back({session.state_id(i),view.device,view.bytes,static_cast<std::size_t>(view.shape[0])});
      }
      if(inputs.pipeline) bindings.push_back(make_prefill_state_binding(views,session.snapshot().max_positions,
        StageSpec{inputs.pipeline->spec.stage,inputs.rank,config.layer_begin,config.layer_end}));
      else if(inputs.stage) bindings.push_back(make_prefill_state_binding(views,session.snapshot().max_positions,*inputs.stage));
      else bindings.push_back(make_prefill_state_binding(views,session.snapshot().max_positions));
    }
    if(!bindings.empty()) {
      session.bind_state(session.conversation_state(0).handle);
      port.publish_state(bindings[0]);
    }
    // Joint decode is a whole-model path (a stage's role refuses it).
    if(!inputs.pipeline && !inputs.stage) port.cache_joint_bindings(bindings);
    if(port.joint_verify_banks() >= 2) joint_verify.emplace(config, port, collective, port.joint_verify_banks());
    // Lever 1 (MIRAGE_V41_PREFILL_OVERLAP=1): Experts in arrival order; off by
    // default until measured (same bits either way).
    driver.set_overlap(inputs.pipeline?inputs.pipeline->activation().profile.at("scheduling").at("prefill_overlap").get<bool>():environment_switch("MIRAGE_V41_PREFILL_OVERLAP"));
    // Step 2 (MIRAGE_V41_PREFILL_LOOKAHEAD=1): speculative reads of the next
    // on-demand layer's predicted Experts; off by default until measured.
    driver.set_lookahead(inputs.pipeline?false:environment_switch("MIRAGE_V41_PREFILL_LOOKAHEAD"));
    // Verify spans' Expert misses (MIRAGE_V41_SPEC_FAULT=row0|all, default row0;
    // MIRAGE_V41_SPEC_FAULT_MAX=N caps the misses of rows >= 1 per verify span).
    if(!inputs.pipeline) apply_spec_fault_environment(driver);
    // M2 phase timing (MIRAGE_V41_PREFILL_TRACE=1): serializes every phase,
    // for measurement windows only; one report per run on stderr.
    if (environment_switch("MIRAGE_V41_PREFILL_TRACE")) {
      trace = std::make_unique<PrefillTrace>(config.layers);
      driver.set_trace(trace.get());
    }
  }

  static std::vector<std::uint32_t> selected_layers(const PrefillConfig& c) {
    std::vector<std::uint32_t> layers;
    for(auto layer=c.layer_begin;layer<c.execution_layer_end();++layer) layers.push_back(layer);
    return layers;
  }
  static PackageRuntime* checked_pool(const PrefillGateInputs& inputs) {
    const auto world = inputs.collectives.world ? inputs.collectives.world : 2U;
    check(inputs.runtime != nullptr && inputs.pool != nullptr && inputs.rank < world,
          "serving inputs are missing");
    return inputs.pool;
  }

  OwnedStream stream;
  const WorkspaceModel workspace_model;
  PrefillConfig config;
  HookCollective collective;
  V41Model port;
  PackageStore<mirage::PackageRuntime, mirage::ExpertKey, mirage::ExpertAdmission> store;
  std::vector<std::uint32_t> present_layers;
  SessionCheckpoints checkpoints;
  PrefillDriver driver;
  JointDecodeDriver joint_driver;
  std::optional<JointVerifyDriver> joint_verify;  // J1: MIRAGE_V41_JOINT_VERIFY=2|3
  std::uint32_t rank;
  std::unique_ptr<PrefillTrace> trace;
  model::ModelSession& session;
  v4st::SessionStates& states;
  std::vector<PrefillStateBinding> bindings;
  bool external_failed{}, external_busy{};
  // G1: the go word's slots (one 8-byte device word, its pinned mirror and an
  // event per slot; a ring so rank 0 never rewrites a mirror an unexecuted
  // copy still reads), allocated once here (Rule H: nothing per call).
  struct WordRing final {
    static constexpr std::size_t slots = 4;
    CUdeviceptr device{};
    std::int64_t* pinned{};
    std::array<CUevent, slots> events{};
    std::size_t next{};          // the slot the next word_begin uses
    std::optional<std::size_t> pending;  // followers: the slot whose word is awaited
    WordRing() {
      cu(cuMemAlloc(&device, slots * sizeof(std::int64_t)), "go word device allocation failed");
      void* host{};
      cu(cuMemHostAlloc(&host, slots * sizeof(std::int64_t), 0), "go word pinned allocation failed");
      pinned = static_cast<std::int64_t*>(host);
      for (auto& event : events) cu(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING), "go word event failed");
    }
    ~WordRing() {
      for (auto event : events)
        if (event != nullptr) static_cast<void>(cuEventDestroy(event));
      if (pinned != nullptr) static_cast<void>(cuMemFreeHost(pinned));
      if (device != 0) static_cast<void>(cuMemFree(device));
    }
    WordRing(const WordRing&) = delete;
    WordRing& operator=(const WordRing&) = delete;
  } word;
};

PrefillSession::PrefillSession(const PrefillGateInputs& inputs, model::ModelSession& session,
                               v4st::SessionStates& states)
    : impl_([&] {
        // D2: fail at start, not at the first wide verify, when a span kernel
        // without a fallback takes fewer rows than a verify span can carry.
        check(mirage_v41_span_router_max_rows() >= static_cast<int>(max_span_rows) &&
                  mirage_v41_bindings_finite_head_max_rows() >= static_cast<int>(max_span_rows),
              "a span kernel takes fewer rows than max_span_rows (span Router twin / finite head)");
        return std::make_unique<Impl>(inputs, session, states);
      }()) {}

PrefillSession::~PrefillSession() = default;

PrefillResult PrefillSession::run(std::span<const std::int64_t> tokens,
                                  std::span<const CheckpointTarget> checkpoints) {
  check(!tokens.empty() && tokens.size() <= impl_->config.super_chunk_rows, "prefill run size differs");
  check(binding_ready(), "prefill binding is not ready");
  impl_->external_busy = true;
  try {
    // The decode steps before this run are on the ModelRuntime's stream.
    cu(cuCtxSynchronize(), "decode work before the prefill failed");
    const PrefillRequest request{impl_->port.position(), tokens.size(), false, checkpoints};
    auto* collectives = CollectiveTrace::instance();
    if (collectives) collectives->reset();
    const auto result = impl_->driver.run(request, tokens);
    if (impl_->trace) impl_->trace->print(std::cerr, impl_->rank, tokens.size(), result.milliseconds);
    if (collectives) collectives->print(std::cerr, impl_->rank, tokens.size(), result.milliseconds);
    impl_->external_busy = false;
    return result;
  } catch (...) {
    impl_->external_failed = true;
    throw;
  }
}

void PrefillSession::set_boundary_import(PrefillDriver::BoundaryTransfer f) { impl_->driver.set_boundary_import(std::move(f)); }
void PrefillSession::set_boundary_export(PrefillDriver::BoundaryTransfer f) { impl_->driver.set_boundary_export(std::move(f)); }
PrefillResult PrefillSession::run_consumer(std::uint64_t position,std::uint64_t rows,
    std::span<const CheckpointTarget> checkpoints) {
  check(binding_ready() && position==impl_->port.position() && rows>0 && rows<=max_tokens(),"consumer prefill state differs");
  impl_->external_busy=true;
  try {
    cu(cuCtxSynchronize(),"previous consumer work failed");
    auto result=impl_->driver.run_consumer(position,rows,checkpoints);
    impl_->external_busy=false;
    return result;
  } catch(...) { impl_->external_failed=true; throw; }
}

std::uint64_t PrefillSession::max_tokens() const noexcept { return impl_->config.super_chunk_rows; }

bool PrefillSession::ced() const noexcept { return impl_->config.ced; }

std::string PrefillSession::spec_fault() const {
  const auto& driver = impl_->driver;
  const std::string mode = driver.spec_fault() == SpecFault::row0 ? "row0" : "all";
  if (driver.spec_fault_cap() == spec_fault_unlimited) return mode;
  return mode + " spec_fault_max=" + std::to_string(driver.spec_fault_cap());
}

void PrefillSession::set_spec_fault_all(bool all) noexcept {
  impl_->driver.set_spec_fault(all ? SpecFault::all : SpecFault::row0, impl_->driver.spec_fault_cap());
}

// D2: MIRAGE_V41_SPAN_HEAD_EXACT_SAMPLED (unset or 1: sampled verifies use the
// decode-order head, so sampled outputs are bit-identical to sequential decoding;
// 0: the fast batched / BF16 head for every verify, argmax-exact only).
bool exact_sampled_heads() {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_HEAD_EXACT_SAMPLED");
    const std::string_view text = value ? value : "";
    check(text.empty() || text == "0" || text == "1", "MIRAGE_V41_SPAN_HEAD_EXACT_SAMPLED must be 0 or 1");
    return text != "0";
  }();
  return on;
}

void PrefillSession::set_sampled_head(bool sampled) {
  impl_->port.set_exact_head(sampled && exact_sampled_heads());
}

SpanResult PrefillSession::span(std::span<const std::int64_t> tokens, bool verify) {
  check(impl_->config.boundary_role==BoundaryRole::full_model,"pipeline span/speculation is not admitted");
  check(!tokens.empty() && tokens.size() <= max_span_rows, "span size differs");
  check(binding_ready(), "prefill binding is not ready");
  impl_->external_busy = true;
  try {
    // The decode steps before this span are on the ModelRuntime's stream.
    cu(cuCtxSynchronize(), "decode work before the span failed");
    auto* collectives = CollectiveTrace::instance();
    if (collectives) collectives->reset();
    impl_->port.span_timing_begin();
    const auto result = impl_->driver.run_span(SpanRequest{impl_->port.position(), tokens.size(), verify}, tokens);
    impl_->port.span_timing_end(tokens.size());
    if (collectives) collectives->fold_span(impl_->rank, tokens.size());
    if (impl_->trace) impl_->trace->print(std::cerr, impl_->rank, tokens.size(), result.milliseconds);
    impl_->external_busy = false;
    return result;
  } catch (...) {
    impl_->external_failed = true;
    throw;
  }
}

SpanHead PrefillSession::joint(std::span<const JointModelRow> rows) {
  check(impl_->config.boundary_role==BoundaryRole::full_model,"pipeline joint decode is not admitted");
  check(binding_ready(), "joint binding is not ready");
  check(!rows.empty() && rows.size()<=max_span_rows,"joint extent invalid");
  for(std::size_t i=0;i<rows.size();++i) {
    const auto& row=rows[i];
    check(row.slot<impl_->bindings.size(),"joint slot invalid");
    const auto state=impl_->session.conversation_state(row.slot);
    check(row.generation==state.handle.generation && row.position==state.position &&
          row.position<state.max_positions && row.token>=0 && static_cast<std::size_t>(row.token)<vocab,
          "joint descriptor invalid");
    for(std::size_t j=0;j<i;++j) check(row.slot!=rows[j].slot,"joint duplicate bank");
  }
  impl_->external_busy=true;
  try {
    cu(cuCtxSynchronize(),"scalar work preceding joint failed");
    auto result=impl_->joint_driver.run(rows);
    // run completed its stream. Only now may public bind readiness become true.
    finalize_joint_positions(impl_->external_busy,impl_->external_failed,true,impl_->states,impl_->session,rows);
    return result;
  } catch (...) { poison_joint(); throw; }
}
namespace {
// J1: every bank of a joint verify span at `position(b)` (the native session
// positions; the replica's bank snapshots follow them). Selection binds each
// bank in turn; the incoming active bank is restored.
template <class Position>
void set_joint_positions(bool& busy, v4st::SessionStates& states, model::ModelSession& session,
                         std::span<const JointSpanBank> banks, Position&& position) {
  const auto incoming = states.active();
  busy = false;  // private completion boundary: selection requires a ready binding
  for (std::size_t b = 0; b < banks.size(); ++b) {
    states.select(banks[b].slot);
    session.set_position(position(b));
  }
  states.select(incoming);
}
}  // namespace

std::size_t PrefillSession::joint_verify_banks() const noexcept {
  return impl_->joint_verify ? impl_->joint_verify->max_banks() : 0;
}
bool PrefillSession::joint_attention_banks() const noexcept {
  return impl_->joint_verify.has_value() && impl_->port.joint_attention_banks();
}

PrefillSession::JointSpanResult PrefillSession::joint_span(std::span<const JointSpanBank> banks,
                                                           std::span<const std::int64_t> tokens) {
  check(impl_->config.boundary_role == BoundaryRole::full_model && impl_->joint_verify.has_value(),
        "joint verify spans are not configured (MIRAGE_V41_JOINT_VERIFY)");
  check(binding_ready() && !impl_->joint_verify->pending(), "joint verify binding is not ready");
  for (const auto& bank : banks) {
    check(bank.slot < impl_->bindings.size(), "joint verify slot invalid");
    const auto state = impl_->session.conversation_state(bank.slot);
    check(bank.generation == state.handle.generation && bank.position == state.position &&
              bank.position + bank.rows <= state.max_positions,
          "joint verify descriptor invalid");
  }
  impl_->external_busy = true;
  try {
    // The decode steps before this span are on the ModelRuntime's stream.
    cu(cuCtxSynchronize(), "decode work before the joint verify span failed");
    JointSpanResult result;
    result.head = impl_->joint_verify->run(banks, tokens);
    set_joint_positions(impl_->external_busy, impl_->states, impl_->session, banks,
                        [&](std::size_t b) { return banks[b].position + banks[b].rows; });
    const auto exported = impl_->port.main_hidden();
    if (exported.data != nullptr)
      for (std::size_t b = 0; b < banks.size(); ++b)
        result.exports[b] = {static_cast<const std::byte*>(exported.data) + banks[b].offset * exported.row_stride_bytes,
                             banks[b].rows, banks[b].position, exported.row_stride_bytes};
    return result;
  } catch (...) {
    impl_->external_failed = true;
    throw;
  }
}

void PrefillSession::joint_span_commit(std::span<const std::size_t> kept) {
  check(impl_->joint_verify.has_value() && impl_->joint_verify->pending(), "joint verify commit without its span");
  const auto span = impl_->joint_verify->banks();
  std::array<JointSpanBank, max_span_rows> banks{};
  std::copy(span.begin(), span.end(), banks.begin());
  check(kept.size() == span.size(), "joint verify commit bank count differs");
  impl_->external_busy = true;
  try {
    impl_->joint_verify->rollback(kept);
    set_joint_positions(impl_->external_busy, impl_->states, impl_->session, {banks.data(), span.size()},
                        [&](std::size_t b) { return banks[b].position + kept[b]; });
  } catch (...) {
    impl_->external_failed = true;
    throw;
  }
}

void PrefillSession::poison_joint() noexcept {
  impl_->external_failed=true;
  impl_->collective.abort();
}
bool PrefillSession::joint_failed() const noexcept { return impl_->external_failed; }
const JointDecodeStats& PrefillSession::joint_stats() const noexcept { return impl_->joint_driver.stats(); }

void PrefillSession::commit(std::size_t accepted) { impl_->driver.rollback_span(accepted); }

// G1: the go word (docs/plans/deepseek-v41-g1-go-word.md) on the span stream:
// rank 0 copies its word to the slot and broadcasts it; a follower broadcasts
// (receives) into the slot, copies it back to the pinned mirror and records the
// slot's event; word_ready() polls that event. The stream orders the word
// before the span that follows it on every rank (the collective order).
bool PrefillSession::word_available() const noexcept { return impl_->collective.can_broadcast(); }
void PrefillSession::word_begin(std::int64_t word, bool root) {
  check(word_available(), "go word without the collective's broadcast");
  auto& ring = impl_->word;
  check(!ring.pending.has_value(), "go word: the previous word was never read");
  const auto slot = ring.next;
  ring.next = (slot + 1) % PrefillSession::Impl::WordRing::slots;
  const auto stream = impl_->stream.get();
  // The slot's last use must have executed before its mirror is rewritten.
  cu(cuEventSynchronize(ring.events[slot]), "go word slot event failed");
  const auto device = ring.device + slot * sizeof(std::int64_t);
  auto* mirror = ring.pinned + slot;
  if (root) {
    *mirror = word;
    cu(cuMemcpyHtoDAsync(device, mirror, sizeof(std::int64_t), stream), "go word upload failed");
  }
  check(impl_->collective.broadcast_on(reinterpret_cast<void*>(device), sizeof(std::int64_t), 0, stream),
        "go word broadcast failed");
  if (!root) cu(cuMemcpyDtoHAsync(mirror, device, sizeof(std::int64_t), stream), "go word download failed");
  cu(cuEventRecord(ring.events[slot], stream), "go word event record failed");
  if (!root) ring.pending = slot;
}
std::optional<std::int64_t> PrefillSession::word_ready() {
  auto& ring = impl_->word;
  check(ring.pending.has_value(), "go word: nothing awaited");
  const auto status = cuEventQuery(ring.events[*ring.pending]);
  if (status == CUDA_ERROR_NOT_READY) return std::nullopt;
  cu(status, "go word event failed");
  const auto word = ring.pinned[*ring.pending];
  ring.pending.reset();
  return word;
}

void PrefillSession::engram_warm(std::uint64_t position, std::span<const std::int64_t> tokens) {
  // Not binding_ready(): the warm runs right after the early draft step, while
  // the verify span is still provisional (span_verify_ until the COMMIT), which
  // binding_ready() refuses; that skipped ~97 % of the warms live. The warm
  // reads token-cache positions below the next span (the provisional span's
  // accepted rows or older) and only submits to the row service, so it needs
  // no span running, nothing failed and a healthy session.
  if (impl_->config.boundary_role != BoundaryRole::full_model || impl_->external_busy || impl_->external_failed ||
      impl_->session.snapshot().poisoned)
    return;
  impl_->port.engram_warm(position, tokens);
}

bool PrefillSession::binding_ready() const noexcept {
  return !impl_->external_failed && !impl_->external_busy && impl_->driver.binding_ready() &&
         impl_->states.open_checkpoints()==0 && !impl_->session.snapshot().poisoned;
}

void PrefillSession::bind_state(std::size_t slot, std::uint64_t expected_generation) {
  v4st::ensure(binding_ready(), "cannot bind unfinished or failed prefill");
  v4st::ensure(slot<impl_->bindings.size(), "prefill resident slot invalid");
  v4st::ensure(impl_->session.active_state()==impl_->session.conversation_state(impl_->states.active()).handle,
        "native state changed outside prefill binding");
  const auto handle=impl_->session.conversation_state(slot).handle;
  v4st::ensure(handle.generation==expected_generation, "prefill resident generation stale");
  const auto& record=impl_->bindings[slot];
  impl_->session.bind_state(handle);
  impl_->port.publish_state(record); // Fixed size, no allocation, no CUDA, no throw.
}

void PrefillSession::set_route_observer(PrefillDriver::RouteObserver observer) {
  impl_->driver.set_route_observer(std::move(observer));
}

}  // namespace mirage::experiments::deepseek_v41::serve
