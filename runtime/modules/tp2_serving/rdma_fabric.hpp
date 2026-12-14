// Mirage Unified L1 High-Throughput Dual-Rail RoCE Collective Fabric (`world == 4`).
//
// Shared across native Mirage engines (Kimi K3.1 V2, GLM-5.3-Flash, and future models)
// while leaving legacy `rdma_gather.{hpp,cu}` and DeepSeek-V4.1's gated-diff contract untouched.
//
// Key capabilities:
//   1. Split-relay on BOTH decode and bulk rings (1.50 B/link vs 2.00 B/link).
//   2. Single-stream CUDA-Graph PDL (zero external event nodes inside capture ->
//      hardware PDL stays active across decode RDMA barriers).
//   3. Zero-own-copy fused AllReduce & Sequence-Parallel RS / AG primitives:
//      - BF16 -> BF16 & BF16 -> FP32 (deterministic rank order 0,1,2,3 in FP32):
//        decode ring zero own copy; bulk ring (>64 KiB) 2-phase Ring RS+AG (0.875 B/link)
//        plus token-aligned zero-bubble streamed RS+AG with per-wave CUDA events.
//      - FP32 -> BF16 (deterministic rank order 0,1,2,3 in FP32 -> rn BF16):
//        decode ring zero own copy; bulk ring (>=64 KiB) 2-phase Ring RS(FP32)+AG(BF16)
//        = 0.6875 B/link vs 1.50 B/link (2.18x less wire, 8x less consumer DRAM, bit-exact!),
//        standalone `reduce_scatter_f32_to_bf16` (0.50 * 4B/elem per link), standalone
//        `allgather_bf16` (0.375 * 2B/elem per link), and token-aligned streamed
//        `allreduce_f32_to_bf16_rs_ag_streamed` with per-wave CUDA events.
//   4. Split-relay AllToAll (0.50 B/link vs 1.50 B/link -> 3.00x less wire).
//   5. Dynamic device-sized row-trimmed gathers (`gather_rows`, `gather_rows2`, plus
//      no-own variants for caller-fused post-block consumers such as GLM `mhc_post_rdma`).
//   6. 1-Warp SM-Free Bulk RDMA Wait (leaves 47.9/48 SMs free for concurrent compute).
//   7. Built-in `RdmaIdleGate` (`coolidle`) futex parking with strict canary & counters.
//
// Pure C++20 header (no CUDA or libibverbs dependency) so host tests compile cleanly.
#pragma once

#include "rdma_gather_plan.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::tp2_serving {

class RdmaIdleGate;

struct RdmaFabricConfig final {
  std::uint32_t rank{};
  std::uint32_t world{4};
  std::size_t max_bytes{std::size_t{2} << 20};  // slot size (decode: 1-2 MiB, bulk: 2-4 MiB)
  std::size_t slots{8};                         // 4..64 (window = slots / 2 for bulk)
  std::size_t devices_per_link{2};              // 1 or 2 PCIe functions per cable
  int cpu{-1};                                  // proxy CPU core (-1: last, -2: second-to-last)
  bool bulk{false};                             // true: multi-chunk pipelined bulk ring
  bool single_stream_pdl{true};                 // true: skip external events during same-stream capture
  bool use_pdl_attr{false};                     // true: launch decode kernels with CUDA PDL attribute
  std::uint64_t sdev_max_bytes{4096ULL};        // decode single-device threshold for tiny payloads
  std::uint32_t bulk_auto_nap_us{200};          // active-phase bulk auto-nap when quiescent (0 disables)
  std::chrono::seconds progress_timeout{300};
  RdmaIdleGate* idle_gate{nullptr};
  std::chrono::microseconds idle_nap{0};
  std::chrono::microseconds idle_linger{2000};
  bool idle_strict{false};
};

// Device-side ring view for caller-fused producer+stage and collect+consume kernels.
struct RdmaFabricDevView final {
  const char* recv_ring{};
  const std::uint64_t* flags{};
  const std::uint64_t* seq{};
  const std::uint64_t* abort_word{};
  std::uint32_t rank{};
  std::uint32_t slots{};
  std::uint64_t max_bytes{};
  // Fused producer+stage fields:
  char* send_ring{};
  std::uint64_t* sizes{};
  std::uint64_t* doorbell{};
  const std::uint64_t* sent{};
  std::uint64_t* seq_mut{};
  unsigned* staged{};
};

// Pure-CPU protocol & layout helpers (unit-tested on host without CUDA/verbs).
namespace rdma_fabric_detail {

inline constexpr std::uint32_t kWorld = 4;
inline constexpr unsigned kSeqBits = 27;
inline constexpr std::uint32_t kSeqMask = (1U << kSeqBits) - 1;
inline constexpr std::uint32_t kSingleDevBit = 1U << 27;
inline constexpr std::uint64_t kRelayWr = std::uint64_t{1} << 63;
inline constexpr std::uint64_t kOpA2ABit = std::uint64_t{1} << 63;

// Immediate layout (32-bit host order -> htonl on wire):
//   bits 30..31: kind (0=gather, 1=a2a_final, 2=a2a_relay_h0, 3=a2a_relay_h1)
//   bits 28..29: origin (0..3)
//   bit  27:     single_dev (1=device 0 only for tiny decode gathers)
//   bits  0..26: seq & 0x07ffffff
[[nodiscard]] constexpr std::uint32_t make_imm(std::uint32_t kind, std::uint32_t origin, std::uint64_t seq,
                                               bool single_dev = false) noexcept {
  return ((kind & 3U) << 30) | ((origin & 3U) << 28) | (single_dev ? kSingleDevBit : 0U) |
         (static_cast<std::uint32_t>(seq) & kSeqMask);
}

struct DecodedImm final {
  std::uint32_t kind{};
  std::uint32_t origin{};
  bool single_dev{};
  std::uint32_t seq_lo{};
};

[[nodiscard]] constexpr DecodedImm decode_imm(std::uint32_t imm) noexcept {
  return {imm >> 30, (imm >> 28) & 3U, (imm & kSingleDevBit) != 0U, imm & kSeqMask};
}

// Reconstruct full 64-bit sequence from 27-bit wrapped low bits around reference sequence `ref`.
// Returns 0 if reconstruction yields non-positive sequence.
[[nodiscard]] constexpr std::uint64_t reconstruct_seq(std::uint64_t ref, std::uint32_t seq_lo) noexcept {
  const std::uint32_t delta_u = (seq_lo - (static_cast<std::uint32_t>(ref) & kSeqMask)) & kSeqMask;
  const std::int32_t diff =
      (delta_u & (1U << (kSeqBits - 1))) != 0U
          ? static_cast<std::int32_t>(delta_u | ~kSeqMask)
          : static_cast<std::int32_t>(delta_u);
  const std::int64_t signed_q = static_cast<std::int64_t>(ref) + static_cast<std::int64_t>(diff);
  return signed_q > 0 ? static_cast<std::uint64_t>(signed_q) : 0ULL;
}

// Elements per chunk for bulk 2-phase RS(FP32)+AG(BF16) (always a multiple of 8 so both
// FP32 bytes = 4*E and BF16 bytes = 2*E are multiples of 16 bytes for uint4/float4 vectors).
[[nodiscard]] constexpr std::size_t f32_to_bf16_rs_ag_chunk_elems(std::size_t slice_elems,
                                                                  std::size_t max_bytes) noexcept {
  const std::size_t max_f32_per_peer = max_bytes / kWorld;
  const std::size_t cap = (max_f32_per_peer / sizeof(float)) & ~std::size_t{7};
  if (cap == 0 || slice_elems == 0) return 0;
  return slice_elems < cap ? slice_elems : cap;
}

// Elements per chunk for standalone bulk Reduce-Scatter FP32 -> BF16 (multiple of 4 so FP32 bytes
// = 4*E is a multiple of 16 bytes for uint4/float4 and BF16 bytes = 2*E is a multiple of 8 bytes for uint2).
[[nodiscard]] constexpr std::size_t f32_to_bf16_rs_chunk_elems(std::size_t slice_elems,
                                                               std::size_t max_bytes) noexcept {
  const std::size_t max_f32_per_peer = max_bytes / kWorld;
  const std::size_t cap = (max_f32_per_peer / sizeof(float)) & ~std::size_t{3};
  if (cap == 0 || slice_elems == 0) return 0;
  return slice_elems < cap ? slice_elems : cap;
}

// Per-chunk byte step for standalone bulk AllGather BF16 (pipelined at max_bytes / 4 so 2 MiB
// payloads fill the 4-deep bulk window cleanly while staying 16-byte aligned).
[[nodiscard]] constexpr std::size_t allgather_bf16_chunk_bytes(std::size_t slice_bytes,
                                                               std::size_t max_bytes) noexcept {
  const std::size_t cap = (max_bytes / kWorld) & ~std::size_t{15};
  if (cap == 0 || slice_bytes == 0) return 0;
  return slice_bytes < cap ? slice_bytes : cap;
}

inline constexpr int kMaxStreamedAgWaves = 16;

// Pure-CPU chunk & wave geometry for token-aligned streamed RS(FP32->BF16) + AG(BF16),
// supporting both even (num_rows % 4 == 0) and uneven (num_rows % 4 != 0) row counts.
struct StreamedRsAgF32Plan final {
  bool valid{};
  int slice_rows{};      // num_rows / 4 (0 when num_rows < 4)
  int tail_rows{};       // num_rows % 4 (0..3 rows reduced via bulk gather-reduce before final AG event)
  int chunk_rows{};      // rows per RS/AG chunk within each rank's slice_rows
  std::size_t chunks{};  // ceil(slice_rows / chunk_rows)
  int num_waves{};       // wave events emitted in [0, kMaxStreamedAgWaves]
  std::array<std::size_t, kMaxStreamedAgWaves> wave_end_chunk{};
  std::array<int, kMaxStreamedAgWaves> wave_row_off{};
  std::array<int, kMaxStreamedAgWaves> wave_row_cnt{};
};

[[nodiscard]] constexpr StreamedRsAgF32Plan plan_f32_to_bf16_rs_ag_streamed(
    int num_rows, int row_elems, std::size_t max_bytes, int max_ag_events) noexcept {
  StreamedRsAgF32Plan p{};
  if (num_rows <= 0 || row_elems <= 0 || (row_elems & 7) != 0 || max_bytes < 256 || (max_bytes % 256) != 0) return p;
  const std::size_t row_f32_bytes = static_cast<std::size_t>(row_elems) * sizeof(float);
  p.slice_rows = num_rows / static_cast<int>(kWorld);
  p.tail_rows = num_rows - p.slice_rows * static_cast<int>(kWorld);
  const int capped_events = max_ag_events > 0 ? (max_ag_events < kMaxStreamedAgWaves ? max_ag_events : kMaxStreamedAgWaves) : 0;
  if (p.slice_rows == 0) {
    // Fewer than 4 rows: all rows handled by bulk gather-reduce; emit 1 wave event if requested so caller drains tail.
    p.valid = true;
    if (capped_events > 0) {
      p.num_waves = 1;
      p.wave_row_off[0] = 0;
      p.wave_row_cnt[0] = 0;
    }
    return p;
  }
  const std::size_t a2a_max = max_bytes / kWorld;
  if (row_f32_bytes > a2a_max) return p;
  const int max_chunk_rows = static_cast<int>(a2a_max / row_f32_bytes);
  int cr = p.slice_rows < max_chunk_rows ? p.slice_rows : max_chunk_rows;
  if (cr >= 32) {
    cr = 32;
  } else if (p.slice_rows >= 4) {
    const int q = (p.slice_rows + 3) / 4;
    if (q < cr) cr = q;
  }
  if (cr < 1) cr = 1;
  p.chunk_rows = cr;
  p.chunks = static_cast<std::size_t>((p.slice_rows + cr - 1) / cr);
  const int chunks_i = static_cast<int>(p.chunks);
  p.num_waves = capped_events > 0 ? (capped_events < chunks_i ? capped_events : chunks_i) : 0;
  for (int wi = 0; wi < p.num_waves; ++wi) {
    const std::size_t c0 = (static_cast<std::size_t>(wi) * p.chunks) / static_cast<std::size_t>(p.num_waves);
    const std::size_t c1 = (static_cast<std::size_t>(wi + 1) * p.chunks) / static_cast<std::size_t>(p.num_waves);
    p.wave_end_chunk[static_cast<std::size_t>(wi)] = c1 - 1;
    const int r0 = static_cast<int>(c0) * cr;
    const int r1_raw = static_cast<int>(c1) * cr;
    const int r1 = r1_raw < p.slice_rows ? r1_raw : p.slice_rows;
    p.wave_row_off[static_cast<std::size_t>(wi)] = r0;
    p.wave_row_cnt[static_cast<std::size_t>(wi)] = r1 - r0;
  }
  p.valid = true;
  return p;
}

inline void validate_config(const RdmaFabricConfig& config) {
  if (config.world != kWorld || config.rank >= kWorld)
    throw std::runtime_error("RdmaFabric: requires world == 4 and rank < 4");
  if (config.max_bytes < 256 || (config.max_bytes % 256) != 0)
    throw std::runtime_error("RdmaFabric: max_bytes must be a multiple of 256");
  if (config.slots < 4 || config.slots > 64)
    throw std::runtime_error("RdmaFabric: slots must be 4..64");
  if (config.devices_per_link < 1 || config.devices_per_link > 2)
    throw std::runtime_error("RdmaFabric: devices_per_link must be 1 or 2");
}

}  // namespace rdma_fabric_detail

class RdmaFabric {
 public:
  virtual ~RdmaFabric() = default;

  // Bootstrap lifecycle (compatible with `rdma_gather_plan.hpp` `RdmaPlan`).
  [[nodiscard]] virtual std::vector<RdmaAddress> addresses() const = 0;
  [[nodiscard]] virtual std::vector<std::byte> open(
      const RdmaPlan& plan, const std::vector<std::vector<RdmaAddress>>& addresses) = 0;
  virtual void connect(const std::vector<std::vector<std::byte>>& infos) = 0;
  virtual void start() = 0;

  // All-Gather: output + p * bytes receives rank p's `bytes` input (p = 0..3).
  [[nodiscard]] virtual bool gather(const void* input, void* output, std::size_t bytes,
                                    void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_begin(const void* input, void* output, std::size_t bytes,
                                          void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_end(const void* input, void* output, std::size_t bytes,
                                        void* stream) noexcept = 0;

  // Dynamic device-sized row-trimmed gathers (decode ring, 16-byte aligned rows):
  //   - `gather_rows`: moves only first clamp(*rows, 1..bytes/row_bytes) rows.
  //   - `gather_rows2`: moves packed [0, *rows0) and [row1_at, row1_at + *rows1) and scatters back.
  [[nodiscard]] virtual bool gather_rows(const void* input, void* output, std::size_t bytes, std::size_t row_bytes,
                                         const int* rows, void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_rows2(const void* input, void* output, std::size_t bytes, std::size_t row_bytes,
                                          const int* rows0, const int* rows1, std::size_t row1_at,
                                          void* stream) noexcept = 0;

  // No-own-copy staging variants for caller-fused collect+consume kernels (pair with `end_fused()`):
  [[nodiscard]] virtual bool gather_rows_begin_no_own(const void* input, std::size_t bytes, std::size_t row_bytes,
                                                      const int* rows, void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_rows2_begin_no_own(const void* input, std::size_t bytes, std::size_t row_bytes,
                                                       const int* rows0, const int* rows1, std::size_t row1_at,
                                                       void* stream) noexcept = 0;

  // BF16 All-Reduce (in -> out_bf16, deterministic rank order 0,1,2,3 in FP32):
  //   - Decode ring (bytes % 16 == 0, bytes <= max_bytes): zero own copy + fused collect-sum.
  //   - Bulk ring (bytes % 64 == 0, bytes >= 64 KiB): 2-phase Ring RS+AG (0.875 B/link, in-place safe!).
  [[nodiscard]] virtual bool allreduce_bf16(const void* input, void* output_bf16, std::size_t bytes,
                                            void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_begin(const void* input, std::size_t bytes,
                                                  void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_end(const void* input, void* output_bf16, std::size_t bytes,
                                                void* stream) noexcept = 0;

  // Token-aligned zero-bubble pipelined RS+AG with per-wave completion events (for streaming overlap).
  struct AgWaveRange {
    int row_off;
    int row_cnt;
  };
  [[nodiscard]] virtual bool allreduce_bf16_rs_ag_streamed(
      const void* input, void* output_bf16, int num_rows, int row_bytes, void* stream,
      void* ev_rs, void** ev_ag, AgWaveRange* ag_ranges, int max_ag_events, int* out_num_ag) noexcept = 0;

  // Decode-ring BF16 -> FP32 All-Reduce (exact FP32 sum in rank order 0,1,2,3, zero BF16 rounding).
  [[nodiscard]] virtual bool allreduce_bf16_to_f32(const void* input_bf16, float* output_f32,
                                                   std::size_t bytes_bf16, void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_to_f32_begin(const void* input_bf16, std::size_t bytes_bf16,
                                                         void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_to_f32_end(const void* input_bf16, float* output_f32,
                                                       std::size_t bytes_bf16, void* stream) noexcept = 0;

  // Exact FP32 -> BF16 All-Reduce (sums (((p0 + p1) + p2) + p3) in rank order 0,1,2,3, then rn -> BF16):
  //   - Decode ring (num_elems % 4 == 0, num_elems * 4 <= max_bytes): zero own copy + fused collect-sum.
  //   - Bulk ring (num_elems >= 16384 && num_elems % 32 == 0): 2-phase Ring RS(FP32)+AG(BF16) = 0.6875 B/link!
  //   - Bulk ring (smaller num_elems, num_elems % 4 == 0): chunked gather + fused collect-sum.
  [[nodiscard]] virtual bool allreduce_f32_to_bf16(const float* input_f32, void* output_bf16,
                                                   std::size_t num_elems, void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_f32_to_bf16_begin(const float* input_f32, std::size_t num_elems,
                                                         void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_f32_to_bf16_end(const float* input_f32, void* output_bf16,
                                                       std::size_t num_elems, void* stream) noexcept = 0;

  // Exact FP32 -> BF16 Reduce-Scatter (sums (((p0 + p1) + p2) + p3) in rank order 0,1,2,3, then rn -> BF16
  // into this rank's owned [num_elems / 4] BF16 slice).
  //   - input_f32: [num_elems] FP32 (16-byte aligned; num_elems % 16 == 0; disjoint from output_bf16_slice).
  //   - output_bf16_slice: [num_elems / 4] BF16 (8-byte aligned).
  //   - Wire traffic: 0.50 * (num_elems * 4B) per link (Split-Relay A2A).
  [[nodiscard]] virtual bool reduce_scatter_f32_to_bf16(const float* input_f32, void* output_bf16_slice,
                                                        std::size_t num_elems, void* stream) noexcept = 0;

  // BF16 All-Gather: gathers each rank's `slice_elems` BF16 slice into `output_bf16` ([4 * slice_elems] BF16,
  // rank p's slice at `output_bf16 + p * slice_elems`). Supports in-place zero-own-copy when
  // `input_bf16_slice == output_bf16 + rank * slice_elems`.
  //   - Wire traffic: 0.375 * (4 * slice_elems * 2B) per link (Split-Relay).
  [[nodiscard]] virtual bool allgather_bf16(const void* input_bf16_slice, void* output_bf16,
                                            std::size_t slice_elems, void* stream) noexcept = 0;

  // Token-aligned zero-bubble pipelined RS(FP32->BF16) + AG(BF16) with per-wave CUDA events (bulk ring).
  // Sums (((p0 + p1) + p2) + p3) in FP32 in deterministic rank order 0,1,2,3, then rn -> BF16.
  //   - input_f32: [num_rows, row_elems] FP32 (16-byte aligned; disjoint from output_bf16).
  //   - output_bf16: [num_rows, row_elems] BF16 (16-byte aligned; row_elems % 8 == 0).
  //   - Supports BOTH even (num_rows % 4 == 0) and uneven (num_rows % 4 != 0) row counts:
  //     * `ev_rs` fires when this rank's owned [rank*slice, (rank+1)*slice) rows are ready (slice = num_rows / 4).
  //     * `ev_ag[wi]` fires when remote peers' sub-slices [p*slice + r0, +r_cnt) are ready (`ag_ranges[wi]`).
  //     * Any tail rows [4*slice, num_rows) (1..3 rows) are reduced before the final `ev_ag[*out_num_ag - 1]` fires.
  [[nodiscard]] virtual bool allreduce_f32_to_bf16_rs_ag_streamed(
      const float* input_f32, void* output_bf16, int num_rows, int row_elems, void* stream,
      void* ev_rs, void** ev_ag, AgWaveRange* ag_ranges, int max_ag_events, int* out_num_ag) noexcept = 0;

  // Device-side ring view + stream bookkeeping for caller-fused stage/collect kernels.
  [[nodiscard]] virtual RdmaFabricDevView dev_view() const noexcept = 0;
  [[nodiscard]] virtual bool begin_fused(void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_begin_no_own(const void* input, std::size_t bytes,
                                                 void* stream) noexcept = 0;
  [[nodiscard]] virtual bool alltoall_begin_no_own(const void* input, std::size_t slice_bytes,
                                                   void* stream) noexcept = 0;
  [[nodiscard]] virtual bool end_fused(void* stream) noexcept = 0;

  // Split-Relay All-to-All: input[d * slice_bytes] -> rank d; output[p * slice_bytes] <- rank p.
  [[nodiscard]] virtual bool alltoall(const void* input, void* output, std::size_t slice_bytes,
                                      void* stream) noexcept = 0;
  [[nodiscard]] virtual bool alltoall_begin(const void* input, void* output, std::size_t slice_bytes,
                                            void* stream) noexcept = 0;
  [[nodiscard]] virtual bool alltoall_end(void* output, std::size_t slice_bytes,
                                          void* stream) noexcept = 0;

  virtual void abort(const char* why) noexcept = 0;
  [[nodiscard]] virtual std::string failure() const = 0;
  [[nodiscard]] virtual const RdmaFabricConfig& config() const noexcept = 0;
  [[nodiscard]] virtual std::size_t max_bytes() const noexcept = 0;
  [[nodiscard]] virtual std::size_t pinned_bytes() const noexcept = 0;
  [[nodiscard]] virtual std::string describe() const = 0;
};

[[nodiscard]] std::unique_ptr<RdmaFabric> create_rdma_fabric(const RdmaFabricConfig& config);

}  // namespace mirage::tp2_serving
