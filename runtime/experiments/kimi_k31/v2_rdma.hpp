#pragma once
// Mirage Kimi K3.1 V2 High-Throughput Dual-Rail RoCE Ring (`world == 4`).
//
// Dedicated self-contained collective engine for Kimi V2 that leaves
// `runtime/modules/tp2_serving/rdma_gather.{hpp,cu}` 100% untouched.
//
// Capabilities over standard RdmaGather:
//   1. Split-relay on BOTH decode and bulk rings (1.50 B/link vs 2.00 B/link).
//   2. Single-stream CUDA-Graph PDL (zero external event nodes inside capture ->
//      hardware PDL stays active across all ~418 decode RDMA barriers).
//   3. Zero-copy-own fused `allreduce_bf16` and `allreduce_bf16_to_f32`:
//      - Decode ring: stages `in` with `own=nullptr`, collects & sums `in` + 3 peers
//        directly in rank order 0,1,2,3 (eliminates own copy + 4x recv scratch).
//      - Bulk ring (>64 KiB): 2-phase Ring ReduceScatter (alltoall + fused BF16 sum)
//        + in-place AllGather -> 0.875 B/link vs 1.50 B/link (1.71x less wire, 4x less DRAM!).
//   4. Split-relay `alltoall` (`slice_bytes` per peer, [4][slice_bytes] -> [4][slice_bytes]):
//      - 2.0 S = 0.50 B/link vs 1.50 B/link -> 3.00x less wire for DSA O+LSE!
#include "rdma_gather_plan.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mirage::tp2_serving {
class RdmaIdleGate;
}  // namespace mirage::tp2_serving

namespace mirage::k31::v2 {

struct V2RdmaConfig final {
  std::uint32_t rank{};
  std::uint32_t world{4};
  std::size_t max_bytes{std::size_t{2} << 20};  // slot size (decode: 2 MiB, bulk: 4 MiB)
  std::size_t slots{8};                         // 4..64 (window = slots / 2 for bulk)
  std::size_t devices_per_link{2};              // 1 or 2 PCIe functions per cable
  int cpu{-1};                                  // proxy CPU core (-1: last, -2: second-to-last)
  bool bulk{false};                             // true: multi-chunk pipelined bulk ring
  bool single_stream_pdl{true};                 // true: skip external events during capture on same stream
  bool use_pdl_attr{false};                     // true: emit CUDA PDL launch attribute (opt-in via MIRAGE_GLM53_PDL=1)
  std::chrono::seconds progress_timeout{300};
  mirage::tp2_serving::RdmaIdleGate* idle_gate{nullptr};
  std::chrono::microseconds idle_nap{0};
  std::chrono::microseconds idle_linger{2000};
  bool idle_strict{false};
};

struct V2RingDevView final {
  const char* recv_ring{};
  const std::uint64_t* flags{};
  const std::uint64_t* seq{};
  const std::uint64_t* abort_word{};
  std::uint32_t rank{};
  std::uint32_t slots{};
  std::uint64_t max_bytes{};
  // Wave-6C fused stage fields (for caller-fused producer+stage kernels):
  char* send_ring{};
  std::uint64_t* sizes{};
  std::uint64_t* doorbell{};
  const std::uint64_t* sent{};
  std::uint64_t* seq_mut{};
  unsigned* staged{};
};

class V2RdmaRing {
 public:
  virtual ~V2RdmaRing() = default;

  [[nodiscard]] virtual std::vector<mirage::tp2_serving::RdmaAddress> addresses() const = 0;
  [[nodiscard]] virtual std::vector<std::byte> open(
      const mirage::tp2_serving::RdmaPlan& plan,
      const std::vector<std::vector<mirage::tp2_serving::RdmaAddress>>& addresses) = 0;
  virtual void connect(const std::vector<std::vector<std::byte>>& infos) = 0;
  virtual void start() = 0;

  // All-Gather: output + p * bytes receives rank p's `bytes` input (p = 0..3).
  [[nodiscard]] virtual bool gather(const void* input, void* output, std::size_t bytes,
                                    void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_begin(const void* input, void* output, std::size_t bytes,
                                          void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_end(const void* input, void* output, std::size_t bytes,
                                        void* stream) noexcept = 0;

  // BF16 All-Reduce (in -> out_bf16, deterministic rank order 0,1,2,3 in FP32):
  //   - Decode ring (bytes % 16 == 0, bytes <= max_bytes): zero own copy + fused collect-sum.
  //   - Bulk ring (bytes % 64 == 0, bytes > 64 KiB): 2-phase Ring RS+AG (0.875 B/link, in-place safe!).
  //   - Split-phase begin/end (decode ring): caller must keep `input` unmodified until `_end`.
  [[nodiscard]] virtual bool allreduce_bf16(const void* input, void* output_bf16, std::size_t bytes,
                                            void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_begin(const void* input, std::size_t bytes,
                                                  void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_end(const void* input, void* output_bf16, std::size_t bytes,
                                                void* stream) noexcept = 0;

  // Wave-6D Token-Aligned Zero-Bubble Pipelined RS+AG with per-wave completion events!
  // Records `ev_rs` (cudaEvent_t) once rank's own slice [rank*slice_rows .. (rank+1)*slice_rows) is reduced,
  // and `ev_ag[w]` once AG wave `w` completes across the 3 peers (covering [row_off .. row_off + row_cnt) in each peer).
  struct AgWaveRange {
    int row_off;
    int row_cnt;
  };
  [[nodiscard]] virtual bool allreduce_bf16_rs_ag_streamed(
      const void* input, void* output_bf16, int num_rows, int row_bytes, void* stream,
      void* ev_rs, void** ev_ag, AgWaveRange* ag_ranges, int max_ag_events, int* out_num_ag) noexcept = 0;

  // Decode-ring BF16 -> FP32 All-Reduce (exact FP32 sum in rank order 0,1,2,3, zero BF16 rounding!):
  //   bytes_bf16 = num_elements * 2 (must be multiple of 16 and <= max_bytes).
  //   output_f32 holds `bytes_bf16 / 2` floats (2 * bytes_bf16 bytes).
  [[nodiscard]] virtual bool allreduce_bf16_to_f32(const void* input_bf16, float* output_f32,
                                                   std::size_t bytes_bf16, void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_to_f32_begin(const void* input_bf16, std::size_t bytes_bf16,
                                                         void* stream) noexcept = 0;
  [[nodiscard]] virtual bool allreduce_bf16_to_f32_end(const void* input_bf16, float* output_f32,
                                                       std::size_t bytes_bf16, void* stream) noexcept = 0;

  // Device-side ring view + stream bookkeeping for caller-fused stage/collect kernels.
  [[nodiscard]] virtual V2RingDevView dev_view() const noexcept = 0;
  [[nodiscard]] virtual bool begin_fused(void* stream) noexcept = 0;
  [[nodiscard]] virtual bool gather_begin_no_own(const void* input, std::size_t bytes,
                                                 void* stream) noexcept = 0;
  [[nodiscard]] virtual bool alltoall_begin_no_own(const void* input, std::size_t slice_bytes,
                                                   void* stream) noexcept = 0;
  [[nodiscard]] virtual bool end_fused(void* stream) noexcept = 0;

  // All-to-All: input[d * slice_bytes] sent to rank d; output[p * slice_bytes] received from rank p.
  // slice_bytes must be a multiple of 16 bytes (decode: <= max_bytes / 4; bulk: arbitrary size).
  [[nodiscard]] virtual bool alltoall(const void* input, void* output, std::size_t slice_bytes,
                                      void* stream) noexcept = 0;
  [[nodiscard]] virtual bool alltoall_begin(const void* input, void* output, std::size_t slice_bytes,
                                            void* stream) noexcept = 0;
  [[nodiscard]] virtual bool alltoall_end(void* output, std::size_t slice_bytes,
                                          void* stream) noexcept = 0;

  virtual void abort(const char* why) noexcept = 0;
  [[nodiscard]] virtual std::string failure() const = 0;
  [[nodiscard]] virtual const V2RdmaConfig& config() const noexcept = 0;
  [[nodiscard]] virtual std::size_t pinned_bytes() const noexcept = 0;
  [[nodiscard]] virtual std::string describe() const = 0;
};

[[nodiscard]] std::unique_ptr<V2RdmaRing> create_v2_rdma_ring(const V2RdmaConfig& config);

}  // namespace mirage::k31::v2
