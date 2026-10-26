#include "mirage/backends/deepseek_v41_ffn/prefill_engram_v41.h"

#include "deepseek_v41_ffn_engram_quant.hpp"
#include "deepseek_v41_ffn_engram_wkv.hpp"
#include "deepseek_v41_ffn_glue.hpp"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

// The few-row twin of the admitted fp8_gemm cubins (cuda/prefill_gemv_rows_v41.cu,
// compiled into mirage_deepseek_v41_ffn_plugin; prefill_internal_v41.hpp):
// cudaErrorInvalidValue = not launched (shape, alignment or its switch).
namespace mirage_v41_prefill {
cudaError_t fp8_gemv_rows(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c,
                          long long ldc, int split, long long split_stride, int rows, int n, int k,
                          cudaStream_t stream);
cudaError_t engram_kv_parts(const void* staging, int rows, int world, void* kv, cudaStream_t stream);
}  // namespace mirage_v41_prefill

namespace {
namespace e = mirage::backends::deepseek_v41_ffn::embedded;

constexpr int kColumns = 24 * 256;      // Engram embedding per row
constexpr int kScaleBlocks = kColumns / 32;
constexpr int kKv = 5 * 5120;           // 4 keys + value
constexpr unsigned kWkvTiles = kKv / 128;
constexpr int kMaxRows = 65'535;        // gridDim.y of the dequant launch

// V1: up to 8 (A1d: 16) rows (verify spans) the wkv GEMM runs as the few-row twin of the
// admitted cubin (fp8_gemv_m1's schedule with the rows in the MMA row slots:
// per element the cubin's chain, bit for bit; the 157 MB weight is read once at
// ~230 GB/s instead of the cubin's 200 CTAs at ~114 GB/s, 1.38 -> ~0.7 ms).
// MIRAGE_V41_SPAN_ENGRAM_GEMV=0 keeps the cubin.
// A1d: up to 16 rows (16-row verify spans; the twin streams A through its ring
// above 8 rows, same chains). MIRAGE_V41_ENGRAM_SPLIT_ROWS16=0: 8, as before
// (9..16-row spans then take the replicated cubin GEMM).
int gemv_max_rows() noexcept {
  static const int rows = [] {
    const char* value = std::getenv("MIRAGE_V41_ENGRAM_SPLIT_ROWS16");
    return value != nullptr && value[0] == '0' && value[1] == '\0' ? 8 : 16;
  }();
  return rows;
}
bool gemv_rows_enabled() noexcept {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_ENGRAM_GEMV");
    return value == nullptr || !(value[0] == '0' && value[1] == '\0');
  }();
  return on;
}

constexpr unsigned long long align256(unsigned long long value) { return (value + 255) & ~255ULL; }

// V3: the wkv GEMM split by output columns over the TP ranks (rows <= 8, the
// few-row twin): each rank reads 157 MB / world of the weight instead of all
// of it; the parts are all-gathered (a copy) and laid out as kv. Needs the twin
// (MIRAGE_V41_SPAN_ENGRAM_GEMV and MIRAGE_V41_PREFILL_GEMV_ROWS not 0);
// MIRAGE_V41_SPAN_ENGRAM_SPLIT=0 keeps the replicated GEMM.
bool split_enabled() noexcept {
  static const bool on = [] {
    const char* split = std::getenv("MIRAGE_V41_SPAN_ENGRAM_SPLIT");
    const char* rows = std::getenv("MIRAGE_V41_PREFILL_GEMV_ROWS");
    return (split == nullptr || !(split[0] == '0' && split[1] == '\0')) && (rows == nullptr || rows[0] != '0');
  }();
  return on && gemv_rows_enabled();
}

struct Views {
  CUdeviceptr quantized, scales, kv, gates;
  unsigned long long bytes;
};
Views views(CUdeviceptr base, int rows) {
  const auto r = static_cast<unsigned long long>(rows);
  Views v{};
  unsigned long long at = 0;
  v.quantized = base + at;
  at = align256(at + r * kColumns);
  v.scales = base + at;
  at = align256(at + r * kScaleBlocks);
  v.kv = base + at;
  at = align256(at + r * kKv * 2);
  v.gates = base + at;
  at = align256(at + r * 4 * sizeof(float));
  v.bytes = at;
  return v;
}

bool load(CUmodule& module, const unsigned char* image) {
  return cuModuleLoadData(&module, image) == CUDA_SUCCESS && module != nullptr;
}
bool function(CUmodule module, CUfunction& out, const char* name, int shared_bytes) {
  return cuModuleGetFunction(&out, module, name) == CUDA_SUCCESS && out != nullptr &&
         cuFuncLoad(out) == CUDA_SUCCESS &&
         (shared_bytes == 0 ||
          cuFuncSetAttribute(out, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes) ==
              CUDA_SUCCESS);
}

}  // namespace

struct MirageV41PrefillEngram {
  CUmodule glue{}, quant_module{}, wkv_module{};
  CUfunction dequant{}, gate{}, quant{}, wkv{};
  ~MirageV41PrefillEngram() {
    for (CUmodule module : {glue, quant_module, wkv_module})
      if (module != nullptr) cuModuleUnload(module);
  }
};

extern "C" MirageV41PrefillEngram* mirage_v41_prefill_engram_create(const char** reason) {
  auto* engram = new (std::nothrow) MirageV41PrefillEngram{};
  const auto failed = [&](const char* text) -> MirageV41PrefillEngram* {
    if (reason != nullptr) *reason = text;
    delete engram;
    return nullptr;
  };
  if (engram == nullptr) return failed("Engram prefill handle allocation failed");
  CUcontext context{};
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
    return failed("Engram prefill needs a current CUDA context");
  // Same functions and dynamic shared memory settings as the Plugin's C1 path.
  if (!load(engram->glue, e::glue_cubin) ||
      !function(engram->glue, engram->dequant, "deepseek_v41_engram_dequantize_rows", 0) ||
      !function(engram->glue, engram->gate, "deepseek_v41_engram_gate", 0) ||
      !load(engram->quant_module, e::engram_quant_cubin) ||
      !function(engram->quant_module, engram->quant, "act_quant_kernel__kernel", 2048) ||
      !load(engram->wkv_module, e::engram_wkv_cubin) ||
      !function(engram->wkv_module, engram->wkv, "fp8_gemm_kernel__kernel", 10240))
    return failed("Engram prefill cubin load failed");
  return engram;
}

extern "C" void mirage_v41_prefill_engram_destroy(MirageV41PrefillEngram* engram) { delete engram; }

extern "C" cudaError_t mirage_v41_prefill_engram_rows(const MirageV41PrefillEngram* engram,
                                                      const void* weight, const void* scale,
                                                      int rows, void* out, cudaStream_t stream) {
  if (engram == nullptr || weight == nullptr || scale == nullptr || out == nullptr || rows < 1 ||
      rows > kMaxRows)
    return cudaErrorInvalidValue;
  auto row_weight = reinterpret_cast<CUdeviceptr>(weight);
  auto row_scale = reinterpret_cast<CUdeviceptr>(scale);
  auto embed = reinterpret_cast<CUdeviceptr>(out);
  std::array<void*, 3> arguments{&row_weight, &row_scale, &embed};
  return cuLaunchKernel(engram->dequant, 24, static_cast<unsigned>(rows), 1, 256, 1, 1, 0,
                        reinterpret_cast<CUstream>(stream), arguments.data(), nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}

extern "C" unsigned long long mirage_v41_prefill_engram_workspace(int max_rows) {
  return max_rows < 1 ? 0 : views(0, max_rows).bytes;
}

namespace {
// The split's gather staging, bf16 [world][rows][25600 / world], right after
// the call's views (the workspace a prefill binding sizes for its sub-chunk
// rows has room for it at <= 8 rows).
constexpr unsigned long long parts_bytes(int rows) { return static_cast<unsigned long long>(rows) * kKv * 2; }
bool split_admitted(const MirageV41PrefillEngramV1* args, int rank, int world) {
  return args != nullptr && split_enabled() && args->rows >= 1 && args->rows <= gemv_max_rows() && world >= 2 &&
         rank >= 0 && rank < world && kKv % (32 * world) == 0 && args->workspace != nullptr &&
         reinterpret_cast<std::uintptr_t>(args->workspace) % 256 == 0 &&
         args->workspace_bytes >= views(0, args->rows).bytes + parts_bytes(args->rows) &&
         reinterpret_cast<std::uintptr_t>(args->wkv) % 16 == 0 &&
         reinterpret_cast<std::uintptr_t>(args->wkv_scale) % 4 == 0;
}
}  // namespace

extern "C" void* mirage_v41_prefill_engram_parts(void* workspace, int rows) {
  if (workspace == nullptr || rows < 1) return nullptr;
  return static_cast<unsigned char*>(workspace) + views(0, rows).bytes;
}

extern "C" void mirage_v41_prefill_engram_views(void* workspace, int rows, void** kv, float** gates) {
  const Views v = views(reinterpret_cast<CUdeviceptr>(workspace), rows < 1 ? 1 : rows);
  if (kv != nullptr) *kv = reinterpret_cast<void*>(v.kv);
  if (gates != nullptr) *gates = reinterpret_cast<float*>(v.gates);
}

extern "C" cudaError_t mirage_v41_prefill_engram_gate(const MirageV41PrefillEngram* engram,
                                                      const MirageV41PrefillEngramV1* args,
                                                      cudaStream_t stream) {
  if (engram == nullptr || args == nullptr || args->rows < 1 || args->rows > kMaxRows ||
      args->table_rows == nullptr || args->hc == nullptr || args->wkv == nullptr ||
      args->wkv_scale == nullptr || args->q_weight == nullptr || args->k_weight == nullptr ||
      args->workspace == nullptr ||
      reinterpret_cast<std::uintptr_t>(args->workspace) % 256 != 0 ||
      args->workspace_bytes < mirage_v41_prefill_engram_workspace(args->rows))
    return cudaErrorInvalidValue;
  const auto launch_stream = reinterpret_cast<CUstream>(stream);
  const auto rows = static_cast<unsigned>(args->rows);
  const Views v = views(reinterpret_cast<CUdeviceptr>(args->workspace), args->rows);
  auto embed = reinterpret_cast<CUdeviceptr>(args->table_rows);
  auto quantized = v.quantized, scales = v.scales, kv = v.kv, gates = v.gates;
  auto wkv = reinterpret_cast<CUdeviceptr>(args->wkv);
  auto wkv_scale = reinterpret_cast<CUdeviceptr>(args->wkv_scale);
  auto q = reinterpret_cast<CUdeviceptr>(args->q_weight);
  auto k = reinterpret_cast<CUdeviceptr>(args->k_weight);
  auto hc = reinterpret_cast<CUdeviceptr>(args->hc);
  int m = args->rows;
  // act_quant: one 32-row x 32-column tile per block; rows beyond M are masked.
  std::array<void*, 4> quant_arguments{&scales, &embed, &quantized, &m};
  // wkv: 32 x 128 tiles over a rasterized (N tiles, M tiles) grid.
  std::array<void*, 6> wkv_arguments{&quantized, &wkv, &kv, &scales, &wkv_scale, &m};
  // gate: one (row, copy) per block at the C1 geometry; x and output alias.
  std::array<void*, 6> gate_arguments{&hc, &kv, &q, &k, &gates, &hc};
  if (cuLaunchKernel(engram->quant, (rows + 31) / 32, kScaleBlocks, 1, 128, 1, 1, 2048, launch_stream,
                     quant_arguments.data(), nullptr) != CUDA_SUCCESS)
    return cudaErrorLaunchFailure;
  // kv [rows][25600] = quantized [rows][6144] x wkv^T (row-major scales [rows][192]).
  cudaError_t twin = cudaErrorInvalidValue;
  if (args->rows <= gemv_max_rows() && gemv_rows_enabled())
    twin = mirage_v41_prefill::fp8_gemv_rows(
        reinterpret_cast<const void*>(quantized), reinterpret_cast<const void*>(scales), args->wkv,
        args->wkv_scale, reinterpret_cast<void*>(kv), kKv, kKv, 0, args->rows, kKv, kColumns, stream);
  if (twin != cudaSuccess && twin != cudaErrorInvalidValue) return twin;
  if (twin == cudaErrorInvalidValue &&
      cuLaunchKernel(engram->wkv, kWkvTiles, (rows + 31) / 32, 1, 128, 1, 1, 10240, launch_stream,
                     wkv_arguments.data(), nullptr) != CUDA_SUCCESS)
    return cudaErrorLaunchFailure;
  return cuLaunchKernel(engram->gate, 4 * rows, 1, 1, 128, 1, 1, 0, launch_stream, gate_arguments.data(),
                        nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}

namespace {
cudaError_t engram_quant(const MirageV41PrefillEngram* engram, const MirageV41PrefillEngramV1* args, const Views& v,
                         CUstream stream) {
  auto embed = reinterpret_cast<CUdeviceptr>(args->table_rows);
  auto quantized = v.quantized, scales = v.scales;
  int m = args->rows;
  std::array<void*, 4> quant_arguments{&scales, &embed, &quantized, &m};
  return cuLaunchKernel(engram->quant, (static_cast<unsigned>(m) + 31) / 32, kScaleBlocks, 1, 128, 1, 1, 2048, stream,
                        quant_arguments.data(), nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}
cudaError_t engram_gate_only(const MirageV41PrefillEngram* engram, const MirageV41PrefillEngramV1* args,
                             const Views& v, CUstream stream) {
  auto hc = reinterpret_cast<CUdeviceptr>(args->hc);
  auto kv = v.kv, gates = v.gates;
  auto q = reinterpret_cast<CUdeviceptr>(args->q_weight);
  auto k = reinterpret_cast<CUdeviceptr>(args->k_weight);
  std::array<void*, 6> gate_arguments{&hc, &kv, &q, &k, &gates, &hc};
  return cuLaunchKernel(engram->gate, 4 * static_cast<unsigned>(args->rows), 1, 1, 128, 1, 1, 0, stream,
                        gate_arguments.data(), nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}
bool gate_args_valid(const MirageV41PrefillEngram* engram, const MirageV41PrefillEngramV1* args) {
  return engram != nullptr && args != nullptr && args->table_rows != nullptr && args->hc != nullptr &&
         args->wkv != nullptr && args->wkv_scale != nullptr && args->q_weight != nullptr &&
         args->k_weight != nullptr;
}
}  // namespace

extern "C" cudaError_t mirage_v41_prefill_engram_wkv_part(const MirageV41PrefillEngram* engram,
                                                          const MirageV41PrefillEngramV1* args, int rank, int world,
                                                          cudaStream_t stream) {
  // Everything checked before the first launch: cudaErrorInvalidValue means
  // nothing ran (the caller keeps the replicated gate; the inputs that decide
  // are equal on every rank, so the ranks decide alike).
  if (!gate_args_valid(engram, args) || !split_admitted(args, rank, world)) return cudaErrorInvalidValue;
  const Views v = views(reinterpret_cast<CUdeviceptr>(args->workspace), args->rows);
  if (const auto status = engram_quant(engram, args, v, reinterpret_cast<CUstream>(stream)); status != cudaSuccess)
    return status;
  const int part = kKv / world;
  const auto* wkv = static_cast<const unsigned char*>(args->wkv) + static_cast<std::size_t>(rank) * part * kColumns;
  const auto* wkv_scale =
      static_cast<const unsigned char*>(args->wkv_scale) + static_cast<std::size_t>(rank) * (part / 32) * kScaleBlocks;
  auto* staging = static_cast<unsigned char*>(mirage_v41_prefill_engram_parts(args->workspace, args->rows)) +
                  static_cast<std::size_t>(rank) * args->rows * part * 2;
  const cudaError_t twin = mirage_v41_prefill::fp8_gemv_rows(
      reinterpret_cast<const void*>(v.quantized), reinterpret_cast<const void*>(v.scales), wkv, wkv_scale, staging,
      part, part, 0, args->rows, part, kColumns, stream);
  // Admitted above: an InvalidValue here is a contract break, not a fallback.
  return twin == cudaErrorInvalidValue ? cudaErrorLaunchFailure : twin;
}

extern "C" cudaError_t mirage_v41_prefill_engram_gate_parts(const MirageV41PrefillEngram* engram,
                                                            const MirageV41PrefillEngramV1* args, int world,
                                                            cudaStream_t stream) {
  if (!gate_args_valid(engram, args) || !split_admitted(args, 0, world)) return cudaErrorInvalidValue;
  const Views v = views(reinterpret_cast<CUdeviceptr>(args->workspace), args->rows);
  if (const auto status = mirage_v41_prefill::engram_kv_parts(
          mirage_v41_prefill_engram_parts(args->workspace, args->rows), args->rows, world,
          reinterpret_cast<void*>(v.kv), stream);
      status != cudaSuccess)
    return status == cudaErrorInvalidValue ? cudaErrorLaunchFailure : status;
  return engram_gate_only(engram, args, v, reinterpret_cast<CUstream>(stream));
}
