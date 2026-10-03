// Per-layer prefill-attention benchmark (one GPU, TP2 rank-local shapes).
//
// Runs mirage_deepseek_v4_prefill_attention (src/prefill_layer.cu) for a chunk
// of M tokens at positions p0 .. p0 + M - 1 on random weights of the real
// (TP2 rank-local) shapes, with an event after every stage, and prints
// per-stage medians. The TP2 all-reduce of the attention output is not run
// (single GPU); its payload is printed. The serving WO-A quant is the admitted
// Triton cubin from --reports.
// Usage: prefill_attention_bench --reports DIR [--rows 128,512,2048]
//        [--ratio 0,4,128] [--context C] [--iterations N]
#include "../src/prefill_layer.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_prepare();
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_prepare();
extern "C" cudaError_t mirage_deepseek_v4_prefill_wo_prepare();

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " (driver)");
}

__device__ std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
__global__ void fill_bf16(__nv_bfloat16* p, long long n, std::uint64_t seed, float scale) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t z = mix(seed + static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
  const float u = static_cast<float>((z >> 40) & 0xffffff) * 0x1p-24F;
  const float v = static_cast<float>((z >> 16) & 0xffffff) * 0x1p-24F;
  p[i] = __float2bfloat16_rn((u + v - 1.0F) * 2.4F * scale);
}
__global__ void fill_u8(std::uint8_t* p, long long n, std::uint64_t seed, int low, int span) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t z = mix(seed + static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
  int b = static_cast<int>(z & 0xff);
  if (span) b = low + static_cast<int>(z % static_cast<std::uint64_t>(span));
  else if ((b & 0x7f) == 0x7f) b ^= 1;  // no E4M3 NaN
  p[i] = static_cast<std::uint8_t>(b);
}
__global__ void fill_f32(float* p, long long n, std::uint64_t seed, float scale) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t z = mix(seed + static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
  p[i] = (static_cast<float>(z & 0xffffff) * 0x1p-23F - 1.0F) * scale;
}

struct Dev {
  void* p{};
  Dev() = default;
  explicit Dev(std::size_t n) {
    check(cudaMalloc(&p, n ? n : 16), "cudaMalloc");
    check(cudaMemset(p, 0, n ? n : 16), "memset");
  }
  ~Dev() { if (p) cudaFree(p); }
  Dev(Dev&& o) noexcept : p(o.p) { o.p = nullptr; }
  Dev& operator=(Dev&& o) noexcept {
    std::swap(p, o.p);
    return *this;
  }
  template <class T> T* as() const { return static_cast<T*>(p); }
};
std::uint64_t seed_counter = 1;
Dev bf16_buffer(long long n, float scale) {
  Dev d(static_cast<std::size_t>(n) * 2);
  fill_bf16<<<static_cast<unsigned>((n + 255) / 256), 256>>>(d.as<__nv_bfloat16>(), n, seed_counter++ * 7919, scale);
  return d;
}
Dev fp8_buffer(long long n) {
  Dev d(static_cast<std::size_t>(n));
  fill_u8<<<static_cast<unsigned>((n + 255) / 256), 256>>>(d.as<std::uint8_t>(), n, seed_counter++ * 104729, 0, 0);
  return d;
}
Dev scale_buffer(long long n) {
  Dev d(static_cast<std::size_t>(n));
  fill_u8<<<static_cast<unsigned>((n + 255) / 256), 256>>>(d.as<std::uint8_t>(), n, seed_counter++ * 31, 118, 8);
  return d;
}
Dev f32_buffer(long long n, float scale) {
  Dev d(static_cast<std::size_t>(n) * 4);
  fill_f32<<<static_cast<unsigned>((n + 255) / 256), 256>>>(d.as<float>(), n, seed_counter++ * 613, scale);
  return d;
}

// --split-rank R: time rank R's share of a TP2 token split (the all-gather is a
// no-op here, so outputs are not meaningful; its payload is printed instead).
bool noop_gather(void*, void* const*, const std::size_t*, std::size_t, void*) { return true; }

std::vector<int> parse_list(const std::string& text) {
  std::vector<int> v;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(std::stoi(item));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::string reports;
  std::vector<int> rows_list{128, 512, 2048}, ratios{0, 4, 128};
  int context = 0, iterations = 5, split_rank = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--reports" && i + 1 < argc) reports = argv[++i];
    else if (arg == "--rows" && i + 1 < argc) rows_list = parse_list(argv[++i]);
    else if (arg == "--ratio" && i + 1 < argc) ratios = parse_list(argv[++i]);
    else if (arg == "--split-rank" && i + 1 < argc) split_rank = std::stoi(argv[++i]);
    else if (arg == "--context" && i + 1 < argc) context = std::stoi(argv[++i]);
    else if (arg == "--iterations" && i + 1 < argc) iterations = std::stoi(argv[++i]);
  }
  try {
    check(cuInit(0), "cuInit");
    check(cudaFree(nullptr), "context");
    check(mirage_deepseek_v4_prefill_fp8_gemm_prepare(), "prepare fp8 gemm");
    check(mirage_deepseek_v4_prefill_sparse_attention_prepare(), "prepare sparse");
    check(mirage_deepseek_v4_prefill_wo_prepare(), "prepare wo");
    CUmodule woa_module{};
    CUfunction woa_quant{};
    {
      const std::string path = reports + "/deepseek-v4-0731-vllm-parity-20260927/woa-native/quant-aot/quant.cubin";
      std::ifstream file(path, std::ios::binary);
      if (!file) throw std::runtime_error("cannot open " + path);
      std::vector<char> image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      check(cuModuleLoadData(&woa_module, image.data()), "load WO-A quant cubin");
      check(cuModuleGetFunction(&woa_quant, woa_module, "_fused_inv_rope_fp8_quant_per_head"), "WO-A quant entry");
    }
    const int stages = mirage_deepseek_v4_prefill_attention_stage_count();
    for (int ratio : ratios) {
      for (int m : rows_list) {
        const int p0 = context - context % 128;
        const int positions = p0 + m + 256;
        const int capacity = ratio ? positions / ratio + 1 : 0;
        const int coff = ratio == 4 ? 2 : 1;
        // Weights, state and activations.
        Dev hc_fn = f32_buffer(24 * 16384, 0.02F), hc_scale = f32_buffer(3, 1.0F), hc_base = f32_buffer(24, 0.5F);
        Dev attn_norm = bf16_buffer(4096, 1.0F), wqkv = fp8_buffer(1536LL * 4096), wqkv_s = scale_buffer(12 * 32);
        Dev q_norm = bf16_buffer(1024, 1.0F), wq_b = fp8_buffer(16384LL * 1024), wq_b_s = scale_buffer(128 * 8);
        Dev kv_norm = bf16_buffer(512, 1.0F), sink = f32_buffer(32, 1.0F);
        Dev wo_a = fp8_buffer(4LL * 1024 * 4096), wo_a_s = scale_buffer(4LL * 8192 * 4);
        Dev wo_b = fp8_buffer(4096LL * 4096), wo_b_s = scale_buffer(8LL * 4096 * 4);
        Dev woa_cos_sin = f32_buffer(static_cast<long long>(positions) * 64, 1.0F);
        Dev hc_ffn_fn = f32_buffer(24 * 16384, 0.02F), ffn_norm = bf16_buffer(4096, 1.0F);
        Dev table = f32_buffer(static_cast<long long>(positions) * 64, 1.0F);
        Dev comp_wkv, comp_wgate, comp_ape, comp_norm, comp_kv, comp_score;
        Dev idx_wkv, idx_wgate, idx_ape, idx_norm, idx_wq_b, idx_wq_b_s, idx_wp, idx_kv, idx_score, idx_cache;
        if (ratio) {
          comp_wkv = bf16_buffer(coff * 512LL * 4096, 0.02F);
          comp_wgate = bf16_buffer(coff * 512LL * 4096, 0.02F);
          comp_ape = f32_buffer(static_cast<long long>(ratio) * coff * 512, 1.0F);
          comp_norm = bf16_buffer(512, 1.0F);
          comp_kv = f32_buffer(static_cast<long long>(coff) * ratio * coff * 512, 1.0F);
          comp_score = f32_buffer(static_cast<long long>(coff) * ratio * coff * 512, 1.0F);
        }
        if (ratio == 4) {
          idx_wkv = bf16_buffer(256LL * 4096, 0.02F);
          idx_wgate = bf16_buffer(256LL * 4096, 0.02F);
          idx_ape = f32_buffer(4 * 256, 1.0F);
          idx_norm = bf16_buffer(128, 1.0F);
          idx_wq_b = fp8_buffer(8192LL * 1024);
          idx_wq_b_s = scale_buffer(64 * 8);
          idx_wp = bf16_buffer(64LL * 4096, 0.02F);
          idx_kv = f32_buffer(8 * 256, 1.0F);
          idx_score = f32_buffer(8 * 256, 1.0F);
          idx_cache = bf16_buffer(static_cast<long long>(capacity) * 128, 1.0F);
        }
        Dev kv_state = bf16_buffer((128LL + capacity) * 512, 1.0F);
        Dev state = bf16_buffer(static_cast<long long>(m) * 16384, 1.0F);
        Dev ffn_input(static_cast<std::size_t>(m) * 8192), ffn_fp8(static_cast<std::size_t>(m) * 4096),
            ffn_scale(static_cast<std::size_t>(m) * 32), residual(static_cast<std::size_t>(m) * 32768),
            ffn_post(static_cast<std::size_t>(m) * 16), ffn_comb(static_cast<std::size_t>(m) * 64);
        const unsigned long long ws_bytes = mirage_deepseek_v4_prefill_attention_workspace(
            ratio, m, ratio == 4 ? capacity : ratio == 128 ? capacity : 0, 32);
        Dev workspace(ws_bytes);
        check(cudaDeviceSynchronize(), "setup");
        std::vector<cudaEvent_t> events(stages + 1);
        for (auto& e : events) check(cudaEventCreate(&e), "event");
        MirageV4PrefillAttentionV1 a{};
        a.ratio = ratio;
        a.rows = m;
        a.position = p0;
        a.local_heads = 32;
        a.hc_state = state.p;
        a.ffn_input = ffn_input.p;
        a.ffn_fp8 = ffn_fp8.p;
        a.ffn_scale = ffn_scale.p;
        a.residual = residual.p;
        a.ffn_post = ffn_post.as<float>();
        a.ffn_comb = ffn_comb.as<float>();
        a.hc_attn_fn = hc_fn.as<float>();
        a.hc_attn_scale = hc_scale.as<float>();
        a.hc_attn_base = hc_base.as<float>();
        a.attn_norm = attn_norm.p;
        a.wqkv_a = wqkv.p;
        a.wqkv_a_scale = wqkv_s.p;
        a.q_norm = q_norm.p;
        a.wq_b = wq_b.p;
        a.wq_b_scale = wq_b_s.p;
        a.kv_norm = kv_norm.p;
        a.attn_sink = sink.as<float>();
        a.wo_a = wo_a.p;
        a.wo_a_scale = wo_a_s.as<int>();
        a.wo_b = wo_b.p;
        a.wo_b_scale = wo_b_s.as<int>();
        a.woa_cos_sin = woa_cos_sin.as<float>();
        a.woa_quant_function = woa_quant;
        a.hc_ffn_fn = hc_ffn_fn.as<float>();
        a.hc_ffn_scale = hc_scale.as<float>();
        a.hc_ffn_base = hc_base.as<float>();
        a.ffn_norm = ffn_norm.p;
        a.rope_table = ratio ? table.as<float>() : nullptr;
        a.compressor_wkv = comp_wkv.p;
        a.compressor_wgate = comp_wgate.p;
        a.compressor_ape = comp_ape.as<float>();
        a.compressor_norm = comp_norm.p;
        a.index_wkv = idx_wkv.p;
        a.index_wgate = idx_wgate.p;
        a.index_ape = idx_ape.as<float>();
        a.index_norm = idx_norm.p;
        a.index_wq_b = idx_wq_b.p;
        a.index_wq_b_scale = idx_wq_b_s.p;
        a.index_weights_proj = idx_wp.p;
        a.kv_state = kv_state.p;
        a.compressed_capacity = capacity;
        a.compressor_kv_state = comp_kv.as<float>();
        a.compressor_score_state = comp_score.as<float>();
        a.index_kv_state = idx_kv.as<float>();
        a.index_score_state = idx_score.as<float>();
        a.index_cache = idx_cache.p;
        a.workspace = workspace.p;
        a.workspace_bytes = ws_bytes;
        a.stage_events = events.data() + 1;
        a.stage_event_count = stages;
        if (split_rank == 0 || split_rank == 1) {
          a.all_gather = noop_gather;
          a.tp_rank = split_rank;
        }
        std::vector<std::vector<float>> times(stages);
        std::vector<float> totals;
        for (int it = 0; it < iterations + 1; ++it) {
          check(cudaEventRecord(events[0], nullptr), "record");
          // Split mode: the untimed first run is unsplit, so the other rank's
          // list rows (never gathered here) hold real lists, not stale bytes.
          MirageV4PrefillAttentionV1 run = a;
          if (it == 0) run.all_gather = nullptr;
          check(mirage_deepseek_v4_prefill_attention(&run, nullptr), "prefill attention");
          check(cudaEventSynchronize(events[stages]), "sync");
          if (it == 0) continue;
          for (int s = 0; s < stages; ++s) {
            float ms = 0.0F;
            check(cudaEventElapsedTime(&ms, events[s], events[s + 1]), "elapsed");
            times[s].push_back(ms * 1000.0F);
          }
          float ms = 0.0F;
          check(cudaEventElapsedTime(&ms, events[0], events[stages]), "elapsed");
          totals.push_back(ms * 1000.0F);
        }
        std::printf("\n== ratio %3d  M %5d  p0 %6d  workspace %.1f MiB\n", ratio, m, p0,
                    static_cast<double>(ws_bytes) / 1048576.0);
        for (int s = 0; s < stages; ++s) {
          auto v = times[s];
          std::sort(v.begin(), v.end());
          if (v[v.size() / 2] < 0.5F) continue;
          std::printf("  %-44s %10.1f us\n", mirage_deepseek_v4_prefill_attention_stage_name(s), v[v.size() / 2]);
        }
        std::sort(totals.begin(), totals.end());
        const float total = totals[totals.size() / 2];
        const double allreduce_mb = m * 4096.0 * 2.0 / 1048576.0;
        std::printf("  %-44s %10.1f us  = %.2f us/token/layer (one rank; + all-reduce of %.1f MiB)\n",
                    "total (median wall)", total, total / m, allreduce_mb);
        if (split_rank == 0 || split_rank == 1) {
          const int rows0 = mirage_deepseek_v4_prefill_split(p0, m, 0);
          double bytes = rows0 * (16.0 + 64.0 + 1024.0 + 8.0 + 1024.0);
          if (ratio) {
            const int g_lo = p0 / ratio, g_mid = (p0 + rows0) / ratio, g_hi = (p0 + m) / ratio;
            bytes += std::max(g_mid - g_lo, g_hi - g_mid) * 1024.0 + 2.0 * coff * ratio * coff * 512 * 4;
          }
          if (ratio == 4)
            bytes += std::max((p0 + rows0) / 4 - p0 / 4, (p0 + m) / 4 - (p0 + rows0) / 4) * 256.0 +
                     2.0 * 8 * 256 * 4 + rows0 * 640.0 * 4;
          std::printf("  split rank %d of rows0 %d: all-gather payload %.2f MiB per rank (each way)\n", split_rank,
                      rows0, bytes / 1048576.0);
        }
        for (auto& e : events) cudaEventDestroy(e);
      }
    }
    cuModuleUnload(woa_module);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
  return 0;
}
