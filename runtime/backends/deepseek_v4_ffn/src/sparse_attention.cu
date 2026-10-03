// Bit-exact twin of the admitted local-head (TP2) TileLang sparse Attention
// cubin (reports/deepseek-v4-0731-vllm-parity-20260927/sparse-tp2, entry
// sparse_attn_kernel__kernel: 32 heads x 512, b = m = 1, 16-index chunks).
//
// Arithmetic contract, per head h (all of it read off the admitted SASS):
//   S[j]  = chain of 32 mma.m16n8k16.row.col.f32.bf16.bf16.f32 over k-steps
//           ki = 0..31 (dims 16ki..16ki+15 in natural k slots), C seeded with
//           0 (idx != -1) or -inf (idx == -1); K rows zero unless 0 <= idx < n;
//           then S[j] = S[j] * 0x3d3504f3 (FMUL, not contracted).
//   per 16-index chunk t, in order:
//     m'    = fmaxf(fmaxf-tree(-inf, S[0..15]), m)      (order irrelevant)
//     scale = expf(m - m'),  p[j] = expf(S[j] - m')     (FADD, then the libdevice
//             expf sequence below, final FMUL materialized)
//     sum   = ((L0 + L0') + (L2 + L2')) + ((L1 + L1') + (L3 + L3')),
//             Lt = (0 + p[2t]) + p[2t+1], Lt' = (0 + p[8+2t]) + p[9+2t]
//             (tl::AllReduce<Sum,128,64> across key halves, then <Sum,4,1>)
//     l     = fma(scale, l, sum)
//     O[d]  = mma(C = O[d] * scale, A = bf16_rn(p[0..15]), B = V[0..15][d])
//   final: l = fma(2^k, ex2(r), l) for expf(sink[h] - m) (the admitted FFMA
//          contraction), out[d] = bf16_rn(O[d] / l) (IEEE division).
//   expf(x): t = fma.sat(x, 0x3bbb989d, 0.5); j = fma.rm(t, 252, 12582913);
//            r = fma(x, 0x32a57060, fma(x, 0x3fb8aa3b, -(j - 12583039)));
//            result = (j << 23) * ex2.approx(r).
// Every rounding step is written as explicit PTX, so compiler flags
// (contraction, -ftz, fast math) cannot change it.
//
// Schedule changes (all exact; see the test and the report):
//  * One cluster of C CTAs per 16-head group (grid C x 2). CTA r computes the
//    score chains of every C-th active 8-key tile (all 256 threads load with
//    cp.async instead of 8 threads), publishes the scaled scores in the head
//    group's own output rows (16 KB of scratch = 16 heads x 256 keys fp32;
//    cluster barrier with release/acquire, then every CTA reads them back;
//    the outputs are stored only after a second cluster barrier), redoes the
//    (cheap) per-chunk softmax recurrence for its 16 heads, and accumulates
//    P V for its 512/C output columns. Each (head, key) score chain and each
//    (head, column) accumulator chain is the reference's, instruction for
//    instruction; the reductions keep the reference's trees (sums) or are
//    order-free (maxima: NaN is ignored and the sign of a zero maximum never
//    changes a result, since expf(+-0) = 1 and x -+ 0 = x). Distributed
//    shared memory would avoid the scratch, but its stores are far slower on
//    GB10 (6.8 us for 672 16-byte stores per CTA).
//  * An 8-key tile whose indices are all -1 is not computed: its scores are
//    -inf. For a head with finite q the reference chain gives exactly -inf
//    (-inf + finite products); for a head with a non-finite q every processed
//    chunk sets its sum to NaN in both kernels, so its output is NaN (0x7fff)
//    either way.
//  * A run of chunks whose 16 indices are all -1 is not multiplied: the
//    softmax recurrence still runs on -inf scores (so m, l and the NaN poison
//    of a leading masked chunk are the reference's), and the accumulators get
//    O = mma(O * scale, 0, 0) once per run. Inside a run m is constant, so
//    scale is 1 (finite m) or NaN (m = +-inf) for every chunk of the run;
//    x * 1 == x, and Z(x) = mma(x, 0, 0) is idempotent (checked on GB10 for
//    all 2^32 inputs: Z(x) == x + 0.0f, i.e. only -0 -> +0), so one Z per run
//    equals the reference's Z per chunk.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kHeads = 32;          // local heads of one TP2 rank
constexpr int kGroupHeads = 16;     // one m16 MMA row tile
constexpr int kDim = 512;
constexpr int kRowBytes = kDim * 2;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxChunks = 16;      // topk <= 256
constexpr int kSmemLimit = 101376;  // sm_121 opt-in maximum per block

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ unsigned smem_addr(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Pending> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(address));
}
__device__ __forceinline__ void ldsm_x4_trans(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
// cute::SM80_16x8x16_F32BF16BF16F32_TN, the atom TileLang's mma_sync emits.
__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                    unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_sub(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_fma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float f_max(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_div(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ unsigned short bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
// The libdevice expf of the admitted cubin, split before its final multiply:
// expf(x) = two_k * e (FMUL), or fused into the sink FFMA.
struct ExpParts {
  float two_k, e;
};
__device__ __forceinline__ ExpParts exp_parts(float x) {
  float t, j, k, r, e;
  asm("fma.rn.sat.f32 %0, %1, 0f3BBB989D, 0f3F000000;" : "=f"(t) : "f"(x));
  asm("fma.rm.f32 %0, %1, 0f437C0000, 0f4B400001;" : "=f"(j) : "f"(t));
  asm("add.rn.f32 %0, %1, 0fCB40007F;" : "=f"(k) : "f"(j));
  asm("fma.rn.f32 %0, %1, 0f3FB8AA3B, %2;" : "=f"(r) : "f"(x), "f"(-k));
  asm("fma.rn.f32 %0, %1, 0f32A57060, %2;" : "=f"(r) : "f"(x), "f"(r));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(r));
  return {__int_as_float(__float_as_int(j) << 23), e};
}
__device__ __forceinline__ float ref_expf(float x) {
  const ExpParts parts = exp_parts(x);
  return f_mul(parts.two_k, parts.e);
}
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ void global_store2(float* address, float a, float b) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\n" :: "l"(address), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ float4 global_load4(const float* address) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(address) : "memory");
  return v;
}
__device__ __forceinline__ int nth_set_bit(unsigned mask, int n) {
  for (int i = 0; i < n; ++i) mask &= mask - 1;
  return __ffs(mask) - 1;
}

// Shared-memory plan (bytes), identical on host and device.
struct Layout {
  int chunks, kslots, v_alias;
  int q, k, v, s, idx, scale, stats, bits, tile, total, p_bytes;
};
__host__ __device__ constexpr int round16(int x) { return (x + 15) & ~15; }
template <int C>
__host__ __device__ Layout make_layout(int chunks) {
  Layout l{};
  l.chunks = chunks;
  l.kslots = (2 * chunks + C - 1) / C;
  const int keys = chunks * 16;
  const int q_bytes = kGroupHeads * kRowBytes;                 // P aliases Q later
  const int k_bytes = l.kslots * 8 * kRowBytes;
  const int v_bytes = keys * (kRowBytes / C);
  const int s_bytes = kGroupHeads * keys * 4;
  const int tail = round16(keys * 4) + round16(chunks * kGroupHeads * 4) + 2 * kGroupHeads * 4 +
                   2 * kWarps * 4;
  l.v_alias = q_bytes + k_bytes + v_bytes + s_bytes + tail > kSmemLimit;
  // P [16][keys + 8] bf16 reuses the Q rows.
  l.p_bytes = round16(kGroupHeads * (2 * keys + 16));
  l.q = 0;
  l.k = q_bytes;
  l.v = l.v_alias ? l.k : l.k + k_bytes;
  l.s = l.v_alias ? l.k + (k_bytes > v_bytes ? k_bytes : v_bytes) : l.v + v_bytes;
  l.idx = l.s + s_bytes;
  l.scale = l.idx + round16(keys * 4);
  l.stats = l.scale + round16(chunks * kGroupHeads * 4);
  l.bits = l.stats + 2 * kGroupHeads * 4;
  l.tile = l.bits + kWarps * 4;
  l.total = l.tile + kWarps * 4;
  return l;
}

// grid (C, 2): blockIdx.y = 16-head group, blockIdx.x = cluster rank = the
// 512/C output columns this CTA accumulates.
template <int C>
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(kThreads, 1)
sparse_tp2_twin(const float* __restrict__ sink, const __nv_bfloat16* __restrict__ kv,
                __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
                const int* __restrict__ topk_idxs, int n, int topk, int chunks,
                const int* __restrict__ device_topk) {
  // Device-length launch (long-context Plans): the list length is read here.
  // Lists of more than 256 entries belong to the long path, so every CTA of
  // the cluster leaves together; shorter lists run with their exact length
  // (the launch reserved the 16-chunk shared-memory plan, the largest one).
  if (device_topk) {
    const int length = *device_topk;
    if (length > kMaxChunks * 16) return;
    topk = length;
    chunks = length > 0 ? (length + 15) / 16 : 0;
  }
  constexpr int v_chunks = kRowBytes / C / 16;    // 16-byte chunks per V row slice
  constexpr int v_row = v_chunks * 16;
  constexpr int tiles_per_warp = v_chunks / kWarps;  // 8-column output tiles per warp
  static_assert(v_chunks % kWarps == 0 && (tiles_per_warp == 1 || tiles_per_warp == 2));
  extern __shared__ __align__(128) unsigned char smem[];
  const Layout lay = make_layout<C>(chunks);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int rank = static_cast<int>(blockIdx.x);
  const int group = static_cast<int>(blockIdx.y);
  const int keys = chunks * 16;
  const unsigned base = smem_addr(smem);
  const unsigned q_s = base + lay.q, k_s = base + lay.k, v_s = base + lay.v;
  float* scores = reinterpret_cast<float*>(smem + lay.s);
  int* idx_s = reinterpret_cast<int*>(smem + lay.idx);
  float* scale_s = reinterpret_cast<float*>(smem + lay.scale);
  float* l_s = reinterpret_cast<float*>(smem + lay.stats);  // final l per head
  unsigned* bits_s = reinterpret_cast<unsigned*>(smem + lay.bits);
  int* tile_s = reinterpret_cast<int*>(smem + lay.tile);  // active tile of each K slot
  unsigned short* p_s = reinterpret_cast<unsigned short*>(smem + lay.q);
  const int p_stride = keys + 8;  // bf16 elements; (2 keys + 16) bytes per row
  // Score exchange: the head group's own output rows (16 x 512 bf16 = 16 KB,
  // = 16 heads x 256 keys fp32) until the outputs are stored.
  float* scratch = reinterpret_cast<float*>(out + group * kGroupHeads * kDim);

  // Q rows of this head group, 16-byte chunk c of head h at c ^ (h & 7).
  const auto* q_bytes = reinterpret_cast<const unsigned char*>(q + group * kGroupHeads * kDim);
  for (int c = tid; c < kGroupHeads * 64; c += kThreads) {
    const int h = c >> 6, ch = c & 63;
    cp_async16(q_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16,
               true);
  }
  cp_commit();

  // Indices (positions >= topk read as -1, like the reference) and the
  // active 8-key tiles (any index != -1).
  int index = -1;
  if (tid < keys) {
    index = tid < topk ? topk_idxs[tid] : -1;
    idx_s[tid] = index;
  }
  const unsigned ballot = __ballot_sync(0xffffffffu, index != -1);
  if (lane == 0) {
    unsigned tile_bits = 0;
    for (int i = 0; i < 4; ++i)
      if ((ballot >> (8 * i)) & 0xffu) tile_bits |= 1u << i;
    bits_s[warp] = tile_bits;
  }
  __syncthreads();
  unsigned tiles = 0;  // bit i: keys 8i..8i+7 hold an index != -1
#pragma unroll
  for (int w = 0; w < kWarps; ++w) tiles |= bits_s[w] << (4 * w);
  const int active = __popc(tiles);
  const int mine = active > rank ? (active - 1 - rank) / C + 1 : 0;

  // K rows of this CTA's tiles (every C-th active tile), chunk c of key row r
  // at c ^ r; masked or out-of-range rows are zero-filled like the reference.
  const unsigned char* kv_bytes = reinterpret_cast<const unsigned char*>(kv);
  const void* dummy = q;
  for (int slot = 0; slot < mine; ++slot) {
    const int tile = nth_set_bit(tiles, rank + slot * C);
    for (int c = tid; c < 8 * 64; c += kThreads) {
      const int r = c >> 6, ch = c & 63;
      const int row = idx_s[tile * 8 + r];
      const bool valid = row >= 0 && row < n;
      cp_async16(k_s + slot * 8 * kRowBytes + r * kRowBytes + ((ch ^ r) << 4),
                 valid ? kv_bytes + static_cast<std::size_t>(row) * kRowBytes + ch * 16 : dummy,
                 valid);
    }
  }
  cp_commit();
  // V slices (columns rank * 512 / C ..) of every key in chunks with an index
  // != -1; key row k, chunk c at (c & ~7) | ((c ^ k) & 7).
  auto issue_v = [&](int first, int stride) {
    for (int c = first; c < keys * v_chunks; c += stride) {
      const int key = c / v_chunks, ch = c % v_chunks;
      const int chunk = key >> 4;
      if (!((tiles >> (2 * chunk)) & 3u)) continue;
      const int row = idx_s[key];
      const bool valid = row >= 0 && row < n;
      cp_async16(v_s + key * v_row + (((ch & ~7) | ((ch ^ key) & 7)) << 4),
                 valid ? kv_bytes + static_cast<std::size_t>(row) * kRowBytes +
                             rank * (kRowBytes / C) + ch * 16
                       : dummy,
                 valid);
    }
  };
  if (tid < mine) tile_s[tid] = nth_set_bit(tiles, rank + tid * C);
  cp_wait<0>();
  __syncthreads();
  // V slices behind the K rows: issued by the warps without a score chain
  // (all warps after the chains when every warp has one, or when V reuses K).
  const bool early_v = !lay.v_alias && mine < kWarps;
  if (early_v && warp >= mine) issue_v(tid - mine * 32, kThreads - mine * 32);

  const int g = lane >> 2, t4 = lane & 3;
  if (warp < mine) {
    // Scores of 16 heads x 8 keys: the reference's 32-step MMA chain.
    const int tile = tile_s[warp];
    const unsigned k_tile = k_s + warp * 8 * kRowBytes;
    const int key0 = tile * 8 + 2 * t4;
    const float seed0 = idx_s[key0] != -1 ? 0.0F : neg_inf();
    const float seed1 = idx_s[key0 + 1] != -1 ? 0.0F : neg_inf();
    float d[4] = {seed0, seed1, seed0, seed1};
    const int qr = lane & 15;
    const int kr = lane & 7;
#pragma unroll
    for (int kp = 0; kp < 16; ++kp) {
      unsigned b[4];
      const int kch = 4 * kp + (lane >> 3);
      ldsm_x4(b, k_tile + kr * kRowBytes + ((kch ^ kr) << 4));
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int qch = 2 * (2 * kp + s) + (lane >> 4);
        unsigned a[4];
        ldsm_x4(a, q_s + qr * kRowBytes + ((qch ^ (qr & 7)) << 4));
        mma(d, a[0], a[1], a[2], a[3], b[2 * s], b[2 * s + 1]);
      }
    }
    const float scale = __int_as_float(0x3d3504f3);
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = f_mul(d[i], scale);
    global_store2(scratch + g * keys + key0, d[0], d[1]);
    global_store2(scratch + (g + 8) * keys + key0, d[2], d[3]);
  }
  if (!early_v) {
    if (lay.v_alias) __syncthreads();  // every local chain has finished reading K
    issue_v(tid, kThreads);
  }
  cp_commit();
  // Scores of every active tile of the head group are in the scratch once all
  // CTAs of the cluster arrive (release/acquire at cluster scope).
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  // Local score matrix: active tiles from the scratch (16-byte pieces: head h,
  // keys 4 half .. +3), all-masked tiles -inf.
  for (int e = tid; e < 2 * chunks * 32; e += kThreads) {
    const int tile = e >> 5, h = (e & 31) >> 1, half = e & 1;
    const int offset = h * keys + tile * 8 + half * 4;
    float4 v = make_float4(neg_inf(), neg_inf(), neg_inf(), neg_inf());
    if ((tiles >> tile) & 1u) v = global_load4(scratch + offset);
    *reinterpret_cast<float4*>(scores + offset) = v;
  }
  // Done with the scratch: the output stores below wait for the whole cluster.
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  __syncthreads();

  // Softmax recurrence of the reference for this CTA's 16 heads, every chunk
  // (masked ones on -inf scores). Lanes 16 w' .. 16 w' + 15 of a warp hold one
  // head, lane t its chunk t: chunk maxima and their running maximum (both
  // order-free), then per chunk scale, p, P = bf16(p) and the reference's sum
  // tree, then the l recurrence in chunk order (gathered into every lane).
  {
    const int h = warp * 2 + (lane >> 4), t = lane & 15, head_lane = lane & 16;
    const bool live_t = t < chunks;
    float sv[16];
    float cm = neg_inf();
    if (live_t) {
      const float4* row = reinterpret_cast<const float4*>(scores + h * keys + t * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 v = row[i];
        sv[4 * i] = v.x;
        sv[4 * i + 1] = v.y;
        sv[4 * i + 2] = v.z;
        sv[4 * i + 3] = v.w;
      }
      float m8[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) m8[j] = f_max(sv[j], sv[j + 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) m8[j] = f_max(m8[j], m8[j + 4]);
      cm = f_max(neg_inf(), f_max(f_max(m8[0], m8[2]), f_max(m8[1], m8[3])));
    }
    float m_new = cm;
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
      const float other = __shfl_up_sync(0xffffffffu, m_new, offset);
      if (t >= offset) m_new = f_max(m_new, other);
    }
    float m_prev = __shfl_up_sync(0xffffffffu, m_new, 1);
    if (t == 0) m_prev = neg_inf();
    float scale = 0.0F, sum = 0.0F;
    if (live_t) {
      scale = ref_expf(f_sub(m_prev, m_new));
      float p[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) p[j] = ref_expf(f_sub(sv[j], m_new));
      unsigned packed[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        packed[j] = bf16_rn(p[2 * j]) | (static_cast<unsigned>(bf16_rn(p[2 * j + 1])) << 16);
      uint4* dst = reinterpret_cast<uint4*>(p_s + h * p_stride + t * 16);
      dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
      float x1[4];
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        const float lo = f_add(f_add(0.0F, p[2 * q4]), p[2 * q4 + 1]);
        const float hi = f_add(f_add(0.0F, p[8 + 2 * q4]), p[9 + 2 * q4]);
        x1[q4] = f_add(lo, hi);
      }
      sum = f_add(f_add(x1[0], x1[2]), f_add(x1[1], x1[3]));
      scale_s[t * kGroupHeads + h] = scale;
    }
    float l = 0.0F;
#pragma unroll
    for (int u = 0; u < kMaxChunks; ++u) {
      const float su = __shfl_sync(0xffffffffu, scale, head_lane + u);
      const float ru = __shfl_sync(0xffffffffu, sum, head_lane + u);
      if (u < chunks) l = f_fma(su, l, ru);
    }
    const float m_final =
        __shfl_sync(0xffffffffu, m_new, head_lane + (chunks > 0 ? chunks - 1 : 0));
    if (t == 0) {
      const ExpParts parts = exp_parts(f_sub(sink[group * kGroupHeads + h], m_final));
      l_s[h] = f_fma(parts.two_k, parts.e, l);
    }
  }
  cp_wait<0>();
  __syncthreads();

  // O tiles: 16 heads x 8 columns, chained over the chunks in order; the
  // fragments and scales of chunk u + 2 are loaded while chunk u multiplies
  // (chunk indices clamped to the live range).
  float acc[tiles_per_warp][4] = {};
  if (chunks > 0) {
    const int pr = lane & 15;
    unsigned fa[kMaxChunks][4], fb[kMaxChunks][2 * tiles_per_warp];
    float slo[kMaxChunks], shi[kMaxChunks];
    auto load = [&](int u) {
      const int c = u < chunks ? u : chunks - 1;
      ldsm_x4(fa[u], smem_addr(p_s + pr * p_stride + c * 16 + (lane >> 4) * 8));
      const int key = c * 16 + (lane & 15);
      if constexpr (tiles_per_warp == 1) {
        unsigned b[2];
        ldsm_x2_trans(b, v_s + key * v_row + (((warp & ~7) | ((warp ^ key) & 7)) << 4));
        fb[u][0] = b[0];
        fb[u][1] = b[1];
      } else {
        const int ch = 2 * warp + (lane >> 4);
        unsigned b[4];
        ldsm_x4_trans(b, v_s + key * v_row + (((ch & ~7) | ((ch ^ key) & 7)) << 4));
        fb[u][0] = b[0];
        fb[u][1] = b[1];
        fb[u][2] = b[2];
        fb[u][3] = b[3];
      }
      slo[u] = scale_s[c * kGroupHeads + g];
      shi[u] = scale_s[c * kGroupHeads + g + 8];
    };
    load(0);
    load(1);
#pragma unroll
    for (int u = 0; u < kMaxChunks; ++u) {
      if (u >= chunks) break;
      if (u + 2 < kMaxChunks && u + 2 < chunks) load(u + 2);
      const bool live = (tiles >> (2 * u)) & 3u;
      // A masked chunk right after a live one (or first) starts a run: P = 0
      // and V = 0; the rest of the run leaves the accumulators unchanged.
      const bool run_start = !live && (u == 0 || ((tiles >> (2 * u - 2)) & 3u));
      if (live || run_start) {
#pragma unroll
        for (int i = 0; i < tiles_per_warp; ++i) {
          acc[i][0] = f_mul(acc[i][0], slo[u]);
          acc[i][1] = f_mul(acc[i][1], slo[u]);
          acc[i][2] = f_mul(acc[i][2], shi[u]);
          acc[i][3] = f_mul(acc[i][3], shi[u]);
          if (live)
            mma(acc[i], fa[u][0], fa[u][1], fa[u][2], fa[u][3], fb[u][2 * i], fb[u][2 * i + 1]);
          else
            mma(acc[i], 0u, 0u, 0u, 0u, 0u, 0u);
        }
      }
    }
  }
  const float l_lo = l_s[g], l_hi = l_s[g + 8];
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  auto* out_rows = reinterpret_cast<unsigned*>(out + group * kGroupHeads * kDim);
#pragma unroll
  for (int i = 0; i < tiles_per_warp; ++i) {
    const int column = rank * (kDim / C) + (warp * tiles_per_warp + i) * 8 + 2 * t4;
    const unsigned lo = bf16_rn(f_div(acc[i][0], l_lo)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[i][1], l_lo))) << 16);
    const unsigned hi = bf16_rn(f_div(acc[i][2], l_hi)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[i][3], l_hi))) << 16);
    out_rows[(g * kDim + column) / 2] = lo;
    out_rows[((g + 8) * kDim + column) / 2] = hi;
  }
}

std::atomic<bool> prepared{false};

cudaError_t prepare_kernels() {
  cudaError_t status = cudaFuncSetAttribute(
      sparse_tp2_twin<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemLimit);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(sparse_tp2_twin<4>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemLimit);
  if (status == cudaSuccess) prepared.store(true, std::memory_order_release);
  return status;
}

template <int C>
cudaError_t launch(const float* sink, const __nv_bfloat16* kv, __nv_bfloat16* out,
                   const __nv_bfloat16* q, const int* idxs, int keys, int topk,
                   cudaStream_t stream, const int* skip_above = nullptr) {
  const int chunks = topk > 0 ? (topk + 15) / 16 : 0;
  if (chunks > kMaxChunks) return cudaErrorInvalidValue;
  const Layout lay = make_layout<C>(chunks);
  if (lay.total > kSmemLimit) return cudaErrorInvalidValue;
  if (!prepared.load(std::memory_order_acquire)) {
    const cudaError_t status = prepare_kernels();
    if (status != cudaSuccess) return status;
  }
  sparse_tp2_twin<C><<<dim3(C, kHeads / kGroupHeads), kThreads, lay.total, stream>>>(
      sink, kv, out, q, idxs, keys, topk, chunks, skip_above);
  return cudaGetLastError();
}

// ------------------------------------------------------------------------
// Long lists (256 < topk): the same per-head arithmetic in three passes.
//
//  L1  scores: every 8-key tile's 16-head x 8-key MMA chain (32 k-steps, seed
//      0 / -inf, FMUL by the softmax scale) into S[32][lcap] (fp32), and the
//      16-key chunk maxima CM[32][ccap] (fmaxf, order-free as in the short
//      twin; an all -1 tile is -inf without a chain, exact as argued there).
//  L2  recurrence inputs, one thread per (head, chunk): m_t = max(-inf,
//      CM[0..t]) (order-free), scale_t = expf(m_{t-1} - m_t), p = expf(S - m_t),
//      P = bf16(p), the reference's 16-value sum tree -> SC/SM[ccap][32]; the
//      final running max -> MF[32].
//  L3  per (head group, 8-column tile) the reference chain in chunk order:
//      O = mma(O * scale_t, P_t, V_t) with V rows zero unless 0 <= idx < n
//      (masked chunks are multiplied literally: P = 0, V = 0), the l chain
//      l = fma(scale_t, l, sum_t), l = fma(2^k, e, l) for expf(sink - m), and
//      out = bf16(O / l).
// Every rounding step is the reference's instruction sequence; only the
// schedule differs. topk <= kLongMaxTopk (ratio128 at 1M positions: 8320).
constexpr int kLongMaxTopk = 8320;
constexpr int kLongTileKeys = 32;
constexpr int kLongScoreThreads = 128;  // 4 warps: 2 head groups x 2 chunks
struct LongScoreSmem {
  unsigned char q[kHeads * kRowBytes];                // 32 heads, XOR-swizzled
  unsigned char k[2][kLongTileKeys * kRowBytes];      // double-buffered K rows
  int idx[2][kLongTileKeys];
};
struct LongScratch {
  float* s;
  float* cm;
  unsigned short* p;
  float* sc;
  float* sm;
  float* mf;
  int lcap, ccap;
};
__host__ __device__ constexpr std::size_t align256(std::size_t x) { return (x + 255) & ~std::size_t{255}; }
__host__ __device__ inline std::size_t long_scratch_bytes(int max_topk) {
  const std::size_t lcap = static_cast<std::size_t>((max_topk + kLongTileKeys - 1) / kLongTileKeys) *
                           kLongTileKeys;
  const std::size_t ccap = lcap / 16;
  return align256(kHeads * lcap * 4) + align256(kHeads * ccap * 4) + align256(kHeads * lcap * 2) +
         align256(ccap * kHeads * 4) * 2 + align256(kHeads * 4);
}
inline LongScratch long_scratch(void* base, int max_topk) {
  LongScratch s{};
  s.lcap = (max_topk + kLongTileKeys - 1) / kLongTileKeys * kLongTileKeys;
  s.ccap = s.lcap / 16;
  auto* p = static_cast<unsigned char*>(base);
  const auto take = [&](std::size_t bytes) {
    unsigned char* at = p;
    p += align256(bytes);
    return at;
  };
  s.s = reinterpret_cast<float*>(take(static_cast<std::size_t>(kHeads) * s.lcap * 4));
  s.cm = reinterpret_cast<float*>(take(static_cast<std::size_t>(kHeads) * s.ccap * 4));
  s.p = reinterpret_cast<unsigned short*>(take(static_cast<std::size_t>(kHeads) * s.lcap * 2));
  s.sc = reinterpret_cast<float*>(take(static_cast<std::size_t>(s.ccap) * kHeads * 4));
  s.sm = reinterpret_cast<float*>(take(static_cast<std::size_t>(s.ccap) * kHeads * 4));
  s.mf = reinterpret_cast<float*>(take(kHeads * 4));
  return s;
}
constexpr int kShortLimit = kMaxChunks * 16;  // 256

__global__ void __launch_bounds__(kLongScoreThreads, 1)
long_scores_kernel(const __nv_bfloat16* __restrict__ kv, const __nv_bfloat16* __restrict__ q,
                   const int* __restrict__ topk_idxs, int n, const int* __restrict__ length,
                   float* __restrict__ S, float* __restrict__ CM, int lcap, int ccap) {
  const int L = *length;
  if (L <= kShortLimit) return;
  const int tiles = (L + kLongTileKeys - 1) / kLongTileKeys;
  if (static_cast<int>(blockIdx.x) >= tiles) return;
  extern __shared__ __align__(128) unsigned char smem[];
  LongScoreSmem& sm = *reinterpret_cast<LongScoreSmem*>(smem);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const unsigned q_s = smem_addr(sm.q);
  const auto* q_bytes = reinterpret_cast<const unsigned char*>(q);
  for (int c = tid; c < kHeads * 64; c += kLongScoreThreads) {
    const int h = c >> 6, ch = c & 63;
    cp_async16(q_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16,
               true);
  }
  cp_commit();
  const auto* kv_bytes = reinterpret_cast<const unsigned char*>(kv);
  auto issue = [&](int tile, int stage) {
    const unsigned k_s = smem_addr(sm.k[stage]);
    for (int c = tid; c < kLongTileKeys * 64; c += kLongScoreThreads) {
      const int r = c >> 6, ch = c & 63;
      const int key = tile * kLongTileKeys + r;
      const int row = key < L ? topk_idxs[key] : -1;
      if (ch == 0) sm.idx[stage][r] = row;
      const bool valid = row >= 0 && row < n;
      cp_async16(k_s + r * kRowBytes + ((ch ^ (r & 7)) << 4),
                 valid ? kv_bytes + static_cast<std::size_t>(row) * kRowBytes + ch * 16 : q_bytes,
                 valid);
    }
    cp_commit();
  };
  int stage = 0;
  issue(static_cast<int>(blockIdx.x), 0);
  const int group = warp >> 1, sub = warp & 1;  // head group, chunk within the tile
  const int g = lane >> 2, t4 = lane & 3;
  const int qr = lane & 15, kr = lane & 7;
  for (int tile = static_cast<int>(blockIdx.x); tile < tiles;
       tile += static_cast<int>(gridDim.x)) {
    const int next = tile + static_cast<int>(gridDim.x);
    if (next < tiles) issue(next, stage ^ 1);
    else cp_commit();
    cp_wait<1>();
    __syncthreads();
    const unsigned k_s = smem_addr(sm.k[stage]);
    float d[2][4];
    bool live[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int key0 = sub * 16 + nt * 8;
      bool any = false;
#pragma unroll
      for (int j = 0; j < 8; ++j) any = any || sm.idx[stage][key0 + j] != -1;
      live[nt] = any;
      const float seed0 = sm.idx[stage][key0 + 2 * t4] != -1 ? 0.0F : neg_inf();
      const float seed1 = sm.idx[stage][key0 + 2 * t4 + 1] != -1 ? 0.0F : neg_inf();
      d[nt][0] = seed0;
      d[nt][1] = seed1;
      d[nt][2] = seed0;
      d[nt][3] = seed1;
    }
    if (live[0] || live[1]) {
#pragma unroll
      for (int kp = 0; kp < 16; ++kp) {
        unsigned b[2][4];
        const int kch = 4 * kp + (lane >> 3);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
          if (live[nt])
            ldsm_x4(b[nt], k_s + (sub * 16 + nt * 8 + kr) * kRowBytes + ((kch ^ kr) << 4));
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int qch = 2 * (2 * kp + s) + (lane >> 4);
          unsigned a[4];
          ldsm_x4(a, q_s + (group * kGroupHeads + qr) * kRowBytes + ((qch ^ (qr & 7)) << 4));
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
            if (live[nt]) mma(d[nt], a[0], a[1], a[2], a[3], b[nt][2 * s], b[nt][2 * s + 1]);
        }
      }
    }
    const float scale = __int_as_float(0x3d3504f3);
    float chunk_lo = neg_inf(), chunk_hi = neg_inf();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) d[nt][i] = live[nt] ? f_mul(d[nt][i], scale) : neg_inf();
      const int key = tile * kLongTileKeys + sub * 16 + nt * 8 + 2 * t4;
      float* lo = S + static_cast<std::size_t>(group * kGroupHeads + g) * lcap + key;
      float* hi = S + static_cast<std::size_t>(group * kGroupHeads + g + 8) * lcap + key;
      *reinterpret_cast<float2*>(lo) = make_float2(d[nt][0], d[nt][1]);
      *reinterpret_cast<float2*>(hi) = make_float2(d[nt][2], d[nt][3]);
      chunk_lo = f_max(chunk_lo, f_max(d[nt][0], d[nt][1]));
      chunk_hi = f_max(chunk_hi, f_max(d[nt][2], d[nt][3]));
    }
#pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1) {
      chunk_lo = f_max(chunk_lo, __shfl_xor_sync(0xffffffffU, chunk_lo, offset));
      chunk_hi = f_max(chunk_hi, __shfl_xor_sync(0xffffffffU, chunk_hi, offset));
    }
    if (t4 == 0) {
      const int chunk = tile * 2 + sub;
      CM[static_cast<std::size_t>(group * kGroupHeads + g) * ccap + chunk] = chunk_lo;
      CM[static_cast<std::size_t>(group * kGroupHeads + g + 8) * ccap + chunk] = chunk_hi;
    }
    stage ^= 1;
    __syncthreads();
  }
  cp_wait<0>();
}

constexpr int kLongSoftmaxThreads = 256;
__global__ void __launch_bounds__(kLongSoftmaxThreads)
long_softmax_kernel(const float* __restrict__ S, const float* __restrict__ CM,
                    const int* __restrict__ length, int lcap, int ccap,
                    unsigned short* __restrict__ P, float* __restrict__ SC,
                    float* __restrict__ SM, float* __restrict__ MF) {
  const int L = *length;
  if (L <= kShortLimit) return;
  const int chunks = (L + 15) / 16;
  const int h = static_cast<int>(blockIdx.x);
  const int c0 = static_cast<int>(blockIdx.y) * kLongSoftmaxThreads;
  if (c0 >= chunks) return;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float red[kLongSoftmaxThreads];
  const float* cm_row = CM + static_cast<std::size_t>(h) * ccap;
  float carry = neg_inf();
  for (int c = tid; c < c0; c += kLongSoftmaxThreads) carry = f_max(carry, cm_row[c]);
  red[tid] = carry;
  __syncthreads();
  for (int offset = kLongSoftmaxThreads / 2; offset > 0; offset >>= 1) {
    if (tid < offset) red[tid] = f_max(red[tid], red[tid + offset]);
    __syncthreads();
  }
  const float before = red[0];
  __syncthreads();
  const int c = c0 + tid;
  red[tid] = c < chunks ? cm_row[c] : neg_inf();
  __syncthreads();
  for (int offset = 1; offset < kLongSoftmaxThreads; offset <<= 1) {
    const float other = tid >= offset ? red[tid - offset] : neg_inf();
    __syncthreads();
    red[tid] = f_max(red[tid], other);
    __syncthreads();
  }
  if (c >= chunks) return;
  const float m = f_max(before, red[tid]);
  const float m_prev = tid ? f_max(before, red[tid - 1]) : before;
  const float scale = ref_expf(f_sub(m_prev, m));
  const float* s_row = S + static_cast<std::size_t>(h) * lcap + 16 * c;
  float p[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) p[j] = ref_expf(f_sub(s_row[j], m));
  unsigned packed[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    packed[j] = bf16_rn(p[2 * j]) | (static_cast<unsigned>(bf16_rn(p[2 * j + 1])) << 16);
  auto* dst = reinterpret_cast<uint4*>(P + static_cast<std::size_t>(h) * lcap + 16 * c);
  dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  float x1[4];
#pragma unroll
  for (int q4 = 0; q4 < 4; ++q4) {
    const float lo = f_add(f_add(0.0F, p[2 * q4]), p[2 * q4 + 1]);
    const float hi = f_add(f_add(0.0F, p[8 + 2 * q4]), p[9 + 2 * q4]);
    x1[q4] = f_add(lo, hi);
  }
  SC[static_cast<std::size_t>(c) * kHeads + h] = scale;
  SM[static_cast<std::size_t>(c) * kHeads + h] = f_add(f_add(x1[0], x1[2]), f_add(x1[1], x1[3]));
  if (c == chunks - 1) MF[h] = m;
}

constexpr int kPvColumns = 32;  // output columns per CTA (4 tiles of 8)
constexpr int kPvBatch = 8;     // chunks per pipeline stage
constexpr int kPvStages = 3;
constexpr int kPvThreads = 96;  // warps: group 0 chains, group 1 chains, l chain
struct PvSmem {
  unsigned char v[kPvStages][kPvBatch * 16 * kPvColumns * 2];  // [chunk][key][col], swizzled
  unsigned char p[kPvStages][kPvBatch * kHeads * 16 * 2];      // [chunk][head][key], swizzled
  float sc[kPvStages][kPvBatch * kHeads];
  float sm[kPvStages][kPvBatch * kHeads];
  float l[kHeads];
};

__global__ void __launch_bounds__(kPvThreads, 1)
long_pv_kernel(const float* __restrict__ sink, const __nv_bfloat16* __restrict__ kv,
               const int* __restrict__ topk_idxs, int n, const int* __restrict__ length,
               const unsigned short* __restrict__ P, const float* __restrict__ SC,
               const float* __restrict__ SM, const float* __restrict__ MF, int lcap,
               __nv_bfloat16* __restrict__ out) {
  const int L = *length;
  if (L <= kShortLimit) return;
  const int chunks = (L + 15) / 16;
  const int batches = (chunks + kPvBatch - 1) / kPvBatch;
  extern __shared__ __align__(128) unsigned char smem[];
  PvSmem& sm = *reinterpret_cast<PvSmem*>(smem);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int column0 = static_cast<int>(blockIdx.x) * kPvColumns;
  const auto* kv_bytes = reinterpret_cast<const unsigned char*>(kv);
  const auto* p_bytes = reinterpret_cast<const unsigned char*>(P);
  auto issue = [&](int batch, int stage) {
    const int chunk0 = batch * kPvBatch;
    const unsigned v_s = smem_addr(sm.v[stage]), p_s = smem_addr(sm.p[stage]);
    const unsigned sc_s = smem_addr(sm.sc[stage]), sm_s = smem_addr(sm.sm[stage]);
    // V: kPvBatch x 16 keys x 4 chunks of 16 bytes.
    for (int e = tid; e < kPvBatch * 16 * 4; e += kPvThreads) {
      const int local = e >> 2, ch = e & 3;
      const int chunk = chunk0 + (local >> 4);
      const int key = chunk * 16 + (local & 15);
      const int row = chunk < chunks && key < L ? topk_idxs[key] : -1;
      const bool valid = row >= 0 && row < n;
      const int r = local & 15;
      cp_async16(v_s + local * (kPvColumns * 2) + ((ch ^ ((r >> 1) & 3)) << 4),
                 valid ? kv_bytes + static_cast<std::size_t>(row) * kRowBytes + column0 * 2 + ch * 16
                       : p_bytes,
                 valid);
    }
    // P: kPvBatch x 32 heads x 2 chunks of 16 bytes.
    for (int e = tid; e < kPvBatch * kHeads * 2; e += kPvThreads) {
      const int local = e >> 1, ch = e & 1;
      const int chunk = chunk0 + local / kHeads, head = local % kHeads;
      const bool valid = chunk < chunks;
      cp_async16(p_s + local * 32 + ((ch ^ ((head >> 2) & 1)) << 4),
                 p_bytes + (valid ? (static_cast<std::size_t>(head) * lcap + chunk * 16) * 2 + ch * 16 : 0),
                 valid);
    }
    // SC, SM: kPvBatch x 32 floats each.
    for (int e = tid; e < kPvBatch * 8 * 2; e += kPvThreads) {
      const int which = e / (kPvBatch * 8), local = e % (kPvBatch * 8);
      const int chunk = chunk0 + local / 8;
      const bool valid = chunk < chunks;
      const float* src = (which ? SM : SC) + (valid ? static_cast<std::size_t>(chunk) * kHeads + (local % 8) * 4 : 0);
      cp_async16((which ? sm_s : sc_s) + local * 16, src, valid);
    }
    cp_commit();
  };
  issue(0, 0);
  if (batches > 1) issue(1, 1);
  else cp_commit();
  const int g = lane >> 2, t4 = lane & 3;
  float acc[4][4] = {};
  float l = 0.0F;
  for (int batch = 0; batch < batches; ++batch) {
    const int stage = batch % kPvStages;
    cp_wait<1>();
    __syncthreads();
    if (batch + 2 < batches) issue(batch + 2, (batch + 2) % kPvStages);
    else cp_commit();
    const int live = min(kPvBatch, chunks - batch * kPvBatch);
    if (warp < 2) {
      const unsigned v_s = smem_addr(sm.v[stage]), p_s = smem_addr(sm.p[stage]);
      for (int u = 0; u < live; ++u) {
        unsigned a[4];
        {
          const int head = warp * kGroupHeads + (lane & 7) + ((lane >> 3) & 1) * 8;
          const int ch = lane >> 4;
          ldsm_x4(a, p_s + (u * kHeads + head) * 32 + ((ch ^ ((head >> 2) & 1)) << 4));
        }
        const float slo = sm.sc[stage][u * kHeads + warp * kGroupHeads + g];
        const float shi = sm.sc[stage][u * kHeads + warp * kGroupHeads + g + 8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          unsigned b[2];
          const int key = lane & 15;
          ldsm_x2_trans(b, v_s + (u * 16 + key) * (kPvColumns * 2) + ((t ^ ((key >> 1) & 3)) << 4));
          acc[t][0] = f_mul(acc[t][0], slo);
          acc[t][1] = f_mul(acc[t][1], slo);
          acc[t][2] = f_mul(acc[t][2], shi);
          acc[t][3] = f_mul(acc[t][3], shi);
          mma(acc[t], a[0], a[1], a[2], a[3], b[0], b[1]);
        }
      }
    } else {
      for (int u = 0; u < live; ++u)
        l = f_fma(sm.sc[stage][u * kHeads + lane], l, sm.sm[stage][u * kHeads + lane]);
    }
  }
  cp_wait<0>();
  if (warp == 2) {
    const ExpParts parts = exp_parts(f_sub(sink[lane], MF[lane]));
    sm.l[lane] = f_fma(parts.two_k, parts.e, l);
  }
  __syncthreads();
  if (warp < 2) {
    const float l_lo = sm.l[warp * kGroupHeads + g], l_hi = sm.l[warp * kGroupHeads + g + 8];
    auto* rows = reinterpret_cast<unsigned*>(out);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int column = column0 + t * 8 + 2 * t4;
      const unsigned lo = bf16_rn(f_div(acc[t][0], l_lo)) |
                          (static_cast<unsigned>(bf16_rn(f_div(acc[t][1], l_lo))) << 16);
      const unsigned hi = bf16_rn(f_div(acc[t][2], l_hi)) |
                          (static_cast<unsigned>(bf16_rn(f_div(acc[t][3], l_hi))) << 16);
      rows[((warp * kGroupHeads + g) * kDim + column) / 2] = lo;
      rows[((warp * kGroupHeads + g + 8) * kDim + column) / 2] = hi;
    }
  }
}

std::atomic<bool> long_prepared{false};
cudaError_t prepare_long_kernels() {
  cudaError_t status = cudaFuncSetAttribute(long_scores_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(sizeof(LongScoreSmem)));
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(long_pv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(sizeof(PvSmem)));
  if (status == cudaSuccess) long_prepared.store(true, std::memory_order_release);
  return status;
}

cudaError_t launch_long(const float* sink, const __nv_bfloat16* kv, __nv_bfloat16* out,
                        const __nv_bfloat16* q, const int* idxs, int keys, const int* length,
                        int max_topk, void* scratch, std::size_t scratch_bytes,
                        cudaStream_t stream) {
  if (max_topk <= kShortLimit || max_topk > kLongMaxTopk || !scratch ||
      scratch_bytes < long_scratch_bytes(max_topk) ||
      reinterpret_cast<std::uintptr_t>(scratch) % 256)
    return cudaErrorInvalidValue;
  if (!long_prepared.load(std::memory_order_acquire)) {
    const cudaError_t status = prepare_long_kernels();
    if (status != cudaSuccess) return status;
  }
  const LongScratch s = long_scratch(scratch, max_topk);
  const int tiles = s.lcap / kLongTileKeys;
  long_scores_kernel<<<tiles < 48 ? tiles : 48, kLongScoreThreads, sizeof(LongScoreSmem), stream>>>(
      kv, q, idxs, keys, length, s.s, s.cm, s.lcap, s.ccap);
  long_softmax_kernel<<<dim3(kHeads, (s.ccap + kLongSoftmaxThreads - 1) / kLongSoftmaxThreads),
                        kLongSoftmaxThreads, 0, stream>>>(s.s, s.cm, length, s.lcap, s.ccap, s.p,
                                                          s.sc, s.sm, s.mf);
  long_pv_kernel<<<kDim / kPvColumns, kPvThreads, sizeof(PvSmem), stream>>>(
      sink, kv, idxs, keys, length, s.p, s.sc, s.sm, s.mf, s.lcap, out);
  return cudaGetLastError();
}

}  // namespace

// Opts both kernels into the 99 KB shared-memory plan; call once per device
// context before capturing launches (a launch does it lazily otherwise).
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_prepare() {
  return prepare_kernels();
}

// out[32][512] = the admitted sparse_tp2 cubin's output for b = m = 1:
// attn_sink fp32[32], kv bf16[keys][512], q bf16[32][512], idxs int32[topk].
// topk <= 256 (cudaErrorInvalidValue otherwise; the caller keeps the cubin).
// out doubles as the score exchange buffer until the outputs are stored, so it
// must not alias the inputs (the cubin only writes it at the end).
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2(
    const void* sink, const void* kv, void* out, const void* q, const void* idxs, int keys,
    int topk, cudaStream_t stream) {
  return launch<8>(static_cast<const float*>(sink), static_cast<const __nv_bfloat16*>(kv),
                   static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q),
                   static_cast<const int*>(idxs), keys, topk, stream);
}

// Same computation with clusters of 4 (V slices reuse the K buffer when the
// shared-memory plan needs it); kept for the benchmark.
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_c4(
    const void* sink, const void* kv, void* out, const void* q, const void* idxs, int keys,
    int topk, cudaStream_t stream) {
  return launch<4>(static_cast<const float*>(sink), static_cast<const __nv_bfloat16*>(kv),
                   static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q),
                   static_cast<const int*>(idxs), keys, topk, stream);
}

// Scratch bytes the dynamic launch needs for lists of up to max_topk entries
// (0 when max_topk <= 256).
extern "C" unsigned long long mirage_deepseek_v4_sparse_attention_tp2_long_scratch(int max_topk) {
  return max_topk <= kShortLimit ? 0ULL
                                 : static_cast<unsigned long long>(long_scratch_bytes(max_topk));
}

// Opts the short twin and the long-list kernels into their shared-memory
// plans; call once per device context before capture.
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_long_prepare() {
  cudaError_t status = prepare_kernels();
  if (status == cudaSuccess) status = prepare_long_kernels();
  return status;
}

// Device-length launch for graph replay at any position: the list length is
// read from *length (int). Lists of <= 256 entries run the short twin with
// that exact length; longer lists (<= max_topk <= 8320) take the three-pass
// path with `scratch` (see ..._long_scratch). The kernel that does not own
// the length returns at once.
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_dynamic(
    const void* sink, const void* kv, void* out, const void* q, const void* idxs, int keys,
    const void* length, int max_topk, void* scratch, unsigned long long scratch_bytes,
    cudaStream_t stream) {
  if (!length || max_topk <= 0 || max_topk > kLongMaxTopk) return cudaErrorInvalidValue;
  const auto* sink_f = static_cast<const float*>(sink);
  const auto* kv_b = static_cast<const __nv_bfloat16*>(kv);
  auto* out_b = static_cast<__nv_bfloat16*>(out);
  const auto* q_b = static_cast<const __nv_bfloat16*>(q);
  const auto* list = static_cast<const int*>(idxs);
  const auto* device_length = static_cast<const int*>(length);
  cudaError_t status = launch<8>(sink_f, kv_b, out_b, q_b, list, keys, kShortLimit, stream,
                                 device_length);
  if (status == cudaSuccess && max_topk > kShortLimit)
    status = launch_long(sink_f, kv_b, out_b, q_b, list, keys, device_length, max_topk, scratch,
                         static_cast<std::size_t>(scratch_bytes), stream);
  return status;
}

// The long path alone (test hook): same contract as the dynamic launch for
// lists longer than 256 entries.
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_long(
    const void* sink, const void* kv, void* out, const void* q, const void* idxs, int keys,
    const void* length, int max_topk, void* scratch, unsigned long long scratch_bytes,
    cudaStream_t stream) {
  return launch_long(static_cast<const float*>(sink), static_cast<const __nv_bfloat16*>(kv),
                     static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q),
                     static_cast<const int*>(idxs), keys, static_cast<const int*>(length),
                     max_topk, scratch, static_cast<std::size_t>(scratch_bytes), stream);
}
