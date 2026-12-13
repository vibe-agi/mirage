// Included within the Kimi implementation namespace.
#ifdef K31_TENSOR
__device__ __forceinline__ unsigned pair_bits(float a, float b) {
  auto v = __floats2bfloat162_rn(a, b);
  return unsigned(__bfloat16_as_ushort(v.x)) | (unsigned(__bfloat16_as_ushort(v.y)) << 16);
}
__global__ void make_tensor_book(const Pair* book, uint2* packed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto w = book[i];
  packed[i] = make_uint2(pair_bits(w.lo, w.hi), pair_bits(w.lo - float(BF(w.lo)), w.hi - float(BF(w.hi))));
}
__device__ __forceinline__ void mma16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                      unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <bool Down, bool Paired>
__global__ void tensor_expert(const ResidentExpert* tables, const uint2* book, GroupIndex plan,
                              const unsigned* input, float* out) {
  constexpr int K = Down ? intermediate : latent;
  constexpr int M = Down ? latent : intermediate;
  constexpr int R = 2;
  constexpr int Rows = Down ? R : R / 2;
  constexpr int T = Paired ? 4 : 2;
  if (int(blockIdx.y) >= plan.total[Paired ? 1 : 0])
    return;
  int group = Paired ? plan.capacity - 2 * (int(blockIdx.y) + 1) : int(blockIdx.y);
  const auto& e = tables[plan.ids[group]];
  const auto& w = Down ? e.w2 : e.w1;
  int row = (blockIdx.x * blockDim.x / 32 + threadIdx.x / 32) * Rows * 16;
  int lane = threadIdx.x % 32, id = lane / 4, pair = lane % 4;
  unsigned q = w.rate.q;
  const auto* x = input + size_t(group) * K * reuse;
  float c[R][T][4] = {};
  // Four adjacent lanes consume the same two weight rows. Fetch four
  // consecutive words per row once for 64 columns (four MMA steps).
  // The starting bit is 0 or 16 within the first word. Up through q=6
  // all lookaheads fit in the quartet. Rate::words includes final padding.
  static_assert(K % 128 == 0);
#pragma unroll 1
  for (int chunk = 0; chunk < K / 16; chunk += 4) {
    unsigned start = chunk * 4 * q;
    unsigned w0[R], w1[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const auto* src =
          (r < Rows ? w.words : e.w3.words) + ((row + r % Rows * 16 + id) * w.stride) + (start >> 5) + pair;
      w0[r] = src[0];
      w1[r] = src[8 * w.stride];
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      int k = chunk + kk;
      unsigned base = (start & 31) + kk * 4 * q + w.rate.offset(pair);
      unsigned ix = base >> 5, shift = base & 31;
#pragma unroll
      for (int r = 0; r < R; r++) {
        unsigned a0 = __shfl_sync(0xffffffffu, w0[r], ix, 4), b0 = __shfl_sync(0xffffffffu, w0[r], ix + 1, 4);
        unsigned a1 = __shfl_sync(0xffffffffu, w1[r], ix, 4), b1 = __shfl_sync(0xffffffffu, w1[r], ix + 1, 4);
        // At q=8 the last step crosses bit 127. Replace the wrapped lane 0.
        if (kk == 3 && q == 8) {
          const auto* src =
              (r < Rows ? w.words : e.w3.words) + ((row + r % Rows * 16 + id) * w.stride) + (start >> 5) + 4;
          b0 = src[0];
          b1 = src[8 * w.stride];
        }
        unsigned m0 = __funnelshift_r(a0, b0, shift);
        unsigned m1 = __funnelshift_r(a1, b1, shift);
        auto v0 = book[m0 & 4095], v1 = book[m1 & 4095], v2 = book[(m0 >> (2 * q)) & 4095],
             v3 = book[(m1 >> (2 * q)) & 4095];
#pragma unroll
        for (int j = 0; j < T; j++) {
          uint4 v = reinterpret_cast<const uint4*>(x)[((j / 2) * (K / 8) + k * 2 + j % 2) * 32 + lane];
          mma16(c[r][j], v0.x, v1.x, v2.x, v3.x, v.x, v.y);
          mma16(c[r][j], v0.y, v1.y, v2.y, v3.y, v.x, v.y);
          mma16(c[r][j], v0.x, v1.x, v2.x, v3.x, v.z, v.w);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; r++)
    for (int j = 0; j < T; j++)
      for (int i = 0; i < 4; i++) {
        int a = row + r * 16 + id + i / 2 * 8;
        int target = plan.order[group * reuse + j * 8 + pair * 2 + i % 2];
        float v = c[r][j][i] * float(w.scale[a]);
        if constexpr (!Down)
          v = activate(v, c[r + Rows][j][i] * float(e.w3.scale[a]));
        if (target >= 0)
          out[target * M + a] = v;
      }
}
#endif
