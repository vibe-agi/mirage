// Exact arithmetic of the frozen serving WO-A input quant: the Triton cubin
// reports/deepseek-v4-0731-vllm-parity-20260927/woa-native/quant-aot/quant.cubin,
// entry _fused_inv_rope_fp8_quant_per_head (grid (tokens, heads), 128 threads,
// thread i = dims 4i..4i+3 of one (token, head), warp w = 128-dim block w).
// Read off its SASS (sm_121a), every rounding step as explicit PTX so that
// compiler flags cannot change it:
//   x      = f32(bf16 o[t][h][d])
//   dims 448..511 (rope tail, pair j = (d - 448) / 2, c = cs[pos][j],
//   s = cs[pos][32 + j]):  y[2j'] = fma(x[2j'], c, x[2j'+1] * s)
//                           y[2j'+1] = fma(x[2j'+1], c, -(x[2j'] * s))
//                           (FMUL then FFMA, no other contraction)
//   other dims: y = x
//   per 128-dim block: a = max(max_i |y_i|, 1e-10)   (FMNMX: NaN dropped,
//                                                     order-free)
//   u = a * 0x3b124925 (1/448, FMUL); l = libdevice log2f(u) (the PTX below,
//   denormal pre-scale, FTZ polynomial); scale = ex2.approx.ftz(ceil.ftz(l))
//   q_i = e4m3.satfinite(min.xorsign.abs(div.full(y_i, scale), 448))
//   div.full(y, b) = rcp.approx(b') * y' (b' = b / 4, y' = y / 4 when b > 2^126;
//   b' = b * 2^24, y' = y * 2^24 when b < 2^-126), one MUFU.RCP per block
//   scale byte = exponent field of scale (UE8M0); a head's word packs block w
//   in byte w.
#pragma once

#include <cstdint>

namespace mirage_woa {

__device__ __forceinline__ float fmul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float ffma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float fabs_max(float m, float v) {
  float r;
  asm("{\n.reg .f32 t;\nabs.f32 t, %2;\nmax.f32 %0, %1, t;\n}" : "=f"(r) : "f"(m), "f"(v));
  return r;
}
__device__ __forceinline__ float fmax_(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

// Inverse RoPE of one (even, odd) dim pair with the pair's cos c and sin s.
__device__ __forceinline__ void inv_rope(float& x0, float& x1, float c, float s) {
  const float a = fmul(x1, s), b = fmul(x0, s);
  float y0, y1;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(y0) : "f"(x0), "f"(c), "f"(a));
  asm("{\n.reg .f32 nb;\nneg.f32 nb, %3;\nfma.rn.f32 %0, %1, %2, nb;\n}" : "=f"(y1) : "f"(x1), "f"(c), "f"(b));
  x0 = y0;
  x1 = y1;
}

// Block scale from the block's raw absolute maximum (before the 1e-10 floor):
// the cubin's max(.., 1e-10), FMUL by 1/448, libdevice log2f, ceil, ex2.
__device__ __forceinline__ float block_scale(float amax) {
  float scale;
  asm("{\n"
      ".reg .pred p4, p5, p7;\n"
      ".reg .b32 a, r80, r81, r7, r82, r83, r84, r85, r86, r88, r89, r92, r94, r96, r98, r100;\n"
      ".reg .b32 r102, r104, r106, r108, r109, r110, r112, r142, r120, r121;\n"
      "max.f32 a, %1, 0f2EDBE6FF;\n"
      "mul.rn.f32 r80, a, 0f3B124925;\n"
      "setp.lt.f32 p4, r80, 0f00800000;\n"
      "mul.rn.f32 r81, r80, 0f4B000000;\n"
      "selp.f32 r7, r81, r80, p4;\n"
      "selp.f32 r82, 0fC1B80000, 0f00000000, p4;\n"
      "add.s32 r83, r7, -1060439283;\n"
      "and.b32 r84, r83, -8388608;\n"
      "sub.s32 r85, r7, r84;\n"
      "cvt.rn.f32.s32 r86, r84;\n"
      "fma.rn.ftz.f32 r88, r86, 0f34000000, r82;\n"
      "add.rn.f32 r89, r85, 0fBF800000;\n"
      "fma.rn.ftz.f32 r92, 0f3DC6B27F, r89, 0fBE2C7F30;\n"
      "fma.rn.ftz.f32 r94, r92, r89, 0f3E2FCF2A;\n"
      "fma.rn.ftz.f32 r96, r94, r89, 0fBE374E43;\n"
      "fma.rn.ftz.f32 r98, r96, r89, 0f3E520BF4;\n"
      "fma.rn.ftz.f32 r100, r98, r89, 0fBE763C8B;\n"
      "fma.rn.ftz.f32 r102, r100, r89, 0f3E93BF99;\n"
      "fma.rn.ftz.f32 r104, r102, r89, 0fBEB8AA49;\n"
      "fma.rn.ftz.f32 r106, r104, r89, 0f3EF6384A;\n"
      "fma.rn.ftz.f32 r108, r106, r89, 0fBF38AA3B;\n"
      "mul.rn.f32 r109, r89, r108;\n"
      "mul.rn.f32 r110, r89, r109;\n"
      "fma.rn.ftz.f32 r112, r89, 0f3FB8AA3B, r110;\n"
      "add.rn.f32 r142, r88, r112;\n"
      "setp.lt.u32 p5, r7, 2139095040;\n"
      "@!p5 fma.rn.ftz.f32 r142, r7, 0f7F800000, 0f7F800000;\n"
      "setp.eq.f32 p7, r7, 0f00000000;\n"
      "selp.f32 r120, 0fFF800000, r142, p7;\n"
      "cvt.rpi.ftz.f32.f32 r121, r120;\n"
      "ex2.approx.ftz.f32 %0, r121;\n"
      "}\n"
      : "=f"(scale)
      : "f"(amax));
  return scale;
}

// div.full.f32(y, scale) for many y with one scale, as ptxas lowers it (one
// MUFU.RCP; operands pre-scaled for huge / tiny divisors).
struct Divisor {
  float rcp;
  bool big, tiny;  // scale > 2^126 (y / 4), !(scale >=u 2^-126) (y * 2^24)
};
__device__ __forceinline__ Divisor divisor(float scale) {
  Divisor d;
  unsigned big, tiny;
  asm("{\n"
      ".reg .pred pb, pn;\n"
      ".reg .f32 t;\n"
      "setp.gt.f32 pb, %3, 0f7E800000;\n"
      "setp.geu.f32 pn, %3, 0f00800000;\n"
      "mul.rn.f32 t, %3, 0f3E800000;\n"
      "selp.f32 t, t, %3, pb;\n"
      "@!pn mul.rn.f32 t, t, 0f4B800000;\n"
      "rcp.approx.ftz.f32 %0, t;\n"
      "selp.u32 %1, 1, 0, pb;\n"
      "selp.u32 %2, 0, 1, pn;\n"
      "}\n"
      : "=f"(d.rcp), "=r"(big), "=r"(tiny)
      : "f"(scale));
  d.big = big != 0;
  d.tiny = tiny != 0;
  return d;
}
__device__ __forceinline__ float divide(float y, const Divisor& d) {
  if (d.big) y = fmul(y, 0.25F);
  if (d.tiny) y = fmul(y, 16777216.0F);
  return fmul(d.rcp, y);
}
// Two quantized values (lo = first dim) as the cubin's e4m3x2 pack.
__device__ __forceinline__ unsigned quant_pair(float y0, float y1, const Divisor& d) {
  float q0 = divide(y0, d), q1 = divide(y1, d);
  asm("min.xorsign.abs.f32 %0, %0, 0f43E00000;" : "+f"(q0));
  asm("min.xorsign.abs.f32 %0, %0, 0f43E00000;" : "+f"(q1));
  unsigned short packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(q1), "f"(q0));
  return packed;
}
// UE8M0 byte of a block scale.
__device__ __forceinline__ unsigned scale_byte(float scale) { return (__float_as_uint(scale) >> 23) & 0xffu; }

}  // namespace mirage_woa
