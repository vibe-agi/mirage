// Includes' hash value: 84c76c8f84f4feb366915885ec5d3803

#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
        0, 1, 6144,
        128, 128,
        1,
        128, 16, 128,
        128, 128,
        0,
        5,
        128, 256,
        48,
        GemmType::Normal, false,
        cutlass::bfloat16_t,
        epilogue::transform::EpilogueIdentity,
        false,
        false,
        false,
        true,
        false,
        128,
        2
    >);
};
