// Includes' hash value: a1975f131e4040297f0c24325bd5f846

#include <deep_gemm/impls/sm120_split_k_reduce.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_split_k_reduce_impl<cutlass::bfloat16_t, 2>);
};
