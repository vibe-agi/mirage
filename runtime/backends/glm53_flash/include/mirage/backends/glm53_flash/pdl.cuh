// Programmatic dependent launch for the GLM-5.3-Flash kernels: each launch may begin while the previous kernel in
// the stream drains (its launch latency and any input-independent prologue overlap); every kernel calls
// glm53_pdl::wait() before reading what earlier kernels wrote (a no-op without a programmatic predecessor).
// MIRAGE_GLM53_PDL=0 launches without the attribute (plain stream order).
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <utility>

// GLM53_PDL_TRIGGER=1: wait() also lets the next kernel launch (griddepcontrol.launch_dependents) once every CTA of
// this one has passed its wait (safe: no kernel writes anything, or reads what an earlier kernel wrote, before its
// wait()). Measured slower (2026-11-16 window 10, NVFP4 verify 8 rows: 43.88 vs 40.91 ms per step, 16-row prefill
// spans 103 vs 80 ms), so off: the next kernel launches as this one's CTAs exit.
#ifndef GLM53_PDL_TRIGGER
#define GLM53_PDL_TRIGGER 0
#endif

namespace glm53_pdl {

__device__ __forceinline__ void wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if GLM53_PDL_TRIGGER
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

inline bool enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MIRAGE_GLM53_PDL");
    return !(e && e[0] == '0');
  }();
  return on;
}

template <class... P, class... A>
inline void launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, A&&... args) {
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = enabled() ? 1 : 0;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  (void)cudaLaunchKernelEx(&cfg, kernel, static_cast<P>(std::forward<A>(args))...);  // errors: cudaGetLastError()
}

}  // namespace glm53_pdl
