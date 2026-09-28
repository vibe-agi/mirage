# GLM MoE-DSA native routed-Expert experiment

`reference_routed_backend.cu` is a correctness backend for the official
`zai-org/GLM-5.3` FP8 Expert Block. It directly consumes the frozen four-view,
38,043,648-byte Block and a route-ordered Top-8 binding set whose direct device
pointers remain pinned through completion. It performs dynamic
group-128 E4M3/UE8M0 activation quantization, two FP8 Expert projections,
SwiGLU, and FP32 weighted reduction without online weight repacking, JIT,
Python, PyTorch, vLLM Runtime, or launch-time allocation.

`reference_routed_expert_plugin_v1()` exposes the formal public routed Plugin
interface. Its `create` function allocates one stateless reference backend per
PackageRuntime activation and `destroy` releases that exact instance. There is
no mutable process-global backend selector or CUDA state. This reference
factory deliberately accepts only `workspace_max_tokens=1`; wider token
buckets require a separately verified backend/AOT recipe.

This backend intentionally uses scalar CUDA reductions. It is an independent
layout and lifecycle oracle, **not** a claim that the production DeepGEMM
performance gate has passed. The selected production design is documented in
`docs/research/native-kernel-decision-matrix.md`: build-time capture of pinned
SM121 DeepGEMM cubins plus an online pure-C++ Driver API launcher, initially
dispatching one active Expert page at a time so Mirage never copies arbitrary
cache pages into vLLM's required contiguous `[G,N,K]` weight tensor.

Main Agent may build this isolated target on a DGX Spark with:

```bash
cmake -S runtime/experiments/glm_moe_dsa_native \
  -B /tmp/mirage-glm-moe-dsa-native -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build /tmp/mirage-glm-moe-dsa-native --parallel
```

No GPU run is claimed by this subtask. Main owns the official Block/input
Oracle harness and all shared-CMake integration.
