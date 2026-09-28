# GLM MoE-DSA M=1 resident backend

This isolated Module implements the two resident Router operations needed by
the official GLM-5.3 bridge:

- `glm_moe_dsa.router_gate_fp32.v1`
- `glm_moe_dsa.router_sigmoid_noaux_topk.v1`

Its Interface is the frozen `ResidentKernelPluginV1`. The Implementation is
stateless, enqueue-only AOT CUDA: no Python/PyTorch/vLLM runtime, file parsing,
JIT, online repack, `cudaMalloc`, or hidden default stream. Descriptor
validation fixes M=1, H=6144, E=256, Top-8, final element strides, target SM,
pointer alignment, and non-aliasing before any CUDA call.

The shared-Expert executor is a separate deep Module. It owns the ordered
quantize/w13/SwiGLU-requant/w2/add policy behind five narrow primitive calls,
while callers own all memory. It is not in the Plugin's advertised kernel set
until its Plan workspace and activation-owned DeepGEMM loader are available.

See [PROVENANCE.md](PROVENANCE.md) for source identity, licensing, exact
semantic choices, and remaining numerical gates.

## Host verification

```bash
cmake -S runtime/backends/glm_moe_dsa_resident \
  -B /tmp/mirage-glm-moe-dsa-resident \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-glm-moe-dsa-resident --parallel
ctest --test-dir /tmp/mirage-glm-moe-dsa-resident --output-on-failure
```

For ASan/UBSan, add
`-DMIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_SANITIZERS=ON` in a Debug build.

## GB10 compile and smoke gate

Run this only in the pinned CUDA 13 reference environment:

```bash
cmake -S runtime/backends/glm_moe_dsa_resident \
  -B /tmp/mirage-glm-moe-dsa-resident-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DMIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build /tmp/mirage-glm-moe-dsa-resident-cuda --parallel
ctest --test-dir /tmp/mirage-glm-moe-dsa-resident-cuda \
  --output-on-failure
```

The CUDA test derives routes from its Gate and does not inject an official
route. It is only a compile/enqueue/synthetic-math smoke test. Acceptance still
requires the frozen official 753B Resident fixture against the pinned vLLM
oracle, with bit-exact Expert IDs and the project's fixed floating-point gate.
