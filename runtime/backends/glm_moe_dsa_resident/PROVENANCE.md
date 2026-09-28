# GLM MoE-DSA resident backend provenance

This private backend targets the official GLM-5.3 MoE-DSA family contract at
`sm_121`, without checkpoint paths or layer identifiers in the implementation.
It is not a Python, PyTorch, Transformers, or vLLM runtime dependency.

## Frozen reference

- vLLM revision:
  [`487ecf187d3dfe74d2cf6119a92881dba403c219`](https://github.com/vllm-project/vllm/tree/487ecf187d3dfe74d2cf6119a92881dba403c219)
- License: Apache-2.0; an unmodified copy is retained in
  `LICENSES/vLLM-Apache-2.0.txt`.
- `vllm/model_executor/layers/fused_moe/router/gate_linear.py`:
  `6fca8c7fba361ac79418dd56d6d3c281ef04f34ebfdd2044cb1d12e1fa9e70d7`
- `csrc/libtorch_stable/moe/dsv3_router_gemm_bf16_out.cu`:
  `741fd9d4b21795a07b52b70d2158e31ff91d8b72f39974fefec147a9d3396ff9`
- `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py`:
  `6a541bfdcf9e9a09fc888ea3f4a2e9689181e889e3a3ac9f49716d8d59cca142`
- `csrc/libtorch_stable/moe/grouped_topk_kernels.cu`:
  `6b025758e54dda2db992cd685ff12f32998085f133feadb081f2af7d108ddc2e`

`router_gate_m1.cu` is a narrow AOT adaptation of the cited vLLM Router GEMM:
Torch bindings, general runtime dispatch, shapes other than M=1/H=6144/E=256,
and unused template instantiations were removed. Mirage adds an in-place,
shared-memory-staged BF16-to-FP32 expansion kernel so the frozen zero-workspace
Plan can preserve the pinned BF16-result-then-FP32-cast fallback semantics.
This does not prove the reduction is generally interchangeable with the actual
pinned `F.linear`/cuBLAS call. The current integrated Bridge independently matches
the official fixed input's ordered Top-8 and eight weights exactly; it does not
capture all 256 intermediate logits or prove route parity on other inputs.
The synthetic smoke is insufficient for any such numerical claim.

`router_topk_m1.cu` is a clean-room fixed-shape implementation from the cited
semantic and CUDA references. It preserves sigmoid
`0.5*tanh(0.5*x)+0.5`, finite-input handling, correction bias for selection
only, smaller-Expert-ID tie breaking, descending route order, unbiased score
gather, normalization, and the 2.5 routing scale. The official configuration
has one group and selects that one group; therefore no group is masked.

## Runtime boundary

The two advertised Router operations are stateless AOT CUDA launches. They do
not allocate, compile, inspect files, or select an algorithm online. The caller
owns every tensor and stream. The Gate uses the first 512 bytes of its 1024-byte
FP32 output as a transient BF16 result, then stages all 256 values in shared
memory before expanding them in place.

`ResidentKernelPluginV1` now has reviewed activation `create/destroy` ownership.
The Registry retains the immutable activation input and CUDA context owner;
the shared Plugin loads authenticated modules during activation and releases
them after Runtime work drains. No process-global mutable owner or launch-time
setup is required. This remains v1 and does not load one module per Plan node.
The Router's broader mathematical interchangeability still needs numerical
evidence; lifecycle support and one fixed input do not establish it.

## Shared Expert status

`SharedExpertWorkspaceLayout` and `launch_shared_expert_m1` form an executable,
allocation-free orchestration Module around final CUDA-ready FP8/packed-scale
w13 and w2 views. Host tests prove ordered quantize → w13 → SwiGLU/requant → w2
→ routed-add dispatch and fail-closed propagation. It is deliberately not
substituted for routed math. `shared_expert_plugin()` now advertises it through
the reviewed Resident v1 activation seam. The official four-node Bridge now
passes with native Router-generated demand and real PackageRuntime leases,
rather than a frozen routed output. It authenticates bounded Resident placement;
the complete Model/Resident Package activation path remains open.

The reviewed FP8 Adapter Plan now reserves 16,896 bytes (256-byte alignment).
`DriverSharedExpertM1Bundle` owns two authenticated DeepGEMM child modules and
one embedded shared-only cubin. It directly passes the four final Resident
weight/scale views to `DriverKernelBundle::launch_operands`; it does not create
an Expert Block or repack weights. All functions load during activation.

`shared_m1_glue.cu` is original Apache-2.0 Mirage code implementing the pinned
shared path's semantics, not a copy of the routed glue. It rounds SiLU to BF16
before multiplying by `up`, rounds that product to BF16, and then applies the
native packed UE8M0 exponent/mantissa quantization. Both input-scale artifacts
initialize their complete four-row TMA footprints (192/64 bytes). A nullable,
caller-owned diagnostic output captures the very BF16 product being quantized;
the normal launch passes null. No extra CUDA entry or online allocation exists.

Additional immutable semantic references at the same pinned vLLM revision:

| Source | SHA-256 |
|---|---|
| `csrc/libtorch_stable/activation_kernels.cu` | `4b9339f37553bc6f1f369a2c4b2a2222536f638e73b61c9d5bda87d3a4e478d7` |
| `csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu` | `1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105` |
| `vllm/model_executor/models/deepseek_v2.py` | `58d8916458de7c6f73b40bfef9d2f57bdd6fa0fb79be9e269331af6e66149fe2` |
| `vllm/model_executor/layers/quantization/input_quant_fp8.py` | `b16ee19f3f75affbaad6feb2099583932f8e4d5c51616b84d8aa5316a72b6ef2` |

`tools/shared_m1_oracle.py` is offline-only: it checks the full pinned source
and installed Python callable set, loads exactly the six official shared source
tensors, finalizes the actual `DeepseekV2MLP`, and proves all four final operands
equal the Bridge package. HF snapshot blob links are resolved only offline;
the pinned index and individual source-content hashes remain mandatory. Two
independent module loads capture the actual quantizer, GEMM and SiLU calls.
Unused native scale padding is normalized only in the saved Oracle artifact,
never in the tensor consumed by the reference.

The 2026-09-05 GB10 standalone comparison passes all eight stages bit-exact,
including 6,144/6,144 BF16 shared and combined outputs. Two fresh cubin compiles
are byte-identical; one `sm_120` ELF, no PTX, exactly three expected entries.
Isolated-allocation Compute Sanitizer memcheck with 128-byte padding reports
zero errors. See [the review receipt](../../../reports/glm53-753b-plan-review/README.md)
for hashes, commands and the deliberately bounded scope.

## Verification scope

Host Release and ASan/UBSan tests validate descriptors, element strides,
alignment, alias rejection, M=1 bounds, Router output order, Top-K semantics,
and shared-Expert orchestration. They do not establish CUDA numerical parity.
The independent standalone shared numerical gate above is separate evidence.
The integrated GPU gate uses a fixed official FFN input, real native Router IDs,
eight faulted official Expert Blocks, and native shared execution. Release and
host-sanitized runs each match 15 raw observations to the pinned Oracle across
cold/warm/post-reset execution. Full-layer/model execution, general Router parity,
registered-Arena TMA safety and whole-model memory accounting remain open.
