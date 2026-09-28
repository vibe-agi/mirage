# Native RMSNorm family

This private Resident Plugin implements the four existing Adapter-selected v1
kernel IDs below. It does not change the public Plugin ABI or Generic Runtime.
Only BF16 contiguous `[1,6144]`, BF16 gamma `[6144]`, epsilon `1e-5`, `sm_121`,
zero workspace, and four disjoint 16-byte-aligned ranges are supported. Other
descriptors or pointer layouts fail before submission. The Offline Adapter is
responsible for selecting these IDs only for the frozen epsilon semantics;
the public descriptor does not carry an independently variable epsilon.

## Source and license

Upstream: [vLLM](https://github.com/vllm-project/vllm), revision
`487ecf187d3dfe74d2cf6119a92881dba403c219` (verified against the local Git HEAD).
All SHA-256 values below were verified before this port.

| Source at the pinned revision | SHA-256 |
| --- | --- |
| `csrc/libtorch_stable/layernorm_kernels.cu` | `2041b5da8fa2e2868c1ef6133a46d4ae85ffdbc599a8a5da0c5e66cb91c573f6` |
| `csrc/libtorch_stable/type_convert.cuh` | `9274a7464c53de92976f6b5a19cc548b315f5d85e68b825515a6ff1fd73be4ca` |
| `csrc/libtorch_stable/quantization/vectorization_utils.cuh` | `991d501211c90a6a5c88d1062723b04c73ca1418d84f8aa07e255bd97128dff8` |
| `csrc/libtorch_stable/cub_helpers.h` | `91bd3c5f862387c475806a13245f0353369439a4e83962d2798e820314c48c31` |
| `LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |

The port is in `cuda/norm_m1.cu`, with an explicit modification notice and vLLM
contributor attribution. The complete upstream Apache-2.0 license is retained
in `LICENSES/Apache-2.0.txt`. No upstream NOTICE file was present. CUDA/CUB remain
external CUDA Toolkit dependencies, not copied source bundles.

## Plan binding and arithmetic

The actual compiler is `src/mirage/adapters/glm_moe_dsa_plan.py`:
`_PlanBuilder.add_node` makes `operation_id` the node ID, not the kernel ID.
Selection therefore uses the immutable `kernel_id`; no layer-name parsing is
needed. Gamma is always `resident_operands[0]` and normalized output is always
`outputs[0]`.

| Kernel ID suffix (prefix `glm_moe_dsa.`) | Inputs | Mutable state | Semantics |
| --- | --- | --- | --- |
| `initialize_residual_rmsnorm.v1` | `[hidden]` | `[residual]` | On every launch overwrite residual with current hidden, then plain weighted RMSNorm |
| `input_residual_rmsnorm.v1` | `[hidden]` | `[residual]` | BF16-rounded hidden+residual becomes residual, then weighted RMSNorm |
| `post_attention_residual_rmsnorm.v1` | `[attention_output]` | `[residual]` | Same fused residual arithmetic, using post-attention gamma |
| `final_rmsnorm.v1` | `[hidden, residual]` | none | Same fused residual arithmetic for output; neither readonly input is modified |

Pinned `deepseek_v2.py` maps `GlmMoeDsaForCausalLM` to these first-layer, fused
input/post-attention and final `RMSNorm` calls. The selected reference path is
`vllm_c`, with batch-invariant mode disabled and aligned BF16 operands:

- Plain RMSNorm uses vec8, 768 threads and scalar-order FP32 squares within each
  vector. Initialization adds only the unconditional residual copy.
- Fused RMSNorm uses vec8, 1024 threads and packed BF16 addition. It **first
  rounds the sum to BF16**, then uses the upstream paired FP32 `sum_squares`.
- Both retain `cub::BlockReduce<float,1024>::Reduce(..., blockDim.x)`, the pinned
  CUB addition-operator selection, `rsqrtf(variance / hidden_size + epsilon)`, and
  FP32 `x * scale * gamma` followed by BF16 conversion. No fast-math flag is added.
- Final norm stages the rounded sum in its caller-owned output before the block
  barrier. This replaces the upstream in-place residual writeback, which the
  Plan does not authorize, without changing the arithmetic or adding a kernel.

Torch entry points, Python, dtype/rank/shape dispatch, unaligned fallback,
weightless paths, ROCm and batch-invariant specialization were removed. The
private implementation does not claim parity with those unimplemented modes.

## Ownership and preparation

`NormActivationInput` supplies the expected CUDA context and a retaining
`shared_ptr<const void>` control block; an alias of an empty owner is rejected.
An owning null alias is accepted because the pointer value is not dereferenced.
Create validates every selected descriptor, requires that context current,
checks actual SM 12.1, and prepares all three kernel instantiations using
`cudaFuncGetAttributes`. The optional native target emits only `121-real` SASS.

One immutable instance can be shared by all selected nodes and Sessions. No
request pointers, session IDs, positions, or mutable tensor state are retained.
Launch revalidates the descriptor, full pointer ranges and current context, then
enqueues one kernel on the supplied stream. There is no explicit allocation,
loading, JIT, Python or stream synchronization in launch. The Runtime must keep
all buffers and context valid until completion and drain every stream before
destroy. Instance destruction only releases the copied context owner.

## Build and evidence boundary

Host-only contract/lifecycle tests, with fake CUDA-boundary calls and **no
numerical Oracle**, are standalone:

```sh
cmake -S runtime/backends/glm_moe_dsa_resident/norm -B /tmp/mirage-norm-host -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-norm-host -j
ctest --test-dir /tmp/mirage-norm-host --output-on-failure
```

For the real target, set `MIRAGE_GLM_MOE_DSA_NORM_ENABLE_CUDA=ON` with CUDA 13+
and link `mirage_glm_moe_dsa_norm_plugin`. The header is
`mirage/backends/glm_moe_dsa_resident/norm_plugin.hpp`, exporting
`norm_plugin()` in the existing private Resident backend namespace.

Host tests cover all four bindings, independent activation owners, fail-closed
descriptor/context/pointer checks, preparation/allocation/launch failure and
1000 allocation-banned token launches. They do not execute CUDA or prove
numerical parity, actual GPU allocation tracing, sanitization of device code,
or complete model execution. Pinned-reference comparison and hardware evidence
must be produced separately; no host-generated expected numbers are substituted.

The CUDA option also builds `mirage_glm_moe_dsa_norm_m1_harness`, called with
`INPUT_DIR NEW_OUTPUT_DIR`. It reads only five fixed 12288-byte LE BF16 files:
`embedding_token42.bf16.bin`, `embedding_token43.bf16.bin`, `input_gamma.bf16.bin`,
`post_gamma.bf16.bin`, and `final_gamma.bf16.bin`. Standalone CUDA configuration
needs the existing project dependency `nlohmann_json` 3.12 available via CMake;
the full Runtime build already supplies it. The Plugin itself does not use JSON.

The runner validates four public descriptors, creates one owned-context Plugin
instance, then executes eight fixed cases using four preallocated device buffers.
It uploads only those inputs/gammas, never reads an expected output, and records
all uploaded input hashes for independent binding to the externally authenticated
Oracle receipt. Both first-init cases reuse the same residual; the second does
not upload it again. Each final case compares both readonly inputs after execution
against the uploaded bytes. Output/residual raw files are retained for every
completed case, with additional final `input_after` raw evidence. The final
residual files contain the unchanged Plan input, not upstream's discarded return.

Only after stream completion and native owner retirement is `receipt.json`
published. Failure returns nonzero, retains completed raw, and writes `failure.json`
where possible without publishing a success receipt. Receipt durability failure
retracts the success marker. If stream completion/context identity cannot be
established, potentially live native resources are deliberately retained until
this one-shot process exits. `execution_passed` concerns execution and pointer
invariants only; `numerical_parity_proven` stays false. The fixed numerical gates
and canonical Oracle verification belong to the separate offline comparison.
