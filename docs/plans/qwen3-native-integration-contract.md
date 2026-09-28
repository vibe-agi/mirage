# Qwen resident control: native integration seam (v1)

2026-09-11. Implements the existing
[active control plan](fully-resident-engine-comparison.md), not a new architecture.
The preceding complete vLLM execution, source inspection, post-load witnesses
and normal-path profile are retained; do not repeat acquisition or the first
benchmark. This document fixes implementation ownership and logical ports.
It does not fabricate a completed native launch/workspace qualification.

## Unchanged public interfaces

Use `ExpertBlockCompiler` / `CompiledExpertPayload`, the existing generic Offline
Build, `ResidentKernelPluginV1` and `RoutedExpertKernelPluginV1`. Runtime remains
model-agnostic. Main owns public headers, registry integration, parent/shared
CMake, complete Model Plan/Package composition and device scheduling.

Initial complete-model bring-up uses M=1 with normal causal KV history. This
means serial prefill until a genuine batched path is implemented; report it
honestly against normal vLLM prefill. Do not remove layers/Experts, change FP8
precision, turn off reference graphs/fusions, or claim this is a high-throughput
prefill implementation.

## Logical native ports

All sizes below are the admitted official control instance, not constants for
Generic Runtime. Source-family recognition still derives dimensions from config
and inventory. Tensor strides are element strides; unspecified trailing axes
are zero. Buffers are contiguous unless a final scale layout explicitly says
otherwise. All kernel IDs remain v1 and live only in Adapter/Plugin code.

| Kernel ID suffix under `qwen3_moe.` | Inputs | Outputs / mutable state | Resident operands |
|---|---|---|---|
| `embedding.v1` | I64 `[1]` | BF16 `[1,H]` | BF16 `[V,H]` |
| `initialize_residual_rmsnorm.v1` | BF16 `[1,H]` | BF16 normalized `[1,H]`; mutable BF16 residual `[1,H]` initialized from input each step | BF16 gamma `[H]` |
| `input_residual_rmsnorm.v1`, `post_attention_residual_rmsnorm.v1` | BF16 `[1,H]` | BF16 normalized `[1,H]`; mutable BF16 residual `[1,H]` | BF16 gamma `[H]` |
| `final_rmsnorm.v1` | BF16 hidden/residual, each `[1,H]` | BF16 `[1,H]`, neither input modified | BF16 gamma `[H]` |
| `fp8_qkv.v1` | BF16 `[1,2048]` | combined BF16 `[1,5120]`, Q/K/V widths 4096/512/512 | FP8 `[5120,2048]`; I32 `[5120,4]`, strides `[1,5120]` |
| `fp8_attention_output.v1` | BF16 `[1,4096]` | BF16 `[1,2048]` | FP8 `[2048,4096]`; I32 `[2048,8]`, strides `[1,2048]` |
| `router_gate.v1` | BF16 `[1,H]` | BF16 `[1,E]` | BF16 `[E,H]` |
| `router_softmax_top8.v1` | BF16 `[1,128]` | I32 `[1,8]` ordered IDs, F32 `[1,8]` renormalized weights | none |
| `lm_head.v1` | BF16 `[1,H]` | BF16 `[1,V]` | BF16 `[V,H]` |
| `greedy_argmax.v1` | BF16 `[1,V]` | I64 `[1]` | none |

Here H=2048, E=128, V=151936 for the first native instance. The remaining
integration ports use the same public Plugin ABI:

- `qwen3_moe.qk_norm_rope.v1`: combined BF16 `[1,5120]` input; outputs Q
  `[1,32,128]`, K/V `[1,4,128]`. Read-only operands: two BF16 gamma `[128]`
  vectors and BF16 RoPE cache `[max_positions,128]` (cos64 then sin64).
  Position comes from `ResidentLaunchV1.position`; reject outside the table.
  Match actual norm/rotary provider rounding and generation of the cached
  values before admitting the operand. Do not generate CPU trigonometry and
  assume equality to the normal reference. Workspace is supplied by the real
  implementation, not guessed by Plan. No mutable state in this operation.
- `qwen3_moe.gqa_decode.v1`: Q/K/V inputs as above, BF16 `[1,4096]` output;
  mutable BF16 cache `[512,4,16,256]`, element strides `[16384,256,1024,1]`.
  Actual candidate workspace374016, alignment256; M1/max8192. Four-position
  operator parity is recorded separately, not full-model qualification.
- `qwen3_moe.fp8_routed_expert.v1`: BF16 hidden `[1,2048]`, ordered I32 IDs
  `[1,8]`, F32 weights `[1,8]`; BF16 output `[1,2048]`. No Resident operands
  or mutable KV. Runtime provides the eight generation-bearing route bindings
  and stable-unique demand through `RoutedExpertKernelPluginV1`. Domain128/Top8,
  exact4,759,552-byte block views as below. The reference uses grouped GEMM;
  preserve the actual activation/weight/reduction rounding. All real demanded
  Experts must execute. No online weight copy/repack to create an easier layout.
  Actual grouped capture and bounded native replay now bind workspace2,475,776 B,
  alignment256, max_tokens1; the Package and node must declare the same exact
  value. The current26-launch implementation is a correctness baseline, not a
  performance optimization or complete-model qualification.

Norm epsilon is 1e-6. Match the current IR/native reference's FP32 variance and
BF16 narrowing points, **not** the legacy GLM `_C` norm arithmetic. The actual
profile includes generated fused norm/quant and packed SwiGLU/quant kernels;
standalone operations must still pass numerical composition against that normal
reference. Do not weaken this gate or switch providers independently per node.

Normal GEMM decode templates observed split-K=1, but final TMA extents and
activation-scale footprints still require explicit measurement. Expert kernels
use the grouped family in the reference. A normal single-Expert projection is
not automatically its numerical/performance equivalent.

## Offline Expert layout seam

The block compiler consumes the already-validated `Qwen3MoeFp8Contract`, one
`ExpertBlock` and the existing `SourceTensorReader`; it returns
`CompiledExpertPayload`. Reuse the proven FP8 requantization/scale packing.
Order: W13 `[gate;up]`, W13 packed scales, W2, W2 packed scales. Roles are
`w13_weight`, `w13_weight_scale_inv`, `w2_weight`, `w2_weight_scale_inv`.
For H=2048/I=768 this is 4,759,552 bytes before any pack separation/alignment:
3,145,728 + 24,576 + 1,572,864 + 16,384. All source identities are retained.

Do not copy the GLM package's kernel/workspace metadata. A production Package
assembler must receive the selected, qualified Qwen kernel contract. In this
slice, fixture use of generic Offline Build tests durability and physical bytes;
it does not register a fake complete Adapter or publish the full model.

## Ownership and acceptance

- A: `src/mirage/adapters/qwen3_moe_compiler.py` and its new test file only.
  Complete block compiler through the existing generic Build, real tiny source
  fixtures and byte/layout/source-identity checks; no new publisher framework.
- B: `runtime/backends/qwen3_moe_resident/basic/` only. Implement token I/O,
  IR-semantic RMSNorm, BF16 router/head linear, and softmax Top8 through the
  existing Plugin interface. Descriptor/lifetime tests, AOT source and bounded
  device test entry points; retain upstream attribution. No GQA or FP8 GEMM.
- C: `runtime/backends/qwen3_moe_resident/linear/` only. Measured normal FP8
  QKV/O AOT path, two complete Plugin operations and fixture/device harness.
  Reuse existing freeze helpers, no old w2-specific freezer import, no new
  broad receipt framework. Do not edit the shared DeepGEMM reader/Driver.
- Main: GQA/QK/RoPE, shared/parent integration, actual GPU runs, full diff review,
  independent tests and complete model composition. No simultaneous device jobs.

Create performs all native loading/BLAS setup/warmup. Launch only uses borrowed
views, bounded preallocated workspace and the caller's stream; no JIT, online
repack/source reads/Python/Torch or launch-time allocation. Errors fail closed
and work/leases drain before resources retire. C++ host tests are not a CUDA
numeric gate; one operation is not a complete layer/model acceptance.

These implementations, Resident recipes, complete Plan and native composition
now exist. The next unfinished work is complete Package publication, real
Package → ModelRuntime execution of all48 layers and the paired control. No old
753B micro-optimization queue, full 730GB rebuild, commit or push.
