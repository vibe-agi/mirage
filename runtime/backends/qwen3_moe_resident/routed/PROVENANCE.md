# Pinned numerical and native source boundary

- Target: official Qwen/Qwen3-30B-A3B-FP8 revision
  `d206ba732169f29bb77fbf80fc2c4b81d4d30782`.
- Original reference image:
  `sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`.
- vLLM source revision `487ecf187d3dfe74d2cf6119a92881dba403c219`, Apache-2.0.
  Exact source hashes are frozen in `tools/oracle.py`, covering the actual
  quantizer, DeepGEMM dispatch, permutation and ordinal weighted-reduction code.
- Actual DeepGEMM CPython312 extension SHA
  `0f8e9775f382275489fa4114c3ba47fef8077bff8fb97ef81cebd9173783b949`.
  Declared revision `8b1392b978f5a03c828dd1711090d7fb50958b8a`, MIT; associated
  CUTLASS lock `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, BSD-3-Clause.
  An installed DSO/declared revision is not reconstructed original source HEAD.

The original generator emitted two grouped F1 sm_120 cubins (no PTX). They are
embedded **without modifying source or cubin bytes**:

| Role | Bytes | SHA-256 |
|---|---:|---|
| W13 | 40856 | `5af81df0fb62c509df140b673bc55615672cc59a7a54390387f96e0d9c7e3ede` |
| W2 | 49184 | `08a83739b695c647a33138e4392e4cbed2a4add5cb07d30f4df8c3ee610526ff` |

Source SHA: W13
`25616aaa54e28df77ba69e4716a3184c0e2d177b67e3e5cb492a61b12a040817`;
W2 `2552f2c48b17c8c0b3b9975c2316dd765debac140239b2fc8eac9cc82e31d932`.
The capture retains original generator/NVCC commands, exact entry/templates,
10 TMA maps and pdl0/48CTA/384thread/92672shared launches. The private native
wrapper changes only TMA dimensions/outer scale stride to independent Blocks
and one local Expert0 region. All actual route bindings remain borrowed,
generation-bearing capabilities under the existing PackageRuntime.

The new `cuda/glue.cu` is independently written Mirage code with semantic
references, not copied vendor source. It uses the original input128-group
E8M0 rounding, packed fused SwiGLU's **post-product BF16 narrowing**, and
original-ordinal FP32 reduction before final BF16. The two padded scale groups
for intermediate width768 use the reference floor exponent, not zero bytes.
Their equivalence must be established by the unchanged GPU Oracle, not by
source comments. No normal-GEMM substitution, altered reference, or tolerance
relaxation is authorized.

Source reuse is limited to existing Mirage module-ownership/Driver idioms,
the shared build-only `aot_freeze_support`, and original compiled native cubins.
There is no historical w2-specific freezer import, Python runtime, vendor
runtime object lifecycle, online weight conversion or new receipt framework.

Each CUDA build preserves the existing complete license texts in `LICENSES/`:

- vLLM Apache-2.0 SHA `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`;
- DeepGEMM MIT SHA `6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85`;
- CUTLASS BSD-3-Clause SHA `80a7a18b73d41f64dd9ca881af35938f8de88b18c728703251f4c94d1299884d`.

This is only the routed native component needed by the complete resident model
control. No new performance experiment, full-model numerical qualification,
source-HEAD reconstruction or completed device-sanitizer result is claimed.

## Batched Prefill addition, 2026-09-12

The original cubins and `cuda/glue.cu` remain byte-identical. New
`cuda/batch_glue.cu` extends the same arithmetic over actual rows and adds
stable activation gather/scatter, without modifying weight layout. It is
independent Mirage code, Apache-2.0 semantic attribution as above, with its
reviewed SHA bound in `embed.py`. The existing DeepGEMM dynamic-M implementation
is used as documented in `impls/sm120_fp8_fp4_gemm_1d1d.cuh:138` and
`scheduler/gemm.cuh:97-105`; the GPU Oracle still decides numerical equality.

The by-value `const __grid_constant__` parameter pattern matches the existing
Driver ABI idiom already used for the original five DeepGEMM TMA descriptors.
No additional native dependency, vendor source patch or online host upload is
introduced. The batch reference reads the eight previously admitted final
Blocks, uses the unchanged normal provider selection, and retains the actual
batch source/cubin files separately; the M1 receipt is not batch numerical
proof. The new capacity requires a new Package identity but keeps public v1.
