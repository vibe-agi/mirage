# Independent GPU reference generator

`generate_reference.py` is an **offline test tool**, never a Mirage Runtime
dependency. It does not run the native candidate, load the complete model,
change normal model graphs/fusions/precision settings, download weights, import
an old GLM Oracle or use candidate outputs as expected tensors. Main owns all
GPU execution and must use the admitted normal reference installation.

Start with the eight small norm cases:

```sh
python3 generate_reference.py --group norm --output NEW_NORM_REFERENCE
```

To reuse the already-exported real BF16 layer-0 gamma/router, add:

```text
--witness EXISTING_POST_LOAD_WITNESS_DIRECTORY
```

The default witness manifest SHA-256 is the retained `native-reference-1`
manifest: `e76fe2b74ca1cceec1a2c495ef2f059ff2aa05268737677c225726a7de75dac2`.
If Main explicitly admits a different witness receipt, supply its SHA with
`--witness-sha256`; source revision, parameter uniqueness, exact BF16 shape,
physical strides, bytes, zero storage offset, basename and raw SHA still check.
The used parameters are `model.layers.0.input_layernorm.weight` and
`model.layers.0.mlp.gate.weight`. Reusing the input-layernorm gamma for synthetic
tests of other norm ports is recorded as that operand's source; it does not
claim those are the complete model's post-attention/final-norm parameters.

Top8 needs Main's admitted **actual loaded** MoE library SHA, not an assumed
`_moe_C.abi3.so` filename:

```sh
python3 generate_reference.py --group top8 --output NEW_TOP8_REFERENCE --moe-dso-sha256 ADMITTED_SHA256
```

The fixed platform loader imports `vllm._moe_C_stable_libtorch`; `_moe_C` is
the **Torch operator namespace**, not this extension's Python module name.
The tool resolves `vllm._moe_C_stable_libtorch` using its actual import spec, hashes before use,
verifies the imported library path and actual CUDA dispatch registration, then
matches it against `/proc/self/maps` and the final library hash. `--group token`
adds three embedding boundary/ordinary IDs and four finite greedy cases;
`--group linear` adds BF16 router/head. `--group all` generates all 20 cases
covering the nine frozen kernel IDs and also requires the MoE DSO pin.
`--list-cases` is CPU-only and imports neither Torch nor vLLM.

## Batched-prefill fixture on the same providers

The existing tool accepts `--batch-tokens T`, where 1<=T<=1024. Capacity is fixed
at 1024 and this mode emits only one case per selected kernel ID (nine for
`--group all`), not the twenty-case M1 variants multiplied by token counts.
Omitting the option preserves the original M1 case plan and values.

```sh
python3 generate_reference.py --group norm --batch-tokens 17 --output NEW_BATCH_NORM_REFERENCE
```

Main can select `T=1024` for the real prefill capacity and `T=1` for decode through
the batch-capacity graph. A small tail such as 17 exposes inactive-row accesses.
All use exactly the same pinned IR/native and actual vLLM Top8 CUDA providers
above. Gate uses one actual BF16 `torch.mm` with T input rows; head/greedy remain
one row. Final norm's independent expected output is computed from input and
residual row T-1, never row zero or C-1. Each row has deterministic varying
values, and batch embedding includes ordinary IDs and V-1 when T>1.

Only the active prefix is passed to reference operators. Fixture storage is
padded to C with NaNs (BF16 inputs/residual) or -1 (token IDs). Expected inactive
outputs retain raw `0xcc` bytes, matching the probe's pre-execution poison;
inactive residual bytes retain their original fixture value. This is a storage
preservation assertion, not fabricated numerical values for nonexistent
tokens. The actual reference outputs are checked finite before padding.

```text
native_probe KERNEL_ID REFERENCE/CASE/fixture NEW_NATIVE_OUTPUT 2 1024 T
```

Per-case `capacity` and `tokens` supply those exact CLI arguments. Head/greedy
still use singleton raw input/output files; the native probe registers a
never-executed C=1024 norm descriptor alongside that readout to reproduce the
actual Basic shared-instance admission. The probe checks all guards/read-only
bytes, untouched inactive rows and same-input repetition before emitting bytes.
This is still a single-operator fixture, not a 48-layer numerical gate. No
provider, source pin, precision setting or existing reference file is changed.

## Actual expected-output producers

- Norm: installed `rms_norm.impls["native"].impl_fn` and
  `fused_add_rms_norm.impls["native"].impl_fn`. No RMSNorm formula is rewritten.
  Initialize additionally copies its BF16 input into expected residual; final
  takes the fused definition's normalized result while leaving both inputs
  read-only. Epsilon is 1e-6. Varying and half-BF16-ULP sums cover the four ports.
- Top8: installed `vllm._custom_ops.topk_softmax` → actual `_moe_C` CUDA kernel,
  **BF16** `[1,128]` logits, renormalization enabled, no bias/padding. It does not
  substitute Torch TopK or cast logits to FP32 before the kernel. Cases include
  varying scores, equal scores and near ties.
- Greedy/embedding: actual CUDA `torch.argmax` and
  `torch.nn.functional.embedding`, with BF16 logits/weights.
- Router/head: actual CUDA `torch.mm(BF16 hidden, BF16 weight.t())`, BF16 output.
  Existing matmul settings are recorded, not modified to help the candidate.

Source identity is vLLM `487ecf187d3dfe74d2cf6119a92881dba403c219` plus the
already-admitted image's reviewed platform patches below. The IR and custom-op
source pins match the public revision. The platform pin binds the actual image
used by the original complete Qwen baseline, not an unpatched replacement.
Required installed files fail closed unless their bytes match:

| Required source | SHA-256 |
|---|---|
| `ir/ops/layernorm.py` | `65d33dcb96404ddde273acf84ef901151a8155a2cffc144bdd0c49fe1d576a22` |
| `ir/op.py` | `fd0355b398c0d96235bb6aba0c9c08f73c199429bd8ec2aed227178c297c1eb2` |
| `_custom_ops.py` | `5ca3b8955ff2dca446813057e6678065a44ec283d73db4a9d8fd24328cb4ed07` |
| `platforms/cuda.py` (actual admitted image) | `654e62487ecc059feefe204897012622ec4ea85907775d37b9dde5fec47e3e7e` |

Main and this tool's implementation review compared the retained actual
[platform source](../../../../../reports/qwen3-fully-resident-control/vllm-image/vllm/platforms/cuda.py)
with the complete upstream file. Only these two existing image changes differ:

- For SM major 12, paged-MQA page sizes are filtered to 64 before computing the
  index-kpool block alignment.
- `supports_pdl` returns true only for major 9 or 10 instead of `major >= 9`;
  its retained comment identifies a PDL-lowering race with KDA state kernels
  on SM12x/GB10.

The previous upstream-only SHA was
`3e8e250f07800c418d6ec88e5161938b44accd0c819fa15f70c5454b62ad7815`.
That pin correctly rejected the patched image before any reference case ran;
the original failure remains in Head's `basic-build-1/reference.stderr`.
Only the generator's admission pin is corrected here. No platform source,
production reference, operator semantics, schema or baseline is changed, and
the generator does not accept both source variants.

Only sources needed by the selected group are required. The environment must
retain Torch `2.13.0+cu130`, the pinned vLLM commit and SM121/48-SM CUDA device.
Actually mapped Torch CUDA/CPU, cuBLAS and MoE libraries are hashed in the
receipt; their original build provenance remains Main's admission evidence.

Pinned source interfaces:
[IR definitions](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/ir/ops/layernorm.py),
[registered native implementations](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/ir/op.py),
[actual Top8 wrapper](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/_custom_ops.py#L2228).
[Stable-libtorch extension loader](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/platforms/cuda.py#L241).

## Output and comparison

Each new output tree contains `CASE/fixture/{input0.bin,input1.bin,state0.bin,
weight0.bin}` as appropriate for the existing probe and independent
`CASE/expected/{output0.bin,output1.bin,state0.bin}`. Per-case `reference.json`
records complete dtype/shape/stride/byte/hash identities. Large generated
weights have one canonical file in `operands/` and hardlinks inside generated
fixture directories only; original witness/reference/Package files are never
linked for writing or replaced.

Run the existing probe separately, preserving its output directory as new:

```text
native_probe KERNEL_ID REFERENCE/CASE/fixture NEW_NATIVE_OUTPUT 2
```

Compare all expected files with those independently computed native outputs,
including the residual and exact ordered Top8 IDs/F32 weights. The generator
does not accept a native binary/path and cannot derive expected values from it.
It writes final `reference.json` only after all selected reference cases and
library checks complete. Failures preserve partial evidence plus `failure.json`;
absence of a complete final receipt cannot qualify the requested scope.

The fixtures are deterministic **nonzero synthetic single-operator inputs**,
optionally with real post-load gamma/router. Embedding and LM-head use separate
complete-shape synthetic BF16 matrices, generated with bounded scratch; neither
is represented as official model parameters. This covers operator behavior,
not complete-layer/48-layer normal-reference equivalence. NaN/Inf/trap cases
remain separate fresh-process native failure tests rather than fabricated
expected tensors.

Development validation ran only pure-stdlib CPU source/witness/output/CLI tests
and CPU `--list-cases`; no GPU reference was generated by the implementation
agent. Main must review the complete tool and run it serially on the admitted
GPU environment. These operator references do not replace the unchanged full
normal-model reference or close its numerical/performance gate.
