# Qwen normal FP8 linear Plugin — C1 and bounded C1024 Prefill

Implements only `qwen3_moe.fp8_qkv.v1` and
`qwen3_moe.fp8_attention_output.v1` through `ResidentKernelPluginV1`.
No Grouped Expert, GQA, ModelRuntime or shared Driver/receipt changes.
This directory is **not a numerical acceptance report**. Until the measured
artifacts and pure Driver replay pass, the CUDA implementation is a candidate.

The original M1 measurements exist under
`reports/qwen3-fully-resident-control/linear-measure-1/`. Both workers exited 0;
the local capture validator independently rehashed all ten artifacts/projection
and admitted their shape, launch and five recorded TMA views:

| Projection | `measurement.json` SHA-256 |
|---|---|
| QKV | `530ec0512ac27c852bbdbbfbf09beb1c92dfb8728be4088e24e0749970b04e5a` |
| O | `5a68a43037eedd765913b043af7df1d575110bda787745483a383b07046099d7` |

This is upstream measurement/source/byte admission, not the pending pure Driver
numeric gate. No CUDA toolkit is available on the Mac host; complete cubin/entry
reinspection and generated-header production run during the real CUDA build.

| Operation | BF16 input/output | Resident FP8 / I32 scale | Workspace |
|---|---|---|---|
| QKV | `[1,2048]` → combined `[1,5120]` | `[5120,2048]`; `[5120,4]`, strides `[1,5120]` | 2048 FP8 bytes + **64** scale bytes = 2112 |
| O | `[1,4096]` → `[1,2048]` | `[2048,4096]`; `[2048,8]`, strides `[1,2048]` | 4096 FP8 bytes + **128** scale bytes = 4224 |

The new Prefill descriptors use BF16 `[C,K]`→`[C,N]`, C=1024 and actual
1<=T<=C. T1 still selects those original swap cubins. T>1 uses one measured
non-swap dynamic-M GEMM, never T old-M1 launches. Weights are unchanged.
The workspace is C*K FP8 bytes followed by the complete C-row I32 scale
capacity: **2,113,536 B(QKV), 4,227,072 B(O), alignment256**, conditional on
actual captured F1 specialization admission. The valid scale view has shape
`[T,ceil(K/512)]`, strides `[1,align_up(T,4)]`. The quantizer writes exactly
T activation rows and all aligned scale padding, not the remaining capacity.
Actual split-K is inspected after the unmodified provider runs; if it selects
F>1, the tool retains its sources/cubins/log and refuses a partial Plugin
binding until the complete workspace/reduction is handled. It never forces F1.

For the necessary first batch captures, use the same commands below with
`--tokens 1024` and **new output directories**. Both captures and Main's
independent SHA admission are required for C1024. Add these four cache keys
to a **fresh** CUDA build (the old M1 captures remain required):

```text
MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT
MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT_SHA256
MIRAGE_QWEN3_O_PREFILL_MEASUREMENT
MIRAGE_QWEN3_O_PREFILL_MEASUREMENT_SHA256
```

Without them, the generated header contains null Prefill artifact pointers and
the Plugin rejects C1024. CPU test artifacts are explicitly synthetic and
never enter a CUDA build. Batched numeric qualification remains unclaimed
until the actual measurement/probe and complete model run pass.

Workspace alignment is 256 bytes. The input-scale region includes all four
TMA rows, including zero-filled padding; its logical strided span is not its
capacity. Output is caller-owned and is not split into Q/K/V inside this Plugin.
The native measurement must independently confirm the five TMA descriptors and
the F=1 launch. The 2-D output map may describe a larger prefetch-only extent;
it does not authorize larger memory accesses or reduce the exact-allocation test.

## First: actual isolated upstream measurement (Main owns GPU scheduling)

Use the already-admitted reference image, immutable witness and a fresh output
parent. The tool must run inside that original image, with `/mirage` and
`/witness` read-only and only `/out` writable. Do not mount the source checkpoint.

```sh
set -eu
python3 -B /mirage/runtime/backends/qwen3_moe_resident/linear/tools/measure.py \
  --projection qkv --witness /witness \
  --witness-sha256 e76fe2b74ca1cceec1a2c495ef2f059ff2aa05268737677c225726a7de75dac2 \
  --cuda-root /usr/local/cuda --output /out/qkv
python3 -B /mirage/runtime/backends/qwen3_moe_resident/linear/tools/measure.py \
  --projection attention_output --witness /witness \
  --witness-sha256 e76fe2b74ca1cceec1a2c495ef2f059ff2aa05268737677c225726a7de75dac2 \
  --cuda-root /usr/local/cuda --output /out/attention-output
```

Each worker has a 300-second bound. Existing outputs are rejected. Actual
worker logs, exit code, generated source/cubin, six raw artifacts and failed
partial directories are retained. `measurement.json` is published last, after
the exact source/launch/TMA/ELF and byte checks. It is a private bounded capture,
not a new public receipt ABI. Raw compiler cubins are retained unchanged and
the tool explicitly does not claim fresh-build byte reproducibility.

`--check-inputs` is a read-only CPU admission mode and imports no Torch/CUDA.
The normal GPU worker calls the pinned E8M0 quantizer and `fp8_gemm_nt` exactly
once, preserving the original Resident operand bytes. It exports full input
scale storage, not only the strided row. No old w2-specific freezer is imported.

## Build only after Main admits both measurement hashes

Configure this directory standalone or add its target from the parent:

```sh
cmake -S runtime/backends/qwen3_moe_resident/linear -B BUILD \
  -DCMAKE_BUILD_TYPE=Release -DMIRAGE_QWEN3_LINEAR_ENABLE_CUDA=ON \
  -DMIRAGE_QWEN3_QKV_MEASUREMENT=/out/qkv/measurement.json \
  -DMIRAGE_QWEN3_QKV_MEASUREMENT_SHA256=ACTUAL_QKV_SHA \
  -DMIRAGE_QWEN3_O_MEASUREMENT=/out/attention-output/measurement.json \
  -DMIRAGE_QWEN3_O_MEASUREMENT_SHA256=ACTUAL_O_SHA
cmake --build BUILD --parallel
ctest --test-dir BUILD --output-on-failure --no-tests=error
```

Build compiles only the new clean-room quantizer, verifies its source and exact
four decode/bounded-row CUDA entries, and rechecks the actual measured GEMM cubin/source/artifact
hashes. `embed.py` then emits a short constexpr launch contract plus cubin arrays.
CUDA builds never include `tests/fakes`; absent captures cannot silently select
a synthetic implementation. Online create preloads the selected GEMM module(s),
quant module/functions and shared-memory attributes. Launch is allocation-free,
only enqueues on the caller stream, and preserves Runtime's drain-before-destroy
contract even after a partial enqueue error.

## Pure Driver replay

`mirage_qwen3_linear_native_probe qkv|attention_output [TOKENS]` reads these complete
files from one re-verified measurement directory, in order, on stdin:

1. `worker/input.bf16.raw`
2. `worker/weight.fp8.raw`
3. `worker/weight-scale.i32.raw`
4. `worker/input.fp8.raw`
5. `worker/input-scale.i32.raw`
6. `worker/expected.bf16.raw`

Feed only the captured bytes whose hashes were independently checked; preserve
the exact native command, input/capture pins, ELF identity and output/exit logs.
The probe performs 100 launches: two instances × guarded/exact allocations ×
25 repeats. It compares full FP8 input, all padded scale bytes and BF16 output
bit-for-bit, checks guards and complete readonly operands, drains before release,
and reports success only after resource cleanup. This is one operation's
numeric gate, not a full layer/model or performance result. Run the same actual
binary under device memcheck as appropriate; CPU tests cannot substitute for it.

Supplying TOKENS selects C1024, including TOKENS=1 for decode in the new Plan.
The six files contain actual T input/quant/output rows and the full padded
`align_up(T,4)` input-SF storage, plus unchanged weights. This bounded batch
probe performs eight launches (two instances × guarded/exact × two repeats),
also checking every inactive activation/SF/output capacity byte. It is not a
new benchmark or Oracle; it compares against the same upstream measurement.

## CPU tests

```sh
python3 -B runtime/backends/qwen3_moe_resident/linear/tools/test_measure.py
python3 -B runtime/backends/qwen3_moe_resident/linear/tools/test_embed.py
cmake -S runtime/backends/qwen3_moe_resident/linear -B HOST_BUILD -DCMAKE_BUILD_TYPE=Release
cmake --build HOST_BUILD
ctest --test-dir HOST_BUILD --output-on-failure --no-tests=error
```

The host test uses a narrow CUDA Driver system-boundary fake plus explicitly
synthetic cubin/TMA fixtures. It exercises the real Plugin's descriptor, selection,
ownership, failure cleanup, alias rejection and allocation-free launch behavior;
it does **not** execute or certify CUDA arithmetic. See [provenance](PROVENANCE.md).
