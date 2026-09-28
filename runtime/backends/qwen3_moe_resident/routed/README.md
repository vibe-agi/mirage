# Qwen grouped routed Expert: required native execution

This is the bounded M1 correctness path for the existing
`RoutedExpertKernelPluginV1`, not a new Runtime or performance optimization.
Register `routed_plugin()` with `register_routed_expert_plugin`, passing an owned
`RoutedActivationInput{context, context_owner}`. The catalog already uses this
Plugin's `validate_package`; **do not** register a duplicate legacy kernel or a
GLM catalog stand-in. Main owns complete Package/Plan/Runtime composition.

The actual capture is
`reports/qwen3-fully-resident-control/routed-capture-1/oracle/oracle.json`, SHA
`d2e5f4c4f601d4f773939d11036a5947089ea04d83049087f875c7c58cb5c619`.
Original permutation: M_sum512, alignment64, per-Expert local_rows64, inverse
`[448,0,320,128,384,64,256,192]`, routes `[7,0,5,2,6,1,4,3]`.
Those are measured facts, not an inference from BLOCK_M.

Each route directly borrows its 4,759,552-byte, 4096-aligned Block. The two
original grouped cubins execute unchanged using local Expert0 metadata and
one-Expert TMA dimensions. No online weight restack/copy/repack is used. The
16 grouped GEMM + 10 glue launches are a correctness baseline. Same-stream
order retains all eight padded route outputs until original-ordinal FP32
weighted reduction and BF16 narrowing. It has no shared Expert.

`routed_workspace_bytes()` is **2,475,776 bytes**, alignment256. The exact
Package `workspace_bytes_per_token` and node `workspace_bytes` are both this
number, `workspace_max_tokens=1`. Quantization is
`qwen3_moe.fp8_e4m3.ue8m0.v1`, target `sm_121`.

| Workspace region | Offset | Complete bytes |
|---|---:|---:|
| FP8 input64×2048 | 0 | 131072 |
| I32 input scales64×4 | 131072 | 1024 |
| local grouped indices64 | 132096 | 256 |
| BF16 gate/up64×1536 | 132352 | 196608 |
| FP8 activation64×768 | 328960 | 49152 |
| I32 activation scales64×2 | 378112 | 512 |
| BF16 route outputs8×64×2048 | 378624 | 2097152 |

Host descriptor/ownership tests run with an explicitly synthetic external CUDA
Driver boundary. They are not numerical evidence. The build-only embed tool
reauthenticates the actual capture, all nine numeric artifacts, source/cubin,
TMA/log contracts, CUDA architecture and entries. Runtime embeds cubins and
parses no JSON; create preloads all functions. Launch uses caller-owned
workspace and never allocates, JITs or imports Python/Torch/vLLM.

## Main's isolated build and one replay gate

No additional capture is required. Example paths below are **container** paths;
Main mounts the same source snapshot, existing captured Oracle and prepared
inputs. Run `set -eu` inside the container, use a new build/output directory,
record actual exit/logs and do not use a pipeline whose producer error is lost.

```sh
set -eu
cmake -S /source/runtime/backends/qwen3_moe_resident/routed -B /build \
  -DCMAKE_BUILD_TYPE=Release -DMIRAGE_QWEN3_ROUTED_ENABLE_CUDA=ON \
  -DMIRAGE_QWEN3_ROUTED_ORACLE=/oracle/oracle.json \
  -DMIRAGE_QWEN3_ROUTED_ORACLE_SHA256=d2e5f4c4f601d4f773939d11036a5947089ea04d83049087f875c7c58cb5c619
cmake --build /build -j 2
ctest --test-dir /build --output-on-failure --no-tests=error
python3 -B /source/runtime/backends/qwen3_moe_resident/routed/tools/replay_input.py \
  --inputs /inputs --oracle /oracle/oracle.json \
  --oracle-sha256 d2e5f4c4f601d4f773939d11036a5947089ea04d83049087f875c7c58cb5c619 \
  > /output/native-input.raw
CUDA_DISABLE_PTX_JIT=1 CUDA_MODULE_LOADING=EAGER \
  timeout 120s /build/mirage_qwen3_routed_native_probe < /output/native-input.raw
```

Production library target: `mirage_qwen3_routed_plugin`. The native probe runs
five repeated complete eight-route calls for both guarded and exact-sized
workspace/output allocations. It compares the exact input FP8/packed scales,
all eight route outputs and final BF16 output against the single original
grouped Oracle. Since gate/up and activation storage is reused, their **last
ordinal only** is additionally checked; no claim is made to retaining all
intermediates. Full read-only Blocks/inputs must be unchanged after completion.
An error quarantines the probe process, never reporting a partial result as
success. It does not replace real PackageRuntime Lease validation or a full
layer/model numerical gate.

Main may use the same entry for host ASan/UBSan and device memcheck; a host test
does not certify those gates. This source drop records **no native Plugin
numerical PASS yet**. The actual build and replay remain pending Main execution.

## 2026-09-12: real batch capacity1024

The preceding sections describe the original C1 source handoff; its later
Main-owned execution receipts remain separate. The new capacity is C1024 and
actual `1<=T<=1024`, with the same kernel/quantization IDs and exact Block bytes.
New immutable Package metadata is **bytes_per_token44844, max_tokens1024**;
the node workspace is **45,920,256 bytes**, alignment256. The new private query
`routed_batch_workspace_bytes()` returns this total. Do not edit an old C1
Package or use its receipt for this new capacity.

Each T>1 call quantizes all actual input rows once, then collects each unique
Expert's stable token-major route ordinals. It gathers all that Expert's rows,
executes **one W13 + SwiGLU + W2** for them, scatters to the original token and
ordinal, and reduces each token in the original eight-route FP32 order.
Different tokens may reuse an Expert, but their capability must be identical;
same-token repeated Experts are rejected. No weights are copied or repacked.
For U unique Experts the request has `2+5*U` launches, not `26*T`.

The original grouped source has `SHAPE_M=0` and scheduler
`num_m_blocks=ceil(shape_m/64)`; independent local Expert0 TMA extents now use
`padded_rows=ceil(valid_count/64)*64`, bounded by1024. This establishes the
dynamic-shape path, **not** batch numerical parity against the reference's
normally selected specialization. The new reference/probe supplies that gate.
Actual T1 still dispatches the unchanged original M1 kernels/layout prefix,
including when activated with the new C1024 descriptor.

| Batch workspace region | Offset | Complete bytes |
|---|---:|---:|
| All-token FP8 input | 0 | 2097152 |
| All-token I32 scales | 2097152 | 16384 |
| Gathered FP8 input | 2113536 | 2097152 |
| Gathered I32 scales | 4210688 | 16384 |
| Local grouped indices | 4227072 | 4096 |
| Expert BF16 gate/up | 4231168 | 3145728 |
| Expert FP8 activation | 7376896 | 786432 |
| Expert I32 scales | 8163328 | 8192 |
| Expert BF16 output | 8171520 | 4194304 |
| Token-major8 route outputs | 12365824 | 33554432 |

The private 1024×uint16 route table is passed **by value** to gather/scatter;
the Driver copies it synchronously with the other kernel arguments. CUDA uses
`const __grid_constant__` parameter storage, not a borrowed host pointer.
The gather's payload sums2116B (well below4KiB), unused entries are zero and
the CUDA code checks each active ordinal and actual device Expert ID. Runtime
still owns authoritative Lease generation verification and stream completion.

Main may reuse the existing eight prepared Blocks and M1 Oracle. No checkpoint
download or repeated finalization is needed. With old inputs at `/inputs`, old
Oracle at `/oracle`, and fresh output directories, run the following in the
fixed reference image, **sequentially** under Main's GPU ownership:

```sh
python3 -B /source/runtime/backends/qwen3_moe_resident/routed/tools/batch_oracle.py \
  --inputs /inputs --m1-oracle /oracle/oracle.json \
  --m1-oracle-sha256 d2e5f4c4f601d4f773939d11036a5947089ea04d83049087f875c7c58cb5c619 \
  --tokens 65 --output /out/reference65
# Repeat once with --tokens 1024 and a new /out/reference1024 if needed.
```

The updated same CMake build additionally creates
`mirage_qwen3_routed_batch_native_probe`. `embed.py` retains the original
grouped/old glue cubins and separately checks/embeds the five-entry batch glue.
After Main admits each actual new `reference.json` SHA:

```sh
python3 -B /source/runtime/backends/qwen3_moe_resident/routed/tools/batch_replay_input.py \
  --inputs /inputs --reference /out/reference65/reference.json \
  --reference-sha256 ACTUAL_MAIN_ADMITTED_SHA > /out/batch65.raw
CUDA_DISABLE_PTX_JIT=1 CUDA_MODULE_LOADING=EAGER \
  timeout 120s /build/mirage_qwen3_routed_batch_native_probe < /out/batch65.raw
```

The probe checks every valid input-quantized row, all token/ordinal route rows,
every final output row, and the retained last Expert's intermediates; both
guarded and exact allocations, unused output tail and complete read-only
inputs/Blocks are checked. The original grouped provider chooses its batch
kernel normally. No per-token fallback is used to manufacture this reference.
Host Release/ASan+UBSan tests cover T65/C1024 grouping, repeated-capability
consistency and old T1 behavior, but are **not** CUDA or full-model acceptance.
