# Native M=1 token I/O

These two Mirage-owned CUDA kernels copy no ATen/vLLM implementation. Semantic
reference: vLLM revision `487ecf187d3dfe74d2cf6119a92881dba403c219`, whose
`vllm/model_executor/layers/vocab_parallel_embedding.py:77` calls `F.embedding`
(file SHA-256 `b3e8a07296607153424b4b7ca5f75f00dcec1bce0f49e54b5eff6262fdf80201`).
The greedy Oracle is ATen `torch.argmax` on the final, unpadded vocabulary.
The revision/file hash were checked locally before implementation. No upstream
code/license bundle or new runtime dependency is introduced.

The actual Adapter Plan selects by `kernel_id`, not `operation_id` (which is
`model.embedding` / `model.greedy_argmax`). Both nodes use workspace 0 with
alignment 256, one token and target `sm_121`:

| Kernel ID | Input | Resident operand | Output |
| --- | --- | --- | --- |
| `glm_moe_dsa.embedding.v1` | contiguous I64 `[1]` | contiguous BF16 `[vocab,hidden]` | contiguous BF16 `[1,hidden]` |
| `glm_moe_dsa.greedy_argmax.v1` | contiguous BF16 `[1,vocab]` | none | contiguous I64 `[1]` |

Dimensions are checked positive, byte-exact and overflow-safe, not hardcoded to
the first Target's vocabulary/hidden size. Natural pointer alignment is 8 bytes
for I64 and 2 for BF16. Full output ranges must be disjoint from every input and
the complete Resident operand, including unselected embedding rows. Read/read
sharing and exactly adjacent ranges are allowed. No mutable state is accepted;
Runtime's unused shared workspace/argument arrays are not dereferenced.

Embedding is a raw BF16-bit row copy. Greedy is one 256-thread CTA with fixed
shared-memory reduction, comparing value then smaller index. BF16-to-FP32 is
exact for finite values; equal values, including signed zero, select the first
index. Neither launch path has source/JIT, allocation, host copy, host/stream
synchronization, TP collective, lm_head or CPU fallback. CTA-local barriers are
part of both kernels. The single-CTA
algorithm is the bounded correctness implementation, not a performance claim.

## Device-value failure is context-fatal

The public ABI has no status buffer and these operations declare no workspace.
An out-of-range device token (`token < 0` or `token >= vocab`) or **any** nonfinite
logit (NaN, +Inf, -Inf) therefore traps before any output write. Host launch may
return successful enqueue; Runtime's completion event/wait must expose the CUDA
failure. Stop this activation and rebuild its CUDA context. Session reset cannot
recover it, and other activations sharing that context are not isolated from it.
No zero/sentinel output is substituted. Nonfinite-logit rejection is an explicit
domain restriction, not a claim to reproduce ATen's NaN/Inf argmax behavior.

`TokenIoActivationInput{expected_context, context_owner}` retains the same owned
current-context contract as the Norm Plugin. Empty-control-block aliases fail;
owning null aliases are valid. Each create validates all selected nodes, checks
SM 12.1 and prepares both native functions through `cudaFuncGetAttributes`.
Instances contain no request/session data. Launch checks current context before
enqueue; Runtime must drain streams before destroy. Callbacks never throw.

## Build and acceptance

Host-only metadata/address/lifecycle checks (no CUDA or numerical evidence):

```sh
cmake -S runtime/backends/glm_moe_dsa_resident/token_io -B /tmp/mirage-token-io-host -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-token-io-host -j
ctest --test-dir /tmp/mirage-token-io-host --output-on-failure
```

For native CUDA 13+, set `MIRAGE_GLM_MOE_DSA_TOKEN_IO_ENABLE_CUDA=ON` and link
`mirage_glm_moe_dsa_token_io_plugin`. The target emits only `121-real`, not PTX.
Header: `mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp`;
factory descriptor: `mirage::backends::glm_moe_dsa_resident::token_io_plugin()`.
Register it with an immutable shared `TokenIoActivationInput` as activation owner.
No shared CMake or public ABI files are changed by this directory.

Main must independently run native CUDA qualification; host tests only replace
CUDA prepare/enqueue/current-context calls and never read fake device addresses:

- Check current cubin/source hashes and absence of PTX; compare embedding bytes
  against actual `F.embedding`, including token 0, last token and ordinary tokens.
- Compare I64 argmax against actual `torch.argmax`: first/last maxima, ties across
  CTA lanes and strided loop iterations, all equal, signed zero, negative values,
  vocabulary smaller than 256 and a nonmultiple of 256, plus official vocabulary.
- Preserve input/weight bytes and output guards; test repeated/interleaved Sessions.
- Run **each invalid device-value case in a fresh process/context**, require CUDA
  completion failure, and retire it. Do not reuse a poisoned context to inspect
  output or run another case. Host-only pointer/shape rejection is a different,
  nonfatal path and must submit zero work.

The implementation task did not run CUDA. Main subsequently built the standalone
CUDA target and the integrated Release target, independently reviewed all seven
original files, and passed 15 numerical cases (100 alternating-instance launches
each) plus five fresh-process trap cases. The
[Main audit](../../../../reports/glm53-753b-plan-review/token-io-native-review.json)
binds sources, binaries, actual published embedding bytes and result hashes.
`tools/compare_native.py` compares the pure-native `tools/native_probe.cpp`
subprocess with pinned CUDA `F.embedding` / `torch.argmax`; it is an **offline
test**, never an online dependency. The native probe emits no expected-output
copies and only emits computed bytes after successful guards/drain/retirement.

This establishes isolated operator parity, not full-layer ModelRuntime execution,
an independent whole-embedding Build Oracle, CUDA allocation tracing, device
memcheck or a unique UMA ledger. The compiler-generated artifact contains one
sm_121 ELF, only the two expected kernel entries, and no PTX.
