# Original TopK module-link observer

This is one bounded, offline observation, not a general profiler or a replacement
for the frozen parent producer. Main owns compilation against the actual image,
the original single-call replay, and independent acceptance. No GPU execution is
performed by the host tests. Nothing here changes a Runtime/Plugin ABI, Plan,
original DSO, CUDA kernel, shared helper, or old receipt.

The implementation has two test seams: the compiled observer's private entry
functions against external CUDA/CUPTI responses, and the Python observation
protocol verifier. There is no second compiler/replay/publication framework.

## Existing evidence, not a new architecture investigation

Main's immutable input is
[topk-loaded-image-review.json](../../../../../reports/glm53-753b-plan-review/topk-loaded-image-review.json).
It records the original DSO SHA
`cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0`,
and this complete 2,150,816-byte pair:

| Artifact | SHA-256 |
| --- | --- |
| Original `_C_stable_libtorch.abi3.147.sm_120.cubin` | `2dc6f4ac1e4371f3ac505691f9d1d5e627b034563c2452bd142c58772ec2af2c` |
| Actual prior CUPTI loaded image | `ff88e51dac9ab30a0f1eef58c9984658a72b9e852c6ff1619a0c439612d26a54` |

Main observed only offset 49 changing from 120 to 121; all 172 sections were
equal. That report explicitly did **not** prove the module-handle association.
`verify_directory()` requires both complete hashes and the exact single-byte
difference. It does not alter images, mask headers, select a compatible
architecture, or accept another image pair. The original disk file must come
from the original DSO extraction, not from modifying the loaded copy.

## Reviewed SDK and finite callback set

The actual image has CUPTI API version **130001**, independently checked by
`cuptiGetVersion()` at begin and by a compile-time assertion. Main copied the
actual headers to `/tmp/mirage-layer0-critical.oaGOF3/sdk/` for this implementation:

| Header | SHA-256 |
| --- | --- |
| `cupti_driver_cbid.h` | `8d203d94c8be9af5ed34db316a4fd483c66a5b946c6bf91b5c77e12eff9511de` |
| `generated_cuda_meta.h` | `28d1995d602631c146a246a3328e07f3f632aceb2bfd75981a9a705c4d04c68c` |

The generated parameter structures were read directly: module loads at lines
262–287, library loads/queries at 366–422, `cuKernelGetName_params.hfunc` at 464,
`cuFuncGetModule_params` at 1510, `_ptsz` launch variants at 1536–1555, and ordinary
launch variants at 3390–3409. The host fake headers are only a test adapter using
these reviewed field declarations; they are not a substitute for an actual SDK
compile. The enum values also agree with NVIDIA's
[CUPTI 13.0 enum reference](https://docs.nvidia.com/cupti-python/13.0.0/cupti.html#cupti.cupti.driver_api_trace_cbid).

Exactly these 18 Driver callbacks are enabled through the actual
`CUPTI_DRIVER_TRACE_CBID_*` constants:

| Purpose | Functions and IDs |
| --- | --- |
| Explicit module load returns | `cuModuleLoad` 18, `cuModuleLoadData` 19, `cuModuleLoadDataEx` 20, `cuModuleLoadFatBinary` 21 |
| Explicit library load returns | `cuLibraryLoadData` 678, `cuLibraryLoadFromFile` 679 |
| Actual ownership queries | `cuKernelGetFunction` 683, `cuFuncGetModule` 566, `cuKernelGetLibrary` 754, `cuLibraryGetModule` 682 |
| Context/name observation | `cuCtxGetCurrent` 304, `cuKernelGetName` 719 |
| Provider submission | `cuLaunchKernel` 307, `cuLaunchKernel_ptsz` 442, `cuLaunchKernelEx` 652, `cuLaunchKernelEx_ptsz` 653 |
| Invalidation | `cuModuleUnload` 22, `cuLibraryUnload` 680 |

Resource callbacks are only `MODULE_LOADED` 6 and `MODULE_UNLOAD_STARTING` 7.
There is no Activity collection, metric collection, whole-domain subscription,
PC sampling, or CUDA call from inside a CUPTI callback. NVIDIA documents callback
parameter lifetime and the successful-exit return slot in
[CUpti_CallbackData](https://docs.nvidia.com/cupti/13.0.0/api/structCUpti__CallbackData.html).
The implementation reads output pointees only on successful EXIT and copies
`pCubin` before its callback returns, as required by
[CUpti_ModuleResourceData](https://docs.nvidia.com/cupti/13.0.0/api/structCUpti__ModuleResourceData.html).

## Private entry functions and integration order

```cpp
extern "C" int mirage_module_link_begin(const char* absolute_private_directory);
extern "C" int mirage_module_link_end();
```

Use one window in a fresh process. The supplied directory must already exist,
belong to the caller, have no group/other permission bits, and have a canonical,
non-symlink path. Begin creates `trace.jsonl` exclusively with mode 0600; it never
overwrites old artifacts. A second begin in that process is rejected.

Main's narrow replay should:

1. Verify the pinned original measurement, raw files, DSO, observer source/build,
   and numerical-profile subset. Prepare the original tensors and synchronize
   **before** begin. Preserve the original 4-byte defined logits domain versus
   the separately prepared 1024-byte backing; do not call it original padding.
2. Call begin **before loading the original DSO or materializing its kernel**.
   Require return 0. Use this observer as the sole launch interposer; do not
   compose the frozen parent's tracing interposer, whose own queries would have
   another ownership scope.
3. Load that unchanged original DSO and make exactly one original
   `torch.ops._C.persistent_topk` call, using the frozen position-0 tensors,
   `topk=2048`, `max_seq_len=128`, and original default stream. Retain the complete
   8192-byte selected result and 4-byte valid logits for independent checks.
4. Synchronize outside callbacks. Always call end in a `finally` path if begin
   succeeded. End unsubscribes and closes/fsyncs private artifacts. Require return
   0 before verification. Neither entry function changes the CUDA context or
   unloads any Runtime-owned CUDA module/library.
5. Call `verify_directory(private_directory, original_disk_cubin)` and separately
   bind its output to the actual original provider call, exact source/build,
   unmodified inputs, numerical profile, and complete selected bytes. Do not
   interpret `end()==0` as an association or numerical pass: it only establishes
   a completed observer window. An original CUDA error is forwarded unchanged
   and subsequently rejected by the protocol verifier.

The frozen parent `worker.py` is not a drop-in runner for this utility: its
interposer signature checks and original architecture gate remain untouched.
Main's separate private replay owns the integration above. This directory does
not relabel the old producer as successful.

Kernel queries occur only inside `__cudaLaunchKernel` interposition, before its
single unchanged forward to the original runtime, and outside all CUPTI
callbacks. The two paths are documented by NVIDIA:
`CUkernel → CUfunction → CUmodule` in
[Library Management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__LIBRARY.html)
and [Execution Control](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__EXEC.html),
and `CUkernel → CUlibrary → CUmodule` in the same Library reference. Both module
queries are for the current context. Runtime-owned modules must not be unloaded
through this observation code.

## Actual-image build inputs

The image SDK root is
`/usr/local/lib/python3.12/dist-packages/nvidia/cu13`; its CUPTI library is
`lib/libcupti.so.13`. A concrete Linux build command is:

```sh
c++ -std=c++17 -shared -fPIC -O2 -Wall -Wextra -Werror -pthread \
  -I/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include \
  -I/usr/local/cuda/include \
  /source/runtime/experiments/glm_moe_dsa/indexer_topk_probe/module_link/observer.cpp \
  -L/usr/local/cuda/lib64/stubs -lcuda \
  -L/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib \
  -Wl,-rpath,/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib \
  -l:libcupti.so.13 -ldl -o /work/PRIVATE-BUILD/module-link-observer.so
```

Create a new owner-private build directory first. The CUDA stub directory is a
link-time input only; do not add it to runtime library search paths. Record the
resolved compiler and command, source hashes, actual consumed SDK/header hashes,
observer ELF hash, actual loaded CUPTI library hash, and Main replay source hash.
The prior Main report's CUPTI library hash is
`a55e03ccab21830f5b9d1ca7a02ecd59c557e0d54c769a181ad1140a3cff8ac1`.

Start the fresh replay with only the built observer in `LD_PRELOAD`. Keep its DSO
loaded until process exit, including on unsubscribe failure. Do not run this
CUPTI observation simultaneously with Nsight or Compute Sanitizer: CUPTI 13.0
supports only one subscriber, and a subscription failure is a rejection, not a
reason to silently omit evidence. CUDA calls from arbitrary callbacks are also
unsupported; see NVIDIA's
[CUPTI callback usage and restrictions](https://docs.nvidia.com/cupti/13.0.0/main/main.html#cupti-callback-api).

## Trace and exact acceptance protocol

The owner-private JSONL records are:

| Event | Required evidence |
| --- | --- |
| `begin` / `end` | Schema 1, actual reviewed CUPTI version, one wrapper launch, zero observer errors, successful unsubscribe |
| `driver_enter` / `driver_exit` | Global sequence, process-local thread tag, invocation ID equal to ENTER sequence, explicit parent invocation, actual callback ID/correlation ID, context, copied input handle and output-slot address; EXIT additionally has original status and copied output value |
| `module_loaded` | Exact active callback parent, context, CUPTI module ID, `module-<event-seq>.cubin`, copied byte count |
| `module_unload` | Context, module ID and callback parent; no invalid cubin dereference |
| `query` | One of the six fixed observer queries, status, actual input/output, matching actual Driver ENTER/EXIT records |
| `launch_begin` / `launch_end` | Original CUkernel and geometry/stream, actual entry name, unchanged original launch return status |

Thread-local query scope is `observer-query` with query ordinals 1–6. Any nested
load/resource caused by those queries retains that origin. The actual forward
uses `provider-forward`; setup is `provider-setup`. No query is silently counted
as provider work. Driver return slots are copied while valid; raw handles and
slot addresses stay private and are not portable identities.

The verifier reconstructs thread-local call stacks rather than trusting event
proximity. A module resource must be inside a strictly paired successful load
invocation, and the nearest enabled load invocation must return either:

- The exact CUmodule produced by both real query chains; or
- The exact CUlibrary produced by the real kernel query, with one resource in
  that same context and the two real module-query paths agreeing.

There must be one candidate, not merely one candidate name. The actual provider
Driver launch must submit the captured CUkernel or its queried CUfunction in the
same context. Unload calls/events, reused CUPTI module IDs, conflicting return
slots, multiple resources, wrong contexts, incomplete/nonnested callbacks, and
missing query callbacks all reject the observation. An observer-triggered
**explicit load return** can be linked but remains labelled `observer-query`.
A resource appearing merely during a query, with no captured load-return
invocation, cannot qualify. If original CUDART internals do not expose that
load-return, preserve the trace and report the missing association. Never infer
it from the symbol name, a timestamp, a compatible architecture, or an opaque
handle's numeric resemblance to `moduleId`.

Capture bounds are 64 threads, depth 64, fewer than 65,536 records, at most 512
images, 128 MiB per image and 256 MiB aggregate images. The Python verifier also
requires a trace no larger than 8 MiB. Failures keep private artifacts and do not
produce an accepted receipt.

`verify_trace(raw_bytes)` checks only the external protocol. `verify_directory()`
additionally reads the actual copied image and original disk file through the
frozen shared FD reader, requires the exact pair above, and rechecks all bytes.
It does not authenticate an arbitrary caller-supplied trace or attest how an
observer binary was compiled. The caller must provide that source/build/provider
binding; the returned field states this explicitly. Its normalized result keeps
event IDs and process-local CUPTI module ID as linkage labels, never ASLR handles
as identity. It leaves producer, N>K, selector, and layer qualification false.

```sh
python3 -I -B /source/runtime/experiments/glm_moe_dsa/indexer_topk_probe/module_link/protocol.py \
  --private /work/PRIVATE-OBSERVATION \
  --disk-cubin /work/ORIGINAL-EXTRACTION/_C_stable_libtorch.abi3.147.sm_120.cubin
```

## Host verification

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover \
  -s runtime/experiments/glm_moe_dsa/indexer_topk_probe/module_link/tests -v
uv tool run --offline ruff check runtime/experiments/glm_moe_dsa/indexer_topk_probe/module_link
```

Set `MIRAGE_MODULE_LINK_HOST_SANITIZERS=1` to compile the real observer plus host
adapter with ASan/UBSan. For the optional actual-byte positive test, provide both
`MIRAGE_TOPK_DISK_CUBIN` and `MIRAGE_TOPK_LOADED_CUBIN` pointing to the independently
retained originals. That test uses a clearly synthetic external trace and does
not claim actual GPU linkage. No test replaces a pinned image hash with a fake.

The compiled host test exercises module/library returns, query-triggered load,
unscoped/cross-thread resources, malformed callback pairing, query failure,
subscription/enable/unsubscribe failure, actual provider failure, wrong module,
multiple resources, callback-byte lifetime, exactly-once unchanged forwarding,
and file-descriptor cleanup. Calling any CUDA function from inside a fake CUPTI
callback aborts the host test. Separate protocol tests cover return-slot and
module-ID validity, both query paths, submission/context/source-scope mismatches,
unload events, and rejection of unpinned image bytes.
