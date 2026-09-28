# Original persistent-TopK ABI observation

This is an **offline producer**, not a Resident Plugin or a complete selector.
Only Main schedules CUDA execution. It loads the original pinned
`vllm/_C_stable_libtorch.abi3.so` through `torch.ops.load_library`, then calls the
unchanged `torch.ops._C.persistent_topk` once at the original position-0 shape.
No model, checkpoint, 65-token Oracle, DeepGEMM/MLA kernel or historical w2
freezer is imported/executed by this replay.

## Inputs and invocation

Required original files:

- `measurement.json`: SHA-256
  `68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f`.
- `valid_logits.bin` (4 bytes), `lengths.bin` (4 bytes), `topk.bin` (8192 bytes),
  each verified against that receipt. The expected TopK output is **never
  uploaded** as the result buffer.
- The installed original DSO: 76,336,536 bytes, SHA-256
  `cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0`.
- The original Torch/vLLM version and SM121/48-SM environment, CUDA-13 SDK
  headers/Driver stub, `cuobjdump`, and a host C++ compiler. Foreign
  `LD_PRELOAD` is rejected.

From the repository snapshot in the original environment:

```sh
python3 -B runtime/experiments/glm_moe_dsa/indexer_topk_probe/capture.py \
  --measurement /work/sparse-mla-measurement/measurement.json \
  --vectors-dir /work/sparse-mla-measurement \
  --output /work/indexer-topk-abi-fresh \
  --cuda-root /usr/local/cuda \
  --cxx /usr/bin/g++
```

The producer builds its interposer from `trace.cpp`, launches an isolated Python
worker with that sole preload, validates the resulting observation, and uses
the existing `aot_freeze_support.publish_staging_directory` as its last fallible
success step. Output must be new; no success stdout write follows publication.
On failure, `.indexer-topk-*` staging/diagnostics are retained and no accepted
output root is published. Staging receipts are not acceptance.

## What is observed

The interposer forwards original CUDA calls unchanged. Within a private window
it observes `cudaMemsetAsync`/`cudaMemsetAsync_ptsz` and the CUDA-13
`__cudaLaunchKernel(cudaKernel_t, ...)` entry for `persistent_topk_kernel`.
It records actual grid/block/shared memory, `CUfunction` attributes, and
`cuFuncGetParamInfo(function, 0)` offset/size plus the actual by-value argument
bytes. The pinned source declares one struct parameter: the observer does
**not** query nonexistent ordinal 1 (which would create a sanitizer API error).

`support.normalize_trace` decodes the intercepted 56-byte LP64 struct, matches
its four pointer fields to the worker's live tensor roles, checks the reference
scalar inputs and same-stream row-state memset, and preserves the observed
geometry. It does not substitute source-derived launch geometry for a trace.

The worker extracts original ELF images from the unchanged DSO and requires a
**unique** match for the observed entry and binary architecture. The selected
original cubin bytes/hash and inspection-tool identity are retained. This is
explicitly an original-DSO ELF correspondence, **not** a claim that a CUDA API
dumped the loaded SASS bytes. Missing/ambiguous matches fail closed.

`private/` remains mode 0700; raw trace/bindings are mode 0600. They may contain
ASLR addresses for local diagnosis. The receipt uses role+offset mappings and
raw-trace SHA, never an opaque pointer as reproducible identity. A raw-trace SHA
can differ between equivalent runs; normalized ABI/source/cubin identities
are the comparison surface.

## Defined data and claim boundary

Only 4 bytes of the old logits were saved. Replay prepares the original
`[1,128]` FP32 view with stride `[256,1]` over 1024 bytes: the first 4 bytes come
from the frozen vector; the remaining 1020 bytes are explicitly prepared A5
padding, **not original observed padding**. Both full prepared backing and
length are checked unchanged. The producer saves actual full 8192-byte selected
output and 4-byte valid-logit readback and compares them with the frozen files.

At N=1<=K=2048 the original TopK shortcut does not read logits. Consequently
`capture_completed` certifies this original TopK ABI/launch observation only.
`full_selector_qualified`, `logits_numerical_chain_qualified`,
`nonshortcut_topk_qualified`, and `full_layer_qualified` stay false.
The applied/verified Torch numerical settings are an explicit TopK-relevant
subset of the old profile, not recreation of the full Worker/IR profile.
The old receipt and its source-history/pending fields are never rewritten.

## Host tests

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover \
  -s runtime/experiments/glm_moe_dsa/indexer_topk_probe/tests -v
```

Tests bind the real receipt and fetched literal raw bytes. CUDA/cubin/compiler
process results are labelled synthetic external protocols, never GPU evidence.
The actual C++ interposer is compiled against a minimal external CUDA fake;
tests check forwarding, compiled parameter observation, no out-of-range probe,
input hashes/FIFO/FD/growth, trace rejection and address normalization, unique
ELF correspondence, and publication rollback on final directory-fsync failure.
