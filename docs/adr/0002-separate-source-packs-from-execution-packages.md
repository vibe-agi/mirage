---
status: accepted
---

# Source owner packs are not execution packages

Mirage will name the current byte-preserving `pack-owner` output a Source Owner
Pack. A later Offline Compiler must turn a pinned Target and source packs into an
immutable Execution Package bound to an explicit hardware and kernel ABI. This
separation prevents aligned checkpoint bytes from being mistaken for CUDA-ready
weights.

## Context

Prior systems already provide checkpoint partitioning, aligned tensor indexes,
C++/CUDA expert dispatch, caching, and precompiled kernels. Therefore neither
"offline build" nor "CUDA kernels" is a sufficiently precise boundary. The useful
contract is that an Expert Fault can read an Execution Expert Block directly into
an Arena slot and launch its declared kernel without rebuilding tensor structure or
changing weight layout on the critical path.

## Required Execution Package contents

- exact Target model, revision, tokenizer, quantization, and compiler identity;
- Resident Core image and its load metadata;
- owner-specific, kernel-native Execution Expert Blocks;
- Expert Key to owner/file/range/Arena-layout metadata;
- target SM, kernel binary, launch, workspace, graph, and alignment metadata;
- tensor/block/package integrity hashes and atomic publication receipt;
- an explicit compatibility contract that rejects the wrong runtime or hardware.

## Considered options

- Treating aligned safetensors payloads as CUDA-ready was rejected because runtime
  kernels may still need fusion, transpose, interleave, quantize/dequantize, scale
  packing, and workspace construction.
- A generic runtime-only transformer was rejected as the primary path because it
  puts repeated conversion work and failure modes on Expert Faults.
- A kernel-bound Execution Package was selected; a generic source-pack reader
  remains a correctness/debug adapter.

## Consequences

- The present Source Owner Pack is useful input but is not completion of Offline
  Build.
- Storage bytes, Arena bytes, and transfer bytes must be measured separately.
- One Target may require multiple packages for different SMs, quantization paths,
  or kernel ABIs.
- Package compilation needs parity tests against the unmodified Target before its
  blocks are accepted by Exact Mode.
