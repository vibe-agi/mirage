# Package Runtime R0: activation, platform, and reference baseline

Date: 2026-09-03  
Node class: one DGX Spark  
Result: R0 passed

## What was established

The v1 [Activation Manifest](../activation-manifest.md) names two independently
verified routed-Expert packages without encoding an Expert-ID split. Offline
validation read both package indexes and produced one compatible catalog containing
288 unique Expert Keys, two opaque owners, one Kernel ID, and a fixed 25,174,016-
byte Arena slot. A duplicate Expert Key across packages is a tested hard failure.

The Linux capability probe used raw `io_uring` syscalls so the result did not depend
on a preinstalled `liburing`. It registered a retained `O_DIRECT` package descriptor
as a fixed file, registered one `posix_memalign + cudaHostRegisterMapped` Arena slot
as a fixed buffer, issued `IORING_OP_READ_FIXED`, and received all 25,174,016 bytes
directly in the GPU-mapped slot. No package installation or host setting changed.

Machine-readable platform evidence is in
[`package-runtime-r0-capabilities.json`](../../reports/package-runtime-r0-capabilities.json).
The Activation validation result is in
[`package-runtime-r0-activation.json`](../../reports/package-runtime-r0-activation.json).

## Frozen synchronous baseline

A clean Release/SM121 build passed all three existing C++/Plugin tests before the
real routed-layer probe ran. The Target Router selected the same Top-8 as the prior
milestone. Eight sequential direct reads took 27.5645 ms, complete cold MoE took
29.3055 ms, warm MoE took 1.68498 ms with zero filesystem reads, and fault versus
resident output remained bitwise equal.

The complete result is
[`package-runtime-r0-baseline.json`](../../reports/package-runtime-r0-baseline.json).
This is the behavioral reference for R2 and the timing reference for R5; it is not
described as physical-cold because O_DIRECT cannot flush NVMe controller cache.

## Reproduction shape

```bash
CUDACXX=/usr/local/cuda/bin/nvcc cmake \
  -S runtime -B /tmp/mirage-r0 \
  -DMIRAGE_BUILD_MODEL_EXPERIMENTS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build /tmp/mirage-r0 -j
ctest --test-dir /tmp/mirage-r0 --output-on-failure

/tmp/mirage-r0/mirage_io_uring_capability_probe \
  /path/to/execution-package/experts.pack 0 25174016

mirage validate-activation \
  --manifest /path/to/activation.json \
  --output /path/to/activation-validation.json
```

The real package paths and filesystem identities are intentionally absent from
tracked evidence because an Activation Manifest and Local Binding are machine-local.
