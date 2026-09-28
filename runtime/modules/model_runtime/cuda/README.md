# CUDA ExecutionPlatform candidate

This directory adapts the private `ExecutionPlatform` v1 candidate to CUDA. It
does not implement model kernels and it does not add CUDA or model-specific
dispatch to `ModelRuntime`.

## Ownership and execution contract

- `ModelRuntime::activate` requests every per-session device arena,
  host-mapped arena, workspace, stream, and completion event. No platform
  resource is created by `ModelSession::run`, `reset`, or `close`.
- `CudaExecutionPlatform` over-allocates only during activation to satisfy the
  Plan's power-of-two alignment. `MemoryRegion::handle` retains the original
  CUDA allocation; the aligned `device`/`host` views are never released
  directly.
- One adapter instance is bound to the process's current CUDA device. Mirage's
  v1 deployment uses one visible device per process; a future multi-device
  process needs an explicit device/context identity in the platform contract.
- Routed IDs are the Runtime's host-mapped Router snapshot. Other buffers are
  device buffers. Plugins receive the session stream through the v1 launch
  descriptor and must enqueue all work on that stream without retaining
  session pointers after the recorded completion event.
- Cancellation stops event polling, then Runtime cleanup synchronizes the
  stream before releasing leases or reusing arenas. A synchronization failure
  cannot safely return through the current `noexcept` cleanup port, so it
  terminates instead of publishing possibly-live storage.
- The fake-CUDA suite executes a generic
  Resident -> Router -> routed Expert -> Resident Plan. It proves bounded
  allocation, launch order, cancellation/shutdown behavior, partial activation
  rollback, 1,000 reset cycles, and 1,000 failure/reset cycles without a GPU.

Activation rejects unknown scalar types and any tensor whose shape/element
strides require more physical storage than its declared bytes, including
packed four-bit operands and overflow in the span calculation.  This closes
the storage invariant before any CUDA resource is allocated or Plugin is
resolved.

The current cleanup port also cannot report an asynchronous stream failure
because `quiesce` is `noexcept`. A future public contract should expose a typed
fatal device-state channel while preserving the rule that storage cannot be
reused until the stream is known quiescent.

## Host-only verification

```sh
cmake -S runtime/modules/model_runtime/cuda \
  -B build/model-runtime-cuda-host \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/model-runtime-cuda-host --parallel
ctest --test-dir build/model-runtime-cuda-host --output-on-failure
```

## Real CUDA smoke test

The cudart target is opt-in for this standalone subdirectory, so ordinary host
builds do not require a CUDA toolkit or driver.  The shared Runtime build turns
it on automatically because `CUDA::cudart` is already present. On a GB10 host:

```sh
cmake -S runtime/modules/model_runtime/cuda \
  -B build/model-runtime-cuda-gb10 \
  -DCMAKE_BUILD_TYPE=Release \
  -DMIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART=ON
cmake --build build/model-runtime-cuda-gb10 --parallel
ctest --test-dir build/model-runtime-cuda-gb10 \
  -R 'mirage_cuda_(execution_platform|runtime_smoke)' \
  --output-on-failure
```

The hardware smoke test first initializes the primary context (matching the
real PackageRuntime-before-ModelRuntime order), then covers direct cudart
adapter initialization, enabling mapped-host access while preserving current device flags,
over-aligned device and mapped-host allocation, a nonblocking stream, a
disable-timing event, asynchronous mapped-memory zeroing, completion, and full
resource retirement. Native Resident/Router/Expert numerical execution remains
the kernel Plugin gate, not an `ExecutionPlatform` responsibility.
