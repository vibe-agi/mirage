# Development validation — host only

Performed locally with AppleClang `21.0.0.21000101`. No SSH, GPU, NVCC/native
CUDA build, model service, weight download or normal-reference modification.
All authored/build files are confined to this new `basic/` directory; generated
`build-*` directories are ignored. Parent CMake and public Runtime ABI are untouched.

The descriptor, native lifetime, BLAS, and Top8 vertical slices each had an
observed failing host test before the corresponding implementation. The final
contract test passes in both configurations below:

```sh
cmake -S runtime/backends/qwen3_moe_resident/basic -B runtime/backends/qwen3_moe_resident/basic/build-host.QfhQ1n -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/backends/qwen3_moe_resident/basic/build-host.QfhQ1n -j2
ctest --test-dir runtime/backends/qwen3_moe_resident/basic/build-host.QfhQ1n --no-tests=error --output-on-failure
```

```sh
cmake -S runtime/backends/qwen3_moe_resident/basic -B runtime/backends/qwen3_moe_resident/basic/build-sanitized.Mynbzu -DCMAKE_BUILD_TYPE=Debug '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer' '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined'
cmake --build runtime/backends/qwen3_moe_resident/basic/build-sanitized.Mynbzu -j2
ASAN_OPTIONS=detect_stack_use_after_return=1:detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ctest --test-dir runtime/backends/qwen3_moe_resident/basic/build-sanitized.Mynbzu --no-tests=error --output-on-failure
```

LSan was not run; leak detection is explicitly disabled in this macOS ASan
invocation. The test replaces only external Driver/cuBLAS interfaces and checks
actual callback behavior, not GPU tensor arithmetic. Coverage includes all nine
descriptors, strict dtype/shape/stride/range/alias rejection, selected-operation
preloading, context owner retention/restoration, exact BF16 GEMM bindings, all
four norm argument mappings, launch with C++ heap forbidden, native-error
propagation, partial activation drain/rollback, and seven terminal cleanup cases.

`tools/native_probe.cpp` additionally passed C++20 `-Wall -Wextra -Wpedantic
-Werror -fsyntax-only` using the external Driver declaration fixture. This is
**not** a CUDA SDK build or a native numerical pass. Main still must compile the
real CUDA target, inspect SASS/no-PTX and source/library pins, run real-device
operator comparisons/failures, audit allocation/lifetime behavior and compose
against the unchanged normal reference through the complete ModelRuntime.

## Batched-prefill slice (2026-09-12)

The C=1024 descriptor and batch-launch slices each had observed failing host
tests before implementation. The first failed on C=1024 admission; the second
failed on missing embedding validation/gather preloading. The extended offline
reference CLI test first failed because `batch_tokens` was not implemented.
After implementation the same Release and ASan/UBSan commands above pass, the
probe again passes the declaration-only C++20 syntax check, and all seven
pure-stdlib `tests/test_reference_generator.py` tests pass. No GPU/NVCC/SSH run
was performed by this implementation agent; LSan remains explicitly disabled.

The real Plugin is exercised with capacities 1 and 1024 and active token counts
1, 2, 17, 1023 and 1024. Checks include operation/capacity admission closure,
all gate T shapes prepared with bounded temporary operands, a single GEMM per
active batch, T-1 input/residual offsets for final norm, singleton head/greedy
with shared-instance batch metadata, embedding's original T1 path and ordered
prevalidation/gather, rejection of zero/over-capacity T, forbidden C++ heap and
no Driver allocation/load/synchronization in launch. Partial gate warmup and
second embedding API-enqueue failures preserve required drain/retirement order.
These external-API fixtures do not execute CUDA arithmetic or claim that a
device-fatal trap is recoverable.

Main's already-reported earlier M1 operator run (20/20) belongs to its retained
source/cubin/reference receipts. It does not qualify this changed cubin. The
existing probe and fixed-provider reference generator now accept explicit
batch T and verify inactive storage without adding a new test framework.
Main must run the new artifact and the complete batched ModelRuntime, including
C=1024/T=1, and preserve the first genuine numerical or resource difference.
