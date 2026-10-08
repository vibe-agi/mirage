# Task 5 GPU/build receipt — 2026-10-08

This receipt records the bounded GPU/build qualification for source revision
`221766f` (`test: classify unbound NVFP4 launch as invalid`). It does not claim
that a complete 491 GiB model was acquired or that an end-to-end service was
qualified.

## Hosts and source

The same source archive was copied to both machines at
`/home/null/mirage-nvfp4-20261008/task5-source-221766f`.

| host | GPU/driver | CUDA | result |
| --- | --- | --- | --- |
| `spark-2a59` | GB10 (compute 12.1), driver 580.173.02 | 13.0 toolchain | build 100%; v41 CTest 30/31 |
| `spark-33bb` | GB10 (compute 12.1), driver 580.173.02 | 13.0 toolchain | build 100%; v41 CTest 30/31 |

Both machines were idle before and after the checks. The Mirage service was
not started or restarted by this receipt.

## Build

The final build used the arm64 image `mirage-build-env:20260914`, CUDA
architecture `121a`, the pinned CUTLASS tree
`0b55a2f691d69981583568fd9eb69687b1f0de8a`, and these explicit options:

```text
-DMIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN=ON
-DMIRAGE_BUILD_DEEPSEEK_V41_NVFP4=ON
-DMIRAGE_NVFP4_CODE_ARCH=sm_121a
-DMIRAGE_CUTLASS_SOURCE_DIR=/workspace/dependencies/cutlass-0b55a2f691d69981583568fd9eb69687b1f0de8a
-DMIRAGE_V4_NCCL_ROOT=/usr/local/lib/python3.12/dist-packages/nvidia/nccl
-DMIRAGE_NVTX3_INCLUDE_DIR=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include
```

`cmake --build /workspace/build -j2` reached 100% on both hosts. The build
included the native NVFP4 plugin, prefill backends, owner/harness targets,
route-wire and target-contract checks, lifecycle checks, and CUDA tests.

## Focused CTest

`ctest --test-dir /workspace/build -R mirage_deepseek_v41_ --output-on-failure`
selected 31 V4.1 tests on each host. The result was identical on both:

* 30 tests passed;
* 1 test was environment-limited;
* no NVFP4, prefill, attention, joint-component, route-wire, target-contract,
  lifecycle, or long-context test failed.

The one failure was `mirage_deepseek_v41_engram_rows_test`. Its only diagnostic
was:

```text
FAIL: open io_uring_setup: Operation not permitted
tables rows=6802,10296
```

This is the Docker seccomp restriction on `io_uring_setup`, reproduced on both
hosts; the test does not indicate a kernel or numerical failure. A host run
with an appropriate io_uring policy is still required before calling that
test green.

The passing native/accelerator gates included:

* `nvfp4_descriptor_contract_test` and `nvfp4_ffn_test`;
* `prefill_ffn_test` and `prefill_attention_test`;
* `joint_ffn_components` and `joint_attention_components`;
* router/lookahead, FP8/FP4 GEMV, decode twins, GemVX storage twins and TP2
  local checks;
* long-context and long-context-layer checks;
* route-wire, target-contract, cluster-store lifecycle and joint-head guard.

## Isolated native probe evidence

The preceding isolated probe on the same GB10/CUDA class exercised real
expert layers 0, 10 and 35 with 3,366 launches per layer and skipped=false.
Each layer produced SASS (69 instructions in the inspected path), finite
outputs, Python quantization equality, FP64 oracle agreement and 512-row
invariance. Cross-host output hashes were identical:

```text
layer0  195c19f4eebfca92276ab66c395e7882d554eca18077a29789dbfd63d18460c
layer10 e59f4bc0c183b8128d7a7aea611524486a3856425824513cf62155f4dcee8fcb
layer35 11bc2e120f971e1ef752263620843775936f5e3ab1037d66085387f5c32377a4
```

Measured isolated full-expert launch times were approximately 0.111–0.128 ms
for one row and 0.348–0.421 ms for 512 rows. These are kernel-probe timings,
not model or Claude Code tok/s measurements.

## Boundary

Follow-up audit on 2026-10-08: the NVFP4 FFN test at this revision exercised
descriptor admission and the projection primitive, not a complete routed
expert through the scalar plugin. The scalar path used packed W2 width as K
and differed from prefill in route-weight placement. The above passes stand
as recorded, but do not qualify scalar/prefill equivalence; a new regression
and correction are required.

The remote hosts still do not contain the authenticated full NVIDIA NVFP4
weight package. Existing files are partial overlay/probe artifacts, not a
valid 491 GiB NVFP4 deployment. Therefore this receipt intentionally does not
claim 1M end-to-end context, multi-slot throughput, dual-rank generation,
Claude Code compatibility, thermal stability, or production readiness.
