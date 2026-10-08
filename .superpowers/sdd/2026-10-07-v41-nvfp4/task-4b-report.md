# Task 4b implementation report

## Phase A — optional bounded prefill baseline harness (2026-10-08)

Status: **NEEDS_CONTEXT**. The controller must record the actual pre-optimization baseline on both Sparks before Phase B changes production dispatch. CUDA compilation, device equality, timing and the <60-second guard duration have not been verified locally. No performance result is claimed.

Source commit: `f8a1a0a test: add bounded native NVFP4 prefill benchmark` (parent `79ad1b6`).

### Implemented

Only `runtime/backends/deepseek_v41_ffn/tests/v41_nvfp4_ffn_test.cu` changed. Its no-argument correctness entry point still calls the same three existing tests. No production CUDA source, workspace formula, scalar arithmetic, scale, golden, source builder, generic scheduler or profile changed.

The optional CLI is:

```sh
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill 1
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill 16
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill 128
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill 256
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill 512
mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill 1025
```

The first command runs all six fixed cases. The controller can select one case per existing bounded guard; no duration is assumed. Each case performs exactly one priming operation (`repeat=-1`) and three measured operations (`repeat=0,1,2`). Setup/reference failures use `repeat=-2`.

The synthetic workload has one nonzero owned expert (owner/expert 0), distinct BF16 inputs, differing non-unit positive weights for every owned row, and five valid foreign expert routes per row. The expert payload retains the admitted fixture's nonzero second-half W2 contribution. The 1025-row case also requires the reference tail's output to differ from the overwritten slot-zero output. Expected bytes come from M=1 native projections and the pre-existing independent weighted-SwiGLU reference kernel, converted from BF16 to FP32 for this single-route owner partial. Expected values must be finite and positive.

The real operation timed is `route_with` → `expert` → `partial`. Caller-stream CUDA events include its route publication/host gaps and partial completion dependencies. Synchronized wall timing additionally waits for all work submitted by this operation, including the shared expert on the side stream. The actual production `partial` still enqueues a zero-weight legacy shared expert: that fixed workload is explicitly identified in the environment record. Finish, setup allocations, scalar reference execution, D2H partial copies, full byte comparison and hashing are outside both timers. Every repetition starts after device synchronization and completes finish/device synchronization before the next repetition.

Output is flushed JSONL with versioned benchmark identity `nvfp4_prefill_one_expert_v1`: environment, case-begin, fixture, sample and failure records. Fixture records include all fixed geometry/settings and FNV-1a64 identities of input, route IDs, route weights, full expert payload and scalar expected bytes. Every priming/measured sample records event/wall milliseconds, timer scopes, waves, stream mode, mismatch count, first mismatch and actual partial hash. Every byte mismatch is retained, the remaining repetitions still run, and the process exits nonzero. CUDA/API or fixture-admission failures retain their stage, row count, repetition and CUDA status and terminate that case; there is no claim of subsequent successful samples after an API failure. Environment admission requires SM121.

### Local verification

Working directory: `/workspace/v41-nvfp4-work`.

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_reference.py tests/test_deepseek_v41_nvfp4_source.py tests/test_deepseek_v41_nvfp4_authority.py tests/test_deepseek_v41_nvfp4_budget.py tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_nvfp4_acquire.py tests/test_deepseek_v41_nvfp4_package.py tests/test_deepseek_v41_nvfp4_stage.py
```

Result: `264 passed in 122.29s (0:02:02)`. These are CPU regression checks, not execution of the new CUDA harness.

```sh
git diff --check
command -v nvcc
rg --files /usr/local /usr/include -g cuda_runtime.h -g nvcc
```

Whitespace check passed. No nvcc or CUDA headers were found. CUDA build and all device checks were **not run**. No installation, SSH, service launch or GPU job was performed.

Two temporary inline Python checks also passed: all six emitted JSON format templates parse; the exact BF16 marker encoding is unique for every row in each of the six fixtures; all owned weights are distinct, positive and non-unit; and default test calls remain identical. An extracted host-only translation unit containing the six exact `std::printf` calls passed `g++ -std=c++20 -Wall -Wextra -Werror -Wformat=2 -fsyntax-only`. This checks C++ format arguments only and is **not CUDA compilation**. The temporary extraction was not added to the repository.

### TDD and self-review

Production batching and the row-weighted primitive have deliberately not been implemented yet. Their required device RED/GREEN evidence cannot exist locally and must be obtained after the controller's Phase A baseline. The harness asserts admitted-reference byte equality on both priming and measured operations; whether those checks pass is pending controller execution.

Self-review confirmed unchanged production sources/default correctness calls, M=1 reference independence from prefill dispatch, exact per-row fixture distinctions, nonzero W2 second-half contribution, ring-tail fixture admission, fixed priming/repetition counts, timer boundaries, failure retention, output flushing, cleanup outside timers, and no added hot-path allocation. No additional source issue found. The existing test file is now larger (870 lines); its benchmark helpers remain isolated rather than restructuring existing tests.

### Controller handoff / next phase

Build the existing `mirage_deepseek_v41_nvfp4_ffn_test` target from source commit `f8a1a0a`, retain its ordinary correctness result, then run the same six selected-row commands above on both isolated Sparks under the existing <=85C/8GiB/<60s guards. Preserve raw JSONL and nonzero exits rather than filtering failed samples. Fixture identities and pinned settings must match for before/after comparisons. Event and wall results have different explicit completion scopes and must remain separate. A whole-test executable duration is not a prefill benchmark metric.

Resume this implementer with baseline run/build receipts and any compilation/equality failures. Phase B will then batch contiguous expert pairs with the existing 512-row scratch and contiguous ring remainder, add the independent row-weighted SwiGLU primitive, and strengthen relevant tests while preserving scalar arithmetic and ring fences. Independent controller review and actual two-host CUDA equality remain required before Task 4b can be complete.
