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

## Phase B — contiguous expert batches and row-weighted SwiGLU (2026-10-08)

Implementation status: **DONE_WITH_CONCERNS** pending controller CUDA GREEN/equal-work measurements and independent review. Task 4b is not claimed complete. No candidate performance result exists yet.

Commits:

- `ddae480 test: cover row-weighted NVFP4 batching boundaries` — tests first; no production/header changes.
- `262b51c perf: batch native NVFP4 prefill expert rows` — implementation and additional collective-path nonfinite tests.

### Controller baseline evidence admitted before production changes

Read `task-4b-baseline-summary.json`, both hosts' `task-4b-gpu-evidence/*/baseline-build/receipt.json`, and raw default/build/benchmark receipts. Source `f8a1a0a` compiled on both hosts, default correctness passed, all six benchmark cases passed with zero byte mismatches, and all fixed priming/three-repeat samples and failures were retained. Full fixture identities/expected hashes matched both hosts. Source SHA256 was `05262794d5f2199026d6cad9ff37b11b4836c4b3158db41cd7562590556feb32`; incremental binary hashes differ and are not treated as byte-identical release builds.

| Synthetic owned rows | Head wall median ms | Worker wall median ms | Head caller-event median ms | Worker caller-event median ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.236864 | 0.238999 | 0.162880 | 0.174464 |
| 16 | 2.202783 | 1.968686 | 2.141600 | 1.910144 |
| 128 | 15.682233 | 16.294386 | 15.585376 | 16.191711 |
| 256 | 33.893648 | 30.457378 | 33.888577 | 30.447744 |
| 512 | 62.301235 | 63.134041 | 62.294273 | 63.123074 |
| 1025 | 121.480970 | 121.828742 | 121.475937 | 121.820000 |

These are actual route/expert/partial operation times with the two Phase A completion scopes, not whole-executable timings. Individual repeats, including the slower M256/M1025 repeats, remain in the summary/raw receipts. Benchmark guards completed in about 2.2 seconds, maximum reported temperature was 50/52C, observed SM clock was 2405MHz, and there were no guard stops. Actual controller commands/telemetry/exit status are retained in those evidence files; this implementer did not run remote commands.

### Production implementation

`launch_nv_wave` now launches contiguous slices of a single expert with `rows=min(512, end-pair, ring-pair%ring)`. Both W1/W3 gather the corresponding contiguous device `pair_row` slice into existing launch-local gate/up storage. The new primitive reads `pair_weight[row]` for each output row and writes existing hidden storage before W2 activation quantization. W2 writes the corresponding contiguous ring slice. The expert pointer/scales are constant across each batch; launch-local storage continues at its existing expert-relative offset. The pair cursor advances by the actual bounded row count.

The previous-wave `combine_done` wait is unchanged. Workspace layout/byte formula, queue/advance logic, canonical combine, side-stream completion, partial's nonfinite admission and finish remain byte-identical source to Phase A. No request-path allocation, workspace increase, input/weight scale change or golden replacement occurred.

`nvfp4_row_weighted_swiglu` explicitly admits native geometry `rows=1..512`, `columns=1..5120`, so the product/launch arithmetic is bounded and null pointers/invalid geometry fail before launch. Its shared kernel template selects `weight[i/columns]` for the new API. The old scalar/unweighted APIs select the scalar template specialization and preserve their previous validation and finite-check/clipping/two-RN-multiply/BF16 conversion expressions. Nonfinite poisoning happens before clipping, including a nonfinite row weight.

### Meaningful test additions

- New primitive checks every BF16 byte against the admitted scalar-weight API independently executed per row, with distinct finite gate/up rows, distinct non-unit positive weights, clipping values, M1/16/17/128/512 and repeated execution. An additional 17x73 shape crosses CUDA block/row boundaries. Nulls, zero/oversized geometry and extreme count input are rejected. NaN gate, Inf up and Inf route weight poison their own outputs before clipping while a neighboring finite row remains finite.
- Existing routed one-expert reference/ring tests now run M16/17/512/513/1025 twice using their original admitted scalar reference bytes and differing row inputs/weights. The original 1025 tail still differs from ring slot zero's old occupant.
- Two experts each own 513 pairs with row-varying top-k order, nonzero weights and reversed/forward arrival. Expected complete FP32 owner bytes come from the unchanged admitted scalar owner-subset entry. This exercises M512+1 for expert 0 and an expert-1 ring remainder of 511 followed by 2 rows after reuse.
- M17 collective-path NaN/Inf checks inject either a gathered input or the last row's route weight and require failed `partial` admission with null output/count zero. Existing small-path nonfinite, order-sensitive combine, source projection and W2 second-half regression tests remain.
- The entire Phase A benchmark helper block is byte-identical, including all fixture bytes/settings, reference, timers, scopes, priming/repeats, hashes and failure records. Only default correctness coverage has expanded.

### TDD evidence and local checks

**RED (real controller CUDA compile):** Head built tests-first `ddae480` with production/header unchanged. The exact Docker invocation is preserved in `task-4b-red-build-spark-2a59.log`; its build command was `cmake --build /workspace/build --target mirage_deepseek_v41_nvfp4_ffn_test -j4`. Exit 2 after 1.625557 seconds, with eight expected diagnostics: `namespace "mirage::backends::deepseek_v41_ffn" has no member "nvfp4_row_weighted_swiglu"`. This is a compile/interface RED, not a failing device arithmetic assertion. Raw remote `phase-b-red-build/{receipt.json,output.log}` also retained by the controller.

**GREEN:** pending actual controller build/default correctness/projection/affected legacy checks and equal-work benchmark on both Sparks at `262b51c`. No locally executed CUDA build/device pass is claimed.

Local commands: `git diff --check` passed before the tests-first and implementation commits. A temporary inline `python3 - <<'PY'` source-comparison audit used `git show f8a1a0a:<path>` and exact substring equality for the complete benchmark block, workspace `Layout layout`, queue/advance schedule, partial/finish, projection/quantization atom, and SwiGLU finite/clipping/RN arithmetic body. All passed. The complete retained benchmark block SHA256 is `2385135689a8cd51942f7e2f7a95eda98e2668ad5bacdf1eb1a24eb7cb400544`. These checks establish source preservation, not device equality. The unrelated 264 Python checks were not rerun for this CUDA-only phase, per controller instruction. nvcc/GPU remain unavailable locally.

Self-review read both diffs against Phase A, checked pair/expert/local offsets and each count bound, contiguous row/weight/output slices, unchanged ring reuse fence and partial finite guard, scalar template selection, nonzero second-half W2 fixture contributions, independent scalar expected bytes, mismatched ring offset coverage, and identical benchmark operation boundaries. No unresolved source issue found. The existing test file is larger; additions remain narrowly limited to relevant primitive/batch tests and the optional harness, without broad test/runtime refactoring.

### Remaining required evidence

Controller must build/run the candidate on both Sparks, retain all comparison failures, compare identical fixture/settings against the actual baseline, and keep caller-event/wall scopes separate. The changed native projection TU also warrants the existing NVFP4 projection gate; scalar-template and prefill-TU changes warrant the existing affected legacy checks. An independent review remains required. Any mismatch fails the candidate; no reference/golden should be adjusted to accept it. Same-operation synthetic results cannot establish a whole-model improvement or replace Task 9.

## Fix round 1 — legal packed W2 alignment (2026-10-08)

Status: **DONE_WITH_CONCERNS** pending controller amended CUDA build/equality/timing and independent review. Candidate `262b51c` is rejected: both actual default GPU gates aborted before benchmark timing (exit `-6`, no guard stop). Read `task-4b-candidate-v1-gpu-{spark-2a59,spark-33bb}.log`; retained TMA diagnostics show packed W2 weight/scale pointers ending in `008` and `Error: Failed to initialize the TMA descriptor 1`. The 6,635,528-byte projection span is 8 mod 16. Existing M<=16 used 4-byte native atom loads, while newly used larger collectives require 16-byte base alignment. This concrete projection/package interaction was missed in the first implementation's source self-review; no failed result is discarded or treated as accepted performance evidence.

Fix commit: `8d34457 fix: tile packed NVFP4 operands without TMA alignment`.

### Amendment

Only `cuda/nvfp4_projection.cu` and `tests/v41_nvfp4_ffn_test.cu` changed. Packed package layout, scales, workspace, request allocations, expert dispatch/fences and complete benchmark block remain unchanged.

Extended the existing native `small_mma` to a 2D grid of independent <=16-row tiles. The batch row is `blockIdx.y*16+group`: A loads, activation-scale coordinates (including 32/128-row layout boundaries), output stores and row-tail predicates all use that actual batch row. Each tile still performs exactly the admitted ascending K64 `Atom::fma` traversal, original weight/scale loads, final scale multiply and BF16 rounding. The old <=16-row case uses y=0; normalizing its new row coordinate to `group` reproduces the original complete atom body exactly.

For M>16, operands whose weight **or** block-scale base lacks 16-byte alignment use this native non-TMA tiled atom. The legal packed W2 is 8 mod 16 and therefore retains valid 4-byte reads. Aligned large W1/W3 still use the existing collective. Quantization still runs once for the actual batch and writes actual row-specific scale coordinates into the existing scratch layout. No weight copy, repacking, layout migration, extra workspace or hot-path allocation was introduced.

### Covering tests and evidence

The existing actual packed routed tests already provide real device RED: both hosts rejected the unamended candidate while attempting W2. A new focused projection fixture explicitly compares four operand views with identical bytes/scales: aligned, weight-only at +8, scale-only at +8, and both at +8. Every BF16 result at M1/16/17/128/512 must match an independent per-row M1 reference, with distinct activation rows, differing group/column weight scales, contiguous and reversed gathered inputs, and repeated scratch/output use. M512 spans all activation-scale row tiles; M17 exercises a partial tile. NaN/Inf in the last row of a packed M17 view must poison all projected outputs before admission. Existing actual packed W2 routed/reference and ring tests remain unchanged, as does the before/after benchmark fixture.

Local `git diff --check` passed. An inline `python3 - <<'PY'` exact source-comparison audit against `git show 262b51c:<path>` passed: the normalized y=0 native atom body is identical; quantization and projection workspace construction are identical; the entire Phase A benchmark block is identical (SHA256 `2385135689a8cd51942f7e2f7a95eda98e2668ad5bacdf1eb1a24eb7cb400544`). Self-review checked actual A/scale/output row coordinates, tail zero predicates, unchanged B scale coordinates/K64 order, the weight-or-scale alignment dispatch condition, and no-copy/no-allocation constraints. No additional issue found.

No local CUDA compilation/device test or amended timing was run: nvcc/GPU remain unavailable. Unrelated CPU NVFP4 tests were not rerun. Controller must run the amended real build/default/projection/legacy checks and unchanged six-case benchmark on both hosts, retaining the failed original receipts and all new outputs. Native tiling should reduce repeated M1 launches for packed W2, but its numerical equality and measured performance are pending; no improvement is claimed and Task 4b remains incomplete until those checks and independent review pass.

## Actual fix GREEN and public measurement report (2026-10-08)

Status: **DONE_WITH_CONCERNS** awaiting controller's scoped fix/report independent re-review. Source remains `8d34457`; this continuation changes only this report and the two requested public report files. The controller's unrelated public plan update is left unstaged.

Read full `task-4b-candidate-v2-summary.json` and both hosts' complete `task-4b-gpu-evidence/{baseline-build,baseline-gpu,candidate-v1-build,candidate-v1-gpu,candidate-v2-build,candidate-v2-gpu}`. Actual corrected GREEN on both hosts: build exit 0; native default (including aligned/misaligned/gathered projection, primitive, routed/ring and finite-admission tests) exit 0; all six unchanged benchmark cases retain one prime/three measured PASS samples and zero byte mismatches; legacy FP4 GEMV plus unmodified default 2K prefill exit 0, with 977,356,007 prefill values and zero mismatches per host. All gate children stopped, with no guard stops. No additional GPU/SSH/build execution was performed by this implementer.

Exact corrected build target command: `cmake --build /workspace/build --target mirage_deepseek_v41_nvfp4_ffn_test mirage_deepseek_v41_prefill_ffn_test mirage_deepseek_v41_fp4_gemv_test -j4`. GPU guard invocations run native/default, native `--benchmark-prefill`, then `/bin/sh /evidence/legacy-check.sh` (FP4 GEMV and default prefill) with `--seconds 60` and outer `timeout --kill-after=5s 90s`. Full Docker arrays, source/binary SHA256 identities, per-gate command/PID/boot identities, raw results/logs and telemetry are embedded in the public metrics, with a digest manifest for 91 retained evidence files.

Corrected native binary SHA256 is `5313609093017f8eec355f81497dd2d36c41680275edf4b4e2be2f204f2c2681` on both hosts; native and prefill static libraries also match. Incremental legacy executables still differ, as did the baseline native executables. No full release artifact/reproducible build claim is made.

All 12 paired host/case fixture blobs match in full between baseline and corrected source and across both hosts. All 72 measured plus 24 priming output hashes equal their scalar-reference hash, with zero mismatches. Public report tables include every measured wall/event repeat and both medians; public metrics additionally include priming and complete sample records. Ratios are computed from the raw repetitions rather than copied without validation. Head/Worker M1025 wall medians are 121.480970→2.865591 / 121.828742→2.810435 ms (42.39×/43.35×). Head M1 regresses 0.236864→0.239938 ms (+1.30%); Worker changes 0.238999→0.238048 ms (−0.40%). M512 spread, slower baseline repetitions, and rejected `262b51c` exit −6/TMA diagnostics are all retained. No candidate-v1 benchmark/legacy execution or timing is invented.

Across corrected gates, maximum sampled temperatures were 56/59 C, Head SM observations 2398–2405 MHz and Worker 2405 MHz. Benchmark-only temperatures were 50–51/52–53 C and SM 2405 MHz. HW/SW thermal statuses were Not Active; raw counter values remain raw, with unavailable values never converted to zero. Minimum reported available memory was 119,572,246,528 / 118,773,620,736 bytes across corrected checks. Whole guard/test elapsed seconds remain explicitly separate from operation timings.

Published:

- `docs/reports/2026-10-08-v41-nvfp4-prefill-batching.md`
- `docs/reports/2026-10-08-v41-nvfp4-prefill-batching.metrics.json`

The public artifact limits the result to resident synthetic one-owned-expert precomputed routing and zero legacy shared weights, without SSD/TP2/model execution. It explains fixed workspace/layout/scales and no request-path copying/allocation, the rejected packed-alignment failure and native tiling correction, distinct event/wall completion scopes, M1 variation, pending scoped re-review, bounded stability limits, and separate Task 9/release provenance. It reports no token throughput or whole-model gain.

Local checks performed only report/evidence validation: inline `python3 - <<'PY'` parsed both controller summaries and all raw JSON/JSONL, verified every build/source commit/hash, gate exit/stop/child result, all per-case fixture/output identities, sample counts/repeat order, raw median arrays and legacy totals, then generated public metrics/tables. A second report-validation pass checks all 91 raw-file digest/length entries, reproduced medians/ratios/percent changes, all 24 markdown timer rows and fixture/gate claims, and current production source hashes. `git diff --check` also passed. No CPU NVFP4 suite or CUDA/device test was rerun for this reporting-only continuation.

Initial independent review identified only Important I1 (packed W2/TMA alignment); its actual physical failure and corrected source/test evidence are retained. Controller will re-review the fix and published report against this updated HEAD before task completion. No additional source change is requested by this reporting step.

Report validation result: `PASS: 91 raw digests/lengths; production source hashes; 72 measured +24 prime samples; all24 markdown timer rows; medians/ratios; fixture/output equality; failed-v1/gate/legacy identities; raw counters preserved`. Public markdown SHA256 `32fa1e69b5e2187805a8144cc7cce897011bbbc729b9c3e254acc5c27063dc80`; public metrics SHA256 `2f5aff1eca7108082e47acd5aa4b541ddb6c074800a8d3b207028fd49b8254ed`. Whitespace validation passed. These are local report/provenance checks; actual CUDA GREEN came from the controller evidence above.
