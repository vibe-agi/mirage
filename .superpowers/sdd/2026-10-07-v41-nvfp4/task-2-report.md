# Task 2 report: native SM121a NVFP4 expert probe

## RED / GREEN

The initial Python suite failed because `reference.py` and the CUDA projection target were absent; initial plain `sm_121` CUTLASS build configured but emitted an assertion-only body (`CUTE_INVALID_CONTROL_PATH`) because the pinned cooperative schedule requires the SM121 feature set. The standalone CMake target now rejects plain `121` and requires explicit `CMAKE_CUDA_ARCHITECTURES=121a`; hardware admission remains compute capability 12.1. The CUDA CTest runs under `bounded-gpu-job.py` on both GB10 hosts and passes all invalid-shape/scratch, tie, signed-zero, nonfinite, exact-code, layout, row-invariance, FP64-bound, and M=1..512 cases.

The selected target binary contains native `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` SASS and PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64...`. Execution receipts record `skipped=false`, positive synchronized native launch count, binary/PTX hashes, normalized SASS hash, and no skipped CUDA example.

## Reference and scale semantics

Pinned NVIDIA ModelOpt and SGLang commit `da64c5cbb8cf6bfd39be19da43573fdfd484c43a` confirm checkpoint `input_scale` is a dequantization multiplier: runtime quantization uses its reciprocal, while GEMM alpha is `input_scale * weight_scale_2`. Gate/up/down scales remain independent. The logical reference uses group16 E2M1 and E4M3 scale bytes, RN tie-to-even, signed-zero preservation, saturation, and finite-input rejection. It deliberately uses explicit FP32 RN division for deterministic fixtures; FlashInfer 0.6.18's production helper uses approximate reciprocal near boundaries. The scale direction is identical; boundary byte differences are expected and documented.

## Real bounded samples and layouts

Only expert 0 projections for layers 0, 10, and 35 were fetched by exact HTTP ranges, with payload hashes in `probe-evidence/real-experts-receipt.json`; no full model payload was downloaded. Captured activation files are two fixed requests (300 and 2048 input tokens, 512 rows each) with manifest and calibration statistics. The final harness first computes scalar M=1 outputs for all 512 distinct captured rows and then checks every M layout against those exact BF16 results. Real activation codes equal the Python reference byte-for-byte.

Final weight layout: packed E2M1 `[N,K/2]`, low nibble is even K; logical E4M3 scales group16 `[N,K/16]`, physical CUTLASS layout offset `(row/128)*(K/64)*512+(group/4)*512+(row%32)*16+((row%128)/32)*4+group%4`, padded to 128 rows and four scale groups. Global and activation scales are FP32 device pointers and remain distinct per projection. C++ layout roundtrips were checked offline. Workspace is 256-byte aligned, sized before launch, and contains no request-path allocation or weight repack. Mainloop tile `[128,128,128]`, FP32 accumulation, BF16 RN output; rows 1..512 are supported.

## Measurements and regressions

The final matrix has three layers, two captured prompt cases, both hosts, all M=1/2/4/8/16/32/64/128/256/512, three timing repetitions, full w1/SwiGLU/w3/w2 sequence and per-projection timing. At layer0/300, the selected small-M candidate gives full-expert medians (ms) M1 .112, M16 .116, M32 .153, M64 .154, M128 .154, M256 .215, M512 .371; retained source W4A8 gives M1 .042, M16 .055, M32 .086, M64 .127, M128 .139, M256 .277, M512 .496. Thus NVFP4 improves M256/M512 and is materially slower for the M1..128 shapes that dominate the captured routed-row distribution (median 3/6 and p95 55/353 rows for the two cases). The small-M native atom reduced the initial NV M1 .159 ms to .112 ms while preserving exact row results, but the decode regression remains a promotion concern. No claim of end-to-end promotion or full checkpoint acquisition is made.

## Artifact identities

Pinned CUTLASS revision `0b55a2f691d69981583568fd9eb69687b1f0de8a`, archive/license/example hashes, CUDA 13.0, SGLang and FlashInfer source hashes, baseline source commit `b22664b44b4f68f88bc09ebb73859c31eabbb997`, capture and route distribution receipts, per-host binary identities, probe JSON, layout JSON, telemetry directories, and bounded expert receipts are under `probe-evidence/`. Every GPU invocation used `/home/null/mirage-nvfp4-20261007/bounded-gpu-job.py`; no service was started.

## Review fixes (round 1)

The review gaps are closed in the follow-up commit. `reference_fixture.py` generates a versioned binary directly through Python `reference_quantize`; its header carries schema/version, input BF16 values, expected packed E2M1/E4M3 bytes, and the SHA256 of `reference.py`. CTest loads this fixture and compares native output bytes and physical scale positions. `prepare_activations.py` generates equivalent `w1.bin`/`w3.bin` fixtures for each captured activation case; the normal probe requires the fixture directory and verifies that its input bytes exactly match the captured row before comparing native bytes to Python output.

CMake now generates the deterministic Python fixture, computes the reference hash, builds a post-link `native-identity.json` through `binary_identity.py`, and makes the identity target a dependency of CTest. The projection test and normal probe both require `sm_121a`, a nonzero native SASS instruction count, PTX instruction identity, and a positive synchronized launch count. The probe embeds the same identity JSON in `probe.json` and emits `skipped=false`; it cannot produce a receipt without these checks. Focused Python compilation/tests pass; both GB10 hosts rebuilt with the integrated gate and bounded CTest passed. A bounded real Head probe with Python-generated captured fixtures completed with `executed_kernel_count=3366`, `skipped=false`, and `native_fp4_sass_count=69`.

## Review fixes (round 2)

The Python reference proof is now a build input. CMake hashes `reference.py`, regenerates the versioned fixture through `reference_fixture.py` as a target dependency, and passes the expected hash into both native consumers. The fixture loader rejects a missing or mismatched reference hash before comparing native E2M1 code bytes and physical E4M3 scale positions; the ordinary projection CTest consumes that fixture, and the real probe consumes the Python-generated per-capture fixtures from `prepare_activations.py`.

Native identity is part of the ordinary build and CTest path. The identity target depends on the linked probe and records binary, PTX, normalized SASS, and native FP4 instruction identity; it falls back to PTX extracted from the linked binary when generator-specific `--keep` filenames differ. CTest runs the identity gate before the projection test, while the probe embeds the identity and rejects missing hashes, missing PTX identity, zero native SASS count, skipped execution, or a non-positive synchronized launch count. The identity writer is replace-safe on rebuilds, so stale receipts cannot block regeneration.

Focused verification on this host: Python compilation passed; fixture generation checked the `reference.py` hash and binary header; and `tests/test_deepseek_v41_nvfp4_reference.py` passed 14 tests. CUDA configure/build/CTest could not run because this environment has no `nvcc`/CUDA installation; the explicit `sm_121a` and no-full-download constraints remain unchanged.

## Review fixes (round 3)

`prepare_activations.py` now uses explicit indentation for the capture-case loop. Each selected capture emits both `layer*-input300` and `layer*-input2048` records and creates the corresponding Python `w1.bin`/`w3.bin` fixtures with the pinned reference hash. A synthetic two-case capture invocation verified both fixture directories and both manifest records.

## Controller revalidation after review fix

After commit `8310200`, both Spark hosts received the exact source files and rebuilt the probe with CMake. `ctest -R 'nvfp4_(native_identity|projection)'` passed 2/2 on each host. A fresh bounded real layer-0/expert-0/300-input probe then passed on both hosts: `skipped=false`, `executed_kernel_count=3366`, `actual_codes_equal_reference_codes=true`, `native_fp4_sass_count=69`, shared PTX and normalized-SASS hashes, and `fp64_oracle=true`/`row_invariant=true`. The independent guard ended normally (`stop_reason=null`); peak temperature was 48 C on spark-2a59 and 50 C on spark-33bb, with no thermal events and no running containers afterward. Receipts are `probe-evidence/integrated-{head,worker}-l0-300.json` and `integrated-binary-identity.json`, tied to source commit `8310200`.
