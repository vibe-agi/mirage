# Native NVFP4 public build and bounded component results

Both DGX Sparks independently compiled the native backend and Rust frontend
from source revision `79af074`, using publicly acquired pinned dependencies.
Both passed the selected real GPU component checks. This establishes the
build and component path; **no complete NVFP4 model request, client quality
screen, TP2 model qualification or model speedup is claimed by this report**.

## Independent builds

| Result | spark-2a59 | spark-33bb |
| --- | ---: | ---: |
| Native configure and build | pass, 98.941 s | pass, 99.442 s |
| Resident AOT cubins emitted | 27 | 27 |
| Offline Rust release build | pass, 46.800 s | pass, 41.445 s |
| Frontend executable bytes | 10,346,128 | 10,346,128 |

The source export contains only committed files: 13,554,676 bytes, SHA256
`439a63fb0e8324e54f50b378e6a521eedc46e0cfc724fd395253773f2630d82c`.
Each build used a fresh directory; the earlier failed build outputs were
retained separately. The successfully compiled native targets are serve,
FP8 GEMV, the Engram hash driver, NVFP4 descriptor and FFN checks, and the
CPU cursor backend harness. The frontend binary was compiled with
`cargo build --locked --offline --release`, with network access disabled.

Inputs include official NVIDIA CUDA base arm64 manifest
`351f28235bee49fbfd8eb97819e8e24934ca33b369edc9656c6d5668bc64ed6c`,
explicit verified NVIDIA/Ubuntu packages, nvcc 13.0.88, GCC 13.3.0,
CMake 3.28.3, Rust 1.93.1, CUTLASS revision
`0b55a2f691d69981583568fd9eb69687b1f0de8a`, pinned TileLang 0.1.12
headers, and nlohmann/json 3.12.0. The two native build environments have
the same 222-package installed inventory digest
`2572fd68069afc21b1a62b10a8229ce7c65d19f1432b918b5886a80b1bef426e`.
The 259 vendored Rust packages were checked against Cargo.lock and all
13,444 vendor file hashes, including a second verification after transfer.
No private historical build image or prebuilt resident cubin was a build input.

The 27 complete AOT cubins are identical across this pair; their artifact-set
ID is `438b6cd4d5335a73cb9efbe27b0581c53d2ee77012b0a02c7468840d915ad932`.
The frontend is also identical, SHA256
`2fefd185a00c1da9543f3f19fd35ea492f70963f94d1eae47fd9e03380fb01aa`.
Native serve/FP8-test/FFN-test whole files differ by 34/17/4 bytes. Every
difference is in non-allocated `.strtab` temporary compiler filenames,
referenced only by local file symbols; every other byte matches. Full
hashes remain distinct and must be retained in the assigned host release.
This observation does not promise identical outputs for future builds.

## Actual component execution

Each host used its own newly built executables and receipt-bound cubins on
GB10, compute capability 12.1, driver 580.173.02.

| Check, per host | Actual result |
| --- | --- |
| Eight FP8 resident shapes, 12 cases each | 96 cases, 700,416 BF16 values, zero mismatches or guard violations |
| Shared-expert plugin path | 3 cases, 15,360 values, zero mismatches |
| Original Engram prefill/decode hash fixture | Both exact exports loaded; 4 launches, 528 hashes, 64 cache values, 8 guards; zero mismatches |
| Deliberately wrong Engram reference | All 4 launches execute; exactly 1 hash mismatch, expected exit 2 |
| Native NVFP4 FFN check | pass, assertions enabled, actual GPU execution required |
| NVFP4 descriptor contract | pass |

FP8 cases deliberately include NaN/Inf and other edge encodings; success means
exact agreement with the selected reference, not an assertion that every
edge-case output is finite. These checks do not execute every model operation
or establish cross-target token equality. NVFP4 and the existing MXFP4 model
have separate numerical contracts.

Every component ran under a host telemetry guard, an independent in-container
240-second timeout, and exact-container cleanup. All containers were stopped
and removed after inspection. Engram's negative case is an expected failure of
the numerical comparison, rather than a skipped test or an ignored error.

The 14 telemetry samples per host observed maximum GPU temperatures of
50°C / 53°C and SM clock 2,405 MHz. Hardware/software thermal flags were
inactive in all samples; unavailable thermal counters remain unknown.
These seconds-long checks provide no sustained-load stability or cooling
qualification.

## Retained failures and remaining work

Actual compiler/build execution exposed and resolved CUDA ELF-header
validation assumptions, cold Make output dependencies, and the host-only
Engram driver's mistaken CUDA compilation mode. CPU coverage and independent
scoped reviews accompanied the fixes. Earlier mismatched AOT outputs were
retained; three sampled cubins differed only in header mtimes in debug-line
tables. No artifact was stripped, rewritten, or admitted by a replacement hash.

Full source acquisition is complete: the 48 pinned NVIDIA shards total
527,293,384,576 bytes. They are the base checkpoint, not an already assembled
or qualified abliteration deployment. Whole-model packaging, overlay and
destination binding, release identity/lifecycle integration, bounded Claude
Code and performance comparisons, and clean public deployment reproduction
remain subsequent acceptance steps. Filled-1M tests and long soaks remain
deferred under the approved scope.

Exact commands, receipts, raw component output and telemetry are in
[build/component evidence](2026-10-08-v41-nvfp4-public-build.metrics.json).
Full ELF section/byte comparison evidence is in
[cross-host diagnostics](2026-10-08-v41-nvfp4-public-build.comparison.json).
These receipts bind this source/build pair only; later rebuilt artifacts need
their own required checks and release records.
