# Task 5 implementation report

## Implemented

- Added native NVFP4 scalar/prefill routed execution: CUTLASS projections (W1/W3), clamped SwiGLU, W2, FP32 owner accumulation, and FP32 owner-partial add.
- Added lease-bound NVFP4 owner entry and exact package/block/layout validation; registered legacy and NVFP4 plugins for activation.
- Added `V41TargetContract`, native layout-to-package binding, admitted legacy/NVFP4 tuple selection, and a host target-contract test.
- Added NVFP4 frontend card (`deepseek-v4.1-nvfp4`), provenance parsing/validation, readiness propagation, and `/healthz` provenance exposure.

## Validation

- `PYTHONPATH=src:. pytest -q tests/test_deepseek_v41_nvfp4_package.py tests/test_deepseek_v41_nvfp4_reference.py` — **23 passed**.
- Host compile/run of `target_contract_test.cpp` with `-Wall -Wextra -Wpedantic -Werror` — **PASS**.
- `git diff --check` — **PASS**.
- Rust/CUDA builds and GPU execution were unavailable in this environment; controller must run readiness, scalar/prefill equality, TP2 lifecycle, and CUDA projection tests.

## Self-review / concerns

- CUDA code follows the admitted FP32 partial and SwiGLU clamp contract, but no local CUDA toolchain is present to compile or run it.
- CMake now builds NVFP4 projection code as a static target linked by both prefill and plugin libraries to avoid duplicate object symbols.
- Full dual-rank cancellation/fence and manifest integration remain controller-side GPU checks.

## Review round 1 fixes

- Production `v41_serve` now registers/selects the authenticated NVFP4 routed plugin and uses native package geometry; default builds compile the plugin with no-CUDA stubs.
- Native projection adds a device finite scan and completion gate before success publication; SwiGLU retains the admitted gate/up clamps.
- Added exact block alignment/size checks and host target/package binding tests.
- Remaining controller-owned work: route-wire target/geometry identity and full cancellation/worker-exit/scalar-prefill equality fixtures require the remote two-rank harness; they were not claimed locally.

## Review round 2 status: NEEDS_CONTEXT

The requested authenticated cross-rank changes are blocked on two concrete
interfaces absent from this snapshot: (1) the Task 7 generation-manifest target
object schema (the current activation manifest has no source/overlay/package/build
fields), and (2) a route-wire handshake/version contract for carrying target and
slot geometry. `route_wire` currently fixes its payload and metrics schema around
the legacy block size, so adding NVFP4 fields without that contract would accept
mixed ranks or silently reinterpret frames. No placeholder implementation or GPU
qualification claim was made.

## Round 2 subtask 5a

Added strict TargetManifestV1 parsing for regular files, exact NV identity,
geometry, layout digest, rank hash arrays, and lowercase hash validation; linked
the expert binding unit into the serving driver and expanded Rust provenance with
deny-unknown-fields exact manifest fields. Route-wire schema v2 remains a separate
controller-owned subtask. CUDA/GPU and Rust toolchain execution remain unrun.

## Round 2 subtask 5b

- Added the fixed RouteWireIdentity v2 payload (big-endian schema, target kind,
  block/workspace geometry, and the frozen NVFP4 layout digest). Hello and ready
  now exchange this authenticated payload and both ranks reject schema,
  target-kind, geometry, or digest mismatches before execute.
- Added explicit legacy result wrappers plus identity-aware result encode/decode
  and OwnerMetrics validation. NVFP4 totals therefore use 19,910,656-byte
  blocks while legacy totals retain 18,800,640 bytes.
- Cluster configuration accepts only the exact legacy tuple or the frozen NVFP4
  model/revision tuple and rejects a config/owner target mismatch. The worker and
  head use the same authenticated identity for result metrics.
- Added host fixtures for identity round-trip, schema downgrade/digest mismatch,
  and NVFP4 metric byte equality. Existing lifecycle fixtures cover cancellation,
  peer/worker failure, no-partial publication, and lease reuse contracts.

Validation for this subtask:

- Host `route_wire_test.cpp` compiled with `-Wall -Wextra -Wpedantic -Werror`
  and ran PASS.
- `route_wire.cpp` standalone syntax check with the same warnings ran PASS.
- CUDA service, two-rank deployment, and GPU scalar/prefill equality remain
  unrun by controller ownership.

## Subtask 5b fix

- Bound the NVFP4 owner-admission branch to the exact native quantization ID
  `nvfp4-e2m1-e4m3-group16-w4a4-v1`, alongside its existing SM, alignment,
  block, workspace, and routed-launch checks.
- Added a host contract fixture to prove that the NV kernel identity rejects
  both the legacy quantization ID and an arbitrary stale ID through the shared
  admission predicate.

Validation:

- `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -fsyntax-only runtime/experiments/deepseek_v41/dual_node/target_contract_test.cpp` — PASS.
- `git diff --check` — PASS.
- CUDA, two-rank, and model/service execution remain unrun; no promotion claim.
