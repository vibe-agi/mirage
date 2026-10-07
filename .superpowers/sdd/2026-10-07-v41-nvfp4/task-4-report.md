# Task 4 implementation report

## Implemented

- Added the CUDA-independent `V41ExpertBackend` identity and explicit
  `workspace_bytes_for` / `create_for` prefill API. Existing create/workspace
  entry points remain MXFP4 wrappers.
- Added the native prefill arena views (BF16 source rows, gate/up/SwiGLU
  staging and measured NVFP4 scratch) and native route dispatch. The native
  path uses `nvfp4_project` for W1/W3/W2, device-side weighted SwiGLU, and the
  existing ordered pair combine. The old MXFP4 path is unchanged by default.
- Added a default-off CMake option with an explicit dependency on the family
  backend and a focused NVFP4 identity/workspace test target.
- Added the native routed plugin descriptor. It validates the complete NVFP4
  package identity and rejects malformed/mixed packages without delegating to
  the MXFP4 plugin. Activation binding and completion-fence ownership remain
  a Task 5 requirement; its launch callback therefore fails closed until that
  binder is present.
- Fixed Task 3's producer contract: `probe.cu` now emits the measured
  `scratch_bytes=11,149,568` and `layout_hash_version=2`. Version 2 hashes the
  complete normalized layout consumed by the compiler; legacy synthetic
  fixtures retain their historical hash semantics for regression coverage.
- The serving binding accepts the legacy `mxfp4` selection.  An
  `MIRAGE_V41_EXPERT_BACKEND=nvfp4` shell override now fails startup until
  Task 5 supplies the authenticated target contract, package provenance,
  activation leases and completion-fence binder; this prevents a stale
  environment from reinterpreting MXFP4 buffers as NVFP4.
- The production NVFP4 translation unit is isolated in an object target with
  `CUDA_ARCHITECTURES OFF` and an explicit `compute_121a,sm_121a` gencode.
  Runtime/package admission remains `sm_121`; code architecture is recorded
  separately.  Configuration rejects a plain `sm_121` NVFP4 code target and a
  plain `CMAKE_CUDA_ARCHITECTURES=121` request.
- Package admission now checks every one of the twelve operands for exact
  role, dtype, rank, shape, element strides, byte span, offset and slot
  closure.  A valid package with any single mutated field is rejected before
  activation.  Slot geometry and projection scratch are exact identities,
  not lower bounds.
- The native CUDA test has a real-device gate (SM 12.1 required), explicit
  row-boundary inventory (1/16/17/513/4096), and a valid descriptor launch
  assertion that remains `launch_failure` until Task 5; it never falls back to
  MXFP4.  It also launches `nvfp4_project` on a zero fixture for each
  boundary, splitting totals above M=512, and checks finite, byte-identical
  rows.  It cannot be claimed as executed on this controller without CUDA.
- Added a host-only negative startup test for the NVFP4 environment override.

## Verification

- `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=src:tests
  python3 -m pytest -q tests/test_deepseek_v41_nvfp4_package.py
  tests/test_deepseek_v41_nvfp4_source.py`: **23 passed, 12 subtests passed**.
  This includes rejection of a layout with scratch above the measured
  11,149,568 B identity and all projection-scale round trips.
- `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=src
  python3 -m pytest -q tests/test_deepseek_v41_nvfp4_source.py`: 16 passed,
  12 subtests passed. The first run through the environment proxy produced a
  local HTTP 403; the required NO_PROXY rerun passed.
- Host prefill planner compiled with `g++ -std=c++20 -Wall -Wextra -Wpedantic
  -Werror` and passed `mirage_deepseek_v41_prefill_plan_test`, including the
  NVFP4 scratch/staging assertions and the existing 1M planner checks.
- `nvfp4_plugin.cpp` passed the same host compiler warning gate.
- `prefill_backend_selection_test.cpp` passed the same host compiler warning
  gate; its `nvfp4` selection negative case passes.
- `git diff --check` passed.
- CUDA configure/build and real GPU FFN tests were not run on the control
  host: it has no `nvcc`/CUDA toolchain. No service or model acquisition was
  started.

## Remaining gates

The earlier Task-3 W2 compiler contract blocker is resolved by the round-2
scoped correction below. The producer, normalized loader/compiler, package
descriptor, plugin schema, and fixtures now agree on the native W2 physical
orientation; this source correction still requires fresh independent review
and both-host GPU execution before acquisition or promotion.

The native scalar plugin launch is intentionally fail-closed until Task 5
binds the native package to the activation context, lease lifetime and
completion fences. This is an explicit Task 5 precondition; no scalar
execution is claimed. Both-host CUDA configure/build, native projection/FFN
exactness (including scalar-versus-prefill byte comparisons, scale and fault
cases), generated `sm_121a` inspection, and the old MXFP4 CUDA golden suite
remain required before promotion. The controller has no CUDA toolchain or
device, so these gates are recorded as unrun rather than passed.

## Round-2 scoped correction

The round-1 review's W2 blocker is resolved in source and fixtures. The
version-2 layout is now a normalized three-projection map. W1/W3 expose the
native logical packed view `[2304,5120]` and block-scale view `[2304,320]`;
W2 exposes `[5120,1152]` and `[5120,144]`, with contiguous strides and the
same 6,635,528-byte projection span. The compiler selects the projection's
own view and preserves the source W2 bytes and scale permutation; it does not
transpose or reinterpret a canonical W1 template. The producer emits this
schema and its normalized digest is `297ec0ff95e41a73bf4a86c761747f52881e716587a6c320753e353fffd2510`.
The loader rejects legacy hash version 1 and any canonicalized W2 shape.

The runtime plugin now applies the same W2 descriptor geometry and requires
the authenticated per-token workspace identity of exactly 11,149,568; the
node extent is capacity-scaled by the round-4 correction below. The focused
CUDA fixture rejects a non-exact workspace extent. The native projection test also records distinct positive global
and input scales, repeated-launch byte equality, and non-finite input/global
scale poisoning. These CUDA tests remain unrun here because the controller
has neither `nvcc` nor a GPU. Scalar activation/fence ownership, scalar versus
prefill byte equality, cancellation lifecycle, both-host execution, and old
MXFP4 goldens remain Task-5 or later gates; no GPU result is claimed.

Round-2 CPU/static evidence: NVFP4 package/source/rank suites **34 passed,
1 skipped, 111 subtests passed**; `nvfp4_plugin.cpp` host compile with
`-Wall -Wextra -Wpedantic -Werror` passed; producer layout parsed and matched
the normalized loader digest; `git diff --check` passed. No model acquisition
or service startup was performed.

## Round-3 scoped correction

The runtime-node admission blocker from the round-2 review is addressed in
`nvfp4_plugin.cpp`. `validate_node` now requires a live activation instance,
an authenticated layer in the 40-layer domain, exact workspace alignment and
bytes, zero mutable-state and resident-operand counts and pointers, and all
three input plus one output descriptors to be rank-2 contiguous matrices with
zero tail dimensions, exact BF16/INT32/FP32/BF16 dtypes, checked byte extents,
and matching token capacity. The token capacity is derived only after the
first descriptor is structurally valid and is bounded by the immutable
`workspace_max_tokens` copied during `create`; an empty or oversized request
is rejected before the native callback can proceed.

The focused CUDA FFN fixture now exercises the authenticated capacity boundary
(capacity two is accepted and a fully reshaped capacity-three request is
rejected), zero capacity, route dtype/byte/stride mutations, rank and tail
dimension mutations, mutable/resident state counts, invalid layer, exact
workspace bytes, and the valid descriptor's deliberate `launch_failure` until
Task 5 supplies activation, route binding, lease and completion-fence ownership.

Round-3 CPU/static evidence: `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror
-fsyntax-only -Iruntime/include
-Iruntime/backends/deepseek_v41_ffn/include runtime/backends/deepseek_v41_ffn/src/nvfp4_plugin.cpp`
passed; `git diff --check` passed. CUDA configure/build, CTest, both-host
execution, scalar/prefill equality, cancellation lifecycle, model acquisition,
and service startup remain unrun and explicitly carried to Task 5 or later.

## Round-4 scoped correction

The round-3 review's workspace contract finding is addressed.  The package
field `workspace_bytes_per_token` remains the authenticated immutable unit,
while a resident node's ABI `workspace_bytes` is now required to equal
`capacity * 11,149,568` exactly.  The multiplication is checked before it is
performed; package admission rejects a maximum capacity whose total would
overflow `size_t`, and node admission rejects under-sized, over-sized, and
over-capacity requests.  It mirrors the existing V4.1 supported node
capacities `{1, 2, 16}` rather than admitting arbitrary per-node shapes.
`create` copies the authenticated maximum into the private instance, so
mutating the borrowed package descriptor after creation cannot change the node
capacity boundary.

The focused CUDA fixture now admits capacity one with one workspace unit and
capacity two with two units, rejects a two-token floor-sized request, rejects
an unsupported capacity-three or overflowing package capacity, checks the
capacity-three and over-sized workspace negatives, and uses the corrected
two-unit workspace in the valid launch request.  The callback remains a
deliberate `launch_failure` until
Task 5 binds activation, route leases, and completion fences; no MXFP4
fallback is introduced.

Round-4 CPU/static evidence: the focused NVFP4 package/source/rank suites
passed **43 tests, 1 skipped, and 111 subtests**; the plugin passed
`g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -fsyntax-only` and
`git diff --check`. CUDA configure/build, the capacity fixture, both-host
execution, scalar/prefill equality, acquisition, and service startup remain
unrun because this controller has no CUDA toolchain or device.

## Round-5 scoped correction

The native routed node now validates and publishes an FP32 partial with exact
`[tokens, 5120]`, contiguous `[5120, 1]` layout and four-byte elements. This
matches the rank Plan's `activation.layer.*.routed` buffer and the existing
`ffn_finish` seam: both EP owners are FP32-all-reduced first, then the shared
Expert/residual branch is rounded to BF16. BF16 remains the internal NVFP4
projection and pair output representation in the prefill path; its
`mirage_v41_prefill_ffn_partial` API already returns the same FP32 `y` partial,
so no MXFP4 or prefill arithmetic was widened.

The CUDA descriptor fixture now uses the FP32 partial and explicitly rejects
BF16 output and an undersized byte extent. A new CUDA-independent
`mirage_deepseek_v41_nvfp4_descriptor_contract_test` constructs the complete
native package/node contract, accepts the exact FP32 output, and rejects both
BF16 reinterpretation and BF16-sized storage. The Python package test also
links every native routed node's output to its `ffn_finish` FP32 partial
buffer, including the exact shape, strides, bytes and FP32 accumulation
identity.

Round-5 CPU/static evidence: the new descriptor contract test passed; the
native plugin passed `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror`; the
focused package/source/rank suites passed **43 tests, 1 skipped, and 111
subtests**; and `git diff --check` passed. CUDA configure/build, native
scalar activation/fences, scalar/prefill byte equality, both-host execution,
model acquisition and service startup remain unrun because this controller
has no CUDA toolchain or device; they are Task 5 or later gates.
