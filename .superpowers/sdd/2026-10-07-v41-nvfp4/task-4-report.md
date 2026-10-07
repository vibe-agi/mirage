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
- The serving binding accepts `MIRAGE_V41_EXPERT_BACKEND=mxfp4|nvfp4` and
  passes the selected backend through the host workspace model and CUDA
  create call.

## Verification

- `PYTHONPATH=src python3 -m pytest -q tests/test_deepseek_v41_nvfp4_package.py`:
  6 passed.
- `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=src
  python3 -m pytest -q tests/test_deepseek_v41_nvfp4_source.py`: 16 passed,
  12 subtests passed. The first run through the environment proxy produced a
  local HTTP 403; the required NO_PROXY rerun passed.
- Host prefill planner compiled with `g++ -std=c++20 -Wall -Wextra -Wpedantic
  -Werror` and passed `mirage_deepseek_v41_prefill_plan_test`, including the
  NVFP4 scratch/staging assertions and the existing 1M planner checks.
- `nvfp4_plugin.cpp` passed the same host compiler warning gate.
- `git diff --check` passed.
- CUDA configure/build and real GPU FFN tests were not run on the control
  host: it has no `nvcc`/CUDA toolchain. No service or model acquisition was
  started.

## Remaining gates

The native scalar plugin launch is intentionally fail-closed until Task 5
binds the native package to the activation context, lease lifetime and
completion fences. Both-host CUDA compile, native projection/FFN exactness,
and the old MXFP4 CUDA golden suite remain required before promotion.
