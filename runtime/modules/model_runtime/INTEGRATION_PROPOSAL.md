# Generic ModelRuntime candidate: v1 batch-routing evidence

Status: lifecycle module and native CUDA `ExecutionPlatform` are wired into the
shared Runtime CMake as bounded candidates. Native v1 Model Package activation
now admits real Resident-only packages; routed catalog integration, official
complete-layer activation and native model kernels remain open. Main owns promotion into an installed
Runtime interface.

## Proven module shape

```text
ModelRuntime::activate(prevalidated model, plugins, platform, Expert stores)
ModelRuntime::open_session() -> move-only ModelSession
ModelSession::run(tokens) / reset() / cancel()
snapshot() / shutdown()
```

`activate_model_package(manifest, registry, platform)` is the internal native
activation boundary. It verifies the v1 root, Plan, Resident index, local Binding
and payload using retained file descriptors; source checkpoint/config parsing
is absent. The Plan projector preserves physical view offsets and element
strides rather than inferring operand order from file order. Routed packages
currently fail closed instead of being converted to synthetic legacy manifests.

The real-package fixture exercises state retention/reset and destruction of
Runtime/Registry before the last Session. Negative cases cover stale inode or
content, symlinks, FIFO paths, malformed metadata, allocation/alignment budget,
first Resident allocation failure, later session failure and post-allocation
payload verification failure. Its test Plugin uses host-backed int32 arithmetic;
this is activation/lifecycle evidence, not official CUDA numerical acceptance.
The preflight covers known Resident/session/workspace allocation sizes including
alignment slack; it is not the full unique-owner native/UMA overhead ledger.

Activation resolves the ordered Plan, Resident pointers, immutable Expert-pool
contracts, routed-node validation, and every bounded session resource before it
publishes a Runtime. Router nodes use `ResidentKernelPluginV1`. Routed nodes use
one `RoutedExpertLaunchV1` preserving row-major `[tokens, top_k]` order.

For each routed node, `run()` performs one transaction:

1. wait for the Router completion event;
2. read every host-mapped route ID exactly once into preallocated snapshot
   storage;
3. reject out-of-domain IDs and duplicates within one token's Top-K;
4. derive stable-unique acquire demand from that same snapshot (repetition
   across tokens remains valid);
5. acquire and verify one complete generation-bearing Lease Set;
6. materialize route-order direct-Block bindings from the snapshot and Lease
   Set;
7. launch once, wait for its event, then release all Leases.

Any launch, completion, I/O, no-victim, stale-generation, cancellation, or
shutdown failure quiesces the stream, releases every Lease, leaves position
unchanged, and poisons the session until reset.

## Acceptance evidence

| Acceptance item | Isolated evidence | State |
|---|---|---|
| Ordered two-layer Plan | fixed Resident/Router/routed/Resident launch trace | pass |
| Formal routed-node inputs | hidden, route IDs, and route weights reach one batch Plugin launch | pass |
| Stable-unique Demand | two-token routes `[1,2,2,1]` acquire only `[1,2]` | pass |
| Route-order bindings | cross-token repetition is retained in four direct-Block bindings | pass |
| Invalid Top-K | same-token duplicate and out-of-domain route fail before acquire | pass |
| Buffer views | shape and complete element strides reach Plugins and public views | pass |
| Package identity | adapter derives Kernel/SM/quantization only from `PackageRuntime::contract()` | pass |
| Multiple opaque pools | explicit `expert_pool` dispatches independent stores, including identical contracts | pass |
| Routed buffer ABI | int32 IDs, fp32 weights, dense strides, and payload bytes fail closed | pass |
| Cold/warm lifecycle | four cold faults, then four hits, zero retained Leases | pass |
| Bounded online resources | arenas, route snapshots/bindings, pointer arrays, streams/events are activation-time allocations | pass |
| Failure closure | no victim, I/O, stale generation, Plugin/event failure, invalid route, cancel | pass |
| Session publication | shutdown and open share a publication mutex; an initializing session cannot publish after shutdown linearizes | pass |
| Shutdown precedence | an active run reports shutdown (not cancellation), increments one failed step, and does not increment cancellation metrics | pass |
| Plugin status mapping | Resident invalid/incompatible and unknown statuses reject the Plugin contract; launch failure remains an execution failure | pass |
| Package adapter link | a separate executable extracts and invokes the real adapter object against an ABI-real PackageRuntime stub, including every RuntimeError translation | pass |
| Resource stability | 1,000 session cycles, 1,000 allocation-free resets, and 1,000 failure/reset cycles; allocation count, bytes, streams, events, and Leases remain constant | pass |
| Shared Runtime composition | reuses the real `mirage_kernel_registry` and links the real `mirage_package_runtime`; no duplicate shared source target | pass |
| Native CUDA platform | direct cudart adapter, post-context mapped-host/device allocation, stream/event lifecycle, and retirement on GB10 | pass |
| Native CUDA model execution | requires native Resident/Router/Expert Plugin integration | not claimed |

`PlanSpec` has no free-standing `max_step_tokens`. Routed token capacity is the
strict minimum of the compiled row-major route-buffer leading extent, the
Expert package workspace token contract, and remaining position capacity. This
keeps capacity in Build artifacts and activation contracts rather than a model
constant in generic Runtime.

## PackageRuntime adapter

`PackageRuntimeExpertStore` takes only an owned `PackageRuntime` plus session
capacity. It copies the already-validated immutable contract from
`PackageRuntime::contract()`; no caller can restate Kernel or quantization
identity. Activation delegates each routed descriptor to
`PackageRuntime::validate_routed_node()`. A session slot owns one
`ExpertLeaseSet`, exposes its immutable `LeasedExpert` records, and delegates
the final batch to `ExpertLeaseSet::launch_routed()`.

The one remaining lifecycle limitation is cancellation while blocked inside
`PackageRuntime::acquire()`: public v1 is not interruptible. The adapter checks
cancellation immediately before and after acquire and releases a late result,
but cannot interrupt in-flight I/O.

`open_session()` reserves a private slot, performs initialization, then
publishes the session while holding the same mutex used by `shutdown()`. The
final publication check is the open linearization point; the shutdown flag
exchange under that mutex is the shutdown linearization point. Whichever point
wins defines the observable result. Shutdown also takes precedence over its
implementation-level cancellation signal for active-run errors and metrics.

## Ownership and online purity

```text
ModelRuntime State
  owns ActivatedModel + Resident lifetime token
  owns ExecutionPlatform and Expert-store adapters
  owns every preallocated SessionSlot

ModelSession
  leases exactly one SessionSlot
  never independently owns CUDA resources

SessionSlot
  owns arenas/workspace/stream/event/fixed pointer arrays
  owns fixed route snapshot, stable-unique Demand, route-binding, and
  domain-relative lookup arrays
  temporarily owns one Lease context per Expert store

PackageRuntime adapter
  owns PackageRuntime and one preallocated ExpertLeaseSet per session slot
```

No online candidate source parses config/safetensors, opens source weights,
uses Python/PyTorch/vLLM, repacks, performs JIT, selects kernels by model/dtype,
or allocates in `run()`. Native activation parses only compiled v1 Model
Package/Binding/Activation artifacts, projects them into `ActivatedModel` and
retains the Resident allocation until the final Session releases it.
The int32 route-ID and fp32 route-weight checks are fixed v1 interchange
validation, not dtype-based Kernel dispatch.

The earlier eight-test GB10 snapshot passed in Release and ASan/UBSan; it does
not cover the new package loader. The new standalone snapshot passes all four
CTests in both configurations, including nine actual-package subprocess cases.
Direct-I/O tests require a container that permits
`io_uring_setup` (for Docker, an explicitly unconfined seccomp profile); the
default profile's `EPERM` is an invalid test environment, not a skipped pass.

## Standalone verification

```bash
set -eu
build_dir="$(mktemp -d /tmp/mirage-model-runtime-build.XXXXXX)"
# Requires the existing nlohmann_json 3.12 CMake package and Python 3 for fixtures.
# For an offline install, also pass -DCMAKE_PREFIX_PATH="$JSON_INSTALL_PREFIX".
cmake -S runtime/modules/model_runtime -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --parallel
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error
```

The isolated target is C++20-only and intentionally configures without CUDA.
Its synthetic platform is test evidence, not an online CPU fallback. Python
only builds test Packages/Bindings; the native activation executable does not
link or invoke Python.
