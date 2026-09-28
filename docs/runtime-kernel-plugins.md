# Generic Runtime, Model Adapters, and Kernel Plugins

Mirage is a model-independent Expert Virtual Memory Runtime. The Runtime sees only:

```text
Execution Package
  ├── Package Identity / Local Binding
  ├── Expert Key → owner/file/range
  ├── Arena and workspace sizes
  ├── Package Kernel Descriptors
  └── immutable Router/Expert kernel IDs
                │
                ▼
Kernel Registry resolves validated Plugins
                │
                ▼
acquire → Expert Fault/Hit → launch → release
```

It does not know model-family tensor names, hidden dimensions, number of Experts,
Top-K policy, activation function, or quantization layout.

Execution Package schema v1 carries `kernel_id`, `kernel_plugin_abi`, and
`quantization_id` separately. Runtime never derives one from another and validates
the complete operand-view descriptor once during Runtime Activation.

Every Expert tensor view explicitly carries logical `shape` and
`element_strides` in elements. This lets a row-major weight and a DeepGEMM
MN-major packed scale use the same generic descriptor; a Plugin must not infer
physical strides from a role, model name, or quantization nickname.

## Offline Compiler seam

`ModelCompilerAdapter` owns the model-specific interpretation of a checkpoint. Its
Expert requests contain a Physical Manifest, source root, selected Expert Keys,
owner, target SM, alignment, and output directory. Its complete-model request
contains a frozen graph plus content identity, storage dtype, target SM, and
compiled session/position limits. An Adapter emits generic Execution Packages
and a complete Model Execution Plan; only the Adapter may translate tensor names
and model topology into those records.

The CLI resolves the Adapter from `config.json`, or accepts an explicit Adapter ID:

```bash
mirage compile-experts --adapter auto ...
mirage compile-router --adapter auto ...
```

Detection must produce exactly one match. Unknown and ambiguous models fail closed.

Adapter 不按 checkpoint、参数规模或仓库逐个复制。兼容范围由架构标识、配置公式、
tensor role/shape/dtype 与量化 metadata 共同决定；同一族的不同尺寸或官方
revision 只要这些契约兼容，就走同一个 Adapter。接入新模型的固定验收顺序是：

1. 只读探测 config 与完整 tensor inventory；
2. 现有 Adapter 必须明确接受或拒绝，禁止模糊 fallback；
3. Adapter 编译一个最小真实 Block，现有 Plugin 验证 descriptor；
4. 与该模型自己的官方实现做字节或数值 oracle；
5. 通过恢复、完整 package 和端到端门后，才扩大兼容声明。

因此确实要逐“模型家族”bring-up 和实测，但不是逐 checkpoint 重写 Runtime。
通用性来自稳定的 package/Runtime seam 与不断复用的 operator Plugin，而不是一个
无法验证的万能 Adapter。

The complete Plan/Resident/root contracts are documented in
[Complete Model Package v1](model-package-format.md). The official 753B Adapter
and a deliberately unrelated synthetic Adapter both pass the same validator.

## Online Kernel seam

The C++ Plugin interfaces contain no model types. The original `KernelPluginV1`
supports legacy per-Expert and Router launches. The formal routed path uses
`RoutedExpertKernelPluginV1`: a Plugin registers immutable Expert kernel IDs,
validates a Package and Plan node, creates one activation-scoped native context,
and receives one complete batched routed-operation launch. That context may own
loaded AOT cubins, immutable launch recipes, and library handles; `launch` may
neither allocate nor JIT. `destroy` runs when the Package activation is torn
down, so mutable process-global backend selection is unnecessary.

`ResidentKernelPluginV1` is the complete-model companion. One Plugin may register
multiple opaque resident Kernel IDs. For each node it validates a generic
`ResidentNodeDescriptorV1` containing operation/Kernel identity, target SM,
workspace bounds, runtime tensor descriptors, mutable-state descriptors, and
physical Resident operand views. `ResidentLaunchV1` supplies only resolved
pointers, session/position, token count, workspace, and CUDA stream.

Runtime owns all buffers, Resident operands, Expert Leases, workspaces, streams,
and completion events. A Plugin may enqueue work but may not retain a borrowed
pointer beyond the completion event observed by Runtime. The Registry deep-copies
plugin IDs and every registered Kernel ID, so destroying the caller's strings
cannot corrupt later lookup.

The concrete C++ `PackageRuntime` retains all package descriptors, preallocates the
Arena/Page Table/workspaces/Demand contexts, and exposes RAII `ExpertLeaseSet`
objects. A Lease dispatches its validated Kernel Plugin and exposes only generic
page/generation, a read-only Page Table view, and read metrics needed for execution
evidence; file IDs, offsets, workspace layout, and `io_uring` stay private.
The Registry owns a copy of every registered descriptor and all of its ID strings;
Activation then copies the validated launch entry point into the immutable package
contract. Neither a Registry awaiting Activation nor an active Runtime dereferences
a borrowed caller descriptor or ID string.
Each Demand entry receives a distinct preallocated workspace when its Plugin
declares one and may launch on a different CUDA stream without workspace aliasing;
zero-workspace Plugins receive `nullptr`. Different `demand_index` values and
different live Lease Sets therefore have non-aliasing workspaces. A single
`demand_index` has one workspace and permits only one in-flight launch at a time;
reusing that index concurrently would alias its workspace. Because CUDA launches
are asynchronous, the caller must retain the Lease until every stream using it has
completed; `release()` deliberately does not impose a device-wide synchronization.

For a routed launch, `ModelRuntime` captures Router IDs once, validates every
token's Top-K row, stable-deduplicates only the acquisition demand, then asks the
explicit domain's `expert_pool` for Leases. Multiple independent pools may have
the same Kernel/SM/quantization contract; the Plan's pool binding, not a global
contract lookup, disambiguates them. `PackageRuntime` constructs route-order
`RoutedExpertBindingV1` records from the actual Leases. Each record carries the
Expert key, page/generation capability, direct pinned Arena block pointer, and
Block size. Cross-token Expert reuse therefore repeats a route record while
retaining one unique Lease; a duplicate within one token row fails closed.

The Demand context owns activation-time page-to-Lease and duplicate-detection
tables, route storage, read receipts, and one bounded workspace. Acquire maps
completed Leases back to the original demand in linear time; routed binding
validation is also linear in route count and performs no launch-time allocation.

`PackageRuntime::acquire(demand, ExpertReadyObserver)` optionally notifies pinned
hits and then complete canonical-page read prefixes before the whole batch has
finished. The old overload retains batch acquisition. The callback borrows its
metadata span only for that call and may enqueue work using the announced weight
addresses; it must not allocate, reenter Runtime, or depend on unannounced pages.
The successful caller still drains its GPU stream before releasing the complete
Lease Set. On failure, submitted I/O drains first, then the observer's noexcept
`quiesce` runs before pin rollback. Already-validated ready pages may remain cached
and retain other callers' pins. Batch ownership is serialized without holding a
Runtime/Arena/ring mutex across the callback. This is C++ Runtime orchestration,
not a change to the v1 Kernel Plugin or Package wire formats.
All referenced pages stay
pinned until the caller has observed the stream completion event and releases
the Lease. Stale generations, a missing route Lease, invalid descriptors, and
Plugin `invalid_launch`/`incompatible_descriptor` statuses are contract failures;
a Plugin `launch_failure` is reported separately as a kernel launch failure.

Plugin node validation is an activation operation, not an online callback.
`PackageRuntime` deep-copies the complete accepted node/domain descriptor into
an immutable validation receipt, deduplicates identical receipts, and seals the
validation set on the first acquire. Every launch must exactly match one receipt;
the Plugin validator is never re-entered after online use begins. This keeps JIT,
allocation, descriptor mutation, and a non-thread-safe validator out of launch.

Linux production activation uses the native `io_uring` path with registered
files and buffers. A container must expose the required syscalls (for example,
with a tested seccomp profile or an explicitly privileged laboratory container);
an environment that blocks the ring fails closed rather than falling back to a
different online I/O or CPU execution path.

The default CMake build compiles only the generic Runtime and registry. Model-family
experiments require `MIRAGE_BUILD_MODEL_EXPERIMENTS=ON` and live below
`runtime/experiments/`. The current `glm5_next` directory is evidence for the first
Adapter; its constants are forbidden from moving into Runtime core.

## Dispatch and dtype detection

Model Adapters must declare four independent facts:

- checkpoint storage dtype;
- compute dtype;
- accumulation dtype;
- Router scoring/output dtype.

For the current GLM acceptance checkpoint, the detected contract is BF16 Router
storage with FP32 compute and accumulation. A model that stores or executes its
Router differently receives another kernel ID or another Adapter; Mirage never
silently converts it to the GLM contract.

The v1 tests register matching synthetic resident/Router/Expert entries and two
different Expert IDs for FP8 and BF16. Lookup selects different function
descriptors solely from those IDs. Generic registry and future ModelRuntime files
contain no GLM, DeepSeek, hidden-width, layer-count, Expert-count, or precision
dispatch constants.
