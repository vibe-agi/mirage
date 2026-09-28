# Mirage Expert Virtual Memory

Mirage makes a Target MoE model executable when its routed Experts exceed
physical memory. The Target remains authoritative; optional prediction may
reduce latency but never determines correctness.

## Version policy

Mirage has not had a public release. Its current Execution Package, Local Binding,
Activation Manifest, Runtime ABI, Kernel Plugin ABI, and evidence schemas therefore
remain v1. Build-directory suffixes, timestamps, and A/B experiment labels are not
public versions. Until the first release, compatible development corrections are
folded into v1 instead of incrementing a public schema.

Reserve `v1` for those public contracts. Name temporary iterations with
`exp-YYYYMMDD-<slug>`, `build-<tree-hash>`, or an explicit A/B strategy label;
never use `v2`, `v3`, and so on merely to distinguish an unpublished experiment.
External paper, model, and dependency versions retain their upstream names.

## Language

**Target**:
The authoritative MoE model whose outputs Mirage executes exactly.
_Avoid_: Full model, real model

**Target Router**:
The Target-owned routing function that selects the Routed Experts for a hidden state.
_Avoid_: Predictor, proxy router

**Resident Core**:
The Target parameters required to advance hidden states between Routed Expert calls and therefore kept resident for an execution.
_Avoid_: Router-only model, dense shell

**Expert Key**:
The logical identity of one Routed Expert, formed by its layer and Expert ID.
_Avoid_: Expert index

**Expert Block**:
The complete independently materializable Target parameter set for one Expert Key. A
Source Expert Block may still use checkpoint layout; an Execution Expert Block is
already in the exact layout consumed by its CUDA kernel.
_Avoid_: Expert page, weight blob

**Block Store**:
The durable collection of Expert Blocks that need not be resident. The store's
package contract, rather than this name, determines whether its blocks are source
layout or directly executable.
_Avoid_: Checkpoint, swap file

**Source Owner Pack**:
An owner-specific, aligned and integrity-checked rearrangement of checkpoint tensor
bytes. It improves physical I/O locality but does not claim CUDA executability.
_Avoid_: CUDA pack, compiled model

**Execution Package**:
An immutable, model/revision/owner/hardware/kernel-bound Offline Build product for
one executable role, such as routed Experts or a Resident component. A routed-
Expert package contains kernel-native Execution Expert Blocks, ownership/range,
Kernel Plugin and quantization contracts, plus integrity metadata. Runtime
Activation selects a compatible package set. A valid package needs no per-fault
tensor restacking, repacking, or model reconstruction.
_Avoid_: CUDA Build, optimized checkpoint

**Package Identity**:
The portable content identity of an Execution Package and every file/block it owns,
independent of paths, inodes, mounts, and machines.
_Avoid_: File identity, inode identity

**Local Binding**:
A machine-local activation record that binds Package Identity to verified open
filesystem objects for one Runtime lifetime. It may record device and inode as
evidence, but they are never the package's portable identity.
_Avoid_: Package identity, fixed path

**Activation Manifest**:
A machine-local declaration that selects compatible Package Identities and Local
Bindings for one Runtime Activation and supplies finite execution budgets. It is
not part of any portable Package Identity.
_Avoid_: Execution Package, deployment identity

**Runtime Activation**:
The fail-closed transition from an Activation Manifest to a locally executable
Target whose packages, bindings, Kernel Plugins, and bounded resources have all
been accepted before inference begins.
_Avoid_: Model load, lazy setup

**Model Adapter**:
An Offline Compiler extension that recognizes one architecture/serialization
family and emits generic package descriptors for its graph, Router, Expert and
Resident operands, quantization, and kernel requirements. Multiple checkpoints,
revisions, and compatible sizes share one Adapter when their detected contracts
match; a new family or incompatible tensor semantics requires another Adapter.
_Avoid_: Model engine, Runtime fork

**Kernel Plugin**:
A versioned implementation selected by an immutable kernel ID that validates a
Package Kernel Descriptor and launches Router or Expert computation through the
generic Runtime interface.
_Avoid_: Model backend, hardcoded Runtime path

**Package Kernel Descriptor**:
The model-independent declaration of operand views, dtypes, shapes, slot/workspace
bytes, target architecture, quantization ID, and kernel ID contained in a package.
_Avoid_: Model config, kernel arguments

**Expert Arena**:
The bounded execution memory holding currently resident Expert Blocks.
_Avoid_: GPU cache, weight buffer

**Expert Page Table**:
The authoritative mapping from every Expert Key to its owner and current Expert Arena state.
_Avoid_: Expert map, cache dictionary

**Expert Fault**:
The correctness-preserving condition in which the Target Router selects an Expert Block that is not ready in the Expert Arena.
_Avoid_: Cache miss, prediction failure

**Demand Set**:
The deduplicated Expert Keys selected by the Target Router that must all be
executable before one Target step may advance.
_Avoid_: Batch, predicted set

**Materialization**:
The transition that makes an Expert Block executable in an Expert Arena slot.
_Avoid_: Model loading, paging in

**Expert Lease Set**:
A scoped claim on every ready Expert Block in a Demand Set. Its lifetime prevents
the claimed Arena slots from being reused until the Target step releases them.
_Avoid_: Loaded experts, cache handles

**Exact Mode**:
Execution driven only by the Target Router, resolving Expert Faults synchronously when necessary.
_Avoid_: Baseline mode, no-predictor mode

**Predictive Prefetcher**:
An optional mechanism that requests probable future Expert Blocks before the Target Router demands them.
_Avoid_: Proxy executor, routing authority

**Expert Owner**:
The node responsible for materializing and executing an Expert Block.
_Avoid_: Shard holder
