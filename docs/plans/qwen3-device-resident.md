# GPU device residency control for the verified Resident image

2026-09-12. Target: same complete Qwen/control workload reaches the normal
vLLM baseline without weaker math or omitted Experts. Kernel templates, launch
geometry and actual cuBLAS/cuBLASLt bytes match; completion coalescing alone is
only a modest gain. A real622,329,856-byte finalized LM-head view, same Plugin
and inputs, measured about4.39ms pinned versus3.41ms device. Graph submission
barely changed either. CPU-filled managed memory measured about3.74ms.
These are diagnostics, not a complete-model score.

## Minimal existing-seam extension

Main owns the generic activation-only loader Interface, test harness and control
composition. Add optional ResidentImageFactory, analogous to the existing
ExpertStoreFactory. It receives the **already byte-verified** CPU image and
alignment and returns the existing ResidentImage type with its own retained
device storage. It cannot change bytes/shape/Plan, Kernel IDs, or source checks.
Default remains the original mapped image. No model/dtype branch enters Runtime.

The factory declares a finite extra-allocation upper bound, added before the
first platform allocation. Loader retains both the original source/FD owner and
new storage owner; validates returned pointer/span/ownership/alignment before
activating kernels. No source checkpoint, repack, JIT or launch allocation.

The control factory reserves3GiB extra, allocates device storage, synchronously
copies the verified image at activation, and retains a context-owning RAII
allocation. Original mapped CPU image is retained during this first diagnostic
implementation, so duplication is explicit and budgeted—not claimed optimal
for the later753B capacity target. Expert Arena and all kernels are unchanged.

## Acceptance

- Existing real tiny-Package harness tests the activation seam: transformed
  bytes/outputs, owner lifetime, before-allocation budget rejection, null/short/
  unowned/misaligned results and failure cleanup. Test first, then implement.
- Same Package -> complete1024-token Prefill +256 decode/reset, reference IDs,
  zero timed weight reads/Faults, final resources retired; verify uploaded bytes.
- Three interleaved same-binary mapped/device controls if the first complete run
  is correct. Count extra memory and separate startup/copy from inference.
- Kernel-only memory/graph probes never count as full-model parity. Old753B,
  full intermediate/route, full GPU/UMA gates remain open. No commit/push.

Completed: same-binary three-pair Decode39.0218→42.2841tok/s (+8.36%);
subsequent Expert placement and complete65-tail/reset also tested. See
`reports/qwen3-fully-resident-control/device-residency.md` for receipts, memory
duplication, failure checks and the still-open normal-vLLM parity target.
