# Next bottleneck slice: native GPU-resident Decode

2026-09-12. Continue the existing architecture and performance-first control,
not a new online vLLM/Python engine. Current retained complete-model Graph
candidate is48.6499tok/s median; fresh normal Graph vLLM53.0947 remains the
target. No parity claim yet. [Next bounded execution plan](qwen3-native-parity-tail.md).

## Evidence, not an assumed graph speedup

Same vLLM process configuration, changing only the requested CUDA Graph mode:

| Mode | Decode tok/s | Decode ms/token | TTFT seconds |
|---|---:|---:|---:|
| default FULL_AND_PIECEWISE |53.3618|18.7400|0.185868|
| NONE; VLLM_COMPILE/Inductor/fusions retained |46.7816|21.3759|0.183438|

Both generated exactly the same256 IDs for the fixed1024-ID prompt. This is
one process pair, not statistical qualification. The2.636ms/token mode effect
is reference-side evidence about the execution path; it is **not a measured
Mirage graph gain**. Dynamic derived compilation/capture settings and kernels
must be checked before attributing every microsecond solely to launch overhead.
[Reproducible checks](../../reports/qwen3-fully-resident-control/reference-graph-1/comparison.json).

The pre-Graph Mirage trace had868 kernels and2.888ms not covered by GPU activities.
Deferring Expert Lease completion reduced fences but improved only0.612% in
three pairs, so that production candidate was withdrawn. Do not keep pursuing
fence-count tuning. Dense/Expert kernel differences also remain; graphs are
the next bounded hypothesis, not permission to ignore those differences.

## Fixed scope and ownership

Main owns public v1 headers, ModelRuntime/PackageRuntime, shared CMake and final
integration. No parallel GPU jobs. Preserve all existing packages, binaries,
reference settings and failed experiments. No commit/push or730GB rebuild.

- Keep Adapter -> CUDA-ready Package -> Generic ModelRuntime -> v1 Plugin ->
  native CUDA seam. Do not replace the Plan with a Qwen-specific second engine
  or disguise the entire Target as one fake Resident operation.
- First optimize **single-token Decode with a fully resident admitted pool**.
  Partial caches keep the existing exact demand/Fault path. Do not silently
  claim this solves753B capacity or N-node execution.
- Frozen real Router remains authoritative. No predicted/dropped Experts,
  precision/provider changes, changed reduction order or weaker numerical gate.
- Weights remain in the current Block layout. Prepare descriptor tables and
  graph-owned resources at activation. No online repack/checkpoint/Python/Torch/
  vLLM/JIT, and no launch-time CUDA allocations.

## Ordered executable slices and acceptance

1. **Freeze the minimum resident-window contract.** Use the real admitted
   PackageRuntime/Lease ownership. Determine how a bounded complete resident
   window can expose immutable device Block bindings to a capable Plugin.
   Reject missing/nonready pages, stale generation, unsupported Plugin and
   insufficient budget. Retain default CPU demand validation unchanged.
   Do not build a general scheduler, distributed graph or elastic cache API.

2. **One real layer, GPU-authoritative route selection.** The Plugin consumes
   real device Top-K IDs and selects pre-admitted Block/TMA descriptors. No
   per-layer CPU route readback. Compare IDs, all8 intermediate route outputs
   and reduced output to the same frozen numeric reference/current accepted
   baseline. Test invalid IDs/duplicate routes/generation errors fail closed;
   queued work never outlives the resident-window Lease. Pure C++/Driver path,
   bounded workspace and CUDA memcheck before widening.

3. **Native graph preparation, then replay.** Only after slice2 works, capture
   or construct the eligible Decode sequence at activation, with stable
   pointers and an explicit policy for position/KV metadata. Keep per-step
   position changes correct without hidden recompile/repack/allocation. Check
   all actual node/Plugin capture limitations before modifying shared headers.
   A graph error must poison the session and quiesce before releasing ownership.

4. **Complete unchanged Package/ModelRuntime control.** All48 layers,1024-token
   Prefill followed by256 Decode and reset; then15x65+49 Prefill. Compare real
   routes and intermediate state, not just final text. Maintain no timed weight
   read/Fault and correct KV positions. Release/SAN, native oracle/memcheck,
   no-runtime-allocation and resource retirement gates remain.

5. **Three fresh interleaved native/normal-vLLM process pairs.** Graph-enabled
   vLLM is never handicapped. Separate startup, TTFT and decode. Only measured
   normal-baseline parity closes the performance target; one microbenchmark or
   comparison against graph-disabled vLLM cannot. Keep full numeric/UMA status
   explicit and profile the remaining absolute gap if the target is not met.

## Current evidence (2026-09-12 continuation)

- Slices1–2 implemented/reviewed: real PackageRuntime-owned ResidentExpertWindow,
  immutable complete-domain bindings and private Lease; invalid status is sticky,
  not a CUDA trap. Real128-Expert layer0/8-route Oracle, changed high IDs120–127,
  six invalid cases, same-context recovery and CUDA memcheck pass. No online
  checkpoint/repack/allocations or source-model branches in ModelRuntime.
- Generic GPU-route Store is integrated through the existing ExpertStore port.
  Complete48-layer1024/256/reset and15x65+49/256/reset pass generated-ID checks,
  zero timed weight reads and zero CPU decode acquires. This is functional
  evidence, **not full intermediate/Router qualification**.
- GPU routing alone is not a promoted speedup: three same-binary/Activation
  pairs44.9908→44.0789tok/s, -2.027%. Keep default device_routes=off.
  [Checks](../../reports/qwen3-fully-resident-control/device-route-pairs-1/comparison.json).
- Slice3 implemented: opt-in ModelSession.prepare_device_graph(), independent
  read-only U64 position cursor, same Plan order and prepared Windows. Only T1
  replays; Prefill executes the normal Plan. Reset updates state without
  recapture; Graph retires before its cursor/Plugins/Window dependencies.
- Host Release and ASan/UBSan8/8 pass, including positive Graph replay across
  Prefill, position/reset, failure, cancellation and final-Session ownership.
  Independent SDK-boundary fault injection found one captured-Graph retirement
  bug (observed RED), fixed and retested GREEN. Neither host tests nor SDK mocks
  are counted as device numerical evidence.
- Device position changes are only QK/GQA metadata; original QK arithmetic
  cubin and FA2 provider/splits/math are unchanged. GQA four positions4096/4096
  BF16 and complete KV append match; batch/tail checks pass. QK host/device
  cursor at17/8191 is byte-identical, memcheck passes.
- Global-map Graph single-process complete/reset samples:48.582tok/s full
  Prefill,48.754 tail. An optional affine-rank3 B/SFB candidate, which proves
  actual complete-domain physical stride before activation, also passed the
  same bounded GPU Oracle and full/reset generation. Approx49tok/s single
  sample is **not a qualified incremental gain or vLLM parity**.
- Slice5 timing completed: fresh three interleaved groups44.8183→48.6499tok/s;
  normal-vLLM53.0947tok/s, Graph/Inductor/fusions retained. Native gains8.549%
  and reaches91.628% of reference; **parity target remains open**.
  [Full report](../../reports/qwen3-fully-resident-control/native-graph.md).
- Current15-step Graph profile (positions1024–1038) is captured; W13/W2 and
  QKV remain large GPU work. Exact normal-M1 TMA recipes and launch geometry
  match; a C1024 activation-overread hypothesis was checked and rejected.
  Next bounded work must isolate actual kernel/memory or fusion differences,
  keeping this faster control and the same numerical gates. Do not return to
  CPU fence/SHA/network/cache-policy tuning. Full numerical/Router comparison
  and physical UMA accounting remain open.

No unrelated tuning queue, new ABI version,730GB rebuild, commit or push.
