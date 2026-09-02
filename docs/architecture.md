# Architecture

## Decision order

Mirage follows this order strictly:

1. prove or reject cross-precision execution-path prediction;
2. build a single-node materializer;
3. add cache and progressive materialization;
4. add dual-node Expert Ownership.

The C++20 + CUDA Runtime is deliberately postponed until the V0 curve shows
that the capacity trade is viable.

## V0 deep module

The external seams are two functions:

```python
fit_correspondence(calibration_proxy, calibration_target, config) -> ExecutionMap
simulate(proxy_events, target_events, layout, config, execution_map) -> ExperimentReport
```

Callers do not need to know how events are joined, conditional correspondence
is counted, evidence is aggregated, candidate units are ranked, budgets are
enforced, or metrics are reduced. File parsing and report serialization are
adapters outside these seams.

The simulator is authoritative only about capacity and coverage under its
declared policy. It does not claim that Proxy scores are calibrated Target
probabilities. `rank` evidence is intentionally conservative and reproducible.
The first learned predictor is also deliberately simple: it estimates
`P(Target Expert | observed Proxy Expert, layer)` by conditional coactivation
counts on a calibration split, then combines those probabilities with Proxy
rank or softmax evidence.

This is a measurable baseline, not the final predictor. It omits interactions
between multiple Proxy Experts, token history, hidden-state features, and
deadline timing. Those features should be added only when held-out results show
which failure mode matters.

Calibration and evaluation traces must be disjoint by request. Mirage does not
silently use identity prediction for an unseen Proxy Expert: missing mapping
coverage must reduce `candidate_ceiling_recall`. Otherwise a learned predictor
could appear successful because the evaluator repaired it.

When `fit-map` receives a manifest, the Execution Map carries Proxy and Target
IDs/hashes. Simulation rejects a mismatch whenever both the map and layout
declare a value.

The initial planner selects a score-density-ranked prefix. This deliberately
keeps selected sets nested as memory grows, so recall cannot fall at a larger
budget. A later solver may improve packing, but must preserve that observable
monotonicity.

## Why multiple scopes are mandatory

For a long prefill, the union of routed Experts across every token can approach
the full model even when each token activates only a few Experts. A single
request-level curve therefore mixes two questions:

- can the whole request working set reside at once?
- can weights be materialized before their execution deadline?

V0 reports:

- `request`: request-wide union;
- `layer`: request/layer union;
- `window:N`: all layer Experts needed by an N-token prediction window.

If request coverage fails but layer/window coverage succeeds, the result points
to progressive materialization rather than a failed predictor.

## Invariants

- Target selected routes are ground truth.
- Proxy and Target events join exactly by request, token, and layer.
- Missing or duplicate events fail closed.
- Every referenced Expert has a resident-byte entry.
- Curves never hide candidates omitted by the Proxy: candidate-ceiling recall
  is reported separately from budgeted recall.
- Learned-map evaluation never falls back to identity Expert IDs.
- Evaluation request IDs must not overlap the map's calibration request IDs.
- An Execution Map can only connect Experts in corresponding layer IDs in V0.
- Increasing a budget must not reduce path recall.
- V0 reports do not mutate traces or layout data.

## Planned seams

Do not introduce these until two real adapters exist:

- block-store adapter: buffered I/O, mmap, io_uring, then optional cuFile;
- executor adapter: in-memory correctness executor, then CUDA target executor;
- transport adapter: local test transport, then NCCL/RDMA.

The predictor seam now has two implementations: identity/rank and offline
conditional correspondence. A richer model must preserve the same simulator
contract so it can be compared on exactly the same held-out traces.
