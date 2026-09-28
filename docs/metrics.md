# Metrics and decision rules

Mirage reports each memory budget at three scopes. A **group** means one request
for `request`, one request/layer pair for `layer`, or one request/token-window
pair for `window:N`. A **unit** is a unique `(layer_id, expert_id)` inside that
group.

## Coverage metrics

- `path_recall`: micro-average `covered_units / actual_units`. It answers what
  fraction of Target Expert units were resident.
- `path_miss_rate`: `1 - path_recall`.
- `full_path_coverage`: fraction of groups for which every actual Target Expert
  was selected. This is the empirical form of
  `P(W_actual ⊆ W_selected)` and is the primary correctness-performance metric.
- `candidate_ceiling_recall`: micro-average recall if the budget were unlimited
  but the predictor and map were unchanged.
- `candidate_ceiling_full_path_coverage`: fraction of groups completely covered
  by the unbudgeted candidate set. If this is poor, adding memory cannot repair
  the predictor.
- `selected_precision`: fraction of selected units that the Target actually
  used. False positives cost memory and I/O but not model correctness, so this
  is subordinate to full-path coverage.

Micro recall can look excellent while every request still misses one Expert.
Do not use `path_recall` alone as a GO criterion.

## Capacity metrics

- `mean_selected_bytes` and `max_selected_bytes`: memory used after budgeted
  selection.
- `mean_predicted_bytes`: size of the complete predictor candidate set before
  enforcing the budget.
- `false_positive_units` / `false_negative_units`: aggregate selected-set errors
  at the declared scope.

## Reading the curve

1. Check `candidate_ceiling_full_path_coverage`. A low ceiling means improve
   trace features, correspondence, or candidate generation.
2. If the ceiling is high but `full_path_coverage` is low, increase the budget
   or improve selection/calibration.
3. Compare `request`, `layer`, and `window:N`. Request failure with strong
   layer/window results supports progressive, deadline-aware materialization.
4. Compare learned correspondence with the identity baseline at the same
   budget. More candidates are not an improvement unless held-out coverage
   rises enough to justify their bytes.

Only held-out requests count. Results from the mapping calibration requests are
training diagnostics, not evidence for a GO decision.

Before fitting, run `mirage compare-routes` on paired traces. Its
`exact_top_k_rate` and `top_k_recall` should be inspected by layer and absolute
position bucket. `candidate_ceiling_recall` uses every captured Proxy Top-N
candidate and shows how much a wider candidate list could recover without a
learned model.
