# V4.1 NVFP4 prefill drift — 2026-10-17

Follow-on to `docs/reports/2026-10-17-v41-nvfp4-borrow-baseline.md`.

## Symptom

Live generation `9b8502a24fbe` / binary tag `5801937e18c3`:

| Workload | Frozen (colsplit2 / restore) | Live |
| --- | ---: | ---: |
| Warm decode 22→128 | 21.7–22.0 tok/s | 21.5–21.6 |
| 16K prefill | 1,234–1,315 tok/s | **488–500** (3 samples) |

Warm decode is fine; prefill is ~2.5× slow. Not a one-off: three uncached ~16K
prompts all landed near 490–500 tok/s.

## Root cause

The operator **intends** the measured-good adaptive schedule, then
`apply_prefill_policy` overrides it from a host file.

In `llc2-5801937e18c3-operator.py` (same pattern on `7f43478`):

```text
manifest['scheduling']['prefill_mode'] = 'adaptive'
manifest['scheduling']['duty_percent'] = 100
manifest['scheduling']['quantum'] = 32768
manifest['scheduling']['contended_quantum'] = 8192
manifest['scheduling']['prefill_overlap'] = True
prefill_policy = apply_prefill_policy(manifest, BASE/'prefill-policy.json')
```

Host file `/home/null/mirage-nvfp4-20261008/prefill-policy.json` currently is:

```json
{"prefill_mode":"fixed","quantum":8192,"duty_percent":50}
```

Live health on the running generation confirms the override won:

| Field | Operator intent | Live health |
| --- | --- | --- |
| `prefill_scheduling` | adaptive | **fixed** |
| `quantum` | 32768 | **8192** |
| `prefill_duty_percent` | 100 | **50** |
| `adaptive_prefill` | present | **null** |
| `prefill_overlap` | true | true (env `MIRAGE_V41_PREFILL_OVERLAP=1`) |

This matches the public diagnostic recommendation in
`docs/reports/2026-10-10-v41-prefill-concurrency-tuning.md`:
`adaptive` + `quantum=32768` + `duty_percent=100` (+ optional
`contended_quantum=8192`). Fixed mode with duty 50% and an 8K quantum is a
known slower solo-prefill shape.

State receipt:
`first-model-perf-9b8502a24fbe/prefill-policy.json` records
`effective_scheduling` with `fixed` / `8192` / `duty_percent=50`.

## Proposed fix (not applied yet)

1. Replace `/home/null/mirage-nvfp4-20261008/prefill-policy.json` with either:
   - delete/disable the override so the operator manifest wins, **or**
   - write an explicit policy aligned with intent, e.g.

```json
{
  "prefill_mode": "adaptive",
  "quantum": 32768,
  "contended_quantum": 8192,
  "duty_percent": 100
}
```

2. Restart the generation via the existing operator/supervisor runbook
   (`docs/operations/v41-nvfp4.md`) — policy is applied at start, not hot-reloaded.
3. Re-run host `speedtest.py` with `DECODE_RUNS=2 PREFILL_RUNS=2 CONCURRENT_RUNS=1`.
4. Gate: 16K prefill within ~10% of frozen (≈1,100+ tok/s); warm decode not
   worse than frozen; fixed identity prompts still match if any stage bytes
   change (env-only fix → texts must be unchanged).

## Quality

Env/scheduling only; no weight, overlay, or kernel arithmetic change. Still
requires the usual post-restart smoke (health ok + identity prompts) before
calling the lever closed.

## Status

- Diagnosis: **complete**
- Live fix / restart: **blocked on user approval** (Task 6 / deploy gate)
- Dense-path P1: **deferred** until prefill is restored or explicitly waived
