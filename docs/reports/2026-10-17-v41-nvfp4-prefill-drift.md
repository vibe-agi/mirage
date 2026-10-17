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

## Fix applied (2026-10-17)

User authorized restart. Procedure on both Sparks:

1. `touch $B/supervisor.pause`
2. Backed up paced file to `prefill-policy.json.bak-paced-20261017`; **removed**
   `$B/prefill-policy.json` (operator defaults apply)
3. `deploy stop` on state `first-model-perf-9b8502a24fbe` → `confirmed_stopped`
4. `dropcache.sh` on Head and Worker
5. `python3 $B/llc2-5801937e18c3-operator.py start` → generation
   `2b8a38b1ef69…`, state `first-model-perf-2b8a38b1ef69`
6. Removed `supervisor.pause`; supervisor `healthy`

Live health after start: `prefill_scheduling=adaptive`, `quantum=32768`,
`prefill_duty_percent=100`, `adaptive_prefill` present with
`bulk_max_tokens=32768` / `contended_max_tokens=8192`.

## Verification (`speedtest.py` → `restore-adaptive-20261017.jsonl`)

| Case | Frozen | Before (paced) | After (defaults) |
| --- | ---: | ---: | ---: |
| Cold decode 22→128 | 11.88 | (not cold) 15.41 | **11.72** |
| Warm decode | 21.77–21.96 | 21.53 / 21.64 | **21.87 / 21.77** |
| 16K prefill | 1,234–1,315 | **488–500** | **1,240 / 1,284** |
| Four concurrent | 12.0–12.15 | 12.44 | **12.48** |

Prefill restored within the frozen band (~2.5× recovery). Warm decode unchanged.
No weight/overlay/kernel change.

## Status

- Diagnosis: **complete**
- Live fix / restart: **done**
- Dense-path P1: **unblocked**
