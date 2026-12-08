# V4.1 NVFP4 production operations (two DGX Spark hosts)

These are the exact host-side tools used to build, gate, deploy and benchmark the production service on 2026-10-12.
Production then was the TP2 routed-expert column split (colsplit2), build `7f43478`.
The subsequent gate/tooling promotion is tagged `v41-prod-20261012-prefill-gate`.
The Head's `supervisor/config.json` names the current operator; its two build receipts pin the exact source and binaries.

They are deliberately host-specific. Paths are under `/home/mirage/mirage-nvfp4-20261008` (`B` below); the Head is
`node-0` (rank 0) and the Worker is reached from it at `198.51.100.21` (rank 1). Python runs from a release source
tree: `PYTHONPATH=$B/latest-<tag>-source/src:$B/latest-<tag>-source`.

Design and results:
- `docs/superpowers/plans/2026-10-12-v41-expert-column-split.md`
- `docs/reports/2026-10-11-v41-performance-headroom.md` (steps 4-6)

Stage recipe: `docs/operations/v41-nvfp4.md`, section *TP2 column-split (colsplit2) stages, release and generation*.

## What runs

| Piece | Location |
|---|---|
| Operator (generation launcher) | `$B/llc2-<tag>-operator.py`, the same file on both hosts. `operator_colsplit2.py` here is the template for tag `7f43478ed55f`; `mirage_prefill_policy.py` is installed beside the generated operator. |
| Supervisor | `runtime/experiments/deepseek_v41/nvfp4/supervisor.py`, user unit `mirage-supervisor`. Its operator is named in `$B/supervisor/config.json`; `$B/supervisor.pause` disables it for manual maintenance. Recovery progress is in `$B/supervisor/status.json`. |
| Stages | Head `$B/colsplit2-ea69a7b/rank0`, Worker `$B/colsplit2-ea69a7b-worker/rank1` |
| Release / draft | `$B/colsplit2-ea69a7b-ordered-pair/release.json`, `$B/colsplit2-ea69a7b-inputs/generation-draft-unresolved.json` |
| Rollback (EP2) | `$B/llc2-76c5cbd13bf2-operator.py` with build trees `latest-76c5cbd13bf2-rank{0,1}`. The EP2 stages are unchanged. |

## Runbook: ship a new build

Restarts are fine during this; the service is down from step 1 to step 6.

1. **Stop the service.** Pause the supervisor (`touch $B/supervisor.pause`), then
   `python3 -m runtime.experiments.deepseek_v41.nvfp4.deploy stop --state-dir <current state> --reason ...`.
   Never build while serving.
2. **Build.** `git archive` the commit to `$B/latest-<tag>.tar` and extract it to `$B/latest-<tag>-source` on both
   hosts, verifying that the archive SHA-256 matches. Then, on each host, run
   `python3 $B/latest-<tag>-source/runtime/experiments/deepseek_v41/nvfp4/ops/build_tree.py <rank> <full commit> latest-<prior tag>`.
   Run it from the complete source tree so its sibling `build_checks.py` is available.
   - The script copies the prior build tree, rebuilds native and frontend in the pinned build container, and runs the
     CPU checks.
   - An explicit CMake configure runs before the build so newly added targets are available on the first attempt.
     A failed output tree may be the prior cache for a new revision; it is not a successful release receipt.
3. **Pin the rebuilt test binaries** that the release inventory pins: `pin_receipt.py <tag> <rank>` on each host.
4. **GPU gates.** Run each as `gpu_run.py <rank> <tag> <binary relative to native/> [ENV=VALUE ...]`:
   - `backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_ffn_test` (includes the colsplit decode gates);
   - `backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_colsplit_prefill_test`, with and without
     `MIRAGE_V41_NVFP4_STAGE_W2=1`;
   - `backends/deepseek_v41_ffn/mirage_deepseek_v41_prefill_ffn_test`;
   - `backends/deepseek_v41_ffn/mirage_deepseek_v41_fp8_gemv_test`, which needs `-- --cubins=<tree>/native/resident-aot/cubins`.
5. **Token A/B**, required before switching production: `ab/genrun.sh <tag> ep2|cs <run> --env ...`.
   - `ab/prof_launch.py` must be at `/home/mirage/claude-perf-20261011/prof/` on both hosts.
   - The colsplit mode needs the colsplit target manifest:
     `--env MIRAGE_TARGET_MANIFEST=<prof>/colsplit-target.json`. Copy it from any colsplit generation's
     `first-model-perf-owners-v3/<generation>/target.json`.
   - Required result: token hash `581e94e6` and proof `18225371663695156899` on the 22-token prompt, same as EP2.
6. **Operator and start.**
   - Generate the operator: `make_operator.py <tag>` on the Head, then copy `llc2-<tag>-operator.py` to the Worker and
     compare SHA-256. Also copy the generated companion `mirage_prefill_policy.py` to the Worker.
   - Run `dropcache.sh` on both hosts.
   - Start: `python3 $B/llc2-<tag>-operator.py start`. It must reach `ready`.
   - Set `supervisor/config.json` to the new operator, `systemctl --user restart mirage-supervisor`, then remove the
     pause file.
7. **Benchmark** (needs the frontend API token file on the Head):
   - `bench/speedtest.py`, with `DECODE_RUNS`, `PREFILL_RUNS`, `LONG_RUNS`, `CONCURRENT_RUNS`;
   - `bench/prefill_identity.py OUT.json` gives greedy outputs of fixed 16K prompts, to diff across modes.
8. **Optional cleanup.** `cleanup_builds.py` has a historical hard-coded keep set. Before using `--delete`, update
   that set to include the current operator's source tag, the candidate and every required rollback tag; inspect the
   dry run first. Do not run deletion with the historical keep set after promoting a newer build.

## Rollback

1. `touch $B/supervisor.pause`.
2. Stop the current generation.
3. Run `dropcache.sh` on both hosts.
4. `python3 $B/llc2-76c5cbd13bf2-operator.py start`, with `PYTHONPATH` from `latest-76c5cbd13bf2-source`.
5. Set `supervisor/config.json` to that operator, restart the supervisor unit, and remove the pause file.

## Sustained cold-prefill pacing

The optional `$B/prefill-policy.json` on the Head is read once at generation creation. Without it, the operator
keeps its adaptive, 32768-token, duty-100 defaults. A bounded operations profile can use the existing scheduler:

```json
{"prefill_mode":"fixed","quantum":8192,"duty_percent":50}
```

The checked-in example is `ops/prefill-policy-paced.json`; installing it as `$B/prefill-policy.json` selects it.

Fixed duty-50 inserts a wait equal to each prefill turn's elapsed time before the next prefill turn. Decode can
run during that interval. This reduces sustained prefill load and increases cold-prompt latency; it does not set
GPU clocks or power limits. It is a mitigation to validate with real temperatures, not a thermal guarantee.
Adaptive mode can bypass duty waits when no scalar work is runnable, so merely reducing adaptive duty does not
bound a sole cold request. Fixed mode removes the adaptive-only `contended_quantum` setting.

The file must contain exactly `prefill_mode`, `quantum` (integer 1..32768), and `duty_percent` (integer 1..100).
Invalid files fail before a generation starts. The effective settings are included in the digested manifest;
the generation's `prefill-policy.json` records the input SHA-256 and selected settings. Check `/healthz` for
`resident.prefill_scheduling`, `resident.quantum`, and `resident.prefill_duty_percent` after starting. Copy the
profile to the Worker for operations parity; the Head's manifest controls both ranks.

Install the helper and updated operator on both hosts before publishing the profile atomically. A running
generation does not reread it. Apply it at a controlled restart after both owners have confirmed stop and both
GPUs have cooled; retain the restart history and the existing guard thresholds. Remove the profile before the
next start to return to defaults. Keep a backup and a receipt of operator/helper/profile hashes when updating
operations tooling without rebuilding the model binaries.

## Compare EP2 and colsplit prefill

Use a build containing `ca84312`: the prefill gate must select the NVFP4 backend
for EP2 as serving does. Stop/pause the service first, as for other GPU diagnostics.
Copy the committed `ab/prof_launch.py` to the profiling directory on both hosts.

```bash
bash runtime/experiments/deepseek_v41/nvfp4/ops/ab/prefill_gate.sh \
  ca84312ca2e7 ep2 RUN_NAME \
  --env MIRAGE_V41_PREFILL_GATE_CASES=0:16384 \
  --env MIRAGE_V41_PREFILL_GATE_MODES=layer,layer,layer,layer \
  --env MIRAGE_V41_PREFILL_GATE_GENERATE=1 \
  --env MIRAGE_V41_PREFILL_OVERLAP=1 \
  --env MIRAGE_V41_NVFP4_STAGE_W2=1
```

Repeat with `cs` and a distinct run name. The wrapper explicitly selects the
production batched owner, shared split, `NCCL_PROTO=^LL128` and two channels;
the historical intent used by `prof_launch.py` alone has different defaults.
Caller `--env` arguments override those settings for controlled experiments.
Both ranks must exit successfully and emit PASS and a clean close. Full digest
lines are printed: a single-mode `match=yes` compares the run with itself and
does **not** establish EP2/colsplit identity. Compare logits, state, checkpoint,
generated-step/final-state hashes and tokens across both complete logs.

The first run includes activation skew and CUDA lazy loading. Report it
separately from subsequent in-process repetitions, which reset model state
but retain runtime/expert-cache state. This checkpoint-heavy synthetic gate
is not an HTTP TTFT or serving-throughput measurement.

For one-case GPU attribution use `MODES=layer` and append `--nsys` (both ranks).
Export each `.nsys-rep` with `nsys export --type=sqlite`, then run
`python3 ab/prefill_profile.py TRACE.sqlite`. The summary separates the entry
embedding collective from the GPU window after that collective, ending at
the prompt's first argmax. Kernel/API totals overlap and are not additive wall
time. `gpu_busy_ms` uses the union of kernel/copy/memset intervals. NCCL kernel
names alone do not establish the protocol; retain the launch settings/logs.

Results and limitations: `docs/reports/2026-10-12-v41-prefill-profile.md`.

## Standing rules

- **Drop the page cache before starts that follow big copies or builds.** A 15-31 GB cache once made every start fail
  `telemetry_stale`. The guard now allows 20 s, and a supervisor restart with a 112 GB cache passed, but dropping the
  cache stays cheap insurance.
- **Keep the 8 GiB host reserve.** Colsplit stages need it in their profiles (recipe `--host-reserve-gib 8`). Without
  it the arena grows ~8.6 GB and the guard stops on `mem_available`.
- **Automatic cooling and recovery.** Three failed health checks trigger recovery. Both hosts must confirm the
  previous generation stopped, and fresh GPU temperature readings must stay at or below 65 C for 60 s before
  another start. Hot or missing readings reset that interval. No GPU clocks, power limits, prefill duty settings,
  or the existing 85 C stop threshold are changed. Cooling is automatic; do not create `supervisor.pause` for it.
- **Restart budget.** The supervisor allows 3 starts per rolling hour and persists attempts in
  `supervisor/recovery.json`, including failed launches. Restarting its systemd unit does not reset the count.
  An exhausted budget resumes automatically after the oldest attempt expires; `supervisor/status.json` records
  `retry_at`. Cleanup of a failed generation still runs while the start budget is exhausted.
- **Maintenance pause.** `supervisor.pause` remains an indefinite manual pause. Remove it when maintenance ends;
  unlike a cooling or retry wait, it deliberately never clears itself. `status.json` distinguishes these states.
- **Supervisor-only updates.** The installed script is `$B/supervisor/mirage_supervisor.py`. Back it up, atomically
  replace it with the tested source, and restart `mirage-supervisor`. `KillMode=process` preserves a healthy serving
  generation. Record the supervisor source commit/hash separately from the unchanged operator/build receipts.
- `reprofile.py` documents how the deployed colsplit stages were re-profiled in place with that reserve. The recipe
  now does it directly.
