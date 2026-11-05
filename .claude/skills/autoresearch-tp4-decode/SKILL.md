---
name: autoresearch-tp4-decode
description: Autonomous optimization loop for Mirage's TP4 DeepSeek-V4.1-Flash-1017 decode speed on the four Sparks (karpathy/autoresearch methodology). Source of truth: autoresearch/pillars.json.
---

# autoresearch-tp4-decode

Loop (one experiment = one branch commit on `tp4/integration`, one mutation):

1. **Sanity**: `git status` clean apart from autoresearch logs; frozen files untouched; protected patterns
   present (`grep -c nonfinite serve/v41_serve.cpp`, `release_build_id` in tp_group_target.cpp, `__fadd_rn`
   in r4_fold.hpp); the service answers `/healthz`.
2. **Hypothesis**: pick the next entry from `autoresearch/knowledge.md` "Domain heuristics" / pillars
   `mutation_strategy_notes`; write it as the experiment label and note.
3. **Mutate** within `pillars.mutable.surface_patterns` only. One change.
4. **Deploy**:
   - host tuning: `runtime/experiments/deepseek_v41/tp4/host-tuning.sh apply PROFILE` on all four hosts
     (service keeps running; ring collectives re-measure with the next step);
   - env-only switches (same binary): `runtime/experiments/deepseek_v41/tp4/autoresearch/arm.sh LABEL "ENV=V"`
     (restart with the extra rank env, warm-up, 3 clean harness + 2 clean sampled runs); the control is an arm
     with `""`, measured after its own restart.
   - serve/collective/kernel code: put it behind an env switch (default off) so one binary carries both arms;
     stop the service, apply the patch to spark-bc70's bootstrap tree `/home/null/mirage-q/work/build/mirage/src`
     (snapshot it first: `tar -C src -cf source-pre-<exp>.tar .`), build there with `./build.sh
     mirage_deepseek_v41_serve <tests>` (incremental, under a minute), run the changed artifacts' gates (the
     4-host RDMA probe `ring/rdma_probe_4host.sh` for transport, the kernel's own test at the new maximum, the
     DSpark replay for drafter changes; `redeploy.sh gates` / `tests` for arithmetic or protocol changes), then
     `SERVE_PATH=<bootstrap out/native/.../mirage_deepseek_v41_serve> redeploy.sh release` (~1.5 min).
5. **Measure**: `runtime/experiments/deepseek_v41/tp4/autoresearch/clean_runs.py <exp> 3` wraps the frozen
   `harness.py measure` (3 runs × 3 prompts, median; guards: output identity, tool call, needle, Rule H floor;
   appends `autoresearch/results.tsv`) and re-does any run an outside request overlapped. Also run
   `sampled_runs.py s-<exp> 2` (production sampling at fixed seeds: outputs must stay byte-identical, timing
   repeats to ~0.3 %). A same-config block spreads ±1.5 %: decide on interleaved blocks (A/B/A).
6. **Decide**: keep if `decode_tok_s` improves ≥ 1 % over the same-window control with every guard PASS, else revert
   (host tuning: `host-tuning.sh revert`; code: `git revert`/reset the experiment commit and redeploy the
   previous serve). L3 review: the diff must not remove defensive code (nonfinite checks, admission, Rule H).
7. **Log**: append the outcome and any learned pattern/anti-pattern to `autoresearch/knowledge.md`.
8. **Meta-review** after 5 consecutive discards, 3 crashes or every 10 experiments: revise
   `pillars.mutable.*` only (budget, surface, strategy notes); never `frozen.*`.

Rules: never change weights, formats or precision; never reuse the earlier deployment's packages; never
lower the 16 GiB floor; the service's rollback (`tp4.sh CONF rollback`) stays available at all times.
