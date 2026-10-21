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
   - serve/collective/kernel code: sync the tree to spark-bc70 (patch over the ring), build with
     `/home/null/tp4-agents/main/build.sh mirage_deepseek_v41_serve <tests>`, run the kernel gates with
     `redeploy.sh gates` (and `redeploy.sh tests` for serve/protocol changes), then `runtime/experiments/deepseek_v41/tp4/autoresearch/redeploy.sh` (new serve → release
     dir on every host → new target → recreate containers → restart; ~3 min downtime).
5. **Measure**: `runtime/experiments/deepseek_v41/tp4/autoresearch/harness.py measure --label <exp>` (3 runs
   × 3 prompts, median; guards: output identity, tool call, needle, Rule H floor). Appends `autoresearch/results.tsv`.
6. **Decide**: keep if `decode_tok_s` improves ≥ 1 % over the current best with every guard PASS, else revert
   (host tuning: `host-tuning.sh revert`; code: `git revert`/reset the experiment commit and redeploy the
   previous serve). L3 review: the diff must not remove defensive code (nonfinite checks, admission, Rule H).
7. **Log**: append the outcome and any learned pattern/anti-pattern to `autoresearch/knowledge.md`.
8. **Meta-review** after 5 consecutive discards, 3 crashes or every 10 experiments: revise
   `pillars.mutable.*` only (budget, surface, strategy notes); never `frozen.*`.

Rules: never change weights, formats or precision; never reuse the earlier deployment's packages; never
lower the 16 GiB floor; the service's rollback (`tp4.sh CONF rollback`) stays available at all times.
