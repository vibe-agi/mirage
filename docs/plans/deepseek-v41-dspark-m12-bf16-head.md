# DeepSeek-V4.1-Flash-1017 DSpark M12: the drafter's own BF16 head quarter (runbook, 2026-10-22)

Branch `dspark/m12-bf16-head` (on `tp4/integration` 95f4bca). The drafter's `lm_head` node read the TARGET's
FP32 vocab quarter `resident.head.weight.rank{r}` (32,320 x 5,120 x 4 B = 662 MB) through the M3c shared-operand
binding: 2.87-2.96 ms of the ~6.5 ms draft step (M11). M12 gives the drafter its own copy of that quarter in the
checkpoint's BF16 (331 MB per rank) and a head kernel that reads it once for the five block rows.

## 1. Design

**Route: the package view** (not a device-side conversion at activation). The checkpoint stores `head.weight` in
BF16; the target's FP32 quarter is the exact widening of those rows (`deepseek_v41_resident.py`
`tp4-rank{r}-rows-bf16-to-fp32`, `official_reference/reference.py` / `dspark_reference.py` "BF16 heads are widened
to FP32 as the official model"). So the drafter's view is the checkpoint bytes cut with the plain
`tp4-rank{r}-rows` transform: **no rounding step exists**, and the head math (FP32 dot products over the widened
rows) is the official ParallelHead's. The reference recorder needs no change. A device-side FP32 -> BF16
conversion would produce the same bytes, but outside the Plan's operand closure and the binding.

| Piece | Change |
| --- | --- |
| Inventory (`deepseek_v41_dspark.py`) | `_PLACEMENT["lm_head.weight"] = "rows"` (was `target`); `DsparkInventory.owned` = the `mtp.*` tensors + the non-`target` shared tensors (the head); `rank_bytes` counts `owned` (+330,956,800 B per rank, component `target_head`). The embedding stays the target's. |
| M2 package (`deepseek_v41_dspark_package.py`) | `resident_views` appends `resident.head.weight.rank{r}` (BF16 [32,320, 5,120], `tp4-rank{r}-rows`, source `head.weight` in shard 43) as the pack's LAST view: the pre-M12 pack is its byte-exact prefix (checked on bc70); `plan-stub.json shared_target_views` = `[resident.embed.weight.rank{r}]`; header scan + receipt cover the head's shard. |
| Plan (`deepseek_v41_dspark_plan.py`) | `lm_head` -> new kernel `deepseek_v41.dspark_lm_head.tp4_local_bf16.v1` on the pack view; workspace 0; contract in `kernel_contracts`; provider contract `lm_head` rank-local quarter (new graph digest). |
| Plugin | `DsparkKind::lm_head` (validate: BF16 in [5, 5120], FP32 out [5, 129280], BF16 operand [32320, 5120], 1 split view, 0 workspace; launch `mirage_v41_lm_head_bf16_rows(x, 5120, W, logits + 32,320 r, 129,280, 32,320, 5, 5120)`: the decode's BF16 gemvx chain, one weight read, each rank writes only its quarter of every row as M11). The FP32 capacity-5 path of `lm_head.tp4_local.v2` stays (rollback = old package + old serve). |
| Serve | `shared_operands_from_target` exports the embedding only; `activate_drafter` requires exactly one shared view. |
| Reserve | `TP4_DSPARK_RESERVE_BYTES` / `tp4::dspark_reserve_bytes` / admission mirror 2,368,809,576 -> **2,649,623,144** (derived, below); `TP4_DSPARK_RESERVE_BYTES_M5` keeps the old pin; `rederive_profile.py` admits exactly 0 or M5 -> M12. |

**Numerics.** Drafts may move at near ties (summation order: gemvx Tx-16 chain vs the batched cuBLAS GEMM): on
random data the two heads agree to max |diff| 1.2e-5 = 2.6e-7 of the largest logit (glue test). Target outputs
stay exact: verification decides every token.

## 2. The reserve (derivation, not a hand number)

`deepseek_v41_dspark_plan.deepseek_v41_dspark_reserve_bytes(plan, inventory, rank, resident_states=3)` over the
M12 Plan and the 1017 inventory, identical on all four ranks (bc70 `m9a-terms.json` = the test fixture value):

| Term | M5 | **M12** | Why |
| --- | ---: | ---: | --- |
| `resident_device_image` | 263,192,576 | **594,542,592** | pack 260,677,632 + head 330,956,800 (80,800 x 4 KiB, no padding) + 2 MiB, MiB-rounded |
| `expert_arena` | 1,939,341,312 | 1,939,341,312 | |
| `expert_page_table` | 9,216 | 9,216 | |
| `runtime_state_bank` | 95,222,898 | **44,686,450** | 2 x the largest workspace: was the FP32 head's 33,656,832, now attention 8 MiB |
| `runtime_state_bank_alignment` | 2,550 | 2,550 | |
| `main_hidden_export` | 3,932,160 | 3,932,160 | |
| `scratch_margin` | 67,108,864 | 67,108,864 | |
| **total** | 2,368,809,576 | **2,649,623,144** | +280,813,568 |

Measured M5 footprint 2,266,910,720 (101.9 MB under the M5 pin). Expected M12 footprint ≈ +331 MB image - the
head's cuBLAS-region workspace; the 64 MiB margin is unchanged. `MIRAGE_V41_DSPARK_BANK_BYTES` = **44,686,450**.

Target stages: only `dspark_drafter_reserve` moves (no Plan change). bc70's re-derivation of the four live views:
Rule H headroom rank 0 4,420,843,889 -> **4,140,030,321**, ranks 1-3 6,492,222,321 -> **6,211,408,753**
(-280,813,568 each); `cuda_uma_ceiling_bytes` rank 0 100,256,735,896 -> 99,975,922,328. Rank 0 measured
17.8 GiB MemAvailable after warm-up with the M5 drafter -> expect ≈ 17.5 GiB (floor 16 GiB).

## 3. Already prepared on spark-bc70 (2026-10-22, while serving; CPU/disk only)

Tree `/home/null/tp4-agents/m12/src` (= this branch), build `/home/null/tp4-agents/m12/out` (gates in §6).

- `m12_bc70.sh dspark 0 1 2 3`: `/home/null/tp4-agents/m12/dspark/rank$r/model/dspark` (each: the live M2
  views as prefix + the head view; Expert index byte-equal to the live one), the compiled M12 Plans + terms
  (`bank_bytes 44686450 ceiling_bytes 2649623144`), ship tars `/home/null/tp4-agents/m12/ship/rank$r-dspark-m12.tar`
  (2,532,864,000 B each, + `.sha256`, internal per-file manifest).
- `m12_bc70.sh stages`: `/home/null/tp4-agents/m12/target-stages/rank$r` (from `/home/null/tp4-pkg/m5/target-stages`)
  and `ship/m12-digests.txt` (activation / model.index / profile digests each host must reproduce).
- `m12_bc70.sh src`: `ship/m12-src.tgz` (the hosts' M12 Python + scripts).
- Rehearsal: `REHEARSAL=1 m12_host.sh 2` on bc70 with every output under `/home/null/tp4-agents/m12/rehearsal`
  (reading the live `rank2-m5` stage): drafter adopt+bind, target derive + `tp4-bind --prior-binding` + `check`
  (admission expert_slots 15360, headroom 6,211,408,753) and the digests equal bc70's. Rehearsal output removed.

What ships is each rank's whole drafter package (~2.5 GB), not only the 331 MB view: the new pack must be
bound in a NEW tree, and hard-linking the unchanged Expert pack out of the live, bound `/home/null/tp4-dspark`
tree would change those inodes' ctime and break the live binding (the rollback); over the ring the extra 2.2 GB
per host costs seconds. The Expert index is byte-equal to the live one and the bind re-hashes every file.

Re-run any of these (idempotent; `dspark` refuses a bound tree) with
`cd /home/null/tp4-agents/m12/src && bash runtime/experiments/deepseek_v41/tp4/m12_bc70.sh <cmd>`. If the
branch changes before the window, refresh the tree and re-run `src` (and `dspark`/`stages` if Python changed).

## 4. Window procedure (operator; service down ~20-30 min)

Shell: `ROOT=<checkout of this branch (or tp4/integration with it merged)>`, `AR=$ROOT/runtime/experiments/deepseek_v41/tp4/autoresearch`,
`TP4=$ROOT/runtime/experiments/deepseek_v41/tp4`, `CONF=<tp4.conf>`.

1. **Stop.** Record `tp4.sh $CONF status` (rank 0 MemAvailable), then `bash $TP4/tp4.sh $CONF stop`. (No
   `redeploy.sh snapshot`: it copies the pre-M5 `rank$r` dirs; `m12_host.sh` snapshots the live `rank$r-m5`
   documents + the release's serve/target into `/home/null/mirage-tp4/snapshots/pre-m12/rank$r` before it writes.)
2. **Build the serve** (service stopped; the M12 plugin + native pin): `BUILD_TARGETS="mirage_deepseek_v41_dspark_glue_test mirage_deepseek_v41_dspark_drafter_test mirage_deepseek_v41_dspark_replay_test mirage_deepseek_v41_tp_group_target_test" bash $AR/redeploy.sh build`
   then `bash $AR/redeploy.sh gates` (tp_group_target now carries the M12 pin; `twins_tp4` FAIL is the known
   pre-existing LM-head twin case, not M12) and
   `ssh null@spark-bc70 /home/null/tp4-agents/main/gpu_gate.sh dspark_glue backends/deepseek_v41_ffn/mirage_deepseek_v41_dspark_glue_test`
   (expect `BF16 head rows == five one-row decode-head calls`, `V4.1 dspark glue gate passed`).
3. **Ship** (operator machine; ring HTTP, sha-checked, unpacks the M12 tree on the three other hosts):
   `bash $TP4/m12_ship.sh`.
4. **Hosts bind** (in parallel, each host its rank; ~5 min: 2.5 GB + 4.7 GB copies, hashes):
   ```sh
   for spec in "spark-2a59 0" "spark-33bb 1" "spark-bc70 2" "spark-c4e4 3"; do set -- $spec
     ssh null@$1 "bash /home/null/tp4-agents/m12/src/runtime/experiments/deepseek_v41/tp4/m12_host.sh $2" > m12-host-r$2.log 2>&1 &
   done; wait; grep -h "digests equal\|ERROR" m12-host-r*.log
   ```
   Per rank it writes `/home/null/tp4-dspark-m12/rank$r/{model/dspark,dspark/{activation,binding,adoption,m9a-terms}.json}`,
   `/home/null/tp4-deploy/rank$r-m12` (bound) and `/home/null/mirage-tp4/snapshots/pre-m12/rank$r`; any ERROR
   stops that rank (re-runnable; it never touches `rank$r-m5` or `/home/null/tp4-dspark`).
5. **tp4.conf** (keep a copy as `tp4.conf.pre-m12`):
   ```sh
   STAGES=(/home/null/tp4-deploy/rank0-m12 /home/null/tp4-deploy/rank1-m12 /home/null/tp4-deploy/rank2-m12 /home/null/tp4-deploy/rank3-m12)
   EXTRA_RANK_ENV=("MIRAGE_V41_SPECULATE=1" "MIRAGE_V41_DSPARK=1"
                   "MIRAGE_V41_DSPARK_ACTIVATION=/home/null/tp4-dspark-m12/rank{rank}/dspark/activation.json"
                   "MIRAGE_V41_DSPARK_BANK_BYTES=44686450"
                   "MIRAGE_V41_DSPARK_REPLAY=/home/null/mirage-tp4/trace/code-trace.bin:/home/null/mirage-tp4/trace/prose-trace.bin"
                   "MIRAGE_V41_DSPARK_REPLAY_OUT=/home/null/mirage-tp4/trace" "MIRAGE_V41_DSPARK_TIMING=1")
   EXTRA_RANK_MOUNTS=("type=bind,src=/home/null/tp4-dspark-m12,dst=/home/null/tp4-dspark-m12,readonly"
                      "type=bind,src=/home/null/mirage-tp4/trace,dst=/home/null/mirage-tp4/trace")
   ```
   (the scratchpad `deploy_profile.sh` hard-codes the M5 `DS`/`MOUNTS_DS` values: update its `DS` to the two
   lines above and `MOUNTS_DS` to `/home/null/tp4-dspark-m12` before using it.) Keep the M11 replay outputs for
   comparison: per host `cd /home/null/mirage-tp4/trace && mkdir -p prev-m11 && cp -p *-trace.native-rank*.* prev-m11/`
   (the replay overwrites them atomically).
6. **Release** with the M12 target views — **`TARGET_STAGES` is required** (without it the target is built from
   the M5 views and the M12 serve's admission refuses every rank):
   `TARGET_STAGES=/home/null/tp4-agents/m12/target-stages bash $AR/redeploy.sh release`
   (step 2 builds the target from those views + the new serve; every host's `activation.json` equals its view's,
   checked in step 4). Optional cross-check: `ssh null@spark-bc70 'cd /home/null/tp4-agents/m12/src && bash runtime/experiments/deepseek_v41/tp4/m12_bc70.sh target /home/null/mirage-tp4/tp4-20261022-v1/serve'`
   writes `/home/null/tp4-release/target-m12.json`; it must be byte-equal to the released `target.json` (same views, same serve).
7. **Verify** (rank logs, in order): `drafter Resident image placed in device memory: …` (≈ 594 MB, was ≈ 263 MB),
   `DSpark drafter activated`, `DSpark drafter footprint: … footprint_bytes=F reserve_bytes=2649623144 within_reserve=1`
   (**F ≈ 2.55 GB expected**), `[v41-dspark-replay] rank r done trace=code-trace … step_ms mean=… accepted_k5=… first_hit=…`
   and the prose line, `Rule H after warm-up: rank0_mem_available_gib=…` (≥ 16; expect ≈ 17.5), ready line.
   Gate: acceptance within noise of M11 (code accepted_k5 2.531 / first_hit 0.824; prose 1.352 / 0.645),
   rank identity (`dspark_replay.py check` rank0 vs rank2 files), `step_ms` ≈ 5.2 (was 6.5).
   Then drop the `REPLAY*`/`TIMING` entries, `redeploy.sh release` again (same TARGET_STAGES) and
   `harness.py measure --label m12 --runs 3` (guards incl. output identity).

## 5. Rollback (serve, stages, drafter package, conf together)

The M12 serve rejects M5 profiles (native pin) and the M11 serve has no `dspark_lm_head` kernel, so they move as
one: `tp4.sh $CONF stop`; per host `cp -p /home/null/mirage-tp4/snapshots/pre-m12/rank$r/{serve,target.json} /home/null/mirage-tp4/tp4-20261022-v1/`;
restore `tp4.conf.pre-m12` (STAGES `-m5`, ACTIVATION `/home/null/tp4-dspark/rank{rank}/…`, BANK_BYTES 95222898,
mount `/home/null/tp4-dspark`); `tp4.sh remove/prepare/create`, drop caches, start (as `redeploy.sh release` step 3,
without re-copying a serve). `rank$r-m5` and `/home/null/tp4-dspark` were never modified. Delete
`rank$r-m12` / `/home/null/tp4-dspark-m12` only after the user confirms.

## 6. Gates run (bc70 m12 build, while serving; MemAvailable ≥ 17.2 GiB throughout)

- `mirage_deepseek_v41_dspark_glue_test --bench`: PASS. BF16 head = five one-row `mirage_v41_lm_head_bf16` calls
  byte for byte, other quarters untouched, rejects FP32/workspace/renamed nodes; **1,665.5 us (199 GB/s) vs the
  FP32 head 2,961.3 us** (same process, L2-cold 331 / 662 MB).
- `_dspark_attention_test` 50/50, `_dspark_window_append_test` 52/52, `mirage_deepseek_v41_dspark_drafter_test`,
  `_dspark_replay_test`, `mirage_deepseek_v41_tp_group_target_test`: PASS; `mirage_deepseek_v41_serve` compiles (-Werror).
- Python (devcontainer): `tests/test_deepseek_v41_dspark*.py`, `test_deepseek_v41_tp_profile.py`,
  `test_deepseek_v41_tp4_admission.py`, `test_deepseek_v41_tp4_rederive.py` (new: M5 -> M12 derive, any other
  previous pin refused): 70 passed, 2 skipped.

Predicted: replay `step_ms` 6.5 -> ≈ 5.2 ms (head -1.3 ms); in-service `draft_ms` 7.2 -> ≈ 5.9 ms. Next lever on
the head: the gemvx twin runs at 199 GB/s; a ~230 GB/s read would take another ~0.2 ms.
