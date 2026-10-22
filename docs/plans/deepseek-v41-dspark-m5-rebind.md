# DeepSeek-V4.1-Flash-1017 TP4: M5 memory re-budget and stage re-bind (runbook, 2026-10-23)

Module M5 of `deepseek-v41-dspark-integration.md` (§2, decision 2 as decided): the four deployed TP4 rank stages
are re-derived with **three** resident 1,048,576-position banks (was four), **44** Expert demand slots (was 41)
and the new **`dspark_drafter_reserve`** budget term, then re-bound and re-admitted. The same cascade also carries
the **M6** Plan change (node `main_hidden`, ordinal 207, schema-2 output 3): the serve built from this tree
requires four session outputs at TP4, so the serve binary, the re-bound stages, the launcher environment and the
target ship together and roll back together. Code: branch `dspark/m5-rebudget` (commits on top of
`tp4/integration` 44da6ab). Nothing here runs by itself; the integrator executes it, hosts are down meanwhile
(optimisation downtime is approved).

## 1. What changes and why

| Item | Before (deployed `tp4-20261022-v1`, exp7 stages) | After (M5) | Where pinned |
| --- | --- | --- | --- |
| Resident 1M banks | 4 | **3** (main session + one subagent + one spare; a 4th parallel session queues at the frontend) | `deepseek_v41_tp_profile.RESIDENT_STATES`, `tp4_expert_format.hpp tp4::resident_states`, `tp4.sh` rank env `MIRAGE_SESSION_RESIDENT_STATES=3 MIRAGE_V41_RESIDENT_STATES=3`, frontend `MIRAGE_CURSOR_MAX_ACTIVE=3` |
| Expert demand slots | 41 = 1 (decode) + 40 Windows | **44** = 1 + 40 + 3 verify-span Lease sets | `DEMAND_SLOTS`/`VERIFY_SPAN_SETS` (profile, admission mirror), `tp4::demand_slots` |
| `dspark_drafter_reserve` | 0 | **2,368,809,576 B** on every rank | `TP4_DSPARK_RESERVE_BYTES`, `tp4::dspark_reserve_bytes`; the admissions accept only this value |
| Rank Plan | 207 nodes, 3 outputs | 208 nodes (`main_hidden`), 4 outputs (M6) | frozen TP4 Build plan (new file), `control.json`, `model/plan.json` |
| Context length | 1,048,576 | unchanged | |

**Why 44.** `serve/prefill_bindings.cpp span_sets()`: `free = demand_slots - reserved` (reserved = the 40 prepared
Expert Windows), `sets = free > 2 ? free - 1 : 1` (the `-1` is the decode's own slot). 41 gives one span set;
three pipelined verify spans need `free = 4`, i.e. 44.

**The reserve** (`deepseek_v41_dspark_plan.deepseek_v41_dspark_reserve_bytes`, the drafter Plan of
`compile_deepseek_v41_dspark_rank_plan` over the pinned 1017 `mtp.*` inventory at 3 slots; every term mirrors how
`deepseek_v41_memory_budget` budgets the same object for the target):

| Term | Bytes | Derivation |
| --- | ---: | --- |
| `resident_device_image` | 263,192,576 | M2 pack (every view 4 KiB-aligned, 260,677,632 B) + 2 MiB slack, rounded to 1 MiB |
| `expert_arena` | 1,939,341,312 | 3 × 128 colsplit4 blocks × 5,050,368 B slot; all resident, no stream ring |
| `expert_page_table` | 9,216 | 384 × 24 B |
| `runtime_state_bank` | 95,222,898 | drafter ModelRuntime bank: 3 × 394,240 B rings/slot map + shared buffers (input `main_hidden` [128, 15360], logits [5, 129280] FP32, …) + 2 × 33,656,832 B max workspace (LM head 32 MiB + 5 rows) + 16 MiB metadata |
| `runtime_state_bank_alignment` | 2,550 | 2 × (3 + 1) × 255 + 2 × 255 |
| `main_hidden_export` | 3,932,160 | M6: 128 rows × 15,360 × 2 B per rank, outside `prefill_workspace` |
| `scratch_margin` | 67,108,864 | explicit 64 MiB (`DSPARK_SCRATCH_MARGIN_BYTES`) |
| **total** | **2,368,809,576** | |

Rank-identical, verified rather than assumed: the arena is slot-padded (the 5/5/4/4 W1/W3 tile difference lands
in the padding) and every dense drafter view is an even quarter (ranks 0/1 vs 2/3 differ only in useful Expert
bytes, 5,048,320 vs 4,352,000, not in bytes allocated). `tests/test_deepseek_v41_dspark_plan.py` ties the pin to
the derivation; `tests/test_deepseek_v41_tp_profile.py` and the two admissions pin the value.

## 2. Rule H per rank (ledger; `TP4_MEM_TOTAL_BYTES` 130,560,000,000; `resident_pack_bytes` 4,967,370,752)

| | 4 banks, no reserve (deployed) | **3 banks + reserve (M5)** | 2 banks + reserve (fallback) |
| --- | ---: | ---: | ---: |
| `runtime_state_bank` | 13,566,125,562 | 10,197,012,273 | 6,827,898,984 |
| `checkpoints` (8 + 4 × (banks − 1)) | 105,349,120 | 84,279,296 | 63,209,472 |
| `dspark_drafter_reserve` | 0 | 2,368,809,576 | 2,368,413,806 |
| fixed steady state, rank 0 / ranks 1–3 | 29,407,008,494 / 28,335,630,062 | 28,385,634,447 / 27,314,256,015 | 24,995,055,054 / 23,923,676,622 |
| **headroom above the 16 GiB floor, rank 0** | 3,399,469,842 (3.40 GB) | **4,420,843,889 (4.42 GB)** | 7,811,423,282 (7.81 GB) |
| **headroom, ranks 1–3** | 5,470,848,274 (5.47 GB) | **6,492,222,321 (6.49 GB)** | 9,882,801,714 (9.88 GB) |

Net effect of M5 on every rank: 3,390,183,623 B freed (one bank, its checkpoints, 510 B of bank alignment) −
2,368,809,576 B reserved = **+1,021,374,047 B of Rule H headroom** (+1.02 GB). (The deployed pre-M6 Plans carry a 30,720 B smaller bank
term; the first-deployment report's 3.50 / 5.57 GB used the host MemTotal instead of the pin: −96 MB.)

**Projected MemAvailable after warm-up (calibrated, not the ledger).** Rank 0 measured ~0.8 GiB above the 16 GiB
floor at 4 banks against a 3.40 GB ledger headroom, i.e. ~2.6 GB of real use the ledger does not book (page
cache, container, CUDA). If the drafter stays inside its reserve, rank 0 lands at **≈ 16 GiB + 1.8 GB** after
M5 (0.8 GiB + 1.02 GB) and at ≈ 16 GiB + 5.2 GB with 2 banks; ranks 1–3 gain the same +1.02 GB over their
measured value. So 3 banks passes Rule H on paper by ~1.8 GB on rank 0; the 64 MiB scratch margin is thin
against the drafter's CUDA graphs and 16 extra collectives per step, so M9 must measure the drafter's real
footprint and, if it exceeds the reserve, this cascade is repeated with a larger pin (or 2 banks). Re-measure the
0.8 GiB before starting (`tp4.sh CONF status` on the running service, rank 0 after a warm prompt).

## 3. Per-stage document changes (what the integrator must expect to see)

Changed: `model/plan.json` (M6 node/buffer/output, `identity.graph_sha256`), `control.json`
(`build_plan_sha256`, `model_plan_sha256`), `model/resident/index.json` (`plan_sha256`, `identity.graph_sha256`,
`build_contract_sha256`; the pack is unchanged), `model/model.index.json` (Plan and Resident index digests),
`mounts.json` (`model_index_sha256`), `memory-budget.json` (`runtime_state_bank`, `_alignment`, `checkpoints`,
`dspark_drafter_reserve` bytes and note; Plan/root digests), `tp4-profile.json` (`resident_states` 3,
`activation.expert_pools[0].demand_slots` 44, `limits.cuda_uma_ceiling_bytes`, `rule_h`, `totals`,
`derivation_inputs.{plan,plan_sha256,model_index_sha256,dspark_reserve_bytes}`, digests), `binding.json`
(regenerated), `activation.json` (`demand_slots`, ceiling, root digest). Unchanged bytes: `experts/rank{r}/index.json`,
`experts.pack`, the Engram shards and descriptors, `resident.pack`, `byte-audit.json`, the literal views.

`rederive_profile.py check` prints exactly this delta and refuses anything else (allow-list in the tool;
`tests/test_deepseek_v41_tp4_rederive.py`).

## 4. Preconditions

- `tp4/integration` with `dspark/m5-rebudget` merged; the serve built from that tree (`autoresearch/redeploy.sh
  build` syncs the tree to spark-bc70 and builds `mirage_deepseek_v41_serve`); `redeploy.sh gates` (includes
  `tp_group_target` = the native fixture test, now the M5 documents) and `redeploy.sh tests` green on bc70.
- The M5 Python code on every host for `tp4-bind` and `rederive_profile.py` (the hosts' `/home/null/tp4-src`
  trees are older): the 430 KB archive of §5b. Below `SRC` is that checkout on the host.
- The source-dependent phases (`tp4-prepare`, `tp4-reseal-resident`, `tp4-assemble`: a header scan of the
  official copy, no payload read) need the official 1017 copy, `official-1017-manifest.json`, the first build's
  all-shards receipt, the `tp4-literals` directory and the old frozen Build plan. **spark-2a59 (rank 0) holds no
  official copy**, and spark-bc70 built all four stages and still holds every input (§5b), so §5 steps 3–7 run on
  bc70 for all four ranks and only the documents travel; §5 as written (every phase on the rank's host) applies
  to a host that holds everything.
- Build container image `IMAGE=sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe`
  (`tp4.conf`), run as `null`'s uid with `PYTHONPATH=/src/src:/src`.
- Drop the page cache before any timing and before production starts (`/data/mirage/dropcache.sh` equivalent:
  `sync; echo 3 > drop_caches; echo 1 > compact_memory`, as `redeploy.sh release` does).

Shell used below (per host `h`, rank `r`; all paths host paths):

```sh
r=0                                          # 0..3 = spark-2a59, spark-33bb, spark-bc70, spark-c4e4
SRC=/home/null/tp4-agents/main/src           # the M5 tree on this host (bc70: the synced build tree)
IMAGE=sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe
OLD=/home/null/tp4-deploy/rank$r             # deployed stage: never modified by this runbook
STAGE=/home/null/tp4-deploy/rank$r-m5        # the M5 stage (a copy; the payloads stay where mounts.json says)
SNAP=/home/null/mirage-tp4/snapshots/pre-m5/rank$r
REL=/home/null/mirage-tp4/tp4-20261022-v1
SOURCE=FILL MANIFEST=FILL RECEIPT=FILL LITERALS=FILL BUILD_PLAN_OLD=FILL
BUILD_PLAN=/home/null/tp4-deploy/tp4-build-plan-m5.json
py() { docker run --rm --user 1000:1000 --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py
RD=runtime/experiments/deepseek_v41/tp4/rederive_profile.py
```

## 5. Procedure

Steps 2–9 run on every host in parallel (rank 0 last to start, as the frontend host). The service is stopped in
step 1 and started in step 11; expect 20–30 min of downtime (three 5 GB hashes of the resident pack per host,
one header scan of the source per phase, plus the ~4 min restart).

**1. Stop the service** (operator session): `bash runtime/experiments/deepseek_v41/tp4/tp4.sh "$CONF" stop`
(rank 0's user unit and the three follower containers; the TP2×PP2 rollback containers stay untouched).
Record the live rank-0 MemAvailable first (`tp4.sh "$CONF" status`).

**2. Snapshot** (every document, never a payload; plus the release's serve and target):

```sh
mkdir -p "$SNAP" && py $RD snapshot "$OLD" "$SNAP"      # refuses to overwrite a differing snapshot
cp -p "$REL/serve" "$REL/target.json" "$SNAP/"
OLD_BUILD_PLAN_SHA=$(python3 -c "import json;print(json.load(open('$OLD/control.json'))['build_plan_sha256'])")
OLD_PLAN_SHA=$(sha256sum "$OLD/model/plan.json" | cut -d' ' -f1)
sha256sum "$BUILD_PLAN_OLD" | grep -q "^$OLD_BUILD_PLAN_SHA " || echo "BUILD_PLAN_OLD is not the deployed Build plan"
```

**3. New frozen TP4 Build plan** (M6 Plans; metadata only, one header scan of the source):

```sh
py runtime/experiments/deepseek_v41/full_target_build/plan_build.py --tp-world 4 --source "$SOURCE" \
   --manifest "$MANIFEST" --output "$BUILD_PLAN"
# expect: a different sha256 than $OLD_BUILD_PLAN_SHA; ranks[*].plan_sha256 differ from the old plan;
# resident_views 1219 and resident_pack_bytes 4,967,370,752 unchanged (tests/test_deepseek_v41_tp4_build.py)
```

**4. The M5 stage as a copy** (5 GB resident pack + small files; placeholders are 0-byte; `cp -a`, never `cp -al`:
a hard link's ctime change breaks the old binding, first-deployment issue 2). Then remove the documents that
`put()` would refuse to replace (all in `$SNAP`):

```sh
[ ! -e "$STAGE" ] && cp -a "$OLD" "$STAGE"
rm "$STAGE"/{control.json,mounts.json,memory-budget.json,tp4-profile.json,activation.json,binding.json} \
   "$STAGE"/model/{plan.json,model.index.json}
# keep: model/resident/{index.json,resident.pack} (resealed in step 6), model/experts/rank$r/*, model/artifacts/*, byte-audit.json
```

**5. Re-prepare** (plan.json = the frozen M6 Plan of this rank, control.json):

```sh
py $BP --phase tp4-prepare --build-plan "$BUILD_PLAN" --rank $r --output "$STAGE" --source "$SOURCE"
```

**6. Reseal the Resident Package** (no source payload reads; hashes the 5 GB pack twice, before and after the
index rewrite; step 8 hashes it a third time — ~15 GB of local reads per host in all):

```sh
py $BP --phase tp4-reseal-resident --build-plan "$BUILD_PLAN" --rank $r --output "$STAGE" --source "$SOURCE" \
   --literals "$LITERALS" --shard-receipt "$RECEIPT" \
   --previous-build-plan-sha256 "$OLD_BUILD_PLAN_SHA" --previous-plan-sha256 "$OLD_PLAN_SHA"
# prints plan_sha256 (= sha256 of the new model/plan.json) and the new build_contract_sha256; views 1219,
# data_bytes 4,965,650,176, pack_bytes 4,967,370,752. A refusal means the pack is not the previous build of
# exactly the new Plan's views: stop, do not fall back to tp4-resident without understanding why.
```

**7. Re-assemble** (Expert index/placeholder unchanged and re-verified, rank 0's Engram descriptors re-put
identically, model.index.json, mounts.json, memory-budget.json, tp4-profile.json with the M5 pins):

```sh
PACK=$(python3 -c "import json;print([m for m in json.load(open('$SNAP/mounts.json'))['mounts'] if m['target'].endswith('experts.pack')][0]['source'])")
ENGRAM=()
[ $r = 0 ] && ENGRAM=(--shard-receipt "$RECEIPT" --engram-host-dir "$(python3 -c "import json,os;print(os.path.dirname([m for m in json.load(open('$SNAP/mounts.json'))['mounts'] if 'artifacts/' in m['target']][0]['source']))")")
MEM_TOTAL=$(python3 -c "import json;print(json.load(open('$SNAP/tp4-profile.json'))['derivation_inputs']['mem_total_bytes'])")
py $BP --phase tp4-assemble --build-plan "$BUILD_PLAN" --rank $r --output "$STAGE" --source "$SOURCE" \
   --expert-index "$STAGE/model/experts/rank$r/index.json" --expert-pack "$PACK" \
   --mem-total "$MEM_TOTAL" "${ENGRAM[@]}"          # the deployed profile's value (exp7 kept derivation_inputs verbatim); --dspark-reserve defaults to the M5 pin
py $RD check "$STAGE" "$SNAP"                       # profile delta; admission "skipped" until step 8
```

**8. Re-bind inside a container with mounts.json applied** (writes binding.json and activation.json). The
Expert pack and rank 0's Engram shards (77 GB+) are not re-hashed: `--prior-binding` takes the (sha256, bytes,
inode identity) rows out of the old receipt's `files` list (`_prior_records`: no re-stat of the old stage, no
root check) and `bind_with_inheritance` accepts a large payload only if its current identity equals such a row.
The identities match because the same host files are bind-mounted (same device, inode, mtime, ctime); the
resident pack is a new inode in the copied stage and is re-hashed (its role is always hashed anyway). Small
files are hashed. A "large payload is not a previously verified inode" refusal means a mount source differs
from the deployed stage's mounts.json: stop and compare.

```sh
MOUNTS=$(python3 -c "
import json; s='$STAGE'
for m in json.load(open(s+'/mounts.json'))['mounts']: print('--mount type=bind,src=%s,dst=%s/%s,readonly' % (m['source'], s, m['target']))")
docker run --rm --user 1000:1000 --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
  -v "$SRC:/src:ro" -v /home/null:/home/null $MOUNTS -w /src --entrypoint python3 "$IMAGE" $BP --phase tp4-bind \
  --build-plan "$BUILD_PLAN" --rank $r --output "$STAGE" --prior-binding "$OLD/binding.json"
```

**9. Check** (allow-listed delta + complete re-derivation + the Python mirror of the native admission):

```sh
py $RD check "$STAGE" "$SNAP" --mem-total "$(awk '/MemTotal/{print $2*1024}' /proc/meminfo)"
```

Expected in the JSON: `resident_states [4, 3]`, `demand_slots [41, 44]`, `dspark_reserve_bytes [0, 2368809576]`,
`terms.runtime_state_bank [13566125562, 10197012273]` (the old value is 30,720 B lower on the deployed pre-M6
Plans), `terms.checkpoints [105349120, 84279296]`, `terms.dspark_drafter_reserve [0, 2368809576]`,
`headroom_delta_bytes 1021374047`, `rule_h.headroom_bytes` → 4,420,843,889 (rank 0) / 6,492,222,321 (ranks 1–3),
`plan.changed true`, `plan.appended_node {main_hidden, 207, deepseek_v41.main_hidden.tp4_local.v1}`,
`plan.new_buffer.bytes 30720`, `plan.liveness_extended` = `activation.layer.{36,37,38}.output`,
`admission.expert_slots 15360`. Any `error` stops the procedure.

**10. New target and release** (operator session; `redeploy.sh release` does these steps with the stages fixed —
here the stages change, so run them explicitly):

1. The new serve to every host as `$REL/serve.new` (`redeploy.sh release` step 1: bc70 build tree → ring → peers).
2. `tp4_target.py` reads only small files, and every document it reads was produced on bc70 (§5b):
   `m5_rebind_bc70.sh target $REL/serve.new` writes `/home/null/tp4-release/target-m5.json` from the four bc70
   work stages (their `activation.json` = the profile's activation, the very bytes `tp4-bind` writes on the
   hosts; targets are immutable, so a new path). Compare the three digests each `m5_rebind_host.sh` printed
   (`activation.json`, `model.index.json`, `profile_sha256`) with the target's `activation_sha256[r]`,
   `package_sha256[r]`, `profile_sha256[r]` before shipping it. (With every phase run on the hosts, as in §5,
   copy each host's `control.json`, `tp4-profile.json`, `activation.json`, `model/{plan.json,model.index.json}`,
   `model/experts/rank$r/index.json` to bc70 instead and run `tp4_target.py` on those.)
3. Copy `target-m5.json` to every host and re-check each stage against the real target:
   `py $RD check "$STAGE" "$SNAP" --target /home/null/tp4-release/target-m5.json`.
4. On every host: `mv $REL/serve.new $REL/serve`; `mv $REL/target.json $REL/target.prev.$(date +%s).json`;
   `cp target-m5.json $REL/target.json`; in `tp4.conf`: `STAGES=(/home/null/tp4-deploy/rank0-m5 … rank3-m5)`
   and `RESIDENT_STATES=3` (tp4/integration a911045: the launcher takes the bank count from the conf; the
   pre-M5 serve/stages need 4).
5. Operator session: `tp4.sh "$CONF" remove && tp4.sh "$CONF" prepare && tp4.sh "$CONF" create` (`prepare`
   rewrites the frontend config with `MIRAGE_CURSOR_MAX_ACTIVE=3` and the rank env with
   `MIRAGE_SESSION_RESIDENT_STATES=3 MIRAGE_V41_RESIDENT_STATES=3` from `RESIDENT_STATES`; `create` mounts the
   `-m5` stages), drop caches on every host, start followers 3 → 1 then rank 0's unit, wait for `/healthz`
   (`redeploy.sh release` step 3 verbatim).

**11. Verify the running service.**

- Each rank's start log: `V4.1 TP4 rank r Rule H: mem_total=130560000000 … fixed_steady=28385634447` (rank 0;
  `27314256015` ranks 1–3) `… expert_slots=15360+384 … headroom=4420843889` (rank 0; `6492222321` ranks 1–3).
- What `check` cannot see and the serve/frontend verify at start: the serve accepts `MIRAGE_SESSION_RESIDENT_STATES=3`
  (fails: "V4.1 TP4 serves 3 resident banks …"), the session has four outputs (M6 serve on M6 stages; an old
  serve or an old stage fails "V4.1 session service ports differ"), and the frontend starts with
  `MIRAGE_CURSOR_MAX_ACTIVE=3` accepted (`resolve_active_limit` rejects a limit above the bank count: a stale
  `frontend-config.json` from before `tp4.sh prepare` fails here). `/healthz` ok implies all three.
- `tp4.sh "$CONF" status`: MemAvailable ≥ 16 GiB on every rank after the first warm prompt; compare rank 0 with
  the value recorded in step 1 (expected ≈ +1.0 GB).
- `autoresearch/harness.py measure --label m5-rebind` (output identity vs `reference_outputs.json`, tool call,
  18K needle, Rule H floor); decode speed should be unchanged within noise (M5 moves no kernel).
- Three concurrent sessions run; a fourth queues (`MIRAGE_CURSOR_MAX_ACTIVE=3`) — the behaviour the user chose.
- A verify span (W0 prompt-lookup, `MIRAGE_V41_SPECULATE=1` in a test window) now gets three span sets:
  `span_sets()` = 3 (visible in the prefill trace with `MIRAGE_V41_PREFILL_TRACE=1`).

## 5b. The flow for this deployment: bc70 derives, every host binds

Host facts (integrator, 2026-10-23): spark-2a59 (rank 0) has no official 1017 copy and 237 GB free. spark-bc70
built all four stages and still holds the first build: `/home/null/tp4-pkg/rank{0..3}` (each with
`model/resident/resident.pack` 4.7 GB, `model/experts/rank$r/index.json`, `control.json`, pre-exp7 documents:
`demand_slots` 1), `/home/null/tp4-pkg/colsplit4/rank{0..3}/experts.pack` (73 GB each), the official source
`/home/null/models/DeepSeek-V4.1-Flash-1017` (with Engram shards 47/48), the old frozen Build plan
`/home/null/tp4-pkg/tp4-build-plan.json` (sha256 `78c86726…` = the deployed `control.json` pins), the all-shards
receipt `/home/null/tp4-pkg/shards.json`, `/home/null/tp4-pkg/literals`, the manifest
`/home/null/dsv41-sglang/official-1017-manifest.json`. Deployed `mounts.json` sources: `experts.pack` →
`/home/null/tp4-deploy/experts/rank$r.pack` on every host; rank 0's Engram shards →
`/home/null/tp4-deploy/engram/model-0004{7,8}-of-00048.safetensors`. Hosts cannot ssh each other; the ring
(`ringcopy.py`) carries bulk, the devcontainer link (~10 KB/s up) carries tiny files only.

So: §5 steps 3–7 run **on bc70 for all four ranks** against copies of `/home/null/tp4-pkg/rank$r`
(`m5_rebind_bc70.sh`), the resulting documents travel to each host, and §5 steps 8–9 run **on each host**
against a copy of its deployed stage (`m5_rebind_host.sh`). Both scripts are in `runtime/experiments/deepseek_v41/tp4/`,
fail closed, and never touch `/home/null/tp4-deploy/rank$r` or the service.

### 5b.1 Is bc70's `tp4-pkg/rank$r` the deployed stage's package?

The deployed stages were shipped from bc70 and then re-derived in place by exp7 (`tp4-profile.json`,
`activation.json` only), so the **package** (`model/`) should be byte-identical and the documents differ only in
the exp7 fields. Verify, not assume (the bc70 script does all of it when given the deployed `binding.json`):

1. `control.json` of `tp4-pkg/rank$r`: `build_plan_sha256` == `sha256sum tp4-build-plan.json` == `78c86726…` ==
   the deployed `control.json`'s (`verify_origin`).
2. Package documents against the deployed `binding.json` (`files[].relative_path` → `content_sha256`): `plan.json`,
   `resident/index.json`, `model.index.json`, `experts/rank$r/index.json`, rank 0's two Engram descriptors. The
   deployed `binding.json` is a few KB per rank: fetch it from each host to the devcontainer and push it to bc70 as
   `/home/null/tp4-pkg/m5/deployed/rank$r/binding.json`. Without it the script refuses (`ALLOW_UNVERIFIED=1`
   overrides; do not).
3. The resident pack: `resident/index.json` equal (item 2) pins `pack_sha256`; the reseal on bc70 hashes bc70's
   pack against it, and the host script requires the bundled (resealed) index's `pack_sha256` to equal the deployed
   index's and the host `tp4-bind` re-hashes the host's pack against it. The 73 GB Expert packs are not touched:
   the Expert index is equal (item 2) and the host inherits the pack's identity from its own prior binding.
4. The old Build plan: `tp4-pkg/tp4-build-plan.json` sha256 must equal every rank's `control.json`
   `build_plan_sha256` (the script's `--previous-build-plan-sha256`).

### 5b.2 `mounts.json`: what covers `source`, and why no rewrite is needed

Nothing hashes `mounts.json`. It is not a package file (`binding.json` binds the files under `model/`), not in
`target.json`, not in the profile; the native admission and its Python mirror only require the file to exist;
`tp4-bind` reads it for `kind` and `model_index_sha256 == root`; `tp4.sh preflight/create` consume `source`
(must exist with `bytes`; bind-mounted onto `$STAGE/<target>`). The per-mount `bytes`/`sha256` come from the
Expert index and the frozen Engram tables (host-independent). Rewriting `source` to the host's paths would
therefore be safe — but it is unnecessary: `tp4-assemble` records `--expert-pack` and `--engram-host-dir`
verbatim (no existence check), so bc70 assembles with the **deployed hosts' paths**
(`--expert-pack /home/null/tp4-deploy/experts/rank$r.pack`, rank 0 `--engram-host-dir /home/null/tp4-deploy/engram`),
and the host script requires the new `mounts.json` to equal the deployed one in `(source, bytes, sha256)` per
target before binding.

What `tp4-bind` checks (`bind_with_inheritance` with `--prior-binding $OLD/binding.json`): for every package
file (plan, resident index, resident pack, Expert index, Expert pack, rank 0's Engram descriptors and shards)
`fstat` size == the index's bytes; files ≤ 64 MiB and the `resident-pack` role are hashed (sha256 == the
index's); any other large payload (Expert pack 73 GB, Engram shards) must match a `(sha256, bytes,
LocalFileIdentity(device, inode, size, mtime_ns, ctime_ns))` row of the prior receipt; identities must not
change during the bind. The prior rows were recorded inside the first bind container on the same host files,
so bind-mounting the same host paths reproduces them; the resident pack in the `-m5` copy is a new inode and is
hashed regardless. A refusal "large payload is not a previously verified inode" means a mount source differs
from the deployed stage's.

### 5b.3 What ships, and the minimal M5 code for the hosts

From bc70 to host r (`m5_rebind_bc70.sh` writes `/home/null/tp4-pkg/m5/ship/rank$r-docs.tgz` + `.sha256`,
~1–3 MB): `control.json`, `mounts.json`, `memory-budget.json`, `tp4-profile.json`, `model/plan.json`,
`model/model.index.json`, `model/resident/index.json` (resealed), rank 0's `model/artifacts/engram-layer{1,14}.json`
(unchanged; the host script compares rather than installs them), `tp4-build-plan-m5.json`, and the sha256
manifest `rank$r-docs.manifest`. Not shipped: `experts/rank$r/index.json` (unchanged; its digest is checked
against the bundle's `model.index.json`), `byte-audit.json`, any payload.

Hosts' M5 code: `tp4-bind` imports `runtime.experiments.deepseek_v41.full_target_build.{build_package,plan_build}`,
`runtime.experiments.deepseek_v41.layer0_ffn.build_package` and a wide slice of `mirage` (model package/binding/
activation, resident build, rule H, the V4.1 adapters); `rederive_profile.py` adds the admission mirror. Ship the
whole `src/mirage` plus the three experiment directories (no `__init__.py` is needed; `runtime` is a namespace
package), from the integrator's checkout of the merged tree:

```sh
git archive HEAD src/mirage runtime/experiments/deepseek_v41/full_target_build \
    runtime/experiments/deepseek_v41/layer0_ffn runtime/experiments/deepseek_v41/tp4 | gzip -9 > m5-src.tgz   # ~430 KB
# on each host: mkdir -p /home/null/tp4-agents/m5/src && tar xzf m5-src.tgz -C /home/null/tp4-agents/m5/src
```

Transport: bc70 → spark-33bb and spark-c4e4 directly over the ring, → spark-2a59 via spark-c4e4 (the path
`redeploy.sh release` uses for the serve), `ringcopy.py serve`/`fetch` as for the first deployment, checking
`sha256sum -c rank$r-docs.tgz.sha256` on arrival; the 430 KB source archive and the few-KB `binding.json`
files can go over the devcontainer link.

### 5b.4 The commands

**A. Devcontainer (tiny files).** For ranks 0, 1, 3 fetch `/home/null/tp4-deploy/rank$r/{binding.json,tp4-profile.json}`
from the host (down is fast) and push them to bc70 as `/home/null/tp4-pkg/m5/deployed/rank$r/` (binding.json a few
KB; tp4-profile.json ~2 MB, a few minutes each at 10 KB/s — or over the ring); rank 2's are local on bc70:
`cp -p /home/null/tp4-deploy/rank2/{binding.json,tp4-profile.json} /home/null/tp4-pkg/m5/deployed/rank2/`. Both are
**required**: the profile's `derivation_inputs` (`mem_total_bytes`, `resident_pack_bytes`, `resident_device_copy`)
are what bc70 re-derives from — exp7 re-derived from them verbatim and the hosts' MemTotal may not be the pin,
or equal across hosts — and `check` compares against the deployed profile; the binding's digests prove
`tp4-pkg/rank$r` is the deployed package (5b.1). Push `m5-src.tgz` to every host and unpack it at
`/home/null/tp4-agents/m5/src` (verified locally: `rederive_profile.py check` and `build_package.py --phase
tp4-bind` import and run from exactly that archive). bc70's own tree `/home/null/tp4-agents/main/src` must be at
the merged M5 commit (`redeploy.sh build` syncs it).

**B. bc70 (service may still run; nothing here touches it):**

```sh
cd /home/null/tp4-agents/main/src && bash runtime/experiments/deepseek_v41/tp4/m5_rebind_bc70.sh 0 1 2 3
```

Per rank: `verify_origin` (5b.1), `cp -a /home/null/tp4-pkg/rank$r /home/null/tp4-pkg/m5/rank$r` (4 × 4.7 GB on
bc70), snapshot of the first build's documents under `/home/null/tp4-pkg/m5/snapshots/pre-m5/rank$r`, removal of
the `put()`-protected documents, `plan_build.py --tp-world 4` (once, `/home/null/tp4-pkg/m5/tp4-build-plan-m5.json`),
`tp4-prepare`, `tp4-reseal-resident` (`--previous-build-plan-sha256 78c86726… --previous-plan-sha256 <old plan>`),
`tp4-assemble --expert-pack /home/null/tp4-deploy/experts/rank$r.pack --mem-total <deployed derivation_inputs.mem_total_bytes>`
(+ `--no-device-copy` if the deployed profile says so; + rank 0 `--shard-receipt /home/null/tp4-pkg/shards.json
--engram-host-dir /home/null/tp4-deploy/engram`), `rederive_profile.py check` against the deployed profile
(admission skipped: no binding on bc70; the host's `check` is the decisive one), the bundle. Expected `check`
output as §5 step 9. The script refuses a `tp4-pkg/rank$r` holding any file above 64 MiB other than the
resident pack (a real pack would be copied), and a deployed profile derived from another Plan than
`tp4-pkg/rank$r`'s. Environment overrides:
`SRC IMAGE PKG WORKROOT SOURCE MANIFEST RECEIPT LITERALS BUILD_PLAN_OLD DEPLOY_PACKS DEPLOY_ENGRAM DEPLOYED`.

**C. Each host (service stopped, §5 step 1 first; rank order 3, 2, 1, 0 or in parallel):**

```sh
cd /home/null/tp4-agents/m5/src && bash runtime/experiments/deepseek_v41/tp4/m5_rebind_host.sh $r /home/null/tp4-deploy/ship/rank$r-docs.tgz
```

It snapshots `/home/null/tp4-deploy/rank$r` → `/home/null/mirage-tp4/snapshots/pre-m5/rank$r` (+ `serve`,
`target.json`), copies the stage to `/home/null/tp4-deploy/rank$r-m5` without the protected documents, verifies
the bundle (manifest, rank/host, Build plan digest, Expert index pin, resident `pack_sha256` equal to the
deployed index's, rank 0's Engram descriptors equal), installs the documents, requires the mount sources to exist
with the recorded sizes and to equal the deployed `mounts.json`, then binds and checks. The bind command it runs
(rank 0 has three mounts, ranks 1–3 one):

```sh
docker run --rm --user 1000:1000 --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
  -v /home/null/tp4-agents/m5/src:/src:ro -v /home/null:/home/null \
  --mount type=bind,src=/home/null/tp4-deploy/experts/rank$r.pack,dst=/home/null/tp4-deploy/rank$r-m5/model/experts/rank$r/experts.pack,readonly \
  --mount type=bind,src=/home/null/tp4-deploy/engram/model-00047-of-00048.safetensors,dst=/home/null/tp4-deploy/rank0-m5/model/artifacts/model-00047-of-00048.safetensors,readonly \  # rank 0 only
  --mount type=bind,src=/home/null/tp4-deploy/engram/model-00048-of-00048.safetensors,dst=/home/null/tp4-deploy/rank0-m5/model/artifacts/model-00048-of-00048.safetensors,readonly \  # rank 0 only
  -w /src sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe \
  python3 runtime/experiments/deepseek_v41/full_target_build/build_package.py --phase tp4-bind \
    --build-plan /home/null/tp4-deploy/tp4-build-plan-m5.json --rank $r --output /home/null/tp4-deploy/rank$r-m5 \
    --prior-binding /home/null/tp4-deploy/rank$r/binding.json
```

(The Engram `dst` paths are `$STAGE/<mounts.json target>`; the script derives them from `mounts.json`, as
`tp4.sh create` does.) Then `rederive_profile.py check $STAGE $SNAP --mem-total <host MemTotal>` — expected as §5
step 9 (`demand_slots [41, 44]`, admission `expert_slots 15360`, headroom per §2) — and the three digests for the
target.

**D. bc70, then every host:** `m5_rebind_bc70.sh target $REL/serve.new` → `/home/null/tp4-release/target-m5.json`;
compare its `activation_sha256[r]`, `package_sha256[r]`, `profile_sha256[r]` with step C's digests; ship the target
(tiny) to every host; `py $RD check $STAGE $SNAP --target …/target-m5.json` per host; release as §5 step 10.4–10.5
(`tp4.conf`: `STAGES` → the `-m5` directories, `RESIDENT_STATES=3`); verify as §5 step 11. Rollback as §6.

## 6. Rollback (binary, stages, launcher env and target together)

The old stages were never modified, so rollback is a pointer flip:

```sh
# operator session (tp4.sh runs locally, as redeploy.sh runs it)
bash runtime/experiments/deepseek_v41/tp4/tp4.sh "$CONF" stop
# every host: the pre-M5 serve and target from the snapshot
ssh null@$h "cp -p $SNAP/serve $REL/serve && cp -p $SNAP/target.json $REL/target.json"
# tp4.conf: STAGES back to /home/null/tp4-deploy/rank{0..3} and RESIDENT_STATES=4 (the pre-M5 serve pins four
# banks and the pre-M5 frontend config needs MIRAGE_CURSOR_MAX_ACTIVE=4; the launcher reads both from the conf)
bash runtime/experiments/deepseek_v41/tp4/tp4.sh "$CONF" remove && bash … "$CONF" prepare && bash … "$CONF" create
# then drop caches and start as in step 10.5
```

Do not copy snapshot documents back into `$OLD`: it was never changed (copying would give its small files new
inode identities and invalidate its binding). The `-m5` stage directories can stay for a retry; delete them only
after the user confirms.

## 7. Notes for the integrator

- Everything the serve checks is in two places that must agree: `deepseek_v41_tp_profile.py` /
  `deepseek_v41_tp4_admission.py` (Python) and `tp4_expert_format.hpp` / `tp_group_target.cpp` (native). The
  native fixture test `serve/tests/tp_group_target_test.cpp` carries the M5 documents and rejects the pre-M5
  ones; it is part of `redeploy.sh gates`.
- `v41_serve.cpp`'s `pipeline_environment` `equal("MIRAGE_SESSION_RESIDENT_STATES","4")` checks are the TP2×PP2
  pipeline's and are unchanged (the TP2 rollback keeps four banks); the `--joint-decode-gate` `== 4` is TP2-era
  and unchanged. TP2 and pipeline profiles are byte-identical (their budget term list has no
  `dspark_drafter_reserve`; the note change applies to the TP4 term only).
- If `tp4-reseal-resident` refuses, the fallback that re-reads payloads is `tp4-resident` into an **empty**
  `model/resident/` (it rebuilds the 5 GB pack from the resident source shards, ~5 GB of reads); the result must
  reproduce the frozen byte audit. Only do this after understanding the refusal.
- Raising the reserve later (M9 measurement) is this same cascade with a new `TP4_DSPARK_RESERVE_BYTES` /
  `tp4::dspark_reserve_bytes` pair; without a Plan change `rederive_profile.py derive` replaces steps 3–7.
