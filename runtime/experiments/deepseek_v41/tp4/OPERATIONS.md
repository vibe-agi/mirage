# DeepSeek-V4.1 on our four Sparks: operations notes (node-0, node-1, node-2, node-3)

One `mirage_deepseek_v41_serve` per host at `MIRAGE_V41_TP_WORLD=4`
(docs/plans/deepseek-v41-tp4-dspark.md): rank 0 on node-0 serves the
existing frontend over stdio, ranks 1-3 follow rank 0's commands over the
session star. The deployed service starts on boot (see Persistence); day-to-day
operation is in "Production operations" below.

| Rank | Host | Session-star link (rank 0 side, follower side) |
| --- | --- | --- |
| 0 | node-0 | leader: connects to every follower |
| 1 | node-1 | 198.51.100.11 -> 198.51.100.21 (direct cable) |
| 2 | node-2 | 198.51.100.11 -> 198.51.101.31 (no cable: forwarded by node-1) |
| 3 | node-3 | 198.51.103.11 -> 198.51.103.41 (direct cable) |

Port 19610 carries the bootstrap of the NCCL identities, 19611 the session
link; followers listen. NCCL itself bootstraps over `wlP9s9` and moves data on
the ring with the patched 2.30.7 (`tp4-ring.env`).

## Files

- `mirage_cluster.py` + `CLUSTER.md` - the cluster file (`mirage.cluster.v1`, one JSON file: machines in rank
  order, ring cables, paths, image, frontend, API key file) and its CLI: `validate`, `check` (read-only ssh
  probes), `render` (the confs below), `status`, `persist`, `topology M`. Nothing else names a host or path.
- `tp4.sh CONF COMMAND` - preflight, prepare, create, cutover, start, status, stop, rollback, remove
  (`DRY_RUN=1` prints every state-changing host command; `tp4_dry_run_test.sh` checks it host-free).
- `tp4.conf.example` - a hand-written conf showing the keys (the dry-run test's input); real confs are rendered.
- `tp4-ring.env` - NCCL ring environment template; `prepare` fills in the conf's three cluster lines
  (`NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`, `NCCL_IB_SUBNET_PREFIX_LEN`) and copies it into the release.
- `tp4_target.py` - writes the `mirage.v41.tp-group-target` from the four rank stages and the serve binary.
- `mirage_packages.py` + `PACKAGES.md` + `packages/` - `mirage_cluster.py build-packages CLUSTER.json`: the official
  checkpoint (committed manifest) -> every rank stage of the topology on its host, verified, bound, and checked
  against the 4-Spark reference payload digests.

## What the serve checks at world 4 (before NCCL, at activation, at readiness)

- The target (`serve/tp_group_target.hpp`): official 1017 checkpoint, MXFP4
  colsplit4 Experts (`deepseek_v41.fp4_routed_expert.colsplit4.v1`,
  `mirage.mxfp4.sm121.colsplit4.v1`, 5,050,368 B slots), one package,
  activation and profile digest per rank, `release_build_id` = SHA-256 of the
  running serve executable.
- The rank stage: TP4 graph `...-tp4-rank{r}` with the tp4 rank-local kernels,
  40 colsplit4 domains, the rank's 15,360-block Expert index, Engram row
  stores on rank 0 only, three resident 1M banks (M5; four before), the
  2,649,623,144 B DSpark drafter reserve (M12; M5: 2,368,809,576), 44 Expert demand slots, and the
  rank's Rule H recomputed in C++ (every block resident, 8 GiB OS floor +
  8 GiB reserve). Re-deriving a deployed stage after a profile-code change:
  `rederive_profile.py` and `docs/plans/deepseek-v41-dspark-m5-rebind.md`.
- NCCL: exactly one `libnccl.so.2.30.7` mapped, version 23007, and the ring
  settings of `tp4-ring.env`.
- Rule H: CUDA context + NCCL connections + R4 staging (4 x 8 MiB) measured
  against the budget's `cuda_context_collectives` term; all 15,360 blocks
  prewarmed with the ready/read-failure counters checked; MemAvailable >= 16
  GiB on every rank after activation, and on rank 0 plus every follower
  (combined health) after the warm-up.

## Host prerequisites (operator, root; not done by tp4.sh)

1. Patched NCCL on every host: `/home/mirage/tp4-ring/bin/lib/libnccl.so.2.30.7`
   (sha256 `4950b7609feb1d9c57247559c1b585fd0b75036e4bd364d97e05e3e962f5a24e`,
   `libnccl.so.2` -> it). Present on all four hosts as of 2026-10-21.
2. `/dev/infiniband/uverbs0..3` and `rdma_cm` on every host (present); the
   containers get all five (today's get uverbs0/1 only).
3. Rank 2 reachability through node-1: our instance of CLUSTER.md "Relays" (the generic recipe and how to
   make it persistent; ours is persistent, see Persistence below). By hand:

   ```sh
   # node-0 (rank 0)
   ip route add 198.51.101.0/24 via 198.51.100.21 dev enp1s0f0np0
   # node-2 (rank 2)
   ip route add 198.51.100.0/24 via 198.51.101.21 dev enp1s0f1np1
   # node-1 (forwarder): Docker sets ip_forward=1 and FORWARD policy DROP
   sysctl -w net.ipv4.ip_forward=1
   iptables -I FORWARD 1 -i enp1s0f0np0 -o enp1s0f1np1 -s 198.51.100.0/24 -d 198.51.101.0/24 -j ACCEPT
   iptables -I FORWARD 1 -i enp1s0f1np1 -o enp1s0f0np0 -s 198.51.101.0/24 -d 198.51.100.0/24 -j ACCEPT
   ```

   Without sudo, a privileged host-network container can install the same
   rules (`docker run --rm --privileged --network host --user 0:0 --entrypoint /bin/sh IMAGE -c '...'`).
   `tp4.sh preflight` pings both directions and prints `ip route get`.
4. Rank stages built by M2's `tp4-*` phases from the hash-verified official
   checkpoint on each rank's host, rank 0's Engram table shards on node-0,
   and the tokenizer (`c90dfa01...`) of the official checkpoint on node-0.

## Deployment topologies

Status and measurements of every machine count: README "Sizes" and "Results" (the one status table). Our
production is the 4-Spark row (release gate: `docs/reports/2026-10-27-tp4-release.md`). Every machine count
produces exactly the TP4 output bits (user decision 2026-10-27: four virtual ranks hosted on fewer machines, or
TP4 groups in pipeline stages); the layouts are in CLUSTER.md "Topology", the plan in
`docs/plans/2026-10-27-tp-world-n.md`. A row moves to "tested" only with a gate run on real hosts.

## Production operations (since 2026-10-27)

What runs: the serve copied to `/home/mirage/mirage-tp4/tp4-20261022-v1` on every host, with the stages in
`ops/production.conf` and its opt-in switches (`EXTRA_RANK_ENV`: DSpark with the H8 drafter, joint verify of two
banks, RDMA one-hop gather with PDL launches (`MIRAGE_V41_RDMA_PDL=1`, since 2026-11-04), the drafter's mHC
projection on its bit-identical 48-CTA twin instead of cuBLAS (`MIRAGE_V41_DSPARK_MHC_SN=1`, since 2026-11-05),
go-word, multi-token cursor, colsplit4 shared split). `MIRAGE_V41_MHC_SPLIT_TWIN=1` (the Sinkhorn split's PDL
twin, proven identical) exists and stays off: +0.55 % measured, under the 1 % rule. Since KV6 (2026-11-01) the serve and the frontend are built on node-2 in the
bootstrap tree `/home/mirage/mirage-q/work/build/mirage` (`build.sh <targets>`, incremental, under a minute;
released with `SERVE_PATH=<its out/native/.../mirage_deepseek_v41_serve> redeploy.sh release`); its `src` is the
release commit's tree plus nothing else: snapshot it (`source-pre-*.tar`) before applying an experiment patch and
reverse the patch after a discard. `/home/mirage/tp4-agents/main` (`redeploy.sh build`) is behind and not the
production builder. The release record is `docs/reports/2026-11-05-tp4-release.md` (before:
`docs/reports/2026-11-04-tp4-release.md`, `docs/reports/2026-10-27-tp4-release.md`).

| File | Use |
| --- | --- |
| `ops/cluster.example.json` | our four Sparks as a cluster file: the source of `ops/production.conf` |
| `ops/production.conf` | the live conf, rendered from `ops/cluster.example.json` (a test keeps them equal); every start copies it to rank 0's `PERSIST_DIR/tp4.conf` |
| `autoresearch/redeploy.sh` | `build`, `release`, `restart`, `snapshot NAME`, `restore NAME`, `gates`, `tests` |
| `ops/gate.sh LABEL` | the release gate (harness, joint identity, long context, stream pause, 44 replays, health) |
| `ops/hold_gpu_locks.sh SECONDS\|release` | keep agents/benches off the GPUs during a window |
| `ops/traces.sh on\|off\|collect LABEL` | per-rank span/collective/speculation trace lines |
| `autoresearch/arm.sh LABEL "ENV=V"` | one same-binary A/B arm: restart with extra rank env, warm-up, 3 clean harness + 2 clean sampled runs |
| `autoresearch/clean_runs.py`, `sampled_runs.py` | harness / seeded sampled-probe runs that no outside request overlapped (another client's request halves a run's rate) |
| `gates/` | the probes `gate.sh` syncs to rank 0's `GATES_DIR` (replay references stay on the host); their endpoint comes from `MIRAGE_TP4_RELEASE` / `MIRAGE_TP4_SERVER_ADDR`, which `gate.sh` and `harness.py` set from the conf |

```sh
T=runtime/experiments/deepseek_v41/tp4
python3 $T/mirage_cluster.py render $T/ops/cluster.example.json --out /tmp/c && cmp /tmp/c/tp4.conf $T/ops/production.conf
$T/tp4.sh $T/ops/production.conf status       # unit, containers, NCCL, MemAvailable, /healthz
$T/autoresearch/redeploy.sh restart           # recreate containers from the conf (env change), ~1 min to ready
$T/autoresearch/redeploy.sh snapshot NAME     # before any release: serve, target, stage files, conf
$T/autoresearch/redeploy.sh build && $T/autoresearch/redeploy.sh gates && $T/autoresearch/redeploy.sh tests
$T/autoresearch/redeploy.sh release           # ~1 min downtime + readiness; then:
$T/ops/gate.sh LABEL                          # ~45 min; exit 0 = PASS
$T/autoresearch/redeploy.sh restore NAME      # rollback: refuses unless the snapshot's stages are the live ones
```

Rules: never build on node-2 or run any container beside a live rank (rank 2's Rule H floor is
16 GiB); drop caches before timing (every start does); the API key is read from the frontend config's
`from_file` and never printed; stopped containers are rollback material, never prune them.

Known gaps:
- The serve refuses `MIRAGE_V41_JOINT_VERIFY` together with `MIRAGE_V41_MAIN_HIDDEN_TRACE`; trace runs
  (drafter data) drop joint verify.
- `MIRAGE_V41_RESIDENT_METRICS_DIR` creates its file exclusively: with it set, move the old file aside
  before a restart or the unit's automatic restart fail-stops. Production does not set it.
- The H8 drafter reserve re-pin (2,649,623,144 -> 2,815,298,152 B, perf/d4-h8-on-1c3c166 c2b3b39) is
  not applied; it needs a stage re-derive window (`h8r_*.sh` on that branch). Until then the H8 drafter
  is 165,675,008 B over the stages' M12 reserve (the ranks log `within_reserve=0`), so Rule H's
  accounting is short by that much; the measured MemAvailable minimum is in the release record.
- node-2's `mirage-host-tuning` unit waits behind a hung `plymouth-quit-wait` job since the 2026-10-30
  boot (getty too): cpuidle 2-3 were applied by hand (2026-11-05) and are lost at the next reboot until that
  job is cleared. node-0 / node-1 lock GPU clocks at 2418 MHz, node-2 / node-3 do not (no speed effect, H2).
- The first unit start after a stop can fail with `cursor backend EOF during readiness`; `Restart=on-failure`
  brings it up 60 s later (~2 min to ready instead of ~1).
- `redeploy.sh gates` tests the production build since 2026-11-05: `GATE_OUT`, default the `out/native` of
  `SERVE_PATH` (the binary a release copies), else `SERVE_TREE/out/native` (default the bootstrap tree), each
  line in the conf's `IMAGE` with the GPU and `CHECKPOINT`, under `GPU_LOCK`, skipped below 22 GiB (a live
  rank). Before, it ran node-2's `/home/mirage/tp4-agents/main/gpu_gate.sh`, which hard-codes the old tree's
  binaries, and a failing line ended it silently. Checked so far with `DRY_RUN=1` and beside live ranks (every
  line SKIPs, exit 1); its first full run is at the next window. `redeploy.sh tests` still runs the old tree's
  `cpu_test.sh` and stops at its first failing line (not changed: it needs bootstrap.py and a window).
- R1's lazy event bracket relies on the device being idle around every captured or replayed gather (the drafter
  bridge's fence, completed sampler draws and Runtime steps): see the 2026-11-04 release record before overlapping
  a captured step with eager target work.
- `redeploy.sh snapshot` / `restore` read the stage files from the conf's `STAGES` (since the cluster file;
  before, a hard-coded path). A snapshot conf taken before the cluster file lacks the cluster keys (`SSH_USER`,
  NCCL lines, ops paths): `restore` adds them from the current conf (`redeploy.sh complete-conf FILE`).

## Commands

```sh
T=runtime/experiments/deepseek_v41/tp4
# The conf: rendered from the cluster file (CLUSTER.md; start from ops/cluster.example.json).
python3 $T/mirage_cluster.py check cluster.json              # read-only: ssh, GPU, memory, disk, docker, image, ring
python3 $T/mirage_cluster.py render cluster.json --out DIR
CONF=DIR/tp4.conf                   # one conf per deployment (both stages of a pipeline)
# Release on every host at RELEASE_DIR: serve, target.json, peer.key (600), seccomp.json
# (+ mirage-model-server on node-0). The target, from the four stages:
python3 $T/tp4_target.py --stage S0 --stage S1 --stage S2 --stage S3 --serve RELEASE_DIR/serve --output RELEASE_DIR/target.json
$T/tp4.sh $CONF preflight            # read-only; prints each rank's Rule H and live MemAvailable
DRY_RUN=1 $T/tp4.sh $CONF prepare    # review, then without DRY_RUN
DRY_RUN=1 $T/tp4.sh $CONF create     # review the four docker create lines, then without DRY_RUN
$T/tp4.sh $CONF cutover              # stops today's unit and containers (kept)
$T/tp4.sh $CONF start                # dropcache x4, start r3, r2, r1, then the frontend unit (rank 0)
$T/tp4.sh $CONF status               # unit, containers, mapped libnccl, MemAvailable, /healthz
$T/tp4.sh $CONF stop                 # TP4 only
$T/tp4.sh $CONF rollback             # only with a standing previous deployment in CURRENT_*; else redeploy.sh restore
$T/tp4.sh $CONF remove               # docker rm of this generation's stopped containers (a deletion)
```

Expected downtime: from `cutover` to TP4 readiness (four full Expert prewarms
in parallel, ~78 GB per rank, plus activation); a rollback restores today's
service in its usual start time.

Known gap: the frontend has no TP-group provenance variant yet, so the TP4
frontend runs without `MIRAGE_TARGET_MANIFEST`; the target is admitted
natively on every rank (and the serve logs its digest at readiness).

## Layer-range stages for pipelines of TP4 groups (plan A1)

`build-packages` runs this for 8 machines (PACKAGES.md "Topologies"); the commands below are the by-hand form
on our live stages.

`build_package.py --phase tp4-layer-range` derives rank r of pipeline stage s (layers
`[--layer-begin, --layer-end)`) from a full TP4 rank stage. The Plan is the exact node/operand/state
subset of the rank Plan (`deepseek_v41_tp4_pipeline`); the Resident views and Expert blocks are byte
copies of the parent's, each hashed against its parent record (`deepseek_v41_tp4_layer_range`). No link
is made and nothing is re-cut. The Expert pack is always copied: the package format allows no partial
reference (blocks must run contiguously to `pack_bytes`, the file size).

Which ranges are legal follows from the Plan. Layer 20's compressed KV, index keys and candidates are
read by every layer from 21 to 39, so session state allows only the boundaries 1, 2, 8, 14 and 20.
Stage 0 must hold both Engram layers (1 and 14), which leaves boundary 20 alone: **P = 2 as [0, 20) +
[20, 40)** is the only pipeline. With `--dspark`, the last stage must also hold layers 37 to 39.

Rule H per stage process, using the 1017 rank Plans with the pinned MemTotal of 130.56 GB:

| Stage, rank | Experts | Headroom, one process per Spark | Headroom, two per Spark (4 Sparks), 1 bank + ring |
| --- | --- | --- | --- |
| 0 [0, 20), rank 0 | 38.79 GB (7,680 blocks) | 52.04 GB | 1.57 GB |
| 0 [0, 20), ranks 1-3 | 38.79 GB | 54.11 GB | 3.64 GB |
| 1 [20, 40) + DSpark reserve | 38.79 GB | 53.48 GB | 1 bank, no ring, DSpark: 2.80 / 4.87 GB |

With today's three 1M banks, two stage processes do not fit on one Spark. Use `--resident-states 1`, or
`--resident-states 2 --stream-slots 0`, and pass the sibling's footprint as `--co-tenant-bytes`. The
derived profile charges it as external baseline, so the OS floor and reserve count once per host.

(4, 2) on the four Sparks: on each host r, stage 0 rank r and stage 1 rank r, derived from that host's
live stage. The copies are about 85 GB per host. Run them in a window and drop the caches afterwards:

```sh
B=runtime/experiments/deepseek_v41/full_target_build/build_package.py
R=0                                              # this host's rank (node-0=0, node-1=1, node-2=2, node-3=3)
PARENT=/home/mirage/tp4-overlay-1017-20261022/rank$R
OUT=/home/mirage/tp4-pp2-1017; mkdir -p $OUT/stage0 $OUT/stage1
S0="--stages 2 --stage 0 --layer-begin 0 --layer-end 20 --output $OUT/stage0/rank$R"
S1="--stages 2 --stage 1 --layer-begin 20 --layer-end 40 --output $OUT/stage1/rank$R"
K="--resident-states 1"                          # two stage processes per Spark (table above)
# 1. sizes and footprints, nothing written:
PYTHONPATH=src python3 -B $B --phase tp4-layer-range --rank $R --parent-stage $PARENT $S0 $K --dry-run
PYTHONPATH=src python3 -B $B --phase tp4-layer-range --rank $R --parent-stage $PARENT $S1 $K --dry-run
# 2. derive both, each charged with the other's footprint_bytes:
PYTHONPATH=src python3 -B $B --phase tp4-layer-range --rank $R --parent-stage $PARENT $S0 $K --co-tenant-bytes F1
PYTHONPATH=src python3 -B $B --phase tp4-layer-range --rank $R --parent-stage $PARENT $S1 $K --co-tenant-bytes F0
/data/mirage/dropcache.sh
# 3. bind (hashes the new packs). Stage 0 rank 0 runs inside the container with its mounts.json applied
#    (the Engram shards) and inherits the parent's binding for those shards:
PYTHONPATH=src python3 -B $B --phase tp4-bind --rank $R --build-plan BUILD_PLAN --output $OUT/stage0/rank$R \
  $( [ $R = 0 ] && echo --prior-binding $PARENT/binding.json )
PYTHONPATH=src python3 -B $B --phase tp4-bind --rank $R --build-plan BUILD_PLAN --output $OUT/stage1/rank$R
# 4. one group target per pipeline stage (the four ranks' stage directories, as for today's target):
python3 runtime/experiments/deepseek_v41/tp4/tp4_target.py --stage .../stage0/rank0 ... --stage .../stage0/rank3 \
  --serve RELEASE_DIR/serve --output RELEASE_DIR/target-stage0.json     # likewise target-stage1.json
```

`tp4-bind` needs `--build-plan` (the CLI requires it for TP4 phases), but the phase never reads it.
A stage derived with `--dspark` (last stage only) also gets a plain copy of the parent's `dspark/`
package, rebound with `tp4-dspark-bind`. That package shares the target's embedding quarter, which only
stage 0 holds, so speculation across stages (A6) still has to resolve where the drafter gets it.
`layer-range.json` in every stage records the parent identity and each copied extent. The control,
profile and target carry `"pipeline": {"stages", "stage", "layer_begin", "layer_end"}`; without it
(P = 1) every document is today's, byte for byte (`tests/test_deepseek_v41_tp4_p1_golden.py`). The serve
admits these stages (A2: graph variant `...-tp4-pp2-stage<s>-rank<r>`, the stage profile kind and block
counts, the boundary transfer); README "Results" has the 8-machine functional test.

## 1017 abliteration overlay (deployed 2026-10-23)

The TP4 target optionally carries `overlay`: the pinned drowzeys 1017 patch
(`wo_b_l10_35_1017.safetensors`, SHA-256 `88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864`)
and the four resulting resident-pack digests. Base model identity still names
the official 1017 source; the overlay records its replacement tensors separately.
Every native rank checks its resident index against these pins. Startup logs
print the overlay digest; the existing frontend health response has no TP-group
provenance field, so use the target and native readiness log to identify it.

To prepare a new stage while keeping the original intact:

```sh
PYTHONPATH=src python3 -m mirage.adapters.deepseek_v41_tp4_overlay \
  --stage ORIGINAL_STAGE --output NEW_STAGE --patch wo_b_l10_35_1017.safetensors --rank 0
```

Repeat for ranks 0–3. This replaces only the FP8 `wo_b.weight` and E8M0 scales
of layers 10–35, split into row-wise column quarters without conversion.
Bind the new stage with the existing `tp4-bind --prior-binding ORIGINAL_STAGE/binding.json`
flow and its original payload mounts, then generate the target with `tp4_target.py`.
Expert packs, Engram shards, DSpark packages, kernel arithmetic and memory budgets
are unchanged. The prior bindings avoid rehashing unchanged large payloads.

Live stages are `/home/mirage/tp4-overlay-1017-20261022/rank{r}` on their rank hosts;
the existing persistent unit and container names remain in use. The directory's
`rollback/` contains the previous serve, target, nonce and launch records.
Stopped original containers have suffix `-official-before-overlay`; restore the
matching old release files and launch records before starting them. Never combine
old containers with the new target. No reboot is required for this cutover.

Same code prompt, greedy 128-token streaming test: official checkpoint
49.98/49.74/50.00 tok/s; patched checkpoint 52.73/50.07/49.90 tok/s. These short
runs show approximately 50 tok/s is retained; they do not establish a speedup.
DSpark remains enabled, all 15,360 expert blocks per rank are preloaded, and the
existing three 1M histories and adaptive-prefill settings are retained.
The patched service also passed the tool-call round trip, the 18K prompt's three
needle lookups (9.49 s first token), and cancel/continue against a fresh session;
health reported zero failed requests, desyncs or sampling mismatches. Full 1M input
execution was not repeated for this weight-only overlay.

## Persistence (installed 2026-10-22)

`mirage_cluster.py persist CLUSTER --out DIR [--install [--apply]]` renders the autostart script and user unit
from a cluster file (CLUSTER.md). The rendered files are new: they follow the description below but were not
diffed against the hand-written ones installed on node-0 in 2026-10-22; `--apply` refuses to overwrite a
differing installed file, so diff before `--replace`.

The deployment survives a power cycle without operator steps:

- **Routes** for the rank-2 session-star link live in NetworkManager (`nmcli con modify ... +ipv4.routes`):
  `roce-primary` on node-0 (`198.51.101.0/24 via 198.51.100.21`) and `mirage-ring-20261020-enp1s0f1np1` on
  node-2 (`198.51.100.0/24 via 198.51.101.21`).
- **Forwarding** on node-1: `/etc/systemd/system/mirage-ring-forward.service` (runs after Docker, puts two
  ACCEPT rules in Docker's `DOCKER-USER` chain, which Docker never flushes).
- **Service**: follower containers r1–r3 have `--restart unless-stopped`; rank 0 + frontend is the enabled user
  unit `mirage-tp4-20261022-v1.service` on node-0 (`~/tp4-persist/tp4-autostart.sh`: waits for the ring
  links and the rank-2 route, drops the page cache, runs `frontend.py`; `Restart=on-failure`). Lingering is on.
  Because that unit file exists, `tp4.sh start` (which uses `systemd-run` under the same name) is replaced by
  `docker start` of r3, r2, r1 and `systemctl --user start mirage-tp4-20261022-v1.service`; `stop`, `status`
  and `rollback` work unchanged.
- **MemTotal**: profiles pin `TP4_MEM_TOTAL_BYTES` (130,560,000,000), below every host's reading; a host's
  MemTotal moves by a few KB across boots and admission requires host >= profile.
- **Cabling**: the ring is port0↔port0 / port1↔port1 alternating (node-0 p0–node-1 p0, node-1 p1–node-2 p1,
  node-2 p0–node-3 p0, node-3 p1–node-0 p1). After any cable work, measure `ib_write_bw` in both directions on every
  link: a node whose cables were re-seated live can come back with a ~13 Gb/s outbound limit, cleared by
  rebooting that node with the cables attached.
