# Cluster file (`mirage.cluster.v1`)

One JSON file describes a DGX Spark cluster: its machines in rank order, their ring cables, the paths on the
hosts, the container image, the frontend address and the API key file. `mirage_cluster.py` validates it and
renders the confs the launcher (`tp4.sh`) and the ops scripts (`autoresearch/redeploy.sh`, `ops/gate.sh`,
`ops/hold_gpu_locks.sh`, `ops/traces.sh`, `autoresearch/harness.py`, the probes in `gates/`) read. None of those
scripts names a host, a user, a path or an address.

JSON (not TOML) because the tools' Python floor is 3.9 with no dependencies (`tomllib` is 3.11+). Keys that start
with `_` (e.g. `"_comment"`) are ignored anywhere; any other unknown key is an error.

```sh
T=runtime/experiments/deepseek_v41/tp4
python3 $T/mirage_cluster.py validate cluster.json          # schema + topology, no host access
python3 $T/mirage_cluster.py check cluster.json             # + read-only ssh probes of every machine
python3 $T/mirage_cluster.py render cluster.json --out DIR  # DIR/topology.json, DIR/tp4.conf
python3 $T/mirage_cluster.py deploy cluster.json --out DIR [--dry-run]  # first deployment, any launchable size
python3 $T/mirage_cluster.py gate cluster.json LABEL --out DIR [--public]  # the release gate (ops/gate.sh)
python3 $T/mirage_cluster.py status cluster.json            # containers, MemAvailable, unit, /healthz
python3 $T/mirage_cluster.py persist cluster.json --out DIR --install          # print the install commands
python3 $T/mirage_cluster.py persist cluster.json --out DIR --install --apply  # run them (never overwrites)
python3 $T/mirage_cluster.py topology 8                     # {"hosts_per_stage": 4, "stages": 2, ...}
python3 $T/mirage_cluster.py build-packages cluster.json --dry-run  # checkpoint -> rank stages (PACKAGES.md)
```

`render` writes one launch conf for the whole deployment, `DIR/tp4.conf` (both stages of a pipeline);
`tp4.sh DIR/tp4.conf preflight|prepare|create|start|...` as in OPERATIONS.md "Commands", and the ops scripts take it as
`CONF=DIR/tp4.conf`. Start a new cluster from `ops/cluster.example.json` (four Sparks on a
ring, generic names). The gate probes take their endpoint from `MIRAGE_TP4_RELEASE` and
`MIRAGE_TP4_SERVER_ADDR`; `ops/gate.sh` sets them and leaves `GATES_DIR/endpoint.env` for manual runs
(`. ./endpoint.env`). Our four Sparks are `ops/cluster.ours.json`; `ops/production.conf` is its
rendering, committed, and `tests/test_deepseek_v41_tp4_cluster.py` fails if they differ. Change the cluster file,
re-render, copy `tp4.conf` over `ops/production.conf`.

## From the checkpoint to an endpoint (any launchable size)

The order of README steps 2–6:

```sh
T=runtime/experiments/deepseek_v41/tp4
python3 $T/mirage_cluster.py validate cluster.json                 # only image + nccl.lib_sha256 may fail (placeholders)
python3 $T/bootstrap/bootstrap.py all --work WORK                  # on the build machine, its clone at the operator's
                                                                   # commit; WORK = paths.work_root
# fill image and nccl.lib_sha256 from the printed values (WORK/toolchain-manifest.json); validate passes
python3 $T/mirage_cluster.py distribute-toolchain cluster.json     # image, NCCL, frontend -> every machine (ring)
python3 $T/mirage_cluster.py check cluster.json                    # read-only prerequisites of every machine
python3 $T/mirage_cluster.py build-packages cluster.json           # checkpoint -> every rank stage (PACKAGES.md)
python3 $T/mirage_cluster.py deploy cluster.json --out DIR --dry-run   # review every host command
python3 $T/mirage_cluster.py deploy cluster.json --out DIR         # release dirs, serve, targets, start, /healthz
python3 $T/mirage_cluster.py gate cluster.json LABEL --out DIR     # ~45 min; exit 0 = PASS
python3 $T/mirage_cluster.py persist cluster.json --out DIR --install --apply   # optional: start on boot
```

`deploy` is `redeploy.sh install` on the rendered conf: it refuses when a container of this generation exists,
creates `RELEASE_DIR` on every host, writes one `peer.key` (32 random bytes, mode 600; kept when every host already
has the same one) and `seccomp.json` (the pinned Moby policy + io_uring, `mirage_cluster.py seccomp`), copies
`BOOTSTRAP_WORK/frontend/mirage-model-server` and (when `frontend_runtime_dir` is the release default)
`BOOTSTRAP_WORK/frontend-runtime` into rank 0's release, copies the checkpoint's `tokenizer.json` (when `tokenizer`
is the release default) and the serve from the build machine over the ring (`SERVE_COPY`), writes each stage's
target with `tp4_target.py` from the stage views build-packages left in `target_stages`, then `tp4.sh
prepare`, `create`, `start` and waits for `/healthz` through rank 0's host. For 1 and 2 machines the conf carries `COLLECTIVE=socket` (below).
`deploy --dry-run` changes nothing but is not host-free: it reads every machine over ssh (existing containers,
`peer.key`, the serve in the build tree, release and stage files). What does not exist yet (a build tree before
the bootstrap, an unwritten release) shows as a placeholder (`SERVE-NOT-BUILT-YET`, `DRY-RUN-DEPLOYMENT`) and the
plan runs on through `prepare`, `create` and `start`.

`gate` runs `ops/gate.sh` with the private suite when `GATES_DIR/ref/SHA256SUMS` exists on rank 0's host, else
the public suite (`gates/public_suite.py`, no private transcripts) against the committed
`gates/reference/public-official-1017.json`, recorded on the 4-Spark official 1017 deployment.

## Topology

Every stage computes the TP4 arithmetic (four ranks), so every machine count produces the 4-Spark output bits
(docs/plans/2026-10-27-tp-world-n.md). M machines (the length of `machines`) become m hosts per stage × P stages:

| M | (m, P) | Ranks per host |
| --- | --- | --- |
| 1 | (1, 1) | 4 virtual (paged pools, stream-ordered collective by default) |
| 2 | (2, 1) | 2 virtual (paged pools, socket collective) |
| 4 | (4, 1) | 1 |
| 8 | (4, 2) | 1 per stage: 8 machines, or 2 per host on 4 machines (8 processes) |
| anything else (3, 6, 12, ...) | - | validation error with the reason: the only pipeline boundary is layer 20, and a TP group wider than 4 needs the deferred TP8 kernels |

What has been tested and measured is in README "Sizes" and "Results", the one status table.

Rank r of stage s runs on `machines[s*m + r*m//4]`.

### Virtual ranks: 1 and 2 machines (A3, A4)

- **Placement.** M = 1: ranks 0-3 on machine 0. M = 2: ranks 0, 1 on machine 0, ranks 2, 3 on machine 1. Each rank
  is its own container (`mirage-NAME-r<r>`, `--network=host`) and process on the host's one GPU.
- **Collective.** A machine repeats, so the conf says `COLLECTIVE=socket` and every rank gets A3's list:
  `MIRAGE_V41_COLLECTIVE=socket SPAN_WINDOWS=0 SPECULATE=0 DSPARK=0 JOINT_VERIFY=0 GO_WORD=0 FOLLOWER_AHEAD=0
  RDMA_GATHER=0 SHARED_SPLIT=0` (all `MIRAGE_V41_*`; such entries in `serve.extra_rank_env` are replaced, with a
  comment in the conf). `MIRAGE_V41_SHARED_SPLIT` is the side-gather switch A3 names; the colsplit4 row split
  (`MIRAGE_V41_COLSPLIT4_SHARED_SPLIT`) is a different variable and passes through as written.
- **Addresses and ports.** A follower f on rank 0's machine: `127.0.0.1` <-> `127.0.0.<f+1>`; on the other machine:
  the cable's addresses (both followers share them). Follower f's base port is `session_port + 4 (f - 1)`:
  +0 bootstrap, +1 session link, +2 collective data (19610..19620 here); preflight checks all three per follower.
- **Banks.** `serve.resident_states`, default 1 at M = 1 (at most 2) and 2 at M = 2 (at most 3): the
  `MIRAGE_SESSION_RESIDENT_STATES`/`MIRAGE_V41_RESIDENT_STATES` of every rank and the frontend's
  `MIRAGE_CURSOR_MAX_ACTIVE`.
- **Stages.** build-packages builds the four full rank stages, ships them, then on each host runs
  `paged_stage.py apply-host PW/paged-snapshot/<host> STAGE... --resident-states B` over exactly that host's stages
  (one pool size per host from Rule H, each rank charged the others' footprint; the result is
  `PW/paged-<host>.json`), then binds; the build machine's target views take the remote ranks' paged
  `tp4-profile.json` and `activation.json`. Rollback per stage: `paged_stage.py restore STAGE PW/paged-snapshot/<host>/rank<r>`.
  Pools (`paged-<host>.json`): M = 2 with 2 banks, 6,143 of 15,360 blocks per rank (README Results); M = 1 with
  1 bank, about 1,410 per rank (A3's derivation).
- **Start order.** Drop caches once per host; ranks 3, 2, 1 one at a time, each until it logged `Rule H
  collectives: measured=` (this run's log), then rank 0 (the frontend unit). No restart policies; `persist`
  renders the same order from rank 0's host (ssh to the other machine at M = 2).
- **Gate.** The reduced identity gate (plan section 2): private references present: the harness with 1 run and 5
  of the 44 replays, the ids at positions 0, 11, 22, 33, 43 of the sorted ids of `ref/requests_all.jsonl`, then
  health; otherwise the public suite and health.

### The (4, 2) pipeline (A2)

- **Machines.** 8 entries: stage 0 = `machines[0..3]` (layers 0–20, Engram and the frontend on its rank 0), stage
  1 = `machines[4..7]` (layers 20–40, the shared head). For 8 processes on 4 Sparks, list the four Sparks twice:
  entries 4–7 have the same `host` as entries 0–3 under other names (e.g. `spark-a-s1`) with the same `ports`
  (peers renamed) and every relay repeated under the new names (stage 1 has its own session star:
  `"relays": {"spark-c": "spark-b", "spark-c-s1": "spark-b-s1"}`; the hosts' routes and forwarding serve
  both); either every stage-1 rank shares its stage-0 rank's host or none does (the lanes bind the
  bank count: 1 bank each when co-located, `serve.resident_states` (default 3) otherwise; build-packages derives
  the stages the same way).
- **Lanes.** Rank r of stage 0 connects to rank r of stage 1 (`--stage-link down|up LOCAL PEER LANE_PORT`),
  one TCP lane each, `LANE_PORT = session_port + 20`. Co-located: the loopback pair `127.0.0.1` (stage 0) <->
  `127.0.0.2` (stage 1): the transport refuses `local == peer`. On 8 machines: each machine's
  `stage_link` address (the address its stage partner reaches), or, when the two are cabled, their addresses
  on that cable; a missing one is a validation error naming the machine.
- **Ports.** Stage s's session star uses `session_port + 10 s` (and + 1): 19610/19611 and 19620/19621 here,
  lanes 19630.
- **Release.** One `RELEASE_DIR` per deployment on every host: one serve, `peer.key`, operator nonce and
  deployment digest for all 8 processes (the digest is sha256 of `target-s0.json` + `target-s1.json`), one
  target per stage (`target-s<s>.json`, `MIRAGE_TARGET_MANIFEST` of that stage's processes). Stage dirs are per
  stage (`{generation}` in `stage_dir` is `NAME-s<s>`).
- **Containers.** `mirage-NAME-s<s>-r<r>` (two per host on 4 Sparks), one unit `mirage-NAME.service` (stage 0
  rank 0 + the frontend, `MIRAGE_CURSOR_MAX_ACTIVE` = the bank count).
- **Switches.** `SPECULATE`, `DSPARK`, `JOINT_VERIFY`, `GO_WORD` and `RDMA_GATHER` are 0 on every process (the
  serve refuses the first four on a stage until A6; the gather stays off until two per host are checked); such
  entries in `serve.extra_rank_env` are dropped at render, with a comment in the conf.
- **Start order.** Stage 1's four processes start, `tp4.sh start` waits until each logs `listening for` (this
  run's log only: `docker logs --since` its StartedAt), then stage 0's ranks 3, 2, 1 and the frontend unit (rank
  0): a sibling activating on the same host would skew Rule H's collectives measurement. No restart policies;
  the pipeline autostart (`persist`) runs the same order from rank 0's host over ssh.

## Schema

```jsonc
{
 "schema": "mirage.cluster.v1",
 "name": "tp4-20261022-v1",       // generation: containers mirage-NAME-r<r>, unit mirage-NAME.service, labels
 "ssh_user": "null",               // every host action is ssh SSH_USER@HOST (BatchMode: keys must be set up)
 "image": "sha256:...",            // bootstrap's image id (its manifest's cluster_config); placeholders fail
 "machines": [                     // rank order; the first is rank 0 (frontend + persistent unit)
  {"host": "spark-2a59",           // ssh host name; also the name others refer to ("name" overrides)
   "stage_link": "192.0.2.10",     // optional, 8 machines: this machine's address for its pipeline lane
   "ports": [                      // the ring cables of this machine; one machine: []
    {"iface": "enp1s0f0np0", "address": "10.10.12.11/24", "peer": "spark-33bb"}]}
 ],
 "network": {
  "session_port": 19610,           // rank 0 <-> follower bootstrap (PORT) and session link (PORT+1)
  "nccl_bootstrap_iface": "wlP9s9",// NCCL_SOCKET_IFNAME (init only): the management interface, same name on
                                   // every host, routed between all of them
  "nccl_ib_hca": ["rocep1s0f0"],   // NCCL_IB_HCA (exact match): the ring ports' RDMA devices ("RDMA devices")
  "relays": {"spark-bc70": "spark-33bb"},  // optional: follower -> machine forwarding its session link ("Relays")
  "serve_copy": [["spark-bc70", "spark-33bb"]]  // optional: [FROM, TO] hops copying a new serve
 },
 "paths": {                        // absolute host paths, the same on every host
  "checkpoint": "/models/DeepSeek-V4.1-Flash-1017",  // required: the official checkpoint
  "work_root": "/home/op/mirage",                    // required: everything below defaults under it
  "release_dir":    "{work_root}/release/{generation}",
  "stage_dir":      "{work_root}/stages/{generation}/rank{rank}",
  "snapshot_dir":   "{work_root}/snapshots",
  "build_tree":     "{work_root}/build/mirage",      // on the build machine: src/, build.sh, out/
  "gpu_lock":       "{work_root}/gpu.lock",
  "gates_dir":      "{work_root}/gates",              // on rank 0: probes + ref/ (replay references)
  "persist_dir":    "{work_root}/persist",            // on rank 0: tp4.conf in use, tp4-autostart.sh
  "target_stages":  "{work_root}/target-stages/{generation}",  // on the build machine: rank{r} stage documents
  "target_work_dir":"{work_root}/target/{generation}",        // on the build machine: target.json is written here
  "nccl_lib_dir":   "{work_root}/nccl/lib",           // patched libnccl.so.2.30.7
  "frontend_runtime_dir": "{release_dir}/frontend-runtime",  // deploy copies bootstrap's into the release
  "tokenizer":      "{release_dir}/tokenizer.json",     // deploy copies the checkpoint's from the build machine
  "bootstrap_work": "{work_root}",                    // bootstrap's WORK: frontend/, frontend-runtime/ (rank 0)
  "package_work":   "{work_root}/packages"          // build-packages' working files (PACKAGES.md)
 },
 "nccl": {"lib_sha256": "..."},    // sha256 of the patched libnccl.so.2.30.7 (bootstrap manifest); placeholders fail
 "frontend": {"listen": "ADDRESS:PORT", "api_key_file": "/abs/path"},  // below; the key is never printed
 "build": {"machine": "spark-bc70"},  // optional, default machines[0]: builds the serve, writes the target
 "serve": {                        // optional
  "resident_states": 3, "cursor_quantum": 32768, "cursor_duty_percent": 100,
  "prefill_scheduling": "adaptive", "prefill_contended_quantum": 4096, "queue_s": 600,
  "extra_rank_env": ["NAME=VALUE"], "extra_rank_mounts": ["type=bind,src=...,dst=..."]
 },
 "previous": {"unit": "...", "frontend": "...", "containers": ["HOST:NAME"]},  // optional: tp4.sh cutover/rollback
 "overlay": {"patch": "/abs/path.safetensors", "sha256": "..."},             // optional, recorded in topology.json
 "requirements": {"min_mem_total_bytes": 130560000000, "min_disk_free_bytes": 0},  // optional, for check
 "packages": {"dspark": true, "dspark_head_numerics": "fp8", "tools_image": "...",   // optional, PACKAGES.md
              "literals_dir": "/abs/path", "overlay": false, "port": 47820, "container_memory": "48g"}
}
```

Placeholders: path values may use `{work_root}`, `{generation}` (the stage's), `{checkpoint}`, and
`tokenizer` also `{release_dir}`; `stage_dir` must contain `{rank}`. `extra_rank_env`/`extra_rank_mounts`
expand `{work_root}` and `{generation}` only: a literal `{rank}` stays for the serve to expand per rank
(e.g. `MIRAGE_V41_DSPARK_ACTIVATION=.../rank{rank}/...`). Any other `{...}` is an error.

Derived (never written by hand):

- **Session star.** For follower r, `LEADER_ADDR[r]`/`FOLLOWER_ADDR[r]` are rank 0's and rank r's addresses on
  the cable between them. A follower with no cable to rank 0 needs `network.relays` naming a machine cabled to
  both; the pair is then rank 0's address toward the relay and the follower's address toward the relay. The
  **routes and forwarding** that make this pair reachable are the operator's ("Relays" below).
- **NCCL_IB_SUBNET_PREFIX_LEN** from the ring ports' prefix length (all ports must share one).
- **Serve copy** (`SERVE_COPY`, used by `redeploy.sh release`): `network.serve_copy`, or breadth-first from the
  build machine over the cables, machine order breaking ties. Each hop: the source serves the release dir over
  HTTP (port 47811) on its address toward the destination, the destination fetches and checks the sha256.

Validation errors name the field (`machines[1].ports[0].address: ...`). A cable must be listed at both ends on
one subnet; machine names are unique; a stage's machines are distinct hosts. `image` and `nccl.lib_sha256`
holding a placeholder (`FILL-...`, `REPLACE-...`, as in the example) fail with `fill from bootstrap manifest`, so a
stale digest never passes silently. Device names (`nccl_ib_hca`) cannot be checked offline: `check` does.

## Frontend and API key

`frontend.listen` is `ADDRESS:PORT` on rank 0's machine: one of its addresses, or `0.0.0.0` for all; `deploy` and
`status` probe `http://ADDRESS:PORT/healthz` from that machine. `frontend.api_key_file` is a file on rank 0's
machine holding one secret string (any; surrounding whitespace is stripped). The operator creates it before
`deploy`, mode 600, and it is never printed:

```sh
ssh USER@RANK0_HOST 'umask 077 && python3 -c "import secrets; print(secrets.token_hex(32))" > API_KEY_FILE'
export ANTHROPIC_API_KEY="$(ssh USER@RANK0_HOST cat API_KEY_FILE)"   # a client: straight into its environment
```

## Relays (`network.relays`)

A follower F with no cable to rank 0 (R) is reached through a machine B cabled to both: `"relays": {"F": "B"}`.
The session link then runs from R's address on the R–B cable to F's address on the B–F cable, so the hosts need
(as root; nothing in Mirage does this):

```sh
# R: the B–F subnet via B's address on the R–B cable
ip route add NET_BF via B_ADDR_RB dev R_IFACE_RB
# F: the R–B subnet via B's address on the B–F cable
ip route add NET_RB via B_ADDR_BF dev F_IFACE_BF
# B: forward between its two ring ports. Docker sets the FORWARD policy to DROP; its DOCKER-USER chain is
# evaluated first and never flushed by Docker, so accept there.
sysctl -w net.ipv4.ip_forward=1
iptables -I DOCKER-USER 1 -i B_IFACE_RB -o B_IFACE_BF -s NET_RB -d NET_BF -j ACCEPT
iptables -I DOCKER-USER 1 -i B_IFACE_BF -o B_IFACE_RB -s NET_BF -d NET_RB -j ACCEPT
```

(On a host without Docker, use the `FORWARD` chain instead.) These commands do not survive a reboot. To keep
them:

- **Routes:** in the ring port's NetworkManager connection, on R and on F:
  `nmcli con modify CONNECTION +ipv4.routes "NET_BF B_ADDR_RB" && nmcli con up CONNECTION` (resp. `NET_RB
  B_ADDR_BF`), or the equivalent `routes:` entry in netplan.
- **Forwarding on B:** `net.ipv4.ip_forward=1` in `/etc/sysctl.d/90-mirage-relay.conf`, and a systemd unit that
  re-adds the two rules after Docker starts (`iptables -C ... ||` first keeps it idempotent):

  ```ini
  # /etc/systemd/system/mirage-relay-forward.service; then: systemctl enable --now mirage-relay-forward
  [Unit]
  After=docker.service
  Requires=docker.service
  [Service]
  Type=oneshot
  RemainAfterExit=yes
  ExecStart=/bin/sh -c 'iptables -C DOCKER-USER -i B_IFACE_RB -o B_IFACE_BF -s NET_RB -d NET_BF -j ACCEPT || iptables -I DOCKER-USER 1 -i B_IFACE_RB -o B_IFACE_BF -s NET_RB -d NET_BF -j ACCEPT'
  ExecStart=/bin/sh -c 'iptables -C DOCKER-USER -i B_IFACE_BF -o B_IFACE_RB -s NET_BF -d NET_RB -j ACCEPT || iptables -I DOCKER-USER 1 -i B_IFACE_BF -o B_IFACE_RB -s NET_BF -d NET_RB -j ACCEPT'
  [Install]
  WantedBy=multi-user.target
  ```

Without root, a privileged host-network container can install the same rules (`docker run --rm --privileged
--network host --user 0:0 --entrypoint /bin/sh IMAGE -c '...'`), but not persistently. `tp4.sh CONF preflight`
pings each relayed pair in both directions and prints `ip route get`. File copies (`build-packages`,
`distribute-toolchain`, deploy's serve copy) never need these routes: they go hop by hop between neighbours. In
the example (`ops/cluster.example.json`) R = spark-a, B = spark-b, F = spark-c, NET_RB = 192.168.12.0/24,
NET_BF = 192.168.23.0/24. 8 machines on 4 Sparks: the `-s1` entries need the same relays in the file; the
host rules above already cover them.

## RDMA devices (`nccl_ib_hca`)

The names NCCL may use, matched exactly. List them on a Spark with `ibv_devices`, and see which network
interface each one serves with `rdma link` (e.g. `link rocep1s0f0/1 ... netdev enp1s0f0np0`). On GB10 the
ConnectX-7 is attached through two PCIe domains, so each of the two ring ports appears twice (netdevs
`enp1s0f0np0` and `enP2p1s0f0np0` for port 0) and the Spark shows **four** RDMA devices for two cables:
`rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1`. List all four, as our ring does: the patched NCCL
(`nccl-2.30.7-dual-pci-domain.patch`) handles the two domains. The names must be the same on every host;
`check` verifies that each exists under `/sys/class/infiniband/` on every machine.

## `check` (read-only)

Per machine, one `ssh` running a Python probe on stdin: GPU (`nvidia-smi`), MemTotal against
`min_mem_total_bytes` (default: the profiles' pinned `TP4_MEM_TOTAL_BYTES`, 130,560,000,000), free disk under
`work_root`, docker usable without sudo, the image present, running Mirage rank containers (a note, never a
failure: builds, distribution and deploy refuse beside one), `/dev/infiniband/rdma_cm` + `uverbs0..3`, every
`nccl_ib_hca` name under `/sys/class/infiniband/`, every ring port up with its address and its peer answering a
ping, the patched NCCL file, and the checkpoint files the host needs: on the build machine every file of the
pinned manifest, on rank 0's host the two Engram shards and `tokenizer.json`, each with the manifest's size. A
missing file is a note (`build-packages --download` fetches the build machine's, the ship wave delivers rank
0's); a file of another size is a problem. Passing probes print `OK` lines; the run ends `check PASS` or `check
FAIL`. `tp4.sh CONF preflight` remains the deeper per-rank check (stage files, NCCL sha256, Rule H against the
rank's profile) once stages exist.

## Persistence

`persist` renders rank 0's `tp4-autostart.sh` (wait up to 900 s for every session-star link, drop the page cache
and compact memory through the image, exec `RELEASE_DIR/frontend.py`) and the user unit
`mirage-NAME.service` (`Restart=on-failure`, `WantedBy=default.target`). `--install --apply` copies both to rank
0's host, enables the unit and lingering, and refuses when an installed file differs (`--replace` to overwrite
after reviewing the diff). Followers restart through docker (`--restart unless-stopped`, set by `redeploy.sh`).

## What stays host-specific (not in the cluster file)

- Spark hardware: aarch64 library paths of libibverbs/librdmacm/libmlx5 mounted into the rank containers, the
  four `uverbs` devices, `--memory=110g` per rank container, the patched NCCL 2.30.7 build.
- The ring itself: cabling (which port goes to which peer) and addresses are the operator's netplan/NetworkManager
  config; the file only describes them. Relayed links need routes on both ends and forwarding on the relay
  ("Relays").
- `ops/gate.sh` replay references (`GATES_DIR/ref`, user transcripts, never committed).
- The build machine's `BUILD_TREE` layout (`build.sh`, `gpu_gate.sh`, `cpu_test.sh`, `.synced-head`).
