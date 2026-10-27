# Cluster file (`mirage.cluster.v1`)

One JSON file describes a DGX Spark cluster: its machines in rank order, their ring cables, the paths on the
hosts, the container image, the frontend address and the API key file. `mirage_cluster.py` validates it and
renders the confs the launcher (`tp4.sh`) and the ops scripts (`autoresearch/redeploy.sh`, `ops/gate.sh`,
`ops/hold_gpu_locks.sh`, `ops/traces.sh`, `autoresearch/harness.py`, the probes in `gates/`) read. None of those
scripts names a host, a user, a path or an address.

JSON (not TOML) because the repo's Python floor is 3.9 with no dependencies (`tomllib` is 3.11+). Keys that start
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
`tp4.sh DIR/tp4.conf preflight|prepare|create|start|...` as in README "Commands", and the ops scripts take it as
`CONF=DIR/tp4.conf`. Start a new cluster from `ops/cluster.example.json` (four Sparks on a
ring, generic names). The gate probes take their endpoint from `MIRAGE_TP4_RELEASE` and
`MIRAGE_TP4_SERVER_ADDR`; `ops/gate.sh` sets them and leaves `GATES_DIR/endpoint.env` for manual runs
(`. ./endpoint.env`). Our four Sparks are `ops/cluster.ours.json`; `ops/production.conf` is its
rendering, committed, and `tests/test_deepseek_v41_tp4_cluster.py` fails if they differ. Change the cluster file,
re-render, copy `tp4.conf` over `ops/production.conf`.

## From the checkpoint to an endpoint (any launchable size)

```sh
T=runtime/experiments/deepseek_v41/tp4
python3 $T/bootstrap/bootstrap.py all --work WORK                  # on the build machine; WORK = paths.work_root
python3 $T/bootstrap/bootstrap.py distribute --work WORK --to HOST2 HOST3 ...   # image, NCCL, frontend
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
prepare`, `create`, `start` and waits for `/healthz` through rank 0's host. 1 and 2 machines are refused with the
reason (A3/A4) before any host command.

`gate` runs `ops/gate.sh` with the private suite when `GATES_DIR/ref/SHA256SUMS` exists on rank 0's host, else
the public suite (`gates/public_suite.py`, no private transcripts) against
`gates/reference/public-official-1017.json`. That reference is recorded on the 4-Spark official 1017 deployment
in the next GPU window; until it is committed, the public gate fails with that reason.

## Topology

Every stage computes the TP4 arithmetic (four ranks), so every machine count produces the 4-Spark output bits
(docs/plans/2026-10-27-tp-world-n.md). M machines (the length of `machines`) become m hosts per stage × P stages:

| M | (m, P) | Ranks per host | `tp4.sh` today |
| --- | --- | --- | --- |
| 1 | (1, 1) | 4 virtual | refused: virtual ranks (plan A3) + paged experts (A4) |
| 2 | (2, 1) | 2 virtual | refused: A3 + A4 |
| 4 | (4, 1) | 1 | **launches** |
| 8 | (4, 2) | 1 per stage: 8 machines, or 2 per host on 4 machines (8 processes) | **launches** (A2; not yet run on a GPU) |
| anything else (3, 6, 12, ...) | - | - | validation error with the reason: the only pipeline boundary is layer 20, and a TP group wider than 4 needs the deferred TP8 kernels |

Rank r of stage s runs on `machines[s*m + r*m//4]`.

### The (4, 2) pipeline (A2)

- **Machines.** 8 entries: stage 0 = `machines[0..3]` (layers 0–20, Engram and the frontend on its rank 0), stage
  1 = `machines[4..7]` (layers 20–40, the shared head). For 8 processes on 4 Sparks, list the four Sparks twice:
  entries 4–7 have the same `host` as entries 0–3 under other names (e.g. `spark-a-s1`) with the same `ports`
  (peers renamed); either every stage-1 rank shares its stage-0 rank's host or none does (the lanes bind the
  bank count: 1 bank each when co-located, `serve.resident_states` (default 3) otherwise; build-packages derives
  the stages the same way).
- **Lanes.** Rank r of stage 0 connects to rank r of stage 1 (`--stage-link down|up LOCAL PEER LANE_PORT`),
  one TCP lane each, `LANE_PORT = session_port + 20`. Co-located: `127.0.0.1`. On 8 machines: each machine's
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
 "image": "sha256:...",            // the container image (id or reference) present on every host
 "machines": [                     // rank order; the first is rank 0 (frontend + persistent unit)
  {"host": "spark-2a59",           // ssh host name; also the name others refer to ("name" overrides)
   "stage_link": "192.0.2.10",     // optional, 8 machines: this machine's address for its pipeline lane
   "ports": [                      // the ring cables of this machine
    {"iface": "enp1s0f0np0", "address": "10.10.12.11/24", "peer": "spark-33bb"}]}
 ],
 "network": {
  "session_port": 19610,           // rank 0 <-> follower bootstrap (PORT) and session link (PORT+1)
  "nccl_bootstrap_iface": "wlP9s9",// NCCL_SOCKET_IFNAME: a routed interface every host shares (init only)
  "nccl_ib_hca": ["rocep1s0f0"],   // NCCL_IB_HCA (exact match), the RDMA devices of the ring ports
  "relays": {"spark-bc70": "spark-33bb"},  // optional: follower -> machine forwarding its session link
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
  "target_stages":  "{work_root}/target-stages",      // on the build machine: rank{r} stage documents
  "target_work_dir":"{work_root}/target",             // on the build machine: target.json is written here
  "nccl_lib_dir":   "{work_root}/nccl/lib",           // patched libnccl.so.2.30.7
  "frontend_runtime_dir": "{release_dir}/frontend-runtime",  // deploy copies bootstrap's into the release
  "tokenizer":      "{release_dir}/tokenizer.json",     // deploy copies the checkpoint's from the build machine
  "bootstrap_work": "{work_root}",                    // bootstrap's WORK: frontend/, frontend-runtime/ (rank 0)
  "package_work":   "{work_root}/packages"          // build-packages' working files (PACKAGES.md)
 },
 "nccl": {"lib_sha256": "..."},    // sha256 of the patched libnccl.so.2.30.7
 "frontend": {"listen": "ADDRESS:PORT", "api_key_file": "/abs/path"},  // on rank 0; the key is never printed
 "build": {"machine": "spark-bc70"},  // optional, default machines[0]: builds the serve, writes the target
 "serve": {                        // optional
  "resident_states": 3, "cursor_quantum": 32768, "cursor_duty_percent": 100,
  "prefill_scheduling": "adaptive", "prefill_contended_quantum": 4096, "queue_s": 600,
  "extra_rank_env": ["NAME=VALUE"], "extra_rank_mounts": ["type=bind,src=...,dst=..."]
 },
 "previous": {"unit": "...", "frontend": "...", "containers": ["HOST:NAME"]},  // optional: tp4.sh cutover/rollback
 "overlay": {"patch": "/abs/path.safetensors", "sha256": "..."},             // optional, recorded in topology.json
 "requirements": {"min_mem_total_bytes": 130560000000, "min_disk_free_bytes": 0},  // optional, for check
 "packages": {"dspark": true, "dspark_head_numerics": "fp8", "tools_image": "...",   // optional, build-packages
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
  **routes and forwarding** that make this pair reachable are the operator's (README "Host prerequisites" 3).
- **NCCL_IB_SUBNET_PREFIX_LEN** from the ring ports' prefix length (all ports must share one).
- **Serve copy** (`SERVE_COPY`, used by `redeploy.sh release`): `network.serve_copy`, or breadth-first from the
  build machine over the cables, machine order breaking ties. Each hop: the source serves the release dir over
  HTTP (port 47811) on its address toward the destination, the destination fetches and checks the sha256.

Validation errors name the field (`machines[1].ports[0].address: ...`). A cable must be listed at both ends on
one subnet; machine names are unique; a stage's machines are distinct hosts.

## `check` (read-only)

Per machine, one `ssh` running a Python probe on stdin: GPU (`nvidia-smi`), MemTotal against
`min_mem_total_bytes` (default: the profiles' pinned `TP4_MEM_TOTAL_BYTES`, 130,560,000,000), free disk under
`work_root`, docker usable without sudo, the image present, `/dev/infiniband/rdma_cm` + `uverbs0..3`, every ring
port up with its address and its peer answering a ping, the patched NCCL file, and the checkpoint (required on
the build machine, noted elsewhere). `tp4.sh CONF preflight` remains the deeper per-rank check (stage files,
NCCL sha256, Rule H against the rank's profile) once stages exist.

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
  config; the file only describes them. Relayed links need routes on both ends and forwarding on the relay.
- `ops/gate.sh` replay references (`GATES_DIR/ref`, user transcripts, never committed).
- The build machine's `BUILD_TREE` layout (`build.sh`, `gpu_gate.sh`, `cpu_test.sh`, `.synced-head`).
