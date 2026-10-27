# DeepSeek-V4.1-Flash-1017 on DGX Sparks: quickstart

Mirage serves the official [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
checkpoint on **1, 2, 4 or 8 NVIDIA DGX Sparks** behind a Claude-compatible (Anthropic Messages) endpoint, also
speaking the OpenAI chat and responses formats. Every machine count computes the same arithmetic (the official
model's four-way tensor-parallel layout) and returns **byte-identical outputs**; more machines buy speed and memory.
Weights are the official MXFP4 experts, unconverted.

Three roles:

- **Operator machine:** any Linux box with Python 3.9+, git, a clone of this repository and ssh to every Spark.
  Every `mirage_cluster.py` command below runs here; it reaches the Sparks only over ssh.
- **Build machine** (`build.machine` in the cluster file, one of the Sparks): runs the toolchain bootstrap (step 3,
  from its own clone, at the operator's commit) and the checkpoint build, and holds the checkpoint.
- **Rank 0's machine** (the first entry of `machines`): runs the frontend; clients connect to it.

The Sparks never need ssh to each other.

## Sizes

| Sparks | Layout | Status | Measured (public suite: median decode / code prompt) | Limits |
| --- | --- | --- | --- | --- |
| 4 | one TP4 group, all experts resident, DSpark speculation | **tested** | 65.6 / 76.2 tok/s | needs a 4-host cable ring |
| 8 | two pipeline stages of TP4 (layers 0–20, 20–40) | **functional test only** (8 processes on 4 Sparks; no 8-Spark hardware) | not measured | no speculation across stages yet (plain decode); needs 8 hosts and the stage links |
| 2 | 2 TP4 ranks per Spark, experts paged from NVMe | **tested** | 5.6 / 5.6 tok/s | slow (NVMe-bound), no speculation, 2 resident sessions |
| 1 | all 4 TP4 ranks on one Spark, experts paged from NVMe | **tested** | 2.75 / 2.71 tok/s | slowest, no speculation, 1 resident session |

Other counts are not supported: the model has one legal pipeline boundary (layer 20) and a tensor-parallel group
must divide the model's 8 output groups. This table and "Results" below are the status of record; the other
documents point here.

## 1. Prerequisites

- **Sparks:** DGX OS 7 (Ubuntu 24.04), driver 580+, Docker with the overlay2 image store and the NVIDIA container
  toolkit, rdma-core (`libibverbs`), `/dev/infiniband/uverbs0..3` and `rdma_cm`, python3. Versions:
  [bootstrap/README.md](bootstrap/README.md).
- **Access:** one ssh user (`ssh_user`) with passwordless ssh from the operator to every Spark in BatchMode
  (`ssh -o BatchMode=yes USER@HOST true` must succeed), docker usable by that user without sudo (`docker` group),
  and, when a follower is relayed, root once on rank 0's host, the relay and that follower for the routes and
  forwarding (below).
- **Disk** (`build-packages --dry-run` prints the figures for your cluster file, per host):

  | Sparks | Build machine | Other Sparks |
  | --- | --- | --- |
  | 4 | ≈ 340 GB + the checkpoint (≈ 510 GB) | rank 0's host ≈ 290 GB (its stage + the Engram shards); others ≈ 85 GB, plus relays |
  | 8 on 4 Sparks | ≈ 680 GB + the checkpoint | as for 4 |
  | 2 | ≈ 330 GB + the checkpoint | rank 0's host ≈ 370 GB (two stages + the Engram shards); ≈ 165 GB when rank 0's host is the build machine |
  | 1 | ≈ 330 GB + the checkpoint | — |

  A Spark that relays files to one beyond it holds them transiently (stored, forwarded, then removed): up to
  rank 0's ≈ 290 GB when it sits between the build machine and rank 0's host. Make rank 0's host, or a Spark
  cabled to it, the build machine when you can: the 203 GB of Engram shards then cross no relay.
- **Network between Sparks** (2, 4, 8): the ConnectX ports cabled as a ring (4 Sparks: A–B–C–D–A; 2: one cable),
  one IPv4 subnet per cable. A Spark with no cable to rank 0 is reached through a neighbour: `network.relays` plus
  routes and forwarding on the hosts ([CLUSTER.md "Relays"](CLUSTER.md#relays-networkrelays)). 8 Sparks: each stage
  is such a ring, plus a link between rank r of stage 0 and rank r of stage 1 (`stage_link`). The RDMA device
  names for `nccl_ib_hca`: [CLUSTER.md "RDMA devices"](CLUSTER.md#rdma-devices-nccl_ib_hca).
- **Ports** to allow between the Sparks on the ring addresses (TCP): 47820 (build-packages copies), 47821
  (distribute-toolchain copies), 47811 (serve copy at deploy), 19610–19631 (session links, collectives, pipeline
  lanes, from `network.session_port`). Clients reach the frontend on rank 0's machine at `frontend.listen`
  (18971 in the example), which is not a ring port.
- **Internet**, first run only, on the build machine: for the bootstrap `nvcr.io` (Docker Hub as the fallback for
  the CUDA base image), `snapshot.ubuntu.com`, `developer.download.nvidia.com`, `files.pythonhosted.org`,
  `github.com`, `raw.githubusercontent.com`, `static.rust-lang.org`, `index.crates.io`, `static.crates.io`; for
  `build-packages --download` `huggingface.co` (or `HF_ENDPOINT`, e.g. a mirror) and the CDN hosts its file
  downloads redirect to (`*.hf.co`). Nothing else ever needs the internet; every container build runs with
  `--network none`.

## 2. Describe the cluster

On the operator:

```sh
git clone <this repository> mirage && cd mirage
T=runtime/experiments/deepseek_v41/tp4
cp $T/ops/cluster.example.json cluster.json     # edit: machines, ports, paths, frontend, build machine
python3 $T/mirage_cluster.py validate cluster.json
```

One JSON file describes the deployment ([CLUSTER.md](CLUSTER.md) has every field):

- `machines` in rank order: the ssh host name and the cabled `ports` with their peers. One machine: `"ports": []`.
  8 machines on 4 Sparks (the functional test): list the four Sparks twice under other names
  ([CLUSTER.md "The (4, 2) pipeline"](CLUSTER.md#the-4-2-pipeline-a2)), and give the second-stage entries their
  own relays too.
- `paths.checkpoint` and `paths.work_root`: absolute, the same on every Spark.
- `frontend.listen`: `ADDRESS:PORT` with an address of rank 0's machine (`0.0.0.0` for all of them).
  `frontend.api_key_file`: a path on rank 0's machine (created in step 6).
- `build.machine`: see Disk above.

`image` and `nccl.lib_sha256` stay placeholders until step 3: `validate` reports them (`fill from bootstrap
manifest`) and must report nothing else.

## 3. Build the toolchain and distribute it (once; 8 min 44 s on a Spark after downloads)

On the build machine (needs git and the internet), from a clone at the operator's commit (`git rev-parse HEAD`
on the operator), with `WORK_ROOT` = the cluster file's `paths.work_root`:

```sh
git clone <this repository> mirage && cd mirage && git checkout COMMIT
python3 runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py all --work WORK_ROOT
```

It builds, from pinned public inputs only, the build/run image, the patched NCCL 2.30.7, the serve and the
frontend, and prints the `image` and `nccl.lib_sha256` values (also in `WORK_ROOT/toolchain-manifest.json`,
`cluster_config`). Put both into `cluster.json`; `validate` must now pass. Then, on the operator:

```sh
python3 $T/mirage_cluster.py distribute-toolchain cluster.json   # --dry-run first to review
```

It copies the image, NCCL and frontend from the build machine to every Spark over the ring (sha256-checked;
[bootstrap/README.md](bootstrap/README.md)).

## 4. Check every machine

```sh
python3 $T/mirage_cluster.py check cluster.json   # read-only
```

Per Spark: GPU, memory, disk, docker, the image, the patched NCCL, `/dev/infiniband`, the `nccl_ib_hca` devices,
every ring port up with its peer answering, running Mirage rank containers (informational), and the checkpoint
files that host needs (build machine: the whole pinned manifest; rank 0's host: the Engram shards and
`tokenizer.json`). Missing checkpoint files are a note (step 5 fetches or ships them); a file of the wrong size is
a problem. It ends with `check PASS`.

## 5. Build the model packages (≈ 35–45 min for 4 Sparks)

```sh
python3 $T/mirage_cluster.py build-packages cluster.json --dry-run   # the plan: bytes per host, time
python3 $T/mirage_cluster.py build-packages cluster.json --download  # --download fetches the checkpoint first
```

The build machine verifies the checkpoint against the pinned manifest (revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`), cuts every rank stage (byte copies of the official tensors; nothing
is requantized), builds the DSpark drafter (4 Sparks), ships each Spark its files over the cables
(sha256-checked) and binds them there. Rerunning resumes. The log and `packages-report.json` land in
`./mirage-logs/NAME/` on the operator. [PACKAGES.md](PACKAGES.md).

## 6. Deploy and verify

Create the API key once, on rank 0's machine (any secret string; clients send the same one):

```sh
ssh USER@RANK0_HOST 'umask 077 && python3 -c "import secrets; print(secrets.token_hex(32))" > API_KEY_FILE'
```

Then, on the operator:

```sh
python3 $T/mirage_cluster.py deploy cluster.json --out deploy/ --dry-run   # review every host command
python3 $T/mirage_cluster.py deploy cluster.json --out deploy/
python3 $T/mirage_cluster.py gate cluster.json first --out deploy/        # ~45 min; exit 0 = PASS
python3 $T/mirage_cluster.py persist cluster.json --out deploy/ --install --apply   # start on boot
```

The dry run changes nothing but reads every Spark over ssh (existing containers, the release files, the serve
in the build machine's tree); before the bootstrap it shows a placeholder serve path. `deploy` writes the
release on every Spark, starts the ranks in order and waits for `/healthz`. `gate` checks the endpoint against
the reference recorded on four Sparks ([gates/reference/public-official-1017.json](gates/reference/public-official-1017.json)):
10 deterministic requests (greedy, seeded sampling, an agentic tool-use turn, a 16K-token prompt) plus 3
concurrent replays must match **byte for byte**, then health (no restarts, memory floor). `persist` installs
rank 0's user unit; followers restart through docker.

## 7. Use it

```sh
export ANTHROPIC_BASE_URL=http://RANK0_ADDRESS:18971                      # frontend.listen's port
export ANTHROPIC_API_KEY="$(ssh USER@RANK0_HOST cat API_KEY_FILE)"        # never echo it
claude --model deepseek-v4.1-flash
```

Any Anthropic Messages client works the same way (`POST /v1/messages`, streaming, tools); OpenAI clients use
`/v1/chat/completions` or `/v1/responses`. Requests that omit `temperature` sample at the model's defaults
(T 1.0, top_p 0.95); `seed` makes sampling reproducible.

## Optional: the 1017 abliteration patch

The build can apply one supported patch on top of the official checkpoint: drowzeys'
[keys-DeepSeek-V4.1-Flash-1017-Abliterated](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)
`wo_b_l10_35_1017.safetensors` (revision `1aa2ab915d75d7686ce28274877e764769552662`, sha256 `88324cea…cde864`), which
replaces `wo_b` of layers 10–35. Download it to the build machine, then add to `cluster.json`:

```json
"packages": {"overlay": true},
"overlay": {"patch": "/abs/path/wo_b_l10_35_1017.safetensors",
            "sha256": "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864"}
```

and run steps 5–6 as usual (a new `name` if official stages already exist). Only the resident packs change (the
Expert packs stay the official bytes); `gate` then checks against the patched reference
([gates/reference/public-overlay-1017-abliterated.json](gates/reference/public-overlay-1017-abliterated.json)).
Other patch files are not supported yet (the patch's tensors and layout are pinned).

Tested 2026-10-27 on 4 Sparks from the checkpoint + patch: the rebuilt patched resident packs are byte-identical to
our production's on all four ranks; our 44 recorded Claude CLI sessions 44/44 equal; harness, joint identity, long
context, stream pause, health PASS; public suite 13/13 equal to the patched reference (median 63.7 tok/s, code 72.8).

## Results

Measured on our four Sparks (GB10, 128 GB), 2026-10-27, with the public suite (median over its cases of decode
tokens per second after the first token; "code" = its greedy code prompt) and the identity verdict against the
4-Spark reference:

| Sparks | Identity | Median decode | Code prompt | Notes |
| --- | --- | --- | --- | --- |
| 4 | **13/13 byte-identical** + joint identity, 16K/50K context, 30 s stream pause, health | 65.6 tok/s | 76.2 tok/s | adopter path end to end from the official checkpoint (bootstrap 8 min 44 s after downloads, build-packages 36 min, deploy ready in 45 s); DSpark on |
| 8, functional test (8 processes on 4 Sparks, two per GPU) | **13/13 byte-identical** + joint identity, 16K/50K context, 30 s stream pause, health on all 8 processes | n/a | n/a | proves the 8-machine layout runs and matches the reference bit for bit; not a speed figure (two processes share each GPU here); build-packages 43 min, deploy ready in 30 s |
| 2 | **13/13 byte-identical** (reduced gate: public suite + health on all 4 rank processes) | 5.6 tok/s | 5.6 tok/s | 2 TP4 ranks per Spark over the socket collective; each rank's pool 6,143 of 15,360 Expert blocks (40 %), misses read from NVMe; 2 resident sessions; no speculation; build-packages 28 min, ready in 30 s |
| 1 | **13/13 byte-identical** (reduced gate: public suite + health on all 4 rank processes) | 2.75 tok/s | 2.71 tok/s | 4 TP4 ranks on one Spark over the socket collective; each rank's pool 1,410 of 15,360 Expert blocks (9 %), misses read from NVMe; 1 resident session; no speculation; build-packages 38 min, ready in 30 s |

The five literals build-packages generates in the pinned NGC PyTorch image (the CUDA RoPE table among them)
matched their pins (`packages-report.json` PASS).

## Known limits

- Speculation (DSpark) runs only with 4 Sparks; 8 Sparks decode without it until speculation crosses stages.
- 1 and 2 Sparks page experts from NVMe: decode and prefill are bound by the drive.
- 8 Sparks: only a functional test (8 processes on our 4 Sparks, two per GPU) has run; there is no 8-Spark hardware here, so 8-Spark speed is unmeasured.
- One stage boundary (layer 20) and TP groups of 4: 3, 5–7 or 12+ Sparks are not supported.

Our own cluster's operations (rollback, snapshots, the abliteration overlay we run, measurements, history):
[OPERATIONS.md](OPERATIONS.md).
