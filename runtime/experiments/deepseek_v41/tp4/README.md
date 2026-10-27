# DeepSeek-V4.1-Flash-1017 on DGX Sparks: quickstart

Mirage serves the official [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
checkpoint on **1, 2, 4 or 8 NVIDIA DGX Sparks** behind a Claude-compatible (Anthropic Messages) endpoint, also
speaking the OpenAI chat and responses formats. Every machine count computes the same arithmetic (the official
model's four-way tensor-parallel layout) and returns **byte-identical outputs**; more machines buy speed and memory.
Weights are the official MXFP4 experts, unconverted.

Everything below runs from one **operator machine** (any Linux box with Python 3.10+ and ssh to every Spark).
The Sparks never need ssh to each other.

## Sizes

| Sparks | Layout | Status | Measured (public suite: median decode / code prompt) | Limits |
| --- | --- | --- | --- | --- |
| 4 | one TP4 group, all experts resident, DSpark speculation | **tested** | 65.6 / 76.2 tok/s | needs a 4-host cable ring |
| 8 | two pipeline stages of TP4 (layers 0–20, 20–40) | **functional test only** (8 processes on 4 Sparks; no 8-Spark hardware) | not measured | no speculation across stages yet (plain decode); needs 8 hosts and the stage links |
| 2 | 2 TP4 ranks per Spark, experts paged from NVMe | **tested** | 5.6 / 5.6 tok/s | slow (NVMe-bound), no speculation, 2 resident sessions |
| 1 | all 4 TP4 ranks on one Spark, experts paged from NVMe | see Results | see Results | slowest, no speculation, 1 resident session |

Other counts are not supported: the model has one legal pipeline boundary (layer 20) and a tensor-parallel group
must divide the model's 8 output groups.

## 1. Prerequisites

- **Sparks:** DGX OS 7 (Ubuntu 24.04), driver 580+, Docker with the overlay2 image store and the NVIDIA container
  toolkit, rdma-core (`libibverbs`), `/dev/infiniband/uverbs*`. Full table: [bootstrap/README.md](bootstrap/README.md).
- **Disk:** the build machine holds the checkpoint (≈ 510 GB) plus every stage it builds (≈ 340 GB for 4 Sparks,
  ≈ 700 GB for 8); every other Spark ≈ 90 GB (rank 0's host ≈ 290 GB: it also keeps the Engram tables).
- **Network between Sparks** (2, 4, 8): the ConnectX ports cabled as a ring (4 Sparks: A–B–C–D–A; 2: one cable),
  one IPv4 subnet per cable. A Spark with no cable to rank 0 is reached through a neighbour (`network.relays`;
  routes + forwarding, [OPERATIONS.md](OPERATIONS.md) "Host prerequisites"). 8 Sparks: each stage is such a ring,
  plus a link between rank r of stage 0 and rank r of stage 1 (`stage_link`).
- **Internet** (build machine, first run only): `huggingface.co` (or `HF_ENDPOINT`, e.g. a mirror), `nvcr.io`,
  `snapshot.ubuntu.com`, `developer.download.nvidia.com`, `files.pythonhosted.org`, `github.com`,
  `static.rust-lang.org`, `crates.io`.

## 2. Describe the cluster

```sh
git clone <this repository> mirage && cd mirage
T=runtime/experiments/deepseek_v41/tp4
cp $T/ops/cluster.example.json cluster.json     # edit: machines, ports, paths, frontend, build machine
python3 $T/mirage_cluster.py validate cluster.json
python3 $T/mirage_cluster.py check cluster.json  # read-only probe of every machine
```

One JSON file describes the deployment: the machines in rank order (ssh name, cabled ports and their peers), the
checkpoint path and a work root on each machine, the frontend address and API key file, the build machine. Every
field: [CLUSTER.md](CLUSTER.md).

## 3. Build the toolchain (once; ≈ 10 min after downloads)

On the build machine (from a clone of this repository, the same commit):

```sh
python3 runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py all --work WORK_ROOT
```

It builds, from pinned public inputs only: the build/run image, the patched NCCL 2.30.7, the serve and the
frontend, and prints the `image` and `nccl.lib_sha256` values to put into `cluster.json`. Then, from the operator:

```sh
python3 $T/mirage_cluster.py distribute-toolchain cluster.json
```

## 4. Build the model packages (≈ 35–45 min for 4 Sparks)

```sh
python3 $T/mirage_cluster.py build-packages cluster.json --dry-run   # the plan: bytes per host, time
python3 $T/mirage_cluster.py build-packages cluster.json --download  # --download fetches the checkpoint first
```

The build machine verifies the checkpoint against the pinned manifest (revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`), cuts every rank stage (byte copies of the official tensors; nothing
is requantized), builds the DSpark drafter, ships each Spark its files over the cables (sha256-checked) and binds
them there. Rerunning resumes. [PACKAGES.md](PACKAGES.md).

## 5. Deploy and verify

```sh
python3 $T/mirage_cluster.py deploy cluster.json --out deploy/    # --dry-run first to review
python3 $T/mirage_cluster.py gate cluster.json first --out deploy/
```

`deploy` writes the release on every Spark, starts the ranks in order and waits for `/healthz`. `gate` checks the
endpoint against the reference recorded on four Sparks
([gates/reference/public-official-1017.json](gates/reference/public-official-1017.json)): 10 deterministic
requests (greedy, seeded sampling, an agentic tool-use turn, a 16K-token prompt) plus 3 concurrent replays must
match **byte for byte**, then health (no restarts, memory floor). Start on boot:
`python3 $T/mirage_cluster.py persist cluster.json --out deploy/ --install --apply`.

## 6. Use it

```sh
export ANTHROPIC_BASE_URL=http://FRONTEND_HOST:18971      # cluster.json frontend.listen
export ANTHROPIC_API_KEY="$(cat API_KEY_FILE)"             # cluster.json frontend.api_key_file
claude --model deepseek-v4.1-flash
```

Any Anthropic Messages client works the same way (`POST /v1/messages`, streaming, tools); OpenAI clients use
`/v1/chat/completions` or `/v1/responses`. Requests that omit `temperature` sample at the model's defaults
(T 1.0, top_p 0.95); `seed` makes sampling reproducible.

## Results

Measured on our four Sparks (GB10, 128 GB), 2026-10-27, with the public suite (median over its cases of decode
tokens per second after the first token; "code" = its greedy code prompt) and the identity verdict against the
4-Spark reference:

| Sparks | Identity | Median decode | Code prompt | Notes |
| --- | --- | --- | --- | --- |
| 4 | **13/13 byte-identical** + joint identity, 16K/50K context, 30 s stream pause, health | 65.6 tok/s | 76.2 tok/s | adopter path end to end from the official checkpoint (bootstrap 8 min 44 s after downloads, build-packages 36 min, deploy ready in 45 s); DSpark on |
| 8, functional test (8 processes on 4 Sparks, two per GPU) | **13/13 byte-identical** + joint identity, 16K/50K context, 30 s stream pause, health on all 8 processes | n/a | n/a | proves the 8-machine layout runs and matches the reference bit for bit; not a speed figure (two processes share each GPU here); build-packages 43 min, deploy ready in 30 s |
| 2 | **13/13 byte-identical** (reduced gate: public suite + health on all 4 rank processes) | 5.6 tok/s | 5.6 tok/s | 2 TP4 ranks per Spark over the socket collective; each rank's pool 6,143 of 15,360 Expert blocks (40 %), misses read from NVMe; 2 resident sessions; no speculation; build-packages 28 min, ready in 30 s |

## Known limits

- Speculation (DSpark) runs only with 4 Sparks; 8 Sparks decode without it until speculation crosses stages.
- 1 and 2 Sparks page experts from NVMe: decode and prefill are bound by the drive.
- 8 Sparks: only a functional test (8 processes on our 4 Sparks, two per GPU) has run; there is no 8-Spark hardware here, so 8-Spark speed is unmeasured.
- One stage boundary (layer 20) and TP groups of 4: 3, 5–7 or 12+ Sparks are not supported.

Our own cluster's operations (rollback, snapshots, the abliteration overlay we run, measurements, history):
[OPERATIONS.md](OPERATIONS.md).
