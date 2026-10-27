# Toolchain bootstrap (README quickstart section, draft)

One command builds every binary the TP4 service needs from this repository and public inputs:
the build/run image, the patched NCCL, the serve and the Claude-compatible frontend. Each input
is checked against a pinned digest, and the outputs are recorded in a digest manifest. Nothing
in it names a host or a host path. `WORK` is the only location; use the cluster's `work_root`
so the outputs land where the cluster config expects them.

## Prerequisites (every machine)

The versions are those of the production hosts. The bootstrap itself has not yet run end to end
on a host (it was validated offline: pinned inputs, dry runs, tests).

| Item | Production hosts (recorded 2026-10-27) | Notes |
| --- | --- | --- |
| Hardware | NVIDIA DGX Spark (GB10, aarch64, 128 GB) | sm_121; the build targets `121a` |
| OS | DGX OS 7.2.3 (OTA 7.6.0), Ubuntu 24.04.5, kernel 7.0.0-1019-nvidia | |
| GPU driver | 580.178.04 | CUDA 13.0 runtime in the image needs driver 580 or newer |
| Docker | 29.6.2 with the **overlay2** image store, nvidia-container-toolkit 1.20.1 | With the containerd image store, image IDs are not config digests and `fetch` stops with instructions |
| RDMA | rdma-core / libibverbs-dev / librdmacm-dev 50.0, libnl-3-200 and libnl-route-3-200 3.7.0, `/dev/infiniband/uverbs0..3`, `rdma_cm` | The image has no verbs. The serve build bind-mounts the host's headers and libraries read-only, and the rank containers mount them at run time |
| Tools | python3 3.10 or newer, git, rsync, ssh between the machines | No Python packages needed |
| Disk under `WORK` | at least 15 GB free | Downloads about 2 GB, image 3.4 GB, builds about 3 GB |
| Network (fetch only) | `snapshot.ubuntu.com`, `developer.download.nvidia.com`, `files.pythonhosted.org`, `github.com` / `raw.githubusercontent.com`, `static.rust-lang.org`, `index.crates.io` / `static.crates.io`, `nvcr.io` (CUDA base and NGC PyTorch; Docker Hub `nvidia/cuda` is the fallback for the base) | Every container build runs with `--network none` |

**Never build beside a live rank.** Every container step refuses to start while a serving rank
container is running on the machine (a build can push a rank below its memory floor). Stop the
service first. The build itself uses no GPU.

## Commands

Run the build on one machine (the cluster's build machine):

```sh
git clone <this repository> mirage && cd mirage
WORK=/path/to/work_root        # absolute; the cluster config's paths.work_root
python3 runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py all --work "$WORK"
```

`all` runs these steps in order. Each one can also be run alone, and a finished step is reused
from its receipt:

| Step | Network | Container | Produces |
| --- | --- | --- | --- |
| `fetch` | yes | none | `WORK/toolchain/downloads`: 156 `.deb`s (19 NVIDIA, 137 Ubuntu snapshot 2026-09-20), TileLang 0.1.12 wheel, nlohmann/json 3.12.0, Rust 1.93.1, CUTLASS 0b55a2f, NCCL 73cf112 + `nccl-2.30.7-dual-pci-domain.patch`; `packages-tools/tokenizers-0.23.3-…aarch64.whl` (build-packages); `nvidia/cuda@sha256:351f28…` and the build-packages tools image `nvcr.io/nvidia/pytorch:25.09-py3@sha256:f3b4a33f…` pulled; CUTLASS checked against its 7,934-file public inventory |
| `image` | no | install (offline APT, empty sources) | the image (`docker tag mirage-build-env:bootstrap-<id>`), `toolchain/image/dpkg-inventory.tsv`, `toolchain/toolchain.json` (the AOT toolchain provenance) |
| `rust` | crates only | language + vendor | Rust prefix (checked against the pinned tree), the 259 Cargo.lock crates (checked against `cargo-lock-inventory.json`), the vendored tree |
| `nccl` | no | build | `WORK/nccl/lib/libnccl.so.2.30.7` (+ `libnccl.so.2`, `libnccl.so`); patched source tree checked against its pin |
| `serve` | no | build | `WORK/build/mirage/{src,out}`: `git archive` of HEAD (uncommitted changes are not built), the serve with RDMA gather, its tests; `WORK/build/mirage/build.sh` (the incremental build entry used by `redeploy.sh build`) |
| `cpu-tests` | no | tests | the five TP CPU unit tests of that tree |
| `frontend` | no | cargo + closure | `WORK/frontend/mirage-model-server` (`--locked --offline`), `WORK/frontend-runtime/` (the loader, libc, libm, libgcc_s and libstdc++ the frontend runs with; `tp4.sh prepare` launches it through that loader) |
| `manifest` | no | none | `WORK/toolchain-manifest.json`; prints the cluster-config values |

Then put the printed values into the cluster config (`image`, `nccl.lib_sha256`; `nccl_lib_dir`,
`build_tree` and `bootstrap_work` are the `work_root` defaults; `mirage_cluster.py deploy` copies
`WORK/frontend/mirage-model-server` and `WORK/frontend-runtime` into rank 0's release dir, the default
`frontend_runtime_dir`) and copy the
machine-independent artifacts to the other machines:

```sh
python3 runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py distribute --work "$WORK" --to HOST2 HOST3 HOST4
```

`distribute` copies the image with `docker save | docker load` (which keeps its ID, so one
`image` value serves every machine), the NCCL directory, the frontend and the manifest to the same
`WORK` path on each machine. It then re-checks every digest there. The serve reaches the other
machines through the release step (`redeploy.sh release`), not through `distribute`.

`verify --work WORK` re-hashes every output named in the manifest on the current machine.
`--dry-run` prints every docker/ssh/network action without running it. `--image ID` builds
with an existing local image instead of the one the `image` step installed.

## Identity: what the manifest proves and what it does not

- Inputs are byte-pinned. Debs, wheel, JSON, Rust components and crates are checked against
  `nvfp4/toolchain_authority/`. CUTLASS is checked against its full file inventory. The NCCL patch
  is pinned by digest, and the patched NCCL source tree is pinned as well (equal to the production
  tree). A pinned GitHub archive whose bytes change is accepted only when its extracted tree still
  matches.
- `toolchain.json` derives from the authority plus the image's dpkg inventory (also for `--image`). Given the
  production inventory digest (`2572fd68…`), the generated file is byte-identical to the production
  file (`42f5eeb0…`). The manifest reports whether a rebuilt image reproduces that digest. That the
  digest covers the same `dpkg-query` listing written by `install_image` is inferred (the original
  inventory file no longer exists on the hosts).
- The image ID differs on every install (`docker commit`). Its content identity is the dpkg
  inventory. Every machine must run the same ID, so build it once and `distribute` it.
- The compiled outputs (`libnccl.so.2.30.7`, the serve, the frontend) are recorded and compared
  with production (`reference_comparison`), but byte equality is not required. nvcc and linker
  outputs are not guaranteed deterministic. The production frontend was built with Rust 1.90 in
  `rust:1.90-slim-bookworm`, not with the pinned Rust 1.93.1 used here. The bootstrap emits the
  digests the config pins, and correctness is established by the release gate (`ops/gate.sh`)
  on the outputs.
- The frontend runtime files come from pinned Ubuntu packages, so they are expected to equal the
  production `frontend-runtime` files.
