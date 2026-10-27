# Rank stages from the official checkpoint (`build-packages`)

One command, run on the operator's machine from this repository, turns the official
DeepSeek-V4.1-Flash-1017 checkpoint into every rank stage the cluster's topology needs, on the
hosts that serve them, verified and bound:

```sh
T=runtime/experiments/deepseek_v41/tp4
python3 $T/mirage_cluster.py build-packages cluster.json --dry-run     # the plan: per host bytes, disk, time
python3 $T/mirage_cluster.py build-packages cluster.json --commands    # + every host script, nothing runs
python3 $T/mirage_cluster.py build-packages cluster.json               # run (rerun the same command to resume)
python3 $T/mirage_cluster.py build-packages cluster.json --download    # fetch the checkpoint from the hub first
```

It ships the committed tree (`git archive` of HEAD; uncommitted changes are not used) to every host,
runs every model phase in the cluster's `image` with `--network none`, and leaves
`build-packages.log` and `packages-report.json` in `--log-dir` (default: the current directory).
Options: `--only PREFIX` / `--from ACTION` (run part of the plan), `--no-dspark`, `--rate K=V`
(estimate rates), `--tree TREE-ISH`.

**Run it in a window.** Every host refuses to build or bind while a Mirage rank container runs on
it (a build pushes a live rank below its Rule H floor), and the build reads the whole checkpoint.

## The checkpoint

- Source: `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`
  (the adapters' `NATIVE_MODEL_ID` / `NATIVE_REVISION`).
- Manifest: `packages/official-1017-manifest.json` (83 files, 510.3 GB; sha256 of the file
  `a834158b…`, the digest the drafter identity and the shard receipts record). Each entry has the
  hub's size and either sha256 (the 48 safetensors shards, Git LFS) or the git blob id (`oid`).
- Where it must be: at `paths.checkpoint` on the **build machine** (`build.machine`, default the
  first machine) only. `--download` fetches missing files from `$HF_ENDPOINT`
  (default `https://huggingface.co`; `HF_TOKEN` is sent if set, never printed), resumably, each file
  verified before it is renamed into place. A file already present that differs is never replaced.
- Verification on the build machine: sizes of all 83 files, the git blob id or sha256 of the 35
  small files, and sha256 of all 48 shards (`colsplit verify-official-shards --all-shards`, which
  writes the shard receipt `PACKAGE_WORK/shards.json` with each shard's inode identity). A later
  run re-checks the receipt's identities and refuses if a shard changed.

### Who gets which bytes (decision)

One central build, then the ring. The build machine reads the checkpoint once for all four ranks
(the four Expert packs come out of one 318 s pass), so no other host needs the 510 GB:

| Host | Receives |
| --- | --- |
| build machine | the checkpoint (input), every rank's full stage and Expert pack (it built them) |
| stage 0 rank 0's host | its rank stages + the two Engram shards (`model-00047/48`, 203 GB: the serve reads Engram rows from them at run time) and `tokenizer.json`, at their `paths.checkpoint` paths |
| every other host | its rank stages only (≈ 85 GB per full rank; ≈ 41–44 GB per layer-range rank) |

Make the first machine (rank 0) the build machine when you can: the Engram shards then never cross
the ring. Transfers use `packages/ringcopy.py` (plain TCP on the ring addresses, sha256 of every file
on arrival, `--allow` = only the destination's manifest is served). Hosts never ssh each other:
the operator's machine starts a server on one end and the fetch on the other, hop by hop along the
cluster's serve-copy tree (`network.serve_copy`, or derived from the cables). A relay host stores
and forwards, then removes its copy.

## What runs, in order

| Wave | Where | Action |
| --- | --- | --- |
| 0 | every host | `preflight`: no rank container, image present, free disk ≥ the plan's figure, no foreign stage directory at a target path; on the build machine the checkpoint, the literal source and (FP8 drafter) numpy in the tools image |
| 1 | every host | `src`: the tree at `PACKAGE_WORK/src-<tree id>` |
| 2 | build | `checkpoint`: (download), verify, shard receipt |
| 3 | build | `plan`: `plan_build --tp-world 4` → `tp4-build-plan.json`; the five literals (`tp4-literals`, GPU, or a copy of `packages.literals_dir`), checked against their pins |
| 4 | build | `experts`: `derive-colsplit4 --rank 0..3` into `<stage parent>/experts/rank<r>/`, each pack checked against the reference |
| 5 | build | `stage-r<r>`: `tp4-prepare`, `tp4-resident` (checked against the reference), `tp4-assemble` (rank 0: Engram descriptors, mounts of `paths.checkpoint/model-0004{7,8}…`), optional overlay, `tp4-dspark` (+ reference check for FP8), `tp4-dspark-adopt` (compiles the drafter Plan), reserve terms (`packages/dspark_terms.py` → `dspark/m9a-terms.json`) |
| 6 | build | 8 machines: `layer-s<s>r<r>`: `tp4-layer-range` from the four full stages (A1; byte copies) |
| 7 | ring | per destination: ship manifest (recorded pack digests, Engram digests from the official manifest), serve / fetch / stop per hop, relay clean-up |
| 8 | every host | `bind-s<s>r<r>`: adopt the shipped drafter Plan (`tp4-dspark-adopt --plan`; its hard links are made here, inside the drafter package, as in production), `tp4-bind --hash-large-payloads` in the image with `mounts.json` applied, `tp4-dspark-bind --ceiling` from the terms |
| 9 | build | target-stage views under `paths.target_stages` (`[s<s>/]rank<r>`: control, plan, root, Expert index, profile, activation) for `tp4_target.py` |
| 10 | every host | `report`: digests per stage → `packages-report.json`, compared with the 4-Spark reference |

Layout: rank r's stage at `paths.stage_dir`; its Expert pack beside the four stages at
`<parent of stage_dir>/experts/rank<r>/experts.pack` (bind-mounted over the stage's placeholder by
`mounts.json`, the same path on the build machine and the destination, so no document is rewritten
after the transfer); the drafter inside the stage (`model/dspark/` + adopted `dspark/`), so
`MIRAGE_V41_DSPARK_ACTIVATION=<stage_dir>/dspark/activation.json` with the literal `{rank}` (the
report prints the `serve.extra_rank_env` lines, `MIRAGE_V41_DSPARK_BANK_BYTES` included). Working
files (`src-*`, `shards.json`, `tp4-build-plan.json`, `literals/`, `state/`, `logs/`, `ship/`, and for
8 machines the full parents in `parents/`) live in `paths.package_work/<name>` (default
`{work_root}/packages/<name>`). `paths.stage_dir` must have `{rank}` in its last path component.

After it: build the serve and write the target (README "Commands": `tp4_target.py --stage
TARGET_STAGES/rank0 … --serve RELEASE_DIR/serve`), then `tp4.sh CONF preflight`.

### Resume and safety

Each step records `PACKAGE_WORK/state/<step>.done` (the plan key: tree, options, topology, manifest).
Rerunning skips done steps. A step that was interrupted removes the partial output it created
(the `.started` marker names it) and runs again; `derive-colsplit4` and the ring fetch resume in place.
An output that exists without a marker was not made by this build and is never touched: the step
refuses. Nothing is hard-linked or overwritten (bindings record inode, size, mtime and ctime; a link
or rename after binding stales them), so binding is the last write to every stage. Large I/O is
followed by a page-cache drop through the image.

## Cluster file keys (`mirage.cluster.v1`)

```jsonc
"paths": {"package_work": "{work_root}/packages"},  // optional; the build's working files
"packages": {                                       // optional, every key optional
  "dspark": true,                  // build the DSpark drafter (default true)
  "dspark_head_numerics": "fp8",   // "fp8" = H8 (production; needs numpy) or "bf16" = M12
  "tools_image": "IMAGE",          // python3 + numpy (FP8 head) and torch-CUDA + transformers (tp4-literals)
  "literals_dir": "/abs/dir",      // on the build machine: the five pinned literal files instead of tp4-literals
  "overlay": false,                // apply the top-level overlay.patch (the 1017 abliteration); default off
  "port": 47820,                   // ringcopy port on the ring addresses
  "container_memory": "48g"        // docker --memory of the build containers
}
```

**The tools-image gap.** The cluster image (Q1's build image) has Python's standard library only.
Two phases need more: `tp4-literals` (torch with CUDA, for the pinned RoPE table; transformers for
the official Engram token map; numpy) and the FP8 drafter head (numpy). Either name an image that has
them in `packages.tools_image`, or give `packages.literals_dir` (any copy of the five files: each is
checked against its sha256 pin, here and again when `tp4-resident` reads it) and set
`dspark_head_numerics` to `bf16` (or add numpy to the image: one Ubuntu package). The preflight tests
numpy in the tools image before anything is written.

## Time estimates (dry-run basis)

| Rate | Default | Basis |
| --- | --- | --- |
| `experts_s` | 330 s | measured: `derive-colsplit4` of all four ranks, 318.2 s (spark-bc70, 2026-10-21) |
| `resident_s` | 40 s / rank | measured: `tp4-prepare` + `tp4-resident`, ~35 s per rank |
| `literals_s` | 100 s | measured: `tp4-literals` incl. the CUDA RoPE table |
| `ring` | 4.18 GB/s | measured: ringcopy, 443.7 GB in 106 s between ring neighbours |
| `hash` | 2 GB/s | assumed: sha256 of local NVMe (verification, bind) |
| `copy` | 1.5 GB/s | assumed: local copies (layer-range stages) |
| `dspark_s` | 180 s / rank | assumed: `tp4-dspark` (~10 GB of shards) + adopt + terms |
| `plan_s` | 60 s | assumed: header scan + Build plan |
| `download` | 100 MB/s | assumed: your uplink |

Override any of them with `--rate NAME=VALUE`. The estimate is the sum over waves of the slowest
host; ring hops run one after another.

## Topologies

- **4 machines**: four full stages, one per host (today's production layout).
- **8 machines**: the build machine builds the four full stages under `PACKAGE_WORK/parents`, then
  derives stage 0 (layers 0–20, rank 0 with the Engram mounts) and stage 1 (layers 20–40, with the
  drafter copy when `dspark`) by A1's `tp4-layer-range` and ships each to its host. Deriving on the
  build machine moves 8 × ~43 GB over the ring instead of 4 full stages; the full parents stay on
  the build machine (≈ 341 GB; remove them yourself once the stages are bound). When two machines of
  the cluster file are the same host (the (4, 2) layout on four Sparks), each stage process gets
  `--resident-states 1` and the sibling's footprint as `--co-tenant-bytes` (README table). The serve
  refuses speculation under a pipeline until A6, and admits these stages only with A2.
- **1 or 2 machines**: the four full stages are built and shipped (each host holds the stages of its
  4/m virtual ranks), but **bind waits for A4** (below): today's rank profile requires all 15,360
  blocks resident per rank, which four (or two) ranks on one Spark cannot hold.

### Interface needed from A4 (paged expert pool)

`build-packages` will bind m < 4 stages as soon as `build_package.py` has a profile re-derivation for
a host that carries k = 4/m rank stages, with this contract:

- `--phase tp4-reprofile --rank R --output STAGE --host-ranks K [--co-tenant-bytes F]` (or the same
  options on `tp4-assemble`) rewrites only `tp4-profile.json` and `memory-budget.json` of an
  assembled stage. It does not touch `model/` (the binding covers `model/` only, so an existing
  `binding.json` stays valid) and needs no checkpoint.
- The derived profile has `slots < expert_block_count` and `full_expert_residency: false`, with
  `prewarm_blocks <= slots`. Its Rule H charges the other k − 1 ranks of the host once, as
  `co_tenant_bytes` does in A1, so the OS floor and the reserve count once per host.
- It reports `footprint_bytes` (as `tp4-layer-range --dry-run` does), so `build-packages` can pass
  each rank its siblings' sum. The per-host rank list is already in the plan (`layout().units[*].co_tenants`).
- `tp4-bind` then writes the activation from that profile as today, and the serve's admission
  (`tp_group_target.cpp`, `package_runtime.cpp`) accepts it.

## Known limits

- Stage documents record each rank's fixed TP4 slot label (`TP4_HOSTS`, compared with the serve's
  `tp4::hosts` constants, never with a hostname) as `"host"`. That is the same on every cluster;
  changing it would change every Build plan and the P = 1 golden documents.
- Document digests (`model.index.json`, `binding.json`, `activation.json`) are host-specific by
  design: the shard receipt records inodes, and bindings record file identities. The payloads
  (resident, Expert and drafter packs, literals) are compared byte for byte with the 4-Spark
  reference (`packages/reference-payloads.json`); the release gate (`ops/gate.sh`) is the output check.
- The H8 drafter's ceiling is its own derived reserve, 165,675,008 B above the TP4 profile's pinned
  M12 term (README "Known gaps"); `dspark_head_numerics: bf16` has no such gap.
- The overlay is applied from the build machine's `overlay.patch`; its resident packs are not in
  the reference, so the report checks only the Expert packs for an overlay build.
- A destination that already holds a checkpoint file at its path (e.g. the Engram shards) hashes it
  and keeps it instead of receiving it; the dry-run still counts those bytes as ring traffic.
- 8 machines: the last stage's drafter is A1's plain copy of the parent's adopted `dspark/`, bound
  by `tp4-dspark-bind`, which reads only that directory. A1's tests derive it from a placeholder
  drafter, so binding a real derived drafter is first exercised in the window.
- Our cluster file (`ops/cluster.ours.json`) names the live overlay stages as `stage_dir` and
  `target_stages`: `build-packages` refuses them. Build from a copy with a new `name` and
  `stage_dir`; it already sets `packages.literals_dir` (the 2026-10-21 literals on spark-bc70). The
  H8 head still needs a numpy image (`packages.tools_image`) or `dspark_head_numerics: bf16`.
