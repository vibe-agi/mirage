# Bounded causal-retention evidence

2026-09-07. This is **offline accounting**, not a native performance result.

The [source manifest](source-manifest.json) binds the official GLM-5.3
`187fb9…` Worker reference `52c23f08…` and first raw archive `67188427…`.
Only 65 **supplied** token positions and routed layers 3–6 are represented:
260 events, 2,080 Expert demands, 538 different Expert Keys. The 1,024-key
possible domain is only 36.28125 GiB. Neither this partial trace nor a 64 GiB
cache that holds its entire domain establishes full-model locality.

The [replayer](../../src/mirage/causal_replay.py) has 17 interface tests and an
independent 702-case/4,996-event comparison against the actual C++ ExpertArena.
That comparison covers cold-start, equal-size, synchronous single-thread
metadata, including 555 mixed-hit/miss steps and 4,217 evictions. It does not
prove asynchronous I/O, GPU lifetime, fixed-slot heterogeneous layouts or timing.

The [fixed-grid summary](summary.json), SHA
`c04bb04cfc851fa0fe260b7ba1dc190fe84b3763ae2978b0d6effcb8cdb50442`,
compares LRU with request-local normalized decayed frequency, decay=.99,
empty initial cache and the same declared final FP8 Block size, 38,043,648 B.
No hyperparameter was selected using this capture's result.

| Capacity in Blocks | LRU misses | Decayed-frequency misses | Modeled read reduction |
|---:|---:|---:|---:|
| 8 | 2080 | 2080 | 0% |
| 16 | 2080 | 1765 | 15.14% |
| 32 | 1342 | 1466 | -9.24% |
| 64 | 1113 | 1188 | -6.74% |
| 96 | 947 | 1017 | -7.39% |
| 128 | 849 | 896 | -5.54% |
| 192 | 735 | 744 | -1.22% |
| 256 | 665 | 674 | -1.35% |

Negative values mean more modeled reads. This does **not** support replacing
native LRU with this frequency policy. It is one non-generated, four-layer
diagnostic with no timing model, no independent development-request population,
no measured NVMe traffic and no predictor or prefetch running online.

## Reproduce

From the repository root:

```sh
PYTHONPATH=src:tests python3 -m unittest test_causal_replay -v
python3 reports/runtime-causal-retention/run_oracle.py --repo "$PWD"
```

The second command compiles the unchanged native Arena source with the included
[harness](arena_oracle.cpp). Build output stays alongside that harness.

```sh
replay_output=$(mktemp -d)
python3 reports/runtime-causal-retention/replay-bounded-routes.py \
  --output "$replay_output/results"
```

The portable reproducer keeps the same input/source pins and emits full
per-event reports plus a summary. Its runner hash differs from the original
run's locally mounted-path script; do not rewrite the archived summary's source
identity. Counts and per-event report hashes can be compared independently.

To export the reference again, provide the separately retained, verified
`receipt.json` and `first.safetensors`; they are not copied into this repo:

```sh
python3 runtime/experiments/glm_moe_dsa/export_causal_routes.py \
  --reference-dir /absolute/real/reference-directory \
  --output /absolute/real/new-export-directory
```

Use actual resolved paths: the exporter rejects symlink path components
(on macOS `/tmp` is an alias of `/private/tmp`). Tests needing the captured
archive require `MIRAGE_WORKER_REFERENCE_FIXTURE` explicitly; otherwise they
skip with a stated reason. Do not publish private text, token sequences or
features when extending the corpus beyond this public supplied-token fixture.
