# GLM-5.3-Flash EXL3 route repeatability pilot

Date: 2026-09-02

This is an execution-repeatability experiment on the Proxy, not a
cross-precision Proxy/Target result.

## Capture profile

- Model revision: `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` at
  `25a44fdbf16862a46b7cc9921142c6c81350af2f`.
- TP=2 across two DGX Spark systems.
- Main routed layers 3–44; auxiliary MTP layer 45 excluded.
- Abliteration, speculative decoding, prefix caching, and CUDA graphs off.
- One sequence; one generated token; temperature zero; seed zero.
- Eight prompts, 248 prompt tokens, 10,416 token-layer events per run.

The stock routed-experts capturer initially rejected GLM5's outer
`UniformTypeKVCacheSpecs`. Mirage's narrow patch recognizes a uniform group
containing `FullAttentionSpec`/`MLAAttentionSpec`. With the patch, vLLM reported
a 2.39 GB scheduler route buffer for 3.32 million slots. This confirms why the
1M collector must drain step chunks rather than retain a KV-pool-wide tensor.

## Fused EXL3 repeatability

Three identical runs with `EXL3_FUSED_MOE=1` produced:

| Pair | Top-K recall | Exact Top-K set rate | Mean Jaccard |
|---|---:|---:|---:|
| A vs B | 97.9035% | 85.0326% | 96.3579% |
| B vs C | 98.7699% | 91.0714% | 97.8558% |
| A vs C | 98.7303% | 90.8794% | 97.7916% |

Layers 3–6 were identical. Drift appeared later and accumulated; the worst
layer in A vs B had 95.2621% Top-K recall. The first generated token could also
change, so this was not a serialization-only difference.

For one Python prompt, five more fused runs produced three distinct trace
hashes. The first three happened to agree; runs four and five diverged.

## Deterministic reference

Setting `EXL3_FUSED_MOE=0` selects the ordered `python_loop` implementation.

- Five repeats of the Python prompt were byte-identical.
- Two repeats of the complete eight-prompt suite were byte-identical.

Comparing one fused run against the deterministic reference over all eight
prompts produced:

- Top-K recall: **94.7221%**;
- exact Top-K set rate: **64.8522%**;
- mean Jaccard: **90.9676%**;
- worst late-layer Top-K recall: about **89.97%**.

This difference is larger than ordinary run-to-run fused variation. It likely
comes from the fused MoE reduction/scatter numerical path accumulating across
layers; identifying the exact kernel instruction is separate from proving the
repeatability gate.

## Decision

All scientific Proxy and Target traces must use a repeatable reference
execution path. A candidate profile must pass repeated byte-identical routing
before its traces can become calibration or evaluation ground truth.

The production fused path remains useful for throughput measurements, but its
routes must not define correspondence labels. Future cross-precision results
must also report the self-repeatability floor for each model/backend pair.
