# GLM-5.3-Flash model-pair audit

Date: 2026-09-02

## Selected pair

- Proxy: `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw`, revision
  `25a44fdbf16862a46b7cc9921142c6c81350af2f`.
- Target: `zai-org/GLM-5.3-Flash`, revision
  `03eb5366286afd40d2221b1d9c63a6dd1ba4832e`.

Both report 45 main hidden layers, 42 main routed MoE layers, 288 Experts per routed
layer, and Top-8 routing. The main Expert coordinate set therefore contains 12,096
entries.

Both checkpoints also contain an auxiliary layer 45 for MTP. Mirage excludes
its Router and 288 Experts from main-path capacity and reports them separately.

## Physical layout

| Measurement | EXL3 Proxy | Official FP8 Target |
|---|---:|---:|
| Indexed model bytes | 175,622,979,576 | 328,326,771,576 |
| Indexed model GiB | 163.562 | 305.778 |
| Main routed Expert bytes | 152,648,955,648 | 304,480,124,928 |
| Main routed Expert GiB | 142.165 | 283.569 |
| Bytes per Expert | 12,619,788 | 25,171,968 |
| MiB per Expert | 12.035 | 24.006 |
| Main Router bytes | 99,138,816 | 99,138,816 |
| Auxiliary Expert bytes | 3,634,498,944 | 7,249,526,784 |

The Proxy routed-Expert representation is 50.1343% of the Target. Its routed
Experts use EXL3 integer/codebook tensors; the Target uses FP8 weights plus FP32
scales.

## Router control

Both main Router layouts contain 42 BF16 matrices and 42 FP32 correction biases.
Their content hashes are exactly equal:

```text
d0f03d7f710045b463ea6af675ab14d390d473022de8efba93813fab963edba7
```

This is a useful controlled experiment. Router parameters are held constant,
while previous routed-Expert outputs can perturb later hidden states and hence
later routes. Layer 3 should initially agree; divergence in later layers or
longer contexts measures accumulated cross-precision activation drift.

It also prevents a false interpretation: high route agreement does not show
that a separately trained small model predicts the Target. It shows how well a
4-bit execution of the same model predicts its official FP8 execution.

## Decision

The pair passes the model-audit gate:

- topology is directly comparable;
- Proxy Expert storage is materially smaller;
- Router identity is proven rather than assumed;
- the 305.778 GiB Target exceeds two 128 GB DGX Spark systems even before KV,
  Runtime, buffers, and the Proxy are reserved.

Proceed to paired prompt-only route collection. The first test must report
route agreement by layer and context position before fitting a more complex
correspondence map.
