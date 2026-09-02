# Trace and manifest schema

## Route trace JSONL

Each non-empty line is one event:

```json
{
  "request_id": "req-001",
  "token_index": 0,
  "layer_id": 3,
  "top_expert_ids": [17, 31, 82],
  "router_scores": [0.41, 0.27, 0.18],
  "selected_expert_ids": [17, 31]
}
```

Rules:

- `(request_id, token_index, layer_id)` is unique;
- indices and Expert IDs are non-negative integers;
- `top_expert_ids` contains no duplicates;
- `router_scores` is finite and has the same length as `top_expert_ids`;
- `selected_expert_ids` contains no duplicates;
- Proxy traces require `top_expert_ids` and `router_scores`;
- Target traces require `selected_expert_ids`;
- Proxy and Target event-key sets must match exactly.

The first simulator uses rank evidence by default, so it remains valid whether
`router_scores` contains logits, softmax weights, or another monotonic score.
Raw scores are preserved for future calibrated predictors.

## Execution Map

`mirage fit-map` writes a versioned artifact:

```json
{
  "schema_version": 1,
  "kind": "conditional_coactivation",
  "joined_events": 10000,
  "fit": {
    "min_support": 8,
    "min_probability": 0.05,
    "max_targets_per_source": 16
  },
  "calibration_request_hashes": [
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  ],
  "target": {"id": "target-model", "sha256": "target-hash"},
  "proxy": {"id": "proxy-model", "sha256": "proxy-hash"},
  "entries": [
    {
      "source_layer_id": 3,
      "source_expert_id": 7,
      "support": 80,
      "targets": [
        {
          "layer_id": 3,
          "expert_id": 17,
          "probability": 0.75,
          "coactivations": 60
        }
      ]
    }
  ]
}
```

For this map kind, `probability == coactivations / support`. V0 only supports
same-layer correspondence. Sources below `--min-support`, targets below
`--min-probability`, and targets past `--max-targets-per-source` are omitted.
An omitted source stays omitted during evaluation; it does not fall back to the
same numeric Target Expert ID.

Model IDs and hashes are copied from `--manifest`. If the map declares a value,
the evaluation manifest must declare the same value; missing or mismatched
metadata fails closed. Use real immutable artifact hashes in experiments; the
values shown above are placeholders.

Mapping data and evaluation data must be split by request before fitting. A
random event-level split leaks adjacent tokens from the same prompt and will
overstate generalization. The map stores domain-separated SHA-256 fingerprints
of calibration request IDs, and simulation rejects a known overlap.

## Expert layout manifest

```json
{
  "schema_version": 1,
  "target": {"id": "target-model", "sha256": "target-hash"},
  "proxy": {"id": "proxy-model", "sha256": "proxy-hash"},
  "experts": [
    {"layer_id": 3, "expert_id": 17, "resident_bytes": 1024}
  ]
}
```

`resident_bytes` is the memory consumed by the executable Target representation,
not necessarily the number of bytes stored on NVMe. V1 will extend this into a
block index with shard offsets, alignment, checksums, owner nodes, and compute
metadata.

## Importing vLLM route capture

Recent vLLM builds can return selected routes when the server starts with
`--enable-return-routed-experts`. Use a non-streaming request and save the full
JSON response, then convert its base64 numpy payload:

```bash
PYTHONPATH=src python3 -m mirage import-vllm-response \
  --response response.json \
  --request-id req-001 \
  --layers 3-44 \
  --output target.jsonl
```

The payload contains selected Top-K IDs, not full router logits. Mirage assigns
deterministic rank scores for the identity baseline. Dense layers must be
excluded explicitly because vLLM's capture buffer leaves their rows zeroed.

Run capture in an isolated vLLM profile with a deliberately bounded KV cache.
The scheduler keeps a slot-indexed route buffer for the whole KV pool; enabling
it on a 1M production serve can consume around a gigabyte of unified memory,
and a near-1M response would also carry an impractically large base64 payload.

The first experiment should be prompt-only: use the same tokenizer and prompt
for Proxy and Target and generate at most one token. Autoregressive rollouts can
diverge immediately; position-only joining of two different generated token
streams is not yet a valid activation-correspondence experiment.
