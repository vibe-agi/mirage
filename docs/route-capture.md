# Route capture

## Bounded pilot

V0 first uses vLLM's existing non-streaming `routed_experts` response. This is
appropriate for tens or hundreds of bounded prompts, not for 1M-context bulk
collection.

Start an isolated vLLM profile with:

- `--enable-return-routed-experts`;
- prefix caching disabled;
- speculative decoding disabled;
- one sequence and eager execution for the first correctness run;
- a bounded model length and batched-token count.

For the selected GLM EXL3 Proxy, scientific capture also requires
`EXL3_FUSED_MOE=0`. The fused path failed the repeatability gate; see
[experiments/glm53-route-repeatability.md](experiments/glm53-route-repeatability.md).

Then capture the same raw prompts from Proxy and Target:

```bash
mirage capture-openai \
  --prompts examples/pilot-prompts.jsonl \
  --endpoint http://127.0.0.1:8888 \
  --model model-name \
  --layers 3-44 \
  --output reports/proxy.jsonl \
  --raw-dir reports/proxy-raw
```

The client always requests exactly one generated token, temperature zero, seed
zero, and a non-streaming response. It preserves request IDs from the dataset
and writes raw responses under request-ID fingerprints when `--raw-dir` is set.

Use the completions endpoint for the first experiment. Chat templates can
otherwise differ across deployments before tokenization and invalidate
position-based pairing.

## Why this cannot be the 1M collector

The current vLLM capture manager indexes routes by the full KV block pool. Its
memory is approximately:

```text
KV slots × hidden layers × Top-K × Expert-ID bytes
```

The final response also serializes the entire NumPy tensor through Base64.
Both costs are unnecessary for offline trace collection. The 1M collector will
instead drain per-step CPU route tensors into append-only binary shards and
will never allocate a request-wide or KV-pool-wide route buffer.

Prefix caching is disabled in the pilot so every paired token is recomputed by
both models. Speculative decoding is disabled so auxiliary MTP/DFlash routes do
not mix with main-model layers.

## GLM5 uniform MLA compatibility

Some vLLM revisions search only for an outer `FullAttentionSpec` when binding
route slots. GLM5 wraps its MLA specs in `UniformTypeKVCacheSpecs`, causing
startup to fail with `Routed-experts capture requires a full-attention KV cache
group`.

Mirage provides a source-drift-checked, idempotent patch:

```bash
mirage patch-vllm-capture \
  --file /path/to/vllm/model_executor/layers/fused_moe/routed_experts_capturer.py
```

The patch accepts a uniform group only when at least one inner spec is a real
`FullAttentionSpec` subclass. Unknown source shapes fail closed rather than
being edited approximately.
