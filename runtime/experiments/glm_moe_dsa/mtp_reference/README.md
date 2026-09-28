# Official GLM-5.3 MTP S0 reference

This offline Adapter fixture loads only official layer 78 plus the shared
embedding and LM head. It consumes the authenticated post-final-norm target
hidden states from the existing complete 19-position reference, replays the
prompt sequentially to build the MTP KV state, then executes up to eight draft
steps. Step 0 computes the MTP indexer TopK; recycled steps use the checkpoint's
`index_share_for_mtp_iteration=true` behavior and reuse that TopK.

The output freezes the actual upstream `fused_eh_norm`, `eh_proj`, decoder,
Router, final Norm, logits, draft IDs, caches and source provenance. It also
teacher-forces every complete target-history window to measure proposer
acceptance and times uncaptured warm K=1/K=4 proposal cycles. The percentile
summary uses nearest-rank indexing. It does not claim equivalence to vLLM's
batched prefill, does not run target verification, and is not an online Mirage
dependency.

Host-only validation:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runtime/experiments/glm_moe_dsa \
python3 -m unittest mtp_reference.test_capture -v
```

The GPU invocation must use the pinned reference image, a read-only official
checkpoint and target-reference mount, a pinned vLLM checkout, a fresh output
directory, the frozen image-binding receipt, `--network none`, and an external
hard timeout. The program itself
rejects a non-GB10 GPU, source drift, incomplete history, unsafe descriptors,
missing layer-78 operands and execution above the 96 GiB gate.
