# Prefix0 LM-head measurement

Offline-only producer for one original `ParallelLMHead → LogitsProcessor →
UnquantizedEmbeddingMethod → F.linear` call. It loads only `lm_head.weight`,
not 78 decoder layers. Snapshot inspection reads the shard metadata; the retained
Package reader still verifies the complete published Package before and after use.

The input is Main's independently captured native final Norm after layer0:
receipt `3e42753563ae70c126024a8ec47abdae9a743cff2370930730a587434498cf17`.
All five input artifacts are pinned and checked, including source hidden/residual,
gamma and final residual. Only the normalized BF16 `[1,6144]` input is uploaded to
the head. The historical sequence/profile/receipts are not rewritten.

The original loader/finalizer materializes the BF16 `[154880,6144]` head.
Its source bytes, actual native layout and Parameter bytes must match the real
Package view. The 1.9 GB weight is hashed/compared, not duplicated into an output
artifact. Synchronous read-only copies observe the original F.linear input/output;
the original call, dtype, layout, BLAS preference and workspace policy are kept.

## Run only in the pinned image, scheduled by Main

Read-only mounts: this repository, the official `187fb9…` snapshot, the pristine
`487ecf187…` vLLM checkout, the immutable `112390…` image-binding JSON, the complete
`53ac677c…` prefix0 Model Package, and the authenticated input directory. The
output parent must be writable. Example container-side paths:

```sh
python /repo/runtime/experiments/glm_moe_dsa/lm_head_probe/probe.py \
  --input-receipt /work/layer0-native-head-input/receipt.json \
  --expected-input-receipt-sha256 3e42753563ae70c126024a8ec47abdae9a743cff2370930730a587434498cf17 \
  --package /package \
  --expected-model-root-sha256 53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442 \
  --model-root /model --vllm-source /vllm-source \
  --image-binding /evidence/reference-image-binding.json \
  --output /work/lm-head-measurement
```

The parent starts a fresh worker with public cuBLAS logging, a 300-second timeout,
and no warmup. It removes only the three detailed `CUBLASLT_LOG_*` settings: that
logger correlated with exit-time heap corruption in this exact image. It never
bypasses teardown or changes math/workspace to obtain a successful exit.

Outputs include input before/after (12,288 B each), original projection and full
BF16 logits (309,760 B each), native argmax I64 (8 B), actual pointer/layout facts,
source/profile/loaded-library hashes and raw logs. Only `measurement.json` in the
published output marks a normally exited, hash-closed capture. Failures retain
diagnostics without publishing that marker; existing output is not replaced.

The public BLAS API, transpose/MNK/leading dimensions, compute/math modes,
algorithm and used workspace must be read from the actual retained log or a
subsequent trace. The producer deliberately leaves interpreted API/algorithm and
minimum workspace unknown: a configured workspace getter is not an algorithm
requirement. A log containing only initialization is not proof of a GEMM entry.

This is prefix0 diagnostic head evidence, not full78 logits, complete layer0,
ModelRuntime/Plugin acceptance, allocation-trace or 96 GiB UMA proof. Host tests
use synthetic protocol data and do not prove CUDA numerics.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests:runtime/experiments/glm_moe_dsa \
  python3 -m unittest lm_head_probe.test_probe -v
```
