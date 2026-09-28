# Original layer0 dense FFN capture

This bounded producer calls the pinned original `DeepseekV2MLP` once:
BF16 `[1,6144]` → gate/up BF16 `[1,24576]` → original `SiluAndMul`
BF16 `[1,12288]` → down BF16 `[1,6144]`. It does not execute the decoder,
rerun the 65-token capture, or implement an alternate numerical reference.

The input is exclusively the separately authenticated norm→FFN receipt
`f787c9ecb83b51620e18f16eaac14f93f08f222d329545e36a16c4ad56cd0f1c`.
Its input SHA is `70a5f60c8c695b2fa775d699ea63ea45cd95a943abdc6b9ded157d29941ebc8a`;
the independent original sequence MLP output SHA is
`6fd60f36bf060a29be86f8952035c9418b45e483d5650a1b86be31b0900389b1`.
Both raws are 12,288 bytes. `expected_mlp_output.bin` must accompany the receipt;
it remains CPU-only. The original `52c23…` receipt was not rewritten and did not
contain `ffn_input`. The input receipt's exact `614829…`→`e15f…` AOT-helper
transition remains recorded; the new complete Worker profile must match exactly.

Run only in the unchanged pinned image on the authorized target. All arguments
below are explicit existing paths except the fresh output directory:

```sh
python -B runtime/experiments/glm_moe_dsa/dense_ffn_probe/probe.py \
  --package /work/package \
  --expected-model-root-sha256 53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442 \
  --model-root /model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
  --vllm-source /work/upstream/vllm \
  --deepgemm-source /work/upstream/deepgemm \
  --image-binding /work/image-binding.json \
  --input-receipt /work/layer0-native-dense-input-bound/receipt.json \
  --input-raw /work/layer0-native-dense-input-bound/ffn_input.bin \
  --output /work/dense-ffn-measurement
```

The producer reuses the existing retained-FD Package reader, reference profile,
original load/finalize helper, and atomic AOT publisher. It pins the current
attention-output helper SHA `ffee3c2f…`. The original DeepGEMM header and include
inventory are mandatory; the Mirage math-barrier override is not an Oracle input.
Paths reject symlink components and parent traversal; only the existing helper's
strict standard-HF metadata leaf handling is reused.

Published `measurement.json` binds four native-finalized W/SF views, their full
before/after raws, input/expected/output and gate/up/activation intermediates,
both original FP8 inputs, original scale spans 180/372B, and separately prepared
full scale footprints 192/384B. Full scales are never read beyond or substituted
for the original allocations. Each actual generated factor determines whether
an original retained FP32 partial tensor must be captured. No F1/workspace result
is preset. Two projection phases may reuse one already loaded reducer.

The receipt preserves actual JIT source/cubin, compiler commands, include
identity, config, TMA/launch logs, and post-reference `cuFuncGetParamInfo` queries
of separately loaded captured SASS modules. Original Driver argument values,
raw TMA bytes, and quant/activation device entry/launch tracing remain **pending**.
SiLU's internal BF16 rounding is identified from pinned source semantics, not
misrepresented as a separately captured original tensor. Synchronizations,
raw copies, extended allocation lifetimes, and diagnostic module queries are
explicit observation perturbations.

Failures retain sibling private staging with logs/raws and `failure.json`; they
do not publish the final directory. Competing publishers to one final name must
be externally serialized. Successful capture is not a Plugin, full-layer,
all-layer, or runtime qualification.

Host checks (no CUDA acceptance):

```sh
.venv/bin/python -B -m unittest discover \
  -s runtime/experiments/glm_moe_dsa/dense_ffn_probe -p test_probe.py
```

Authenticated-fixture tests use `MIRAGE_DENSE_INPUT_FIXTURE`, with the current
local Main-provided directory as a fallback. They explicitly skip if unavailable;
all ran locally during handoff. External process/framework/JIT protocol fakes
do not simulate tensor arithmetic and are not GPU passes.
