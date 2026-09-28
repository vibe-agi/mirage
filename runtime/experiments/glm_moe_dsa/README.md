# `glm_moe_dsa` offline reference tools

These programs are model-specific acceptance fixtures. They may use Python,
PyTorch, vLLM, and source safetensors; Mirage's online Runtime may not.

## Freeze the graph

`freeze_graph.py` validates official config and inspection evidence, freezes the
78-layer base-generation graph, and binds the exact Transformers/vLLM source
files used to interpret it. The committed FP8 result is
[`reports/glm53-753b-fp8-graph.json`](../../../reports/glm53-753b-fp8-graph.json).

## Bind the installed reference image

`bind_reference_image.py` proves that the installed vLLM Python data plane is
either byte-identical to the graph's pinned source or differs by an explicitly
reviewed path, exact observed hash, and reason. It also hashes the native
artifacts and binds the hardware/runtime versions. An unlisted mismatch, a stale
allowance, or a missing artifact fails closed.

Run it inside the immutable reference image, mounting the graph read-only. These
three allowances describe the reviewed image deltas; changing the image requires
a new review rather than updating hashes blindly:

```bash
/experiment/bind_reference_image.py \
  --graph /reports/glm53-753b-fp8-graph.json \
  --output /reports/glm53-753b-vllm-reference-image.json \
  --container-image ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  --container-image-id sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
  --hardware-device "NVIDIA GB10" \
  --compute-capability 12.1 \
  --driver-version 580.173.02 \
  --allow-mismatch vllm/model_executor/models/registry.py \
    72e2d1b1699726ee4570af28ef3f89b7afdb45bf138f122503298e5850044ad5 \
    registry-adds-only-DFlash2DraftModel \
  --allow-mismatch vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py \
    13834fa765e997d41f3955182e48e98555893b203c05d25341da62669e7f1b5c \
    restricts-supported-kernel-block-sizes-to-64 \
  --allow-mismatch vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py \
    d665ef2109b0183d48e3541ecd24e9fa8e1dc3e410983bc29b8d997af9d7cd01 \
    adds-valid-topk-length-empty-row-and-no-dense-prefill-handling \
  --native-artifact vllm/_C_stable_libtorch.abi3.so \
  --native-artifact vllm/_moe_C_stable_libtorch.abi3.so \
  --native-artifact vllm/_flashmla_C.abi3.so \
  --native-artifact vllm/_flashmla_extension_C.abi3.so \
  --native-artifact vllm/_qutlass_C.abi3.so \
  --native-artifact \
    vllm/third_party/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so
```

The committed receipt is
[`reports/glm53-753b-vllm-reference-image.json`](../../../reports/glm53-753b-vllm-reference-image.json).
It is reference evidence only; Mirage's online Runtime does not import vLLM.

## Freeze the native operation inventory

First capture installed callable locations, CUDA math policy, backend alignment,
and explicit workspace ownership without loading checkpoint tensors:

```bash
/experiment/native_reference_probe.py \
  --graph /reports/glm53-753b-fp8-graph.json \
  --image-binding /reports/glm53-753b-vllm-reference-image.json \
  --output /reports/glm53-753b-native-reference-probe.json
```

Then join that evidence with one completed layer-streamed reference:

```bash
python3 freeze_operation_inventory.py \
  --graph ../../../reports/glm53-753b-fp8-graph.json \
  --image-binding ../../../reports/glm53-753b-vllm-reference-image.json \
  --native-probe ../../../reports/glm53-753b-native-reference-probe.json \
  --complete-reference ../../../reports/glm53-753b-full-reference.json \
  --output ../../../reports/glm53-753b-operation-inventory.json
```

The resulting 22-family inventory is complete reference semantics, not an
implementation claim. Each declared Mirage v1 Kernel ID remains explicitly
`declared-not-implemented` until its CUDA Plugin passes conformance.

## Probe one upstream layer load

`layer_load_probe.py` constructs one decoder layer inside the pinned reference
image, streams only that layer's official checkpoint tensors through vLLM's
weight loaders, runs native post-load finalization, and records source versus
CUDA parameter layouts. It is the fail-fast gate before a 78-layer reference.

Run it in a clean, short-lived GPU container. The source snapshot and script are
read-only; only the report directory is writable:

```bash
docker run --rm --gpus all --network host --ipc host \
  --user "$(id -u):$(id -g)" \
  --entrypoint python3 \
  -v "$MODEL_CACHE:/hf-model:ro" \
  -v "$MIRAGE_ROOT/runtime/experiments/glm_moe_dsa:/experiment:ro" \
  -v "$MIRAGE_ROOT/reports:/reports" \
  ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  /experiment/layer_load_probe.py \
  --model /hf-model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
  --layer 3 \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-index-sha256 e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf \
  --container-image ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  --container-image-id sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
  --output /reports/glm53-753b-layer3-load.json
```

Mount the complete Hugging Face model-cache directory, not only its snapshot:
snapshot entries are relative symlinks into the sibling `blobs` directory. Run
dense/full-indexer layer `0`, MoE/shared-indexer layer `3`, and MoE/full-indexer
layer `6` twice. Every run must remain below the plan's 96 GiB ceiling, consume
every selected source tensor exactly once, have no missing runtime parameter,
and produce deterministic source, loaded, and final CUDA inventory hashes.

Close their source-to-CUDA relationship with:

```bash
python3 runtime/experiments/glm_moe_dsa/freeze_load_transform_inventory.py \
  --graph reports/glm53-753b-fp8-graph.json \
  --operation-inventory reports/glm53-753b-operation-inventory.json \
  --pair reports/glm53-753b-layer0-load.json reports/glm53-753b-layer0-load-repeat.json \
  --pair reports/glm53-753b-layer3-load.json reports/glm53-753b-layer3-load-repeat.json \
  --pair reports/glm53-753b-layer6-load.json reports/glm53-753b-layer6-load-repeat.json \
  --output reports/glm53-753b-load-transform-inventory.json
```

This receipt rejects any unexplained source or CUDA operand. It also freezes the
per-Expert post-finalize operand templates. Descriptor closure is not a
numerical hash of the transformed bytes and does not claim the Mirage Plugin is
implemented.

## Execute one real DSA/MLA layer

`layer_forward_probe.py` advances token ID 42 through dense/full-indexer layer 0
twice from zeroed cache state. It requires a semantic causal top-k set of exactly
`[0]`, nonzero native MLA and indexer caches, finite hidden/residual outputs, and
a byte-identical repeat receipt. Use the same mounts and immutable identities as
the load probe, replacing its command with:

```bash
/experiment/layer_forward_probe.py \
  --model /model \
  --layer 0 \
  --token-id 42 \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-index-sha256 e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf \
  --container-image ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  --container-image-id sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
  --output /reports/glm53-753b-layer0-forward.json
```

This remains an offline upstream reference. It is not the Mirage Runtime and it
does not turn a representative layer into a complete-model claim.

## Close one fixed routed-Expert operation

The P4 harness consumes the final CUDA-ready Package directly and invokes the
formal `RoutedExpertKernelPluginV1` seam with one deterministic BF16 token,
route-order Expert IDs `0..7`, and fixed binary-exact route weights. The strong
gate requires an exactly eight-Block layer-3 Package. A one-Block alias can be
run only as an explicitly weak math/layout diagnostic and is never accepted as
the eight-Expert numerical gate.

Build the isolated CUDA harness on GB10 without adding it to the shared Runtime
CMake graph:

```bash
cmake -S runtime/experiments/glm_moe_dsa \
  -B /tmp/mirage-p4-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DMIRAGE_GLM_MOE_DSA_BUILD_CUDA_HARNESS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build /tmp/mirage-p4-cuda --parallel
ctest --test-dir /tmp/mirage-p4-cuda --output-on-failure

/tmp/mirage-p4-cuda/mirage_glm_moe_dsa_fixed_routed_expert_harness \
  --package /path/to/layer3-experts0-7 \
  --layer 3 \
  --route-experts 0,1,2,3,4,5,6,7 \
  --report /path/to/reports/p4-mirage.json
```

The harness hashes the complete Package before CUDA activation, materializes
all Blocks and buffers before the timed launch, and emits adjacent raw input
and BF16 output files. Its online launch contains no Python, PyTorch, vLLM,
JIT, repack, file I/O, or `cudaMalloc`.

Next, run the independent upstream Oracle inside the immutable pinned vLLM
image. The report and its adjacent raw input must be mounted together. The
Oracle reconstructs the input independently, rehashes the Package, proves all
eight final Expert Blocks byte-for-byte against vLLM's finalizer, and executes
`RoutedExperts.forward_modular` twice with the same manual routes:

```bash
docker run --rm --gpus all --network host --ipc host \
  --user "$(id -u):$(id -g)" \
  --entrypoint python3 \
  -v "$MODEL_CACHE:/hf-model:ro" \
  -v "$MIRAGE_ROOT/runtime/experiments/glm_moe_dsa:/experiment:ro" \
  -v "$P4_PACKAGE:/package:ro" \
  -v "$P4_REPORTS:/reports" \
  "$PINNED_VLLM_IMAGE" \
  /experiment/fixed_routed_expert_oracle.py \
  --model /hf-model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
  --package /package \
  --harness-report /reports/p4-mirage.json \
  --container-image "$PINNED_VLLM_IMAGE" \
  --container-image-id "$PINNED_VLLM_IMAGE_ID" \
  --output /reports/p4-upstream.json
```

Finally compare the two raw BF16 vectors. The gate remains fixed at cosine
similarity at least `0.9999`, normalized RMSE at most `0.01`, and finite output;
the script also reports exact bitwise equality without requiring it:

```bash
python3 runtime/experiments/glm_moe_dsa/compare_routed_expert_oracle.py \
  --mirage-report "$P4_REPORTS/p4-mirage.json" \
  --oracle-report "$P4_REPORTS/p4-upstream.json" \
  --output "$P4_REPORTS/p4-comparison.json"
```

The first official GB10 run is preserved under
[`reports/glm53-753b-p4-routed-expert`](../../../reports/glm53-753b-p4-routed-expert/).
All eight layer-3 Blocks were byte-exact to the pinned finalizer. The CUDA
correctness backend produced cosine `0.9999999961731154` and normalized RMSE
`0.00008749573101992066` against `RoutedExperts.forward_modular`, passing the
frozen `0.9999 / 0.01` gates. Its Plugin, hardware, immutable reference image,
vLLM revision, and harness-report digest form one fail-closed receipt chain.

This backend intentionally uses scalar CUDA GEMMs. It proves semantics and the
direct CUDA-ready Block boundary; it is not evidence that the production AOT
DeepGEMM/CUTLASS path or its performance is complete.

This closes fixed routed Expert execution only. Because the IDs are supplied
manually, it does not claim the official Router selected the same Top-8 set or
that shared-Expert/full-layer execution is complete.

## Stream the complete base graph

`full_model_reference.py` retains only one finalized layer at a time, persists
hidden/residual and the shared sparse-token buffer after every layer, and can
resume only when every immutable identity field still matches. New captures bind
the Worker IR priority, actual Norm provider, installed sources/native library
and helper hashes. They are `diagnostic-partial` / `diagnostic-complete`, **not
accepted full-layer Oracles**: the image's attention patches remain unqualified.
Use a new state directory; do not resume or relabel historical numerical runs.
Start with Layer 0:

```bash
python3 /experiment/full_model_reference.py \
  --model /model \
  --token-id 42 \
  --state-dir /state/token-42 \
  --stop-after-layer 0 \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-index-sha256 e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf \
  --container-image ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  --container-image-id sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
  --image-binding /reports/glm53-753b-vllm-reference-image.json \
  --vllm-source /vllm-source \
  --output /reports/glm53-753b-full-reference-partial.json
```

`/vllm-source` must be the pinned source checkout, including `.git`, mounted
read-only. Removing `--stop-after-layer` resumes through layer 77, final RMSNorm,
the untied LM head, full logits and greedy selection, but does not upgrade the
diagnostic qualification. Do this only after the plan's bounded gates. The state
and report directories must be writable durable mounts; source remains read-only.
`sequence_reference.py` also requires `--vllm-source` and uses the same profile;
its status is `diagnostic-profile-pending-not-mirage-accepted`.

## Recover only a completed durable state

`full_model_finalize.py` is an exceptional recovery/closure checker. It refuses
any state short of all 78 contiguous layers, binds the original runner and both
support-file hashes, rereads the final carry receipts, and only then executes the
official final norm and LM head. Mount `/state` read-only so the check cannot
advance or rewrite the expensive layer run:

This legacy checker is only for the historical unprofiled reference. Its closed
identity rejects new Worker-profile progress; recover those runs through the
same `full_model_reference.py` invocation instead.

```bash
/experiment/full_model_finalize.py \
  --model /model \
  --state-dir /state \
  --token-id 42 \
  --max-positions 128 \
  --block-size 64 \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-index-sha256 e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf \
  --expected-reference-runner-sha256 "$REFERENCE_RUNNER_SHA256" \
  --expected-forward-support-sha256 "$FORWARD_SUPPORT_SHA256" \
  --expected-load-support-sha256 "$LOAD_SUPPORT_SHA256" \
  --container-image ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  --container-image-id sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
  --output /reports/glm53-753b-full-reference-finalized.json
```

This does not turn a partial prefix into a full reference and does not count as
an independent second layer execution.

## Compare two clean complete runs

This section describes historical unprofiled receipts. The current comparison
tool rejects diagnostic status; do not change it to `pass` to bypass qualification.

After executing the full graph from two empty state directories, compare only
semantic receipts. Timing and allocator telemetry are deliberately excluded,
while all 78 hidden/residual states, 75 Router choices, cache semantics, final
logits, and greedy selection must match:

```bash
python3 compare_full_references.py \
  --first /reports/glm53-753b-full-reference.json \
  --second /reports/glm53-753b-full-reference-repeat.json \
  --output /reports/glm53-753b-full-reference-repeatability.json
```

The result reports whether distinct bound runner sources established independent
processes; copying or merely re-finalizing one durable layer state never does.

## Freeze public prompt token IDs

`freeze_prompt_tokens.py` runs without a GPU and with networking disabled. It
loads only the pinned local tokenizer, applies the official chat template with an
explicit reasoning effort and assistant generation prefix, and requires the
rendered text to re-encode byte-for-byte to the same Token IDs:

```bash
/experiment/freeze_prompt_tokens.py \
  --model /model \
  --prompts /examples/pilot-prompts.jsonl \
  --expected-count 8 \
  --reasoning-effort max \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-tokenizer-sha256 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d \
  --expected-tokenizer-config-sha256 98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc \
  --expected-chat-template-sha256 69bb3ab52067898e2466b855407636de559568947f367945842aabcb7fcc1705 \
  --output /reports/glm53-753b-public-prompt-tokens.json
```

The committed fixture is an input oracle for later 8×16-token generation; it is
not evidence that Mirage can execute those prompts yet.
