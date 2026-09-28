# Model adapter experiments

Everything below this directory is model-family-specific validation code. It is not
part of the Mirage Runtime core and is disabled by default. Build it only with:

```bash
cmake -S runtime -B runtime/build \
  -DMIRAGE_BUILD_MODEL_EXPERIMENTS=ON
```

The generic Runtime owns Block Store activation, Expert Faults, Arena leases, the
device Page Table, package validation, and kernel lookup. A model Adapter owns:

- checkpoint tensor recognition;
- Router semantics;
- Expert operand layout;
- quantization and numerical contract;
- one or more kernel plugins addressed by immutable kernel IDs.

An experiment becomes a supported Adapter only after its package compiler and
kernel plugin validate the generic descriptors and pass resident-reference parity.

## Offline full-model reference

`glm5_next/full_model_reference.py` is an offline, model-specific reference tool.
It is not linked into or called by the Mirage Runtime. It uses the pinned upstream
vLLM implementation to load exactly one decoder layer at a time, checkpoints the
mHC carry after every layer, and resumes only when checkpoint, implementation,
launch, CUDA capability, and container identities still match.

Mount the `glm5_next` experiment scripts together because the full-model runner
deliberately reuses the already validated layer loader and metadata builders:

```bash
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  --entrypoint python3 -e PYTHONPATH=/probe \
  -v <PROBE_DIR>:/probe \
  -v <HF_CACHE>:/hf:ro \
  <PINNED_IMAGE> \
  /probe/full_model_reference.py \
  --model-root /hf/<PINNED_MODEL_SNAPSHOT> \
  --token-id <FROZEN_TOKEN_ID> \
  --max-positions 128 \
  --state-dir /probe/state \
  --output /probe/full.json \
  --container-image <PINNED_IMAGE> \
  --container-image-id <PINNED_IMAGE_ID>
```

`--stop-after-layer N` creates a bounded partial receipt. Re-running the same
command without that option continues from `state/progress.json`; it does not
reload an already durable layer prefix. A changed script, checkpoint, token,
launch shape, GPU architecture, or declared image is rejected as stale progress.

If all decoder layers are durable but the final norm/head step fails, do not edit
`progress.json` or replace its source identity. Run the separately identified
recovery finalizer instead:

```bash
python3 /probe/finalize_full_model_reference.py \
  --model-root /hf/<PINNED_MODEL_SNAPSHOT> \
  --state-dir /probe/state \
  --output /probe/final-head.json \
  --container-image <PINNED_IMAGE> \
  --container-image-id <PINNED_IMAGE_ID>
```

The finalizer revalidates the complete layer prefix, final carry, checkpoint,
container declaration, SM/cache layout, and memory ceiling. Its receipt binds the
original progress hash, carry hash, original layer-runner hash, and finalizer hash;
it never masquerades as one uninterrupted run.

After an independent clean run produces an integrated `full.json`, compare every
deterministic layer and final-head field and emit a public receipt with:

```bash
python3 glm5_next/compare_full_model_references.py \
  --first-progress <FIRST_STATE>/progress.json \
  --first-final <FIRST_RUN>/final-head.json \
  --repeat-full <REPEAT_RUN>/full.json \
  --native-mapped-manifest <FIRST_RUN>/native-mapped-artifacts.sha256 \
  --native-jit-manifest <FIRST_RUN>/native-jit-artifacts.sha256 \
  --output full-model-reference-agreement.json
```

The comparison excludes timing and memory samples, but requires exact equality of
every load contract, hidden/mHC receipt, Router selection, attention-cache
receipt, normalized hidden state, full-logits digest, Top-10, and greedy token.

### Frozen native dispatch and workspace evidence

`glm5_next/native_reference_probe.py` records the actual frozen-image dispatch
sources and explicit workspace facts without loading the model. Model dimensions
are required inputs so the probe derives backend padding and scratch sizes instead
of embedding GLM constants in its implementation:

```bash
python3 /probe/native_reference_probe.py \
  --hidden-size 4096 \
  --routed-experts 288 \
  --top-k 8 \
  --expert-intermediate-size 2048 \
  --hc-residual-streams 4 \
  --output /probe/native-reference-probe.json
```

`glm5_next/native_reference_report.py` strictly joins that receipt with the R0
semantic inventory, accepted full-model agreement, and raw mapped/JIT manifests
and log from the accepted run:

```bash
python3 glm5_next/native_reference_report.py \
  --inventory ../../reports/full-model-r0-inventory.json \
  --source-probe ../../reports/glm53-native-reference-probe.json \
  --full-model-agreement ../../reports/glm53-full-model-reference-agreement.json \
  --mapped-manifest <NATIVE_MAPPED_MANIFEST> \
  --jit-manifest <NATIVE_JIT_MANIFEST> \
  --reference-log <REFERENCE_LOG> \
  --output ../../reports/glm53-native-operation-contracts.json
```

Raw manifests and logs remain local run evidence because they contain machine
paths. The report publishes only allow-listed artifacts under normalized logical
paths and fails closed on any missing identity, source, operation, artifact group,
selection marker, or workspace owner.

### Frozen multi-token sequence reference

`glm5_next/sequence_reference.py` extends the same official-FP8 boundary to the
frozen prompt suite without making every prompt reload every decoder layer. It
loads one layer, advances all known positions of each sequence with isolated
KDA/DSA state, checkpoints every sequence carry, then unloads the layer. This is
still an offline model-Adapter experiment; it is not an implementation shortcut
for the model-generic Runtime.

```bash
python3 /probe/sequence_reference.py \
  --model-root /hf/<PINNED_MODEL_SNAPSHOT> \
  --prompt-fixture /probe/full-model-r0-prompts.json \
  --max-positions 128 \
  --state-dir /probe/sequence-state \
  --output /probe/sequence-reference.json \
  --container-image <PINNED_IMAGE> \
  --container-image-id <PINNED_IMAGE_ID>
```

An optional `--candidate-continuations <JSON>` supplies already-known token IDs
for teacher-forced verification. Candidate request IDs must exactly match the
prompt fixture. Candidate tokens are never promoted merely because the forward
pass completed: the receipt reports the first position where official greedy
logits disagree and recommends only the verified prefix plus one authoritative
Target token. Use the checked advance tool to prepare the next round:

```bash
python3 glm5_next/advance_sequence_candidates.py \
  --reference sequence-reference.json \
  --output next-candidates.json
```

An OpenAI-compatible model may provide an untrusted 16-token suffix to reduce the
number of official sweeps. Supply the latest officially advanced candidate file
as a prefix so the seed model continues from Target-confirmed history:

```bash
python3 glm5_next/seed_sequence_candidates.py \
  --prompt-fixture ../../reports/full-model-r0-prompts.json \
  --prefix-candidates next-candidates.json \
  --endpoint http://<CANDIDATE_HOST>:<PORT> \
  --model <CANDIDATE_MODEL> \
  --output seeded-candidates.json
```

The helper sends pre-tokenized inputs and requires the API to echo every prompt
token ID and return the exact requested token count. Its output carries
`acceptance_authority: false`; only a subsequent official-FP8 teacher-forced
receipt can promote any part of the suffix.

Run the complete capture again from an empty state directory, then compare the
two references while excluding only timing and memory samples:

```bash
python3 glm5_next/compare_sequence_references.py \
  --first first-sequence-reference.json \
  --repeat repeat-sequence-reference.json \
  --output sequence-reference-agreement.json
```

This conservative loop is intentional. Logits after a mismatching candidate are
conditioned on an invalid history and cannot be treated as autoregressive Target
output. A close external implementation may seed all 16 candidate tokens to
reduce the number of rounds, but only the official FP8 receipt is acceptance
truth.
