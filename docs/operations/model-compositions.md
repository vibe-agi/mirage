# V4.1 model compositions

## Official 1017 native source locks

The registered `deepseek-v41-flash-1017-mxfp4-sm121a-v1` profile admits exactly
`deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170`
with its complete official config and tokenizer. It retains all six MXFP4
expert operands unchanged and selects `flash_1017_v1` attention. Native source
files are ordinary `config.json`, `model.safetensors.index.json` and every
indexed complete safetensors shard. Admission rejects `hf_quant_config.json`,
headers-only evidence, stale index totals, incomplete payload extents and
config differences. Upstream documentation/code may remain beside those files.

The base-only recipe is
[`deepseek-v41-1017-native-base.json`](../../configs/models/deepseek-v41-1017-native-base.json).
The paired recipe
[`deepseek-v41-1017-native-drowzeys.json`](../../configs/models/deepseek-v41-1017-native-drowzeys.json)
selects the immutable drowzeys 1017 patch; both serve `deepseek-v4.1-flash`.
After separately authenticating and obtaining complete local inputs:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.composition lock \
  --recipe configs/models/deepseek-v41-1017-native-drowzeys.json \
  --source /path/to/complete-1017-base --tokenizer /path/to/tokenizer.json \
  --patch /path/to/wo_b_l10_35_1017.safetensors \
  --output /path/to/new-1017-lock.json
```

Use the base-only recipe and omit `--patch` for the base-only lock. Recipe
schema remains 1; native locks use schema 2 and omit quantization-metadata
fields. Lock creation hashes every complete file and checks exact config,
native full-family inventory, paired replacement/source views and unchanged
file identities. `load_composition_source` reopens and verifies those locked
bytes; native acquisition/verification receipts state adopted-local authority,
without scalar-calibration claims. Locks record reproducibility, not publisher
authentication or executed-model quality.

## Native source-only packages and unbound stages

The neutral `composition_stage` CLI supports the registered native 1017
profile. Run `inputs` once, then `experts` for ranks 0 and 1, then `assemble`
for ranks 0 and 1. Every output must be a new path. Atomic output publication
requires Linux `renameat2(RENAME_NOREPLACE)`; unsupported hosts fail closed.
These commands perform offline CPU verification and packaging.

The following commands are operator templates; replace every `/path/to/...`
and supply an independently reviewed original RoPE generation receipt digest:

```sh
python3 -m runtime.experiments.deepseek_v41.composition_stage inputs \
  --source /path/to/complete-1017-base --composition-lock /path/to/new-1017-lock.json \
  --tokenizer /path/to/tokenizer.json --output /path/to/new-native-inputs

python3 -m runtime.experiments.deepseek_v41.composition_stage experts \
  --source /path/to/complete-1017-base --composition-lock /path/to/new-1017-lock.json \
  --inputs /path/to/new-native-inputs --rank 0 --output /path/to/new-native-expert-rank0
python3 -m runtime.experiments.deepseek_v41.composition_stage experts \
  --source /path/to/complete-1017-base --composition-lock /path/to/new-1017-lock.json \
  --inputs /path/to/new-native-inputs --rank 1 --output /path/to/new-native-expert-rank1

python3 -m runtime.experiments.deepseek_v41.composition_stage assemble \
  --source /path/to/complete-1017-base --composition-lock /path/to/new-1017-lock.json \
  --inputs /path/to/new-native-inputs --rank 0 \
  --expert-package /path/to/new-native-expert-rank0 \
  --literal-evidence /path/to/original-literal-evidence --rope-literal /path/to/rope.bin \
  --rope-receipt-sha256 "$reviewed_original_rope_receipt_sha256" \
  --output /path/to/new-native-rank0
python3 -m runtime.experiments.deepseek_v41.composition_stage assemble \
  --source /path/to/complete-1017-base --composition-lock /path/to/new-1017-lock.json \
  --inputs /path/to/new-native-inputs --rank 1 \
  --expert-package /path/to/new-native-expert-rank1 \
  --literal-evidence /path/to/original-literal-evidence --rope-literal /path/to/rope.bin \
  --rope-receipt-sha256 "$reviewed_original_rope_receipt_sha256" \
  --output /path/to/new-native-rank1
```

All three commands consume only the base/source/profile of either a base-only
or patched lock. They never open or apply the patch. For identical source and
input paths, both locks produce identical base artifacts; the artifacts bind
the source-lock and architecture profile, without a composition or overlay
digest. The public module also exports `plan_composition_inputs`,
`build_composition_experts`, and `assemble_composition_stage` directly from
their implementation modules. Existing NVFP4 entry points remain NVFP4-only.

`--rope-receipt-sha256` is mandatory and pins the raw bytes of the retained
original generation receipt. Obtain the reviewed digest independently of the
mutable receipt being consumed. Assembly verifies existing RoPE bytes and
deterministic Engram tokenizer/hash lookup, primes, offsets and multipliers
against their original receipts and the authenticated 1017 semantic inputs.
It preserves the original receipt bytes and generator claims and records
`mode=verified-existing-literal-bytes`, `generator_executed=false` in the new
literal provenance. Actual Engram embedding weight and scale tables must come
from the authenticated 1017 source.

Native inputs have kind `deepseek-v41-native-stage-inputs`; complete expert
packages have identity kind `deepseek-v41-native-rank-package`. The assembled
rank stage has kind `deepseek-v41-native-stage`, state `incomplete-unbound`,
and `model_executed=false`. External expert packs and rank-0 Engram shards
have empty ordinary-file placeholders with authenticated mount descriptors.
These outputs are not bound or executable. Binding, overlays, runtime
admission, deployment and real two-Spark qualification remain later work;
this phase makes no new model performance or quality claim. The remaining
commands in this document apply to the existing NVFP4 workflow.

## NVFP4 compositions

The registered `deepseek-v41-flash-nvfp4-sm121a-v1` profile can serve a
compatible V4.1 NVFP4 base by itself or with one whole-tensor replacement
patch. The first installation needs a native/frontend binary that understands
schema-3 targets. Later compatible weight or patch changes reuse those binary
bytes, but each composition needs new verified packages, a release and a fresh
service generation. A new API model name selects the admitted generation; a
client request cannot load a different set of weights. KV and compressor state
belong to that generation and are never shared across compositions.

The two checked-in example recipes are
[`deepseek-v41-nvfp4-base.json`](../../configs/models/deepseek-v41-nvfp4-base.json)
and [`deepseek-v41-nvfp4-drowzeys.json`](../../configs/models/deepseek-v41-nvfp4-drowzeys.json).
They are recipes, not packaged weights. Replace the repository/revision/name
fields only with a compatible source and immutable 40-character revision. A
recipe requires `overlay`: use explicit JSON `null` for base-only, or exactly
`{"kind":"tensor-replace","model_id":...,"revision":...,"filename":...,"sha256":...}`.
Omitting `overlay` is invalid. The patch is a single safetensors file containing
paired `layers.N.attn.wo_b.weight` F8_E4M3 `[5120,8192]` and `.scale`
F8_E8M0 `[160,256]` tensors for a nonempty subset of layers 0–39. The filename
must be a safe relative name. LoRA, arithmetic deltas, unpaired tensors and
different graph/quantization layouts are outside this profile.

## Complete local inputs and portable lock

The commands below are **operator templates**: replace every `/path/to/...`
with a new local path and use actual host observations. They are executable CLI
shapes, but do not themselves acquire a repository or qualify a model. The
source directory must contain a complete regular-file snapshot: raw
`config.json`, `hf_quant_config.json`, `model.safetensors.index.json` and every
referenced safetensors shard with full payload bytes. A symlink-only HF cache or
headers-only export is insufficient. Supply the profile-compatible
`tokenizer.json` and, for patched recipes, the exact patch file. Obtain and
authenticate remote bytes separately. The configurable acquire CLI verifies a
local locked snapshot; it does not download arbitrary repositories.

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.composition lock \
  --recipe configs/models/deepseek-v41-nvfp4-base.json \
  --source /path/to/complete-base --tokenizer /path/to/tokenizer.json \
  --output /path/to/new-base-lock.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.composition lock \
  --recipe configs/models/deepseek-v41-nvfp4-drowzeys.json \
  --source /path/to/complete-base --tokenizer /path/to/tokenizer.json \
  --patch /path/to/wo_b_l10_35.safetensors \
  --output /path/to/new-patched-lock.json
```

For another compatible base or patch, write a new recipe in the same closed
schema and run the same command with its actual local files. Lock creation
hashes whole source and patch payloads, checks metadata, inventory, scalar
operands and the registered profile. The portable lock excludes local paths,
inodes and timestamps; its digest identifies the selected bytes and recipe.
Loading checks its strict structure and self-digest, while downstream build
admission reopens and rehashes the actual files. A locally created lock is an
adoption/reproducibility record, not publisher authentication. Keep independent
origin evidence for the source and patch.

After locking, run the selected local acquisition check against **that same
complete existing directory**. For the checked-in recipes the revision below
is exact; use the selected lock's `recipe.base.revision` for another base. In
selected mode this command does not fetch missing files: it rechecks source
bytes against the lock and writes exact `source_receipt_bytes(lock.source)` to
`/path/to/complete-base/acquisition.json`. Retain those file bytes unchanged
for the pair release's `common.source` descriptor.

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.acquire \
  --revision 3431dde3247c13b5957f682b1e3c6fcae2566079 \
  --output /path/to/complete-base --composition-lock /path/to/selected-lock.json
```

## Build the source-only intermediate and publish the selection

Pass the **same lock** at each public boundary. Source planning and admission
must happen before optional replacement publication. These commands use the
public CLIs; the resident AOT, expert/literal evidence and package build inputs
must first be prepared as described in [the NVFP4 build guide](v41-nvfp4.md).
`/path/to/base-pair` denotes a directory containing complete `rank0` and
`rank1` native stages. The source-only intermediate must not be skipped merely
because a patch is available.

The existing literal generator also receives the selected lock's source. Its
`--evidence` path is the separately prepared public literal fixture evidence
described in the [NVFP4 build guide](v41-nvfp4.md); `generate` uses CUDA and
emits the full RoPE bytes plus a receipt. The fixed layout extraction itself
does not require the lock:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.literals layout \
  --output /path/to/kernel-layout.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.literals generate \
  --source /path/to/complete-base --evidence /path/to/public-literal-evidence \
  --output /path/to/full-rope-p1048576.bin \
  --composition-lock /path/to/selected-lock.json
```

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage plan \
  --source /path/to/complete-base --layout /path/to/kernel-layout.json \
  --tokenizer /path/to/tokenizer.json --composition-lock /path/to/selected-lock.json \
  --output /path/to/new-stage-inputs
python3 -m runtime.experiments.deepseek_v41.nvfp4.build_package \
  --source /path/to/complete-base --layout /path/to/kernel-layout.json --rank 0 \
  --physical-manifest /path/to/new-stage-inputs/physical-manifest.json \
  --rank-plan /path/to/new-stage-inputs/rank0/plan.json \
  --composition-lock /path/to/selected-lock.json --output /path/to/new-expert-rank0
python3 -m runtime.experiments.deepseek_v41.nvfp4.build_package \
  --source /path/to/complete-base --layout /path/to/kernel-layout.json --rank 1 \
  --physical-manifest /path/to/new-stage-inputs/physical-manifest.json \
  --rank-plan /path/to/new-stage-inputs/rank1/plan.json \
  --composition-lock /path/to/selected-lock.json --output /path/to/new-expert-rank1
```

Assemble the source-only rank stages, with the separately generated literal
evidence and full RoPE literal. The latter is a compiled input, not an overlay
patch. Then materialize each rank's declared mounts with the checked helper in
the linked build guide, before binding. Bind each fully materialized rank with
its own observed `MemTotal`, check the pair, and publish to a **new** path:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage assemble \
  --source /path/to/complete-base --inputs /path/to/new-stage-inputs --rank 0 \
  --expert-package /path/to/new-expert-rank0 --literal-evidence /path/to/literal-evidence \
  --rope-literal /path/to/full-rope-p1048576.bin \
  --composition-lock /path/to/selected-lock.json --output /path/to/base-pair/rank0
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage assemble \
  --source /path/to/complete-base --inputs /path/to/new-stage-inputs --rank 1 \
  --expert-package /path/to/new-expert-rank1 --literal-evidence /path/to/literal-evidence \
  --rope-literal /path/to/full-rope-p1048576.bin \
  --composition-lock /path/to/selected-lock.json --output /path/to/base-pair/rank1
# Materialize both ranks' declared mounts as in v41-nvfp4.md before bind.
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage bind \
  --stage /path/to/base-pair/rank0 --rank 0 --resident-states 4 \
  --mem-total-bytes "$rank0_mem_bytes" --composition-lock /path/to/selected-lock.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage bind \
  --stage /path/to/base-pair/rank1 --rank 1 --resident-states 4 \
  --mem-total-bytes "$rank1_mem_bytes" --composition-lock /path/to/selected-lock.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage check-pair \
  --stage /path/to/base-pair --composition-lock /path/to/selected-lock.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.prepare \
  --stage /path/to/base-pair --rank 0 --resident-states 4 \
  --rank0-mem-total-bytes "$rank0_mem_bytes" --rank1-mem-total-bytes "$rank1_mem_bytes" \
  --composition-lock /path/to/selected-lock.json --output /path/to/new-published-pair
```

For a patched recipe, add `--patch /path/to/selected-patch.safetensors` to
`prepare`; for a base-only recipe, omit it. The patch path and digest must agree
with the lock. Base-only output has no overlay manifest, provenance or
verification document; both outputs include the portable composition lock and
rank receipts. Pair build mode uses schema-2 composition inputs, requires
`common.composition` and an explicit `common.overlay` (`null` for base-only),
and verifies both rank outputs and package bytes. The composition **pair input
config** has exactly these seven top-level keys: `schema_version: 2`,
`mode: "pair"`, `hosts`, `packages`, `common`, `comparison`, and `target_inputs`.
`common` has exactly five keys: `source`, `layout`, `overlay`, `tokenizer`, and
`composition`. Every non-null file descriptor is exactly
`{"path":"/absolute/regular-file","bytes":INTEGER,"sha256":"64-lowercase-hex"}`;
the pair builder reopens the actual file and checks both size and raw SHA-256.

| Config field | Selected composition value |
| --- | --- |
| `hosts` | Ordered rank 0 then rank 1, distinct `host_id`; each has exactly `host_id`, `rank`, `local_receipt` descriptor and `artifact_bundle: {root, inventory}`. Use independently verified local-build receipts and bundle inventories from the [public build guide](v41-nvfp4.md#public-offline-local-build-and-ordered-pair-release). |
| `packages` | Ordered rank 0 then rank 1; each has exactly `rank`, `root`, `inventory`, `build_id`, `package_sha256`. `root` is the newly published `rankN/model` directory, `inventory` describes its complete file tree, `build_id` is that source/expert producer's build identity, and `package_sha256` is the actual `model/model.index.json` **file-byte** SHA. Both ranks must belong to one paired publication. |
| `common.source` | Descriptor of the selected acquire command's exact `/path/to/complete-base/acquisition.json` bytes. It must equal the producer's generated source receipt byte hash; a semantically equal reserialization fails. The legacy `source-verification.json` is wrong for this mode. |
| `common.layout`, `common.tokenizer` | Descriptors of the published rank's kernel layout and the locked tokenizer file, respectively. |
| `common.composition` | Descriptor of the complete portable `composition-lock.json` file, such as `/path/to/new-published-pair/composition-lock.json`; its contents must match both rank locks and receipts. |
| `common.overlay` | **Required** JSON `null` for base-only, otherwise the full selected patch file descriptor matching the replacement lock. Omission, an empty string, or a fake overlay descriptor is invalid. |
| `comparison` | Exactly `status` (`"pending"` or `"reviewed"`) and a descriptor under `evidence`; a new binary needs evidence for its exact bytes. |
| `target_inputs` | Required JSON `null` until both finalized native model indices and activations are ready. Then exactly `target` (the pinned 16-field schema-1 base target descriptor), `model_indices` (two ordered actual file descriptors) and `activations` (two ordered actual file descriptors). |

Build the pair only after filling those fields with actual measured paths,
integer byte counts and hashes:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.build \
  --config /path/to/composition-pair-config.json \
  --output /path/to/new-composition-release
```

With `target_inputs: null`, the candidate release contains `release.json` and
`target-contract.json`; it has no final target and cannot start a generation.
With finalized inputs, the builder checks their actual model-index/activation
bytes and derives a **20-field schema-3** `target.json`: the existing 16-field
schema-1 target, `release_build_id`, `architecture_profile`,
`composition_sha256`, and normalized `source_layout_sha256`. The source/base
identity, served API name and required nullable overlay must agree with the
lock; the release build ID is distinct from the reusable binary build ID.
The historical guide's schema-1 pair input, `source-verification.json`,
mandatory overlay and schema-2 target describe the **legacy** path only.
Its local-build receipt, host bundle and full-tree inventory rules still apply
here. Do not reuse a prior composition's package or release identity.

## Serving and limits

After the pair release, prepare a new schema-3 target and generation through
the public deployment workflow in [the NVFP4 build guide](v41-nvfp4.md). The
target carries the base model/revision, portable composition digest, normalized
base source-layout digest, required release build ID and explicit overlay hash
or `null`. The frontend uses the registered V4.1 NVFP4 card for tokenizer and
encoding, but takes the served API name from the admitted target. Native
readiness must match the target field-for-field. `/v1/models`, health and
request validation then use that selected name. A mismatched readiness or
stale rank/composition receipt fails admission.

Only the registered V4.1 NVFP4 TP2/EP2 graph, quantization, kernel, tokenizer,
native layout and 1,048,576-position profile are supported. A compatible
weight change does not require a new CUDA binary, but it does require full
package/receipt verification and a fresh generation with private KV state.
These controller CPU workflows do not establish GPU numerical quality,
throughput, long-context fill or deployment readiness; the real component and
driver gates in the linked guide still apply.
