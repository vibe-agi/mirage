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

## Native candidate binding and admission

After materializing or explicitly mounting the expert and Engram payloads in
both source-only stages, bind each rank with its independently observed
MemTotal. The neutral facade delegates to the existing native producers:

```sh
python3 -m runtime.experiments.deepseek_v41.composition_promote bind \
  --stage /path/to/base/rank0 --lock /path/to/native-lock.json --rank 0 \
  --mem-total "$rank0_mem_total_bytes" --reserve 8589934592 --states 4 \
  --scheduling /path/to/native-scheduling.json
python3 -m runtime.experiments.deepseek_v41.composition_promote bind \
  --stage /path/to/base/rank1 --lock /path/to/native-lock.json --rank 1 \
  --mem-total "$rank1_mem_total_bytes" --reserve 8589934592 --states 4 \
  --scheduling /path/to/native-scheduling.json
python3 -m runtime.experiments.deepseek_v41.composition_promote publish \
  --stage /path/to/base --lock /path/to/native-lock.json \
  --rank0-mem-total "$rank0_mem_total_bytes" --rank1-mem-total "$rank1_mem_total_bytes" \
  --reserve 8589934592 --states 4 --scheduling /path/to/native-scheduling.json \
  --output /path/to/new-publication
python3 -m runtime.experiments.deepseek_v41.composition_promote verify-publication \
  --stage /path/to/new-publication --lock /path/to/native-lock.json
python3 -m runtime.experiments.deepseek_v41.composition_promote build \
  --config /path/to/native-local-or-pair-config.json --output /path/to/new-build
```

For the paired patch, supply the selected patched lock and `--patch` to
`publish`; the bound base remains reusable. The explicit scheduling document
for the first candidate is:

```json
{"joint_decode":0,"speculation":false,"lookahead":false,"prefill_overlap":true,"prefill_mode":"fixed","quantum":16384,"duty_percent":75,"paired_gathered_quant":false}
```

The pure policy helper also validates an explicitly supplied `prefill_overlap=false`;
missing or nonboolean overlap is rejected. Each rank retains four full 1M
histories, active4, and 8GiB additional reserve. New local schema2 and pair
schema3 configs require architecture profile
`deepseek-v41-flash-1017-mxfp4-sm121a-v1`. Build receipts admit CPU checks and
candidate artifacts; they do not establish numerical or model qualification.
Portable destination finalization independently binds the current payloads
and memory, then native release/target admission pins the destination package
and activation file bytes. The existing `nvfp4.deploy` destination,
prepare/validate/start/stop/status/controller interfaces dispatch by the
explicit native profile. A native draft uses
`mirage.v41.native.generation-draft`; sealing uses kind and digest domain
`mirage.v41.native.generation.v1`. Its target is the native schema3 target;
sealing updates destination file hashes and derives the final target through
the same release authority.

The native runtime uses backend `mxfp4`, frontend `deepseek-v4.1`, a required
authenticated target, fixed quantum16384/duty75, joint0/speculation0/lookahead0,
and paired gathered quantization0. Health must join the same target, served
alias `deepseek-v4.1-flash`, allocation and scheduling. The configured canonical
endpoint remains `http://192.0.2.10:18971/v1`. Candidate and diagnostic purposes
remain explicit; `purpose=promoted` is rejected.

Root owns an exclusive reservation covering both hosts. Before any numerical
gate, retain the actual old generation ownership, aggregate confirmed stop,
and both host stop records. Run the seven gates on each rank as fourteen
sequential one-host jobs: `fp8`, `engram-positive`, `engram-negative`,
`native-fp4`, `native-prefill-ffn`, `attention-1017-quant`, and
`attention-1017-wo`. The native component evidence kind is
`mirage.v41.native.component-admission`; its exact fields are
`schema_version`, `kind`, `hosts`, `exclusivity`. Each gate retains the existing
raw executable/launch/completion/guard/telemetry/stop/stdout/stderr/summary
descriptors and adds `job_id`. SHA256 and byte length authenticate the exact byte snapshots parsed. All
ordinary-file identities are retained and rechecked at final acceptance;
executables are streamed for hashing without retaining their complete bytes. Executables and AOT sets must match the assigned native
release. Numerical admission requires actual coverage and the intended
negative controls, with finite telemetry bounds, no OOM, no reserve stop,
and confirmed closure.

The serialized exclusivity receipt has exactly:

```text
schema_version=1, kind=mirage.v41.native.exclusivity,
reservation_id, controller={host_id,boot_id},
hosts=[{rank,host_id,boot_id},{rank,host_id,boot_id}],
started_at, ended_at,
prior={ownership:<descriptor>,stop:<descriptor>,host_stops:[<descriptor>,<descriptor>],
       observation:<descriptor>},
jobs=[{job_id,hosts,started_at,ended_at,observation:<descriptor>,
       records:[{rank,launch:<descriptor>,completion:<descriptor>,guard:<descriptor>,
                 telemetry:<descriptor>,stop:<descriptor>}]}]
```

Each descriptor has exactly `path`, `bytes`, and `sha256`. An observation has
exactly `schema_version=1`, `kind=mirage.v41.native.job-observation`,
`reservation_id`, `job_id`, `controller`, `hosts`, `started_at`, `ended_at`,
and `records_sha256`. The latter is `canonical_digest(records,
"mirage.v41.native.job-records.v1")`. All global times belong to the one
pinned controller's monotonic clock. Capture a job's start before requesting
launch, and its end only after confirmed closure on every listed host.
Host-local launch/completion/telemetry clocks prove local coverage; their
values are never compared between hosts. The receipt joins the actual old
generation and observed boots, with successful stop transport, empty errors,
and no pending launch or frontend. An `exclusive=true` claim is insufficient.
Component jobs and gate descriptors must match exactly, with no omitted or
extra jobs and no intersecting intervals anywhere in the reservation.

The IO-free `validate_native_exclusivity(receipt, gate_intervals)` accepts the
normalized form: resolve prior descriptors, job observations and per-host
records to decoded bodies; telemetry becomes a list of samples. Preserve
original descriptor records under each job's added `record_pins` key. All
other fields stay unchanged. `gate_intervals` is the ordered list of
`{job_id,hosts,started_at,ended_at}` derived from authenticated observations.
The normalized prior also retains its original `ownership`, `stop` and
`host_stops` descriptors in `prior.record_pins`. Its observation has exactly
`schema_version=1`, `kind=mirage.v41.native.prior-stop-observation`,
`reservation_id`, `controller`, `hosts`, `observed_at`, and `records_sha256`.
The hash uses domain `mirage.v41.native.prior-stop-records.v1` over that
original descriptor object. Root records `observed_at` on the controller
clock only after both actual host closures. It must fall within the
reservation and precede every GPU job; a cancellation deadline is not a
stop-completion timestamp. The pure validator checks exact equality with the declared list. The generic
interval helper supports a single TP2 job with both hosts, while component
admission requires exactly the fourteen individual one-host jobs.

The FFN test now executes numerical gates for explicit `--sizes` and emits
`native_prefill_coverage` after each size. Rebuild
`mirage_deepseek_v41_prefill_ffn_test` from this source and create new native
local/pair receipts before collecting evidence. Old binaries cannot supply
this coverage. No GPU execution is part of CPU implementation validation.

After component admission, root runs one TP2 candidate at a time for separate
base/patched quality, capability, performance and capacity evidence, then
chooses a controlled canonical cutover with rollback evidence. Preserve the
old rollback operator, supervisor config and generation recipe. The existing
old operator templates retain their historical behavior; the separate native
operator must revalidate its pinned recipe on recovery. CPU completion alone
leaves actual canonical native service and the external qualification work
outstanding.

Native recovery uses the separate config-driven generator
`python3 -m runtime.experiments.deepseek_v41.nvfp4.ops.make_native_operator
--config <approved-operator.json> --output <fresh-directory>`. It publishes
`llc2-<tag>-operator.py` and its sibling `.json`; `<tag>` is the first twelve
characters of the full runtime source revision. The script embeds the raw
config SHA256, compiles without execution, and delegates to the public
prepare/start/status/stop functions. It never imports or rewrites the old
colsplit operator templates. The output directory must be new. Root installs
the two files explicitly under the chosen base after qualification.

The closed operator document has exactly `schema_version=1`,
`kind=mirage.v41.native.operator`, `recipe`, `release`, `architecture_profile`,
`source_revision`, `source_root`, `source_inventory`, `base`, `state_root`,
`release_build_id`, `served_model`, `policy_sha256`, `rollback_operator`, and
`rollback_config`. The recipe is a byte-pinned native generation draft for already finalized
stages; each host must have `finalization.reuse_same_path=true` and
`finalization.source_stage` equal to its destination `stage`. Initial copying
and destination finalization use the separate public preparation API before
operator publication. The operator rejects a one-shot copying recipe.
The recipe must retain both hosts' `source_verification`,
`package.inventory`, and `finalization.approved_acceptance` descriptor files
outside disposable incoming payload trees. `approved_acceptance` pins the
original destination's `destination-completion.json` bytes; retain a verbatim
copy, and put that exact parsed acceptance in `host.acceptance`. The target's
package and activation byte hashes must already match this approval. The
owning host's actual completion must match the retained bytes before any
binding/stat observation. Recovery preserves this authority; it cannot
rebind or accept a newly resealed profile/receipt. Initial non-reuse
finalization performs the full payload audit and rejects this recovery
descriptor. Root installs this small metadata closure controller-readable and
available to each owning host at the same absolute recipe paths; admission
authenticates and retains their ordinary-file identities. A restart can then
reuse each finalized destination after the incoming trees are removed.
Release, source inventory, and retained rollback files are descriptors with
exactly `path`, `bytes`, and `sha256`. `source_revision` identifies the runtime
Git revision, distinct from the target's Hugging Face model revision.
`source_root` must equal `base/latest-<tag>-source`. Its complete actual
inventory/tree and full revision must match rank0's admitted native local
identity receipt and the ordered release; existing preparation/admission
checks rank1. The architecture profile is
`deepseek-v41-flash-1017-mxfp4-sm121a-v1`. The scheduling-only policy digest is
`canonical_digest(scheduling, "mirage.v41.native.operator-policy.v1")`;
resident4/active4, one-million-position capacity and the additional 8GiB host
reserve are independently enforced by native draft/profile/runtime/health
admission. Every start rechecks pins and uses fresh generation/connection
nonces and separate preparation/controller directories under `state_root`.

The original supervisor configuration remains `{operator: filename}`. Native
installation explicitly selects `{operator: filename, native: {...}}`, whose
closed native object has exactly `operator_sha256`, `operator_config_sha256`,
`architecture_profile`, `source_revision`, `source_root`, `release_build_id`,
`served_model`, and `policy_sha256`. The config hash transitively pins the
complete operator document; the supervisor pins the script separately,
avoiding a self-hash cycle. Filename, source tag, full revision, release,
profile, alias and policy must agree before recovery mutates state.

The installed supervisor is a copied standalone script. Its old one-key
configuration needs no runtime import environment. For native installation,
root must preserve the old unit/drop-in state and explicitly install a native
unit drop-in with `PYTHONPATH=<source_root>/src:<source_root>` and
`PYTHONDONTWRITEBYTECODE=1`. Native recovery rejects missing/wrong environment
or deployment modules imported from another source tree; it never derives or
changes `sys.path` from configuration. Generated wrappers disable bytecode
writes before importing the runtime. Authenticated native source operations
and controller launch also carry `-B` and `PYTHONDONTWRITEBYTECODE=1` through
their explicitly constructed child environments; legacy launch defaults are
unchanged. No `__pycache__` may be added to the
exact pinned export. Reverting the saved unit/drop-in and selecting the saved
old config/operator is an explicit root rollback operation.

After the existing two-host confirmed stop, native recovery additionally
requires fresh successful, empty compute-process observations on both
configured hosts before cooling and again before launch. Active or unknown
GPU work resets cooling and waits; unrelated jobs are never killed. These
are observations under the existing cooperative ownership and
`supervisor.pause` maintenance protocol, not an atomic hardware reservation
against arbitrary external jobs. Pause, peer readiness, cooling and durable
restart limits remain in force. Native health checks the current admitted
target and fixed16K/duty75/four-bank policy through deployment health
validation; an old `status=ok` response is insufficient.

The controller-start notification occurs only after durable ownership and a
matching live controller identity. It atomically updates
`first-model-smoke-current.json` with `{state,generation_id}` and emits the
existing `phase=controller_started` event. Readiness still comes from the
controller's actual health and request checks. A native `validated` state
suppresses recovery only while its admitted matching controller/boot/owners
remain live within its finite readiness deadline. Expiration, controller
death or stale ownership returns to normal confirmed-stop recovery. Failed
starts retain inspectable generation/stop evidence and the pinned rollback
files; no automatic model/config substitution occurs.

Native recovery metadata operations (`prepare` and `observe`) each have a
300-second host watchdog and 15 seconds of transport grace. The preparation
phase allows 2205 seconds: six serial host operations (two preparations and
two observations in each of two validations), plus one local metadata
allowance. On durable controller notification the operator switches to the
admitted `ready_seconds + request_seconds` bound. The enclosing supervisor
allows `2205 + ready_seconds + request_seconds`, then TERM with 150 seconds
for existing cleanup, KILL/reap if necessary, and bounded closure checks.
These are finite admission limits, not measured startup latency. Legacy
supervisor argv, environment and 900-second timeout remain unchanged.

Before spawning, native recovery writes `base/native-start-attempt.json`
with its nonce and intended state path. An operator holds the separate
`.owner.lock` through preparation and cleanup. Each metadata operation is
recorded before dispatch and has a durable owning-host acknowledgement under
`host.state_root/native-preparation/<operation-id>.json`; only a reaped child
and absent process group permit `closed=true`. The attempt retains pending
operations if transport loses an acknowledgement. Restart reconciliation
reads those acknowledgements and invokes existing generation cleanup if
`ownership.json` exists, even when no controller notification was delivered.
A live operator lock, missing/negative acknowledgement, surviving local
process group, or unconfirmed generation stop blocks another start. Do not
delete the attempt barrier to force retry; investigate retained host records
and ownership first. An absent remote record remains unconfirmed because a
lost dispatch has no positive completion evidence.

CPU/fake recovery tests do not qualify the installed service. Root's later
exclusive gate must restart the actual admitted native generation once,
verify target/policy/alias and reserve again, and restore and verify the
chosen final state. This implementation performs no installation, restart,
GPU work or automatic supervisor config selection.
