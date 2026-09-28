# Execution Package schema v1

The public format is model-independent. One package binds opaque Expert Keys,
owners, physical ranges, operand views, quantization identity, target SM, and a
Kernel Plugin entry. The Runtime validates those declarations without knowing a
model family. GLM FP8 below is the first concrete Compiler Adapter/Plugin fixture,
not a branch in the format or Runtime.

Mirage has not published a release before this contract, so all development fixes
are consolidated into schema v1. Temporary A/B directory suffixes are experiment
labels only. Schema v1 is closed: missing or
unknown index, block, tensor-view, source, or Local Binding fields fail activation.

The first compiler target is deliberately narrow:

- Target architecture: `sm_121`;
- quantization: FP8 E4M3, dynamic activation, 128×128 weight blocks;
- operation: bias-free SwiGLU Expert;
- source projections: separate `gate_proj`, `up_proj`, and `down_proj` tensors;
- execution operands: `w13`, `w2`, and their inverse block scales;
- one fixed-size, 4 KiB-aligned stored Block per Expert.

The generic descriptor ID for this quantization/compute contract is
`fp8-e4m3-block128-dynamic-w8a8`. Runtime treats that value as opaque and passes it
to the selected Kernel Plugin; only the Adapter and Plugin know its semantics.

Execution Package schema v1 records three separate immutable fields:

- `kernel_id`: selects the exact Kernel Plugin entry;
- `kernel_plugin_abi`: selects the generic C++ Plugin interface version;
- `quantization_id`: declares the opaque numerical/layout contract validated by
  that Plugin.

Schema v1 also records `pack_gap_bytes`. It may insert aligned physical spacing
between stored Blocks without changing `arena_slot_bytes`, useful bytes, read bytes,
or Kernel ABI. The value is an Offline Build layout knob and defaults to zero.

The pre-release pilot briefly called the Kernel ID `kernel_abi`; that experimental
spelling was removed before the v1 contract was published.

This is an Expert package within the larger ADR-0002 format. It contains explicit
workspace metadata and complete owner partitions for the acceptance layer. The
Router and shared Expert are separate resident artifacts; kernel binary and graph
metadata are not bundled yet.

Every tensor view carries both logical `shape` and explicit `element_strides`
(measured in elements). The Runtime forwards both unchanged to the selected
Plugin. It never assumes row-major storage: the official 753B FP8 scale views
are physically DeepGEMM MN-major and therefore have transposed strides even
though their useful bytes are dense.

## Historical Flash fixture

The earlier GLM-5.3-Flash experiment (`hidden=4096`, `intermediate=2048`) used the
following source-like fixture. It remains a regression fixture, not the current
official Target ABI:

| Relative offset | Role | Dtype | Shape | Bytes |
|---:|---|---|---|---:|
| 0 | `w13_weight = [gate; up]` | FP8 E4M3 | `[4096, 4096]` | 16,777,216 |
| 16,777,216 | `w2_weight = down` | FP8 E4M3 | `[4096, 2048]` | 8,388,608 |
| 25,165,824 | `w13_weight_scale_inv = [gate; up]` | FP32 | `[32, 32]` | 4,096 |
| 25,169,920 | `w2_weight_scale_inv = down` | FP32 | `[32, 16]` | 2,048 |
| 25,171,968 | trailing alignment | zero padding | — | 2,048 |

`arena_slot_bytes = stored_bytes = 25,174,016`. The trailing padding allows one
aligned direct read to fill a complete slot. A kernel derives its four immutable
operand views from the slot base and these fixed offsets.

## Official GLM-5.3 753B FP8 Expert ABI

The current Adapter derives `hidden=6144` and Expert intermediate width `2048`
from the pinned official configuration. It dequantizes each source FP8/F32 block
pair and requantizes into the exact E4M3/UE8M0 layout produced by the pinned
upstream vLLM/DeepGEMM finalizer. One routed Expert is:

| Relative offset | Role | Dtype | Shape | Element strides | Bytes |
|---:|---|---|---|---|---:|
| 0 | `w13_weight` | FP8 E4M3 | `[4096, 6144]` | `[6144, 1]` | 25,165,824 |
| 25,165,824 | `w13_weight_scale_inv` | packed UE8M0 in I32 | `[4096, 12]` | `[1, 4096]` | 196,608 |
| 25,362,432 | `w2_weight` | FP8 E4M3 | `[6144, 2048]` | `[2048, 1]` | 12,582,912 |
| 37,945,344 | `w2_weight_scale_inv` | packed UE8M0 in I32 | `[6144, 4]` | `[1, 6144]` | 98,304 |

`arena_slot_bytes = useful_bytes = stored_bytes = 38,043,648`; the size is
already 4 KiB aligned. A first real Block (`layer=3`, `expert=0`) compiled from
the official immutable checkpoint matched every operand and the complete Block
byte-for-byte against a fresh native CUDA finalization. The complete Block
SHA-256 is `641c23a56ed5218ff4cc7aa5bf1a584ec6cf7ce4e7c924c1de1f038787dad9a0`.
This proves the Adapter transform for one Block; it does not claim that all
19,200 Blocks have been built or that the Expert CUDA Plugin exists.

The index binds every block and source tensor to SHA-256, model revision, source
layout, compiler ID, owner, target SM, kernel ABI, config, quantization, alignment,
and pack digest. Loading the wrong shape, dtype, owner, SM, or source tensor set
fails before publication.

`scope` is package provenance, not an executable kernel contract. Owner partitions
may use different scope labels; activation still requires identical model, source,
config, target, layout, quantization, workspace, and Kernel Plugin contracts.

## Commands

```bash
mirage compile-experts \
  --manifest reports/glm53-target-physical-manifest.json \
  --source-root /path/to/pinned-target-snapshot \
  --owner spark-a --layers 3 --expert-ids 0-15 \
  --adapter auto \
  --target-sm sm_121 \
  --alignment 4096 \
  --output-dir /path/to/execution-package

mirage verify-execution-package \
  --package-dir /path/to/execution-package
```

The same `bind-owner-pack` and `benchmark-pack-io` commands accept this indexed
package. They treat each stored Block as one opaque tensor, so each cold Expert
load issues one read rather than six checkpoint-layout reads.

## Evidence

The early 16-Expert physical-layout comparison is documented in
[the execution-layout experiment](experiments/glm53-execution-layout-io.md).
The first direct mapped-Arena CUDA consumer is documented in
[the SM121 kernel experiment](experiments/glm53-direct-arena-kernel.md).
The Router and real Top-8 validation is documented separately as a
[GLM5Next Adapter experiment](experiments/glm53-router-routed-layer.md).

The official 753B first-Block byte oracle is
[`glm53-753b-layer3-expert0-package-oracle.json`](../reports/glm53-753b-layer3-expert0-package-oracle.json).

Both current W8A8 owner partitions contain 144 blocks and 3,625,058,304 bytes; the
resident shared package contains one 25,174,016-byte block. Their final model,
owner, SM, quantization, workspace, kernel ID, pack hash, and index hash contracts
are [recorded together](../reports/glm53-final-package-contracts.json). Build
interruption and full verification evidence is in the
[recovery experiment](experiments/execution-build-recovery.md).
