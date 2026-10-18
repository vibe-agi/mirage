# Explicit V4.1 1017 reference identity

The approved deployment target is official `deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170` with the independently authenticated drowzeys 1017 overlay. Qualification must execute the matching official reference source, rather than disable September source checks or emit September provenance for new code. This bounded change adds an explicit source selector to the existing offline reference tooling. It does not change online kernels or claim that model weights have been qualified.

The September default remains `deepseek-ai/DeepSeek-V4.1-Flash@dba1be0a40aa45a94ad051997016db3960a90277`. Only these two immutable source revisions are admitted. A source specification records the repository, revision, and SHA-256 of `inference/model.py`, `kernel.py`, `engram.py`, and `config.json`. The loader verifies these bytes before importing publisher code. Existing CPU kernel overrides remain explicitly identified and never count as official kernel execution. Existing synthetic CPU fixtures may still use `verify=False` for the September default, with unverified provenance; the 1017 selector cannot disable verification.

Authenticated 1017 SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `inference/model.py` | `e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d` |
| `inference/kernel.py` | `1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455` |
| `inference/engram.py` | `11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897` |
| `inference/config.json` | `2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809` |

The actual 1017 tokenizer matches the existing `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` pin. Its index matches `74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`. These metadata facts do not authenticate shard payloads. Complete source acquisition remains a separate gate.

The authenticated model-source diff changes index-key publication to publish an owner's cache on every step and adds in-place group-32 FP8 activation quantization before the grouped `wo_a` multiplication in main attention and DSpark. These changes must be included in later runtime equivalence checks. Selecting the new reference version is not itself implementation of those online changes.

The reference CLI and row-invariance probe receive an optional `--source-revision` with the same September default. Their receipts must report the actual selected repository/revision, observed hashes, and whether verification ran. No source path or revision may be silently inferred from a directory name. Legacy constants remain available for existing imports.

Validation is CPU-only for this change: verify the closed registry, reject unknown revisions and corrupted source before import, exercise complete imports using small harmless source fixtures and their real digests, distinguish kernel overrides and disabled checks, and check both CLI selectors. Existing numerical reference behavior and public defaults remain intact. No GPU work, model download, production restart, merge, or push belongs to this source change. Committed artifacts must not contain workstation-specific absolute home paths.
