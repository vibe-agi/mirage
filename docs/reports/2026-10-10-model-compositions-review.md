# Model compositions: independent review record

The first report below reviewed the complete feature at `f8b1882`. Both Minor
notes were then fixed in `e362064`; the appended scoped re-review records their
closure. No findings remain open. Execution counts and every controller ruling
are in [the validation report](2026-10-10-model-compositions.md).

# Whole-branch independent review

Reviewed range: `e507d78527daa23c4551b76470ec1fe45554713b..f8b188266b55d758b03037e7d0353f857e6177f5`.

Read the review instructions, prepared context, tracked specification, current plan, validation report and operator guide. Reviewed the implementation in passes across source/lock admission, compiler/stage propagation, optional replacement/publication, pair release/deployment, native startup/readiness, Rust configuration/card/HTTP, and the corresponding fixture boundaries. The checkout, index and branch were left unchanged; this requested report is the only review output in the checkout.

## Strengths

- `src/mirage/model_composition.py:240` and `src/mirage/adapters/deepseek_v41_nvfp4_source.py:74`: portable lock parsing and full-byte source admission are separate operations. Downstream admission rehashes the actual files, checks exact observed metadata and registered semantics, reads all expert scalars, and preserves file-identity checks. Local adoption is correctly distinguished from publisher authentication.
- `src/mirage/adapters/deepseek_v41_native_overlay.py:599` and `:896`: selected layer/filename inventories drive replacement, while base geometry, unchanged resident bytes, expert packages, actual payload hashes and local bindings remain checked. Base-only publication does not invent replacement provenance.
- `runtime/experiments/deepseek_v41/nvfp4/build.py:1268` and `runtime/experiments/deepseek_v41/nvfp4/deploy.py:257`: release admission joins actual package bytes, both rank receipts, selected source/lock and exact producer receipt bytes. Destination copying recreates bindings and composition receipts. Binary build identity remains independent of weights while release identity includes the composition.
- `runtime/experiments/deepseek_v41/serve/target_manifest.cpp:20`, `runtime/services/deepseek_v41_agent/src/engine.rs:179`, and `runtime/services/deepseek_v41_agent/src/main.rs:157`: schema3 has a closed target shape and required nullable overlay; readiness equality and production configuration propagate the target-selected base identity and API name. Legacy target schemas remain separately admitted.
- Tests exercise real source payload hashing, public lock and prepare CLI loading, paired publication verification, copied destination receipts, native metadata admission and an actual compiled native child through Rust/card/config into HTTP. The tracked report accurately states the synthetic geometry and CPU evidence limits. Existing 1M capacity and 1..8 state controls are retained.

## Issues

### Critical

None found.

### Important

None found.

### Minor

1. **Native replacement lock validation does not fully match Python name/path validation.**
   - File: `runtime/experiments/deepseek_v41/serve/target_manifest.cpp:231` (replacement identity joins), `:250` (replacement file validation).
   - The native validator equates the recipe filename with the replacement file path and manifest filename, but never applies the recipe's safe single-file-name rule. It also does not independently validate the overlay model name. Python rejects such values through `_name` in `src/mirage/model_composition.py:42` and `:81`.
   - Focused reproducer: copied the native target-manifest test into `/tmp/composition-final-review-wu31qknf/case.cpp`, changed all fixture `patch.safetensors` strings to `../patch.safetensors`, and compiled against the existing production `libmirage_deepseek_v41_target_manifest.a`. The modified test still completed with exit 0 and `target_manifest 131 cases PASS`, including patched `validate_composition_package` admission. No source or build artifact in the checkout was modified.
   - Impact: native metadata admission accepts a lock outside the documented portable recipe language. The normal Python lock/release workflow already rejects it; this reproducer does not demonstrate filesystem traversal or a complete native activation bypass, so this is a nonblocking parser-parity defect.
   - Recommendation: reuse a native bounded safe-name helper for overlay `model_id` and filename/file-path fields, and add a focused rejection case for traversal, slash-containing filenames and invalid/overlong names.

2. **New blank line at EOF fails full-range whitespace checking.**
   - File: `src/mirage/adapters/deepseek_v41_nvfp4_source.py:114`.
   - The controller reports that full-range `git diff --check` flags this trailing blank line. Remove it during closeout. This has no runtime effect.

## Plan assessment

The implementation substantially follows Tasks 1–4 and the global constraints. It supports one registered V4.1 NVFP4 profile, alternative compatible source identity/revision, optional paired wo_b replacement subsets, base-only publication, full-byte adoption locks, schema3 release/native/frontend joins and a target-derived API alias. It preserves explicit legacy paths and the existing resource controls. No CUDA arithmetic or live deployment changes are part of this range.

The controller's fixture-boundary adjustment is reasonable for this feature-branch merge. The full-byte public lock CLI fixtures and the public paired-publish CLI fixtures have different synthetic geometries; manually fabricating a connecting producer chain would not prove source compilation. The separate tests still exercise real public file loading, serializers, hashing, publication and receipt verification, while native package metadata tests and the actual child-to-HTTP test cover distinct downstream boundaries. This is less evidence than one unified source-to-service run, but the limitation is explicit and is not disguised as GPU or compiler qualification. Inspection of the source-lock propagation, producer/source joins, package mapping and native activation call site did not reveal a material integration gap caused by that split.

Validation evidence accepted from the controller report: Python 351 + 207 passed, native CPU 4/4, Rust 217 passed with two previously intentional ignored tests; actual production-linked CPU child was used. I did not rerun broad suites. The only new execution was the bounded native parser reproducer described above.

## Recommendations

Apply the small native name-validation parity improvement and EOF cleanup when convenient; neither requires repeating the full validation matrix. Preserve the documented distinction between metadata/protocol acceptance and later exact-artifact deployment qualification.

## Declined to judge

- GPU numerical correctness, model quality and throughput: no live GPU/model execution is supplied or authorized for this code/data-flow task, and no such qualification is claimed.
- Actual 1,048,576-token filling and long-duration service stability: resource controls are preserved and reviewed, but runtime capacity/soak qualification requires later exact-artifact execution.
- One unified complete-source → compiler → native activation → HTTP execution: the two Python fixture families have incompatible synthetic geometry; the explicitly disclosed split is accepted for this feature-branch merge, not treated as proof of that end-to-end run.
- Publisher authentication of operator-adopted source/patch bytes: the selected-lock trust boundary deliberately establishes reproducibility of local bytes; independent publisher authentication is outside that promise, with legacy authority admission retained.
- New model compositions through historical MXFP4/old dual-node deployment documents: these remain compatibility paths; the supported new entry point is schema3 NVFP4. Shared kernel selection and affected legacy behavior were reviewed, but new architecture/quantization support is not claimed.

## Assessment

**Ready to merge? Yes**, into the existing `codex/v41-nvfp4` feature branch, with the two minor notes above.

The weight/configuration generalization is coherent across source, publication, release, native admission and frontend identity, with substantial real-byte and cross-language coverage. No critical or important defect was found; this verdict does not qualify a live model or deployment.

## Scoped final fix re-review

- **Native replacement name/path validation differs from Python** — ADDRESSED. `runtime/experiments/deepseek_v41/serve/target_manifest.cpp:19` matches `src/mirage/model_composition.py:44`: nonempty 1..256 ASCII names, alphanumeric first character, allowed remaining characters, no empty/dot/dot-dot slash components, and no slash for single filenames. String extraction rejects nonstrings. Overlay model_id and recipe filename are checked at `target_manifest.cpp:227`; replacement.file.path is checked at `:254`. Existing repository/filename joins remain at `:236`, so manifest fields inherit the same constraints. The extracted helper preserves the previous schema3 target-name predicate; legacy schema paths and base-only admission are unchanged.
- **New source-loader EOF blank line** — ADDRESSED. `src/mirage/adapters/deepseek_v41_nvfp4_source.py:113` now ends with the return statement and one newline; the supplied diff removes only the extra blank line.
- **Regression evidence check** — `runtime/experiments/deepseek_v41/serve/tests/target_manifest_test.cpp:30` supplies 25 name cases, including valid punctuation/repository slashes and 256-character boundaries, plus traversal, filename slashes, invalid components/characters and overlength rejection. Name-dependent lock/manifest/identity pins are rebuilt at `:83`, `:92`, `:105`, `:115` and `:134`; no stale name-dependent pins explain rejection. Existing stale-receipt/producer checks remain at `:146`. The report records a pre-fix traversal acceptance RED and production-library GREEN with `composition package names 25 cases PASS` and `target_manifest 131 cases PASS`, plus the production harness rebuild and covering whitespace checks. These named command/output claims are consistent with the supplied diff; no suite was repeated.
- **New Breakage in the Fix Diff** — None found.
- **Out-of-Scope Observations** — None.
- **Check performed** — Read the supplied fix package once, compared the helper with Python `_name`/`_recipe`, inspected refreshed fixture pins and joins, and inspected source-loader EOF bytes. No source/index/branch mutation or test execution; only this requested report was written.
- **Fix round** — All findings addressed, no new Critical/Important breakage.
