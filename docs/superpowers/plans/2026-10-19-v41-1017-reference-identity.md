# V4.1 1017 Reference Identity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let offline qualification explicitly load authenticated 1017 reference code and report its true identity, while preserving the September default.

**Architecture:** A closed source registry supplies code/config pins to the existing official loader. Both reference entry points forward a revision selector. Verification occurs before import; synthetic fixture bypasses are visibly unverified and cannot select 1017.

**Tech Stack:** Python standard library; existing reference tooling. CPU fixtures must not need Torch, CUDA, TileLang, network access, or actual model payloads.

**Spec:** `docs/superpowers/specs/2026-10-19-v41-1017-reference-identity-design.md`

## Global Constraints

- Admit only September revision `dba1be0a40aa45a94ad051997016db3960a90277` and 1017 revision `1bae0e1088993b9b82de08f59de5be5a34e42170`; preserve the September default and existing exported constants.
- The selected source repository/revision and observed source hashes must be truthful. A code verification receipt does not claim checkpoint-payload verification or official-kernel execution under a CPU override.
- Do not execute publisher code until all required source/config pins pass. Do not allow `verify=False` with the 1017 selector.
- Preserve existing numerical algorithms. Online runtime changes, weight conversion, GPU work, production changes, network acquisition, merge and push are outside this task.
- Do not put workstation-specific absolute home paths in tracked files. Use only this isolated worktree and do not include the separate untracked research report in this task's commit.

---

### Task 1: Pin and select official 1017 reference code

**Files:**
- Modify: `runtime/experiments/deepseek_v41/official_reference/official_source.py`
- Modify: `runtime/experiments/deepseek_v41/official_reference/reference.py`
- Modify: `runtime/experiments/deepseek_v41/official_reference/probe_row_invariance.py`
- Create: `tests/test_deepseek_v41_reference_sources.py`
- Modify: the existing reference README if it documents invocation; otherwise add the selector example to the module-level reference documentation.

**Interfaces:**
- Existing callers retain `load_official(root, kernel_override=None, verify=True)` behavior and imports of `REVISION`, `OFFICIAL_MODEL_SHA`, `OFFICIAL_KERNEL_SHA`, `OFFICIAL_ENGRAM_SHA`, and `INFERENCE_CONFIG_SHA`.
- Add keyword `source_revision: str = REVISION` to `load_official`. Reject unknown revisions before reading/importing source. Export `SOURCE_REVISIONS` as the two supported immutable revision strings for CLI choices.
- A private immutable source record stores `model_id`, `revision`, `model_sha256`, `kernel_sha256`, `engram_sha256`, and `config_sha256`. It is a closed registry, not a caller-provided digest allowlist.
- Returned provenance retains existing fields and adds `model_id` and `source_verified`. Its `revision` is the selected revision and `inference_config_sha256` is the observed config digest. `kernel_override` remains explicit. No checkpoint-verification claim is added.
- CLI parser arguments use `--source-revision`, `choices=SOURCE_REVISIONS`, `default=REVISION`, then forward `source_revision=args.source_revision` to `load_official`. Existing direct test calls with older Namespace objects may use `getattr(args, 'source_revision', REVISION)` at the call boundary only.

- [ ] **Step 1: Write failing CPU tests for admission and provenance.** Import `official_source.py` without importing the heavy reference engine. Create harmless `model.py`, `kernel.py`, `engram.py`, and `config.json` fixtures in a temporary directory, each with real computed SHA-256. Patch the private registry entry only within tests so the real loader verifies and imports fixture bytes. A model fixture can write a marker file on import to prove that a corrupted pin is rejected before execution. Do not mock the hashing or verification functions.

```python
def test_wrong_source_is_rejected_before_import(self):
    # fixture registry entry pins the original harmless module bytes
    self.model_path.write_text(self.model_path.read_text() + '\nCHANGED = True\n')
    with self.assertRaisesRegex(ValueError, 'model.py differs'):
        source.load_official(self.root, source_revision=self.selected_revision)
    self.assertFalse(self.import_marker.exists())
```

Cover both supported selections; exact real registry pins from the spec; September default; unknown selector; corruption of every required source/config file; 1017 verification bypass rejection; unverified September fixture provenance; a CPU kernel override reported distinctly; and preservation/restoration of imported module names during fixture cleanup. Keep corruption tests independent of whether old/new model modules happen to be installed.

- [ ] **Step 2: Run the focused tests and record expected RED.**

```sh
python3 -m unittest discover -s tests -p 'test_deepseek_v41_reference_sources.py' -v
```

Expected failure: the selector/registry is absent. Record the actual failure in the task report before implementation.

- [ ] **Step 3: Implement the closed registry and pre-import checks.** Preserve September pins already present in `official_source.py`. Add the exact 1017 pins below. Read source/config bytes once, verify selected model/engram/config hashes and the official kernel hash when no kernel override is used, then proceed with the existing import behavior. Preserve the explicit override path and mark it in provenance. Make the selected verification state explicit even for fixture bypasses.

```python
SOURCE_REVISIONS = (
    'dba1be0a40aa45a94ad051997016db3960a90277',
    '1bae0e1088993b9b82de08f59de5be5a34e42170',
)
# 1017 record:
# model_id: deepseek-ai/DeepSeek-V4.1-Flash-1017
# model_sha256: e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d
# kernel_sha256: 1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455
# engram_sha256: 11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897
# config_sha256: 2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809
```

Do not broaden trust to arbitrary revisions or arbitrary caller hashes. Pin-check failures must occur before `text_only_stubs`, module removal, or source execution. Keeping preexisting legacy constants as aliases avoids unrelated imports changing.

- [ ] **Step 4: Wire the selector into both entry points and document one executable CLI shape.**

```python
parser.add_argument('--source-revision', choices=SOURCE_REVISIONS, default=REVISION)
official, kernel, provenance = load_official(
    args.model, kernel_override=args.kernel_override,
    source_revision=getattr(args, 'source_revision', REVISION),
)
```

```sh
python3 runtime/experiments/deepseek_v41/official_reference/reference.py \
  /path/to/authenticated-1017 /path/to/new-reference-output \
  --source-revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --tokens 0,1 --decode 0
```

Test each CLI's parser and forwarding without requiring its heavy GPU dependencies; a small isolated AST-extracted parser/call harness is acceptable if it executes the actual relevant AST and asserts the selector reaches a fake loader, rather than asserting a source substring. Do not refactor the large reference engine solely for parser tests.

- [ ] **Step 5: Verify, self-review, and commit the bounded change.** Run the focused CPU suite, compile the three changed reference modules, and run the existing offline-reference CPU suite only if its declared dependencies are available. Clearly report any dependency-limited tests without installing large packages or claiming GPU equivalence. Check the diff for unintended algorithm changes and private paths. Commit only the task files.

```sh
python3 -m unittest discover -s tests -p 'test_deepseek_v41_reference_sources.py' -v
python3 -m py_compile runtime/experiments/deepseek_v41/official_reference/official_source.py runtime/experiments/deepseek_v41/official_reference/reference.py runtime/experiments/deepseek_v41/official_reference/probe_row_invariance.py
git diff --check
```

The report must contain RED and GREEN evidence, exact commands/results, commit SHA, and any limits. Completion means source selection is tested; deployment and new attention arithmetic remain separate work.
