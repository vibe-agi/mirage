# Task 7c implementation report

Status: **DONE_WITH_CONCERNS** (implementation and offline checks complete;
controller-owned real integrated builds and execution gates remain).
Base: `b6f546538afda94decbc11e276ee9382556fb131`, branch `codex/v41-nvfp4`.
Implementation commit: see the commit containing this report.

## Implemented scope

- Imported exact 21 frozen CUDA files (238,512 bytes) under backend `aot/sources/`.
  DeepSeek MIT and TileLang MIT license bytes match the original inventory pins.
  Added full Apache 2.0 text from the existing repository for the wheel's
  `nvrtc_std.h`, the verbatim CUTLASS BSD3 comment, and all 13 unique leading
  header copyright/license comments with their originating paths. Full extracted
  headers retain their notices. The provided `wheel-notices.json` lists only the
  wheel MIT text; inspection of the authenticated wheel established the BSD3 and
  Apache template notices. No license was invented for generated CUDA output.
- Added reviewed `aot/manifest.json`: public source/header/license pins, all 27
  embedding symbols, legacy whole-cubin pins, required kernel entries, unchanged
  resident flags/architecture, exact public wheel URL/metadata hashes and status
  chronology, upstream attribution and eight historical receipt digests.
  The malformed historical `gemm_down` source digest is preserved explicitly
  beside its actual 64-character correction.
- Added stdlib `aot/generate.py` `build`, `verify`, and `embed`. A source build
  covers the 21 frozen files **and six local groups**, with local CUDA/header
  files remaining under `cuda/` and retaining their existing core compile flags.
  Compilation and dependency scans use explicit CUDA13.0.88/g++13.3.0 inputs,
  sanitized recorded environment, no shell, 120-second process-group timeouts,
  8-GiB address-space and 256-MiB file-size bounds, and bounded diagnostics.
- Whole wheel SHA/size is checked before extraction. All archive names/types,
  duplicate paths and size bounds are checked. Only the complete template,
  bundled CUTLASS include and wheel-license trees are selected. The reviewed
  manifest pins the entire sorted selected-header/license inventory; cached
  extraction and rehashed header-receipt tampering fail closed.
- Recipes bind input manifest/generator, complete header inventory, actual
  nvcc/g++/toolkit and host-helper binary hashes, operator immutable package/image
  provenance digest, and compiler-reported consumed source/header hashes.
  Undeclared dependency roots and ambient TileLang/CUTLASS fallback headers fail.
  Exact commands/absolute paths/versions remain provenance. Domain-separated
  canonical JSON IDs bind whole artifact bytes and exact selected kernel names.
- Existing success is invalidated on a failed build attempt. A stable exclusive
  sibling `.<output-name>.pending` directory preserves failed evidence and
  avoids random staging-path differences. Preexisting pending evidence fails
  without overwrite. Fully validated outputs and receipt publish together by
  directory rename. An unrelated nonempty output directory is preserved.
- ELF64 validation checks CUDA machine/type, sm_121/compute_121 flags, symbol
  definitions, CUDA entry marking and executable sections. Full cubins are
  preserved, never normalized or stripped. This is structural validation only.
- CMake exposes explicit `source|legacy` mode and source dependency/tool/artifact
  inputs. Source generation has explicit dependencies/byproducts; embedding
  validates receipt, all inputs and actual cubins and passes actual full hashes
  into the existing unchanged shared embedding script. Candidate reuse runs
  verification before resident/plugin/prefill targets. Legacy default, original
  frozen/local full pins and original local compile rules remain intact. Source
  graph contains no historical report dependency, and both modes copy public
  correctly named license files.
- FP8 GEMV source mode checks flat-directory cubins against the same generated
  embedding SHA constants. Its historical table remains effective in legacy
  mode. Its numerical comparison logic is unchanged.
- Controller explicitly authorized the narrow `src/plugin.cpp` Engram change:
  source mode uses two exact strings from the validated embedding header. Strict
  unique mangled signatures include complete argument types; missing, ambiguous,
  mismatched or receipt-tampered names fail. Legacy retains both exact old
  compiler-generated names. Frozen source bytes/native math were not changed.
- Added focused CPU tests and public build docs. No `N/build.py`, `N/deploy.py`,
  native/frontend release schema, model execution or readiness changes.

## Files

`runtime/backends/deepseek_v41_ffn/aot/{generate.py,manifest.json,sources/*.cu,licenses/*}`;
`runtime/backends/deepseek_v41_ffn/CMakeLists.txt`;
`runtime/backends/deepseek_v41_ffn/src/plugin.cpp` (two-name source-mode seam only);
`runtime/backends/deepseek_v41_ffn/tests/v41_fp8_gemv_test.cu`;
`tests/test_deepseek_v41_resident_aot.py`;
`docs/operations/v41-nvfp4.md`; this report.

The controller's plan edit is intentionally excluded from the implementation
commit. No plan/ledger or unrelated source was edited by this implementer.

## Exact RED/GREEN commands and results

All commands ran from `/workspace/v41-nvfp4-work`, with this exact environment
prefix (no local nvcc, GPU, Torch or private evidence execution):

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest
```

Append the following exact argument strings to that prefix:

| Arguments | Result |
| --- | --- |
| `tests/test_deepseek_v41_resident_aot.py -q` | Initial RED: exit 2, missing `aot/generate.py` collection error, 0.19s. |
| `tests/test_deepseek_v41_resident_aot.py -q` | Intermediate RED: 10 failed,11 passed,84.70s; inventory sorted by Path components disagreed with canonical string-path ordering. Fixed inventory sorting. |
| `tests/test_deepseek_v41_resident_aot.py -q` | GREEN: 21 passed,72.92s (one intentional duplicate-ZIP warning). |
| `tests/test_deepseek_v41_resident_aot.py -q -k 'current_tool or cmake or engram_entry'` | Substantive RED: 4 failed,4 passed,23 deselected,8.79s. Changed current compiler was incorrectly accepted; three graph tests also found local CMake3.22 vs3.24 prerequisite. Added tool/header/provenance revalidation. |
| `tests/test_deepseek_v41_resident_aot.py -q -k 'current_tool or cmake or engram_entry'` | Intermediate: 1 failed,7 passed,23 deselected,10.76s; CXX-only graph harness needed JSON/OpenSSL targets and CUDA-file language stubs. |
| `tests/test_deepseek_v41_resident_aot.py -q -k cmake` | GREEN: 3 passed,28 deselected,3.81s. **Stub graph test only**, see limitation below. |
| `tests/test_deepseek_v41_resident_aot.py -q` | Intermediate collection failure: exit 2,0.16s; scoped output-directory protection inserted at wrong indentation. Corrected before continuing. |
| `tests/test_deepseek_v41_resident_aot.py -q` | GREEN: 37 passed,116.35s. |
| `tests/test_deepseek_v41_resident_aot.py -q -k rehashed_header` | Substantive RED: 1 failed,37 deselected,7.24s; tampered headers and recomputed IDs bypassed receipt-only inventory. Added reviewed manifest inventory pin. |
| `tests/test_deepseek_v41_resident_aot.py -q` | GREEN: 38 passed,117.74s. |
| `tests/test_deepseek_v41_resident_aot.py -q -k candidate_build` | Substantive RED: 1 failed,37 deselected,7.39s; relative embedding paths were interpreted under the temporary working directory. Normalize paths before invoking CMake. |
| `tests/test_deepseek_v41_resident_aot.py -q -k stable_pending` | Substantive RED: 1 failed,38 deselected,7.26s; random staging ignored existing stable pending evidence. Applied controller's stable exclusive pending-directory ruling. |
| `tests/test_deepseek_v41_resident_aot.py -q` | **Final GREEN: 39 passed,117.35s**, exit 0, no warnings. |

The tests exercise positive fake-tool generation/actual shared-script embedding;
source/license/wheel/symbol/path rejection; traversal/duplicate archive names;
failed/missing/wrong-architecture/wrong-export compiler outputs; stale success;
receipt/cubin/header/source/tool tampering; cache changes; timeout; undeclared
headers; wrong compiler version; qualification edits; legacy pin rejection;
exact/ambiguous/wrong-type Engram entries; relative embedding; source graph/mode
selection; and preservation of unrelated output and failed pending evidence.
Fake compilers and synthetic ELF prove **orchestration only**.

The local CMake is 3.22.1. The graph fixture copies the backend, lowers only its
minimum to 3.22 inside that fixture, supplies imported dependency stubs and marks
CUDA files as CXX. It configures/generates the source graph without a CUDA
compiler. This establishes graph assertions only, **not** supported-CMake
configuration, CUDA compilation, linkage, or an integrated clean build.

## Actual public-input validation

The exact input validation command was:

```sh
python3 - <<'PY'
import importlib.util,json,tempfile
from pathlib import Path
p=Path('runtime/backends/deepseek_v41_ffn/aot');s=importlib.util.spec_from_file_location('aot',p/'generate.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
manifest=m.validate_manifest(p/'manifest.json');wheel=next(Path('.superpowers/sdd/2026-10-07-v41-nvfp4/public-aot-inputs').glob('*.whl'))
with tempfile.TemporaryDirectory(prefix='v41-public-headers-') as tmp:
 root=Path(tmp)/'headers';rows=m.extract_wheel(wheel,manifest['wheel'],root);assert m.extract_wheel(wheel,manifest['wheel'],root)==rows
 print(json.dumps({'frozen_sources':21,'frozen_source_bytes':sum(x['bytes'] for x in manifest['sources'] if x['kind']=='frozen'),'local_sources':6,'licenses':len(manifest['licenses']),'wheel_bytes':wheel.stat().st_size,'wheel_sha256':m.sha256(wheel),'selected_files':len(rows),'selected_inventory_id':m.identity('mirage.v41.resident-aot-headers.v1',rows),'selected_bytes':sum(x['bytes'] for x in rows),'manifest_sha256':m.sha256(p/'manifest.json'),'generator_sha256':m.sha256(p/'generate.py')},indent=2))
PY
```

Exit 0. Actual frozen source count 21 / bytes 238,512; local source count 6; public
license/notice files 5. Wheel 46,281,933 bytes/SHA
`a1701eba4ad603d73f1b128b88f6a2350f1b1161729e5b2d1e540a1ec7a82d52`.
Extracted and rechecked 843 files (45 templates, 797 CUTLASS includes, 1 wheel MIT text),
26,809,706 bytes; selected inventory ID
`bc3cac2d6df9e2bcb9b7ea0342a924a63d07c9410f7011e1af2b8e383e06a7c4`.
Final input manifest SHA
`66e45c05dba387813b0c96c91293a41920b5583de59a0ba4b62b1c2db2d258a4`;
generator SHA
`10893a5611e1eaaab9f3c77afddc9613978fb224dce17225663eba0f5bcebf4c`.
The ignored input directory was import/validation evidence only; shipped code has
no dependency on it. No wheel installation/import/code execution occurred.
Unstaged `git diff --check` exited 0 before staging. The full staged check
reports the deliberately retained CRLF DeepSeek license, three trailing-space
header-notice lines and blank EOF lines in the frozen CUDA files. These bytes
must remain exact; they were not normalized. The staged implementation/docs
check excluding `aot/sources/` and `aot/licenses/` exited 0:
`git diff --cached --check -- . ':!runtime/backends/deepseek_v41_ffn/aot/sources' ':!runtime/backends/deepseek_v41_ffn/aot/licenses'`.

## Self-review and remaining real gates

Self-review checked unchanged frozen/native math, both architecture choices,
all original full legacy pins, public source-mode dependency closure, both FP8
hash sites, generated Engram name binding, complete candidate hashing, extraction
and receipt tamper rejection, failure publication and stable paths. No shared ELF
admission infrastructure or ELF equivalence/normalization claim was introduced.

Remaining controller-owned gates:

1. Actual CUDA 13.0.88/g++13.3.0 source-mode generation from arbitrary clean roots,
   including all six locals, actual dependency discovery, real CUDA ELF flags
   and entry/signature validation, supported CMake configuration, embedding and
   linked native/frontend targets. Existing all 21 scratch compile evidence does
   not establish this integrated build or actual Engram driver lookup.
2. Public immutable complete toolkit/compiler dependency provenance. Named
   NVIDIA public packages exist, but complete closure/host authority/clean public
   distribution recipe remains unestablished. The operator attestation plus
   measured actual tool/header hashes is not an assertion of that complete recipe.
   The runtime's preexisting generic JSON fetch fallback must be supplied offline;
   the backend makes no fetch. Docs show explicit offline cache selection.
3. Independent host builds and required full-hash/loadable-code comparison with
   explained differences, then bounded driver module/function loads, dynamic
   shared-memory setup and numerical/parameter-ABI gates on **each exact set**.
   Stable paths support measuring byte equality but do not claim it.
4. Task7d linked-output identities, separate `release_build_id`, schema2
   native/frontend readiness and pair host/rank binding; subsequent model/client
   qualification/performance/promotion gates. This receipt remains a candidate,
   and does not inherit any historical numerical qualification or readiness.

No SSH, network fetch, GPU/model/service execution, source-weight copying or
subagents were used by this implementer. Independent review is scheduled by the
controller; this report is self-review only.

## Review round 1 fix — standalone prefill Engram reuse

Base: `a786339bafbac202c225e021892aba22dacbb545`. Addressed Important I1 from
`task-7c-review.md`: the independent `mirage_deepseek_v41_prefill_engram` library
consumes three generated AOT headers but could reuse them without running the
candidate verifier. Added its direct dependency on
`mirage_deepseek_v41_aot_verify` under the existing source-mode conditional.
Legacy behavior and all compilation/embedding/native math remain unchanged.

Amended the existing source-mode graph test to inspect each independent
library's **own object-order dependency rule**, covering the plugin, prefill
attention and prefill Engram. This is stronger than checking that the verifier
name occurs anywhere in the graph: the standalone Engram rule must name it.
Inspection of analogous direct header consumers in the same backend CMake
confirmed the existing verifier edges for the plugin/prefill-attention and
plugin-bound tests; no additional source change or refactor was needed.

Exact command from `/workspace/v41-nvfp4-work`, executed before and after the fix:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k test_cmake_source_graph_has_no_private_inputs
```

RED: exit 1, **1 failed, 38 deselected in 2.06s**. The failure printed the
standalone prefill-Engram object-order rule, which lacked the verifier despite
listing its cached receipt/cubin/header prerequisites.
GREEN: exit 0, **1 passed, 38 deselected in 1.98s**. Only the amended focused test
was rerun. It remains the explicitly labeled CPU stub graph check; real
supported-CMake/CUDA/integrated builds and GPU/ABI qualification remain
controller gates. No SSH, GPU, subagent, network, model or service work occurred.

Files changed by this fix: backend `CMakeLists.txt`, the existing focused test,
and this report. Self-review confirmed the dependency is source-only and the
assertion binds each independent library to the always-run target. The
controller's plan edit is preserved and excluded from the fix commit.

## Actual compiler fix round 2 — pinned CUDA 13 ABI 8 header

Base: `c5cebed1a306f95588e05d801e17b7af428430d8`. The controller's actual
CPU-only generator attempt rejected its first compiled candidate,
`csa2.cubin` (160,080 bytes), because the original checker and synthetic
fixtures incorrectly assumed an older ELF flags layout. The actual NVIDIA
CUDA 13 reader reports:

```text
64-bit ELF: type=ET_EXEC, ABI=8, sm=121, toolkit=13.0, flags=0xa007902
```

The complete captured cubin SHA is
`2f5558606d64a261228cfe05980914387b48560f4d7dc980132ac38c047783f8`.
The controller supplied its actual header/symbol diagnostic and recovered cubin
under this task's ignored scratch directory. These are compiler/reader evidence,
not GPU execution or a completed integrated public build.

The controller approved a narrow, fail-closed source-mode contract: OSABI
`0x41`, ABI `8`, and exact complete `e_flags=0x0a007902`. `cuda_elf_header()` now
checks that contract together with the existing ELF64, ET_EXEC, CUDA machine,
version and header-size checks; `elf_kernels()` retains its section/symbol/entry
validation. Other ABI/flag values fail pending explicit reviewed evidence.
No flags are deleted, masked away or normalized, and no virtual-architecture
semantics are invented. The original `compute_121` inference in the initial
report/docs is superseded by this exact observed header contract. Legacy-mode
embedding and its pins remain unchanged.

Authoritative format evidence is the actual output of NVIDIA's pinned reader
above, not a guessed bit-layout decoding. A primary-source web query was
unavailable (`operation_not_catalogued`); no fetched source or command-based
network acquisition was used for the fix. Committed portable fixture
`tests/fixtures/resident_aot/cuda13-abi8-csa2-header.json` preserves all 64 actual
header bytes, full-cubin size/SHA, reader identity/output and its limited purpose.
Tests accept the unmodified real header and reject OSABI, older/future ABI,
altered architecture-associated byte and all other changed flag bytes. Synthetic
ELF fixtures now model the approved ABI 8 contract instead of the old layout.
Operations docs describe the exact supported policy and remaining real gate.

Exact actual-cubin RED command from `/workspace/v41-nvfp4-work`:

```sh
python3 - <<'PY'
from pathlib import Path
import importlib.util
p=Path('runtime/backends/deepseek_v41_ffn/aot/generate.py');s=importlib.util.spec_from_file_location('aot',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
print(m.elf_kernels(Path('.superpowers/sdd/2026-10-07-v41-nvfp4/task-7c-csa2-cuda13-abi8.cubin')))
PY
```

RED: exit 1, `ValueError: wrong CUDA ELF architecture: expected sm_121/compute_121`.
The exact portable-regression RED command was:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k 'actual_cuda13 or cuda13_header'
```

RED: exit 1, **9 failed, 39 deselected in 0.12s** before the new header helper
existed. Actual-cubin rejection above independently demonstrates the substantive
pre-fix failure on authentic compiled bytes.

Exact amended-test GREEN command:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k 'actual_cuda13 or cuda13_header or candidate_build or compiler_failure or engram_receipt or rehashed_header'
```

GREEN: exit 0, **16 passed, 32 deselected in 54.26s**. This covers real-header
acceptance/mutations plus changed synthetic candidate generation, bounded
compiler/output rejection, full-hash embedding, Engram receipt binding and
rehashed-header pin rejection. No unrelated suites were run.

Exact complete actual-cubin GREEN command:

```sh
python3 - <<'PY'
from pathlib import Path
import importlib.util,json
p=Path('runtime/backends/deepseek_v41_ffn/aot/generate.py');s=importlib.util.spec_from_file_location('aot',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
cubin=Path('.superpowers/sdd/2026-10-07-v41-nvfp4/task-7c-csa2-cuda13-abi8.cubin');manifest=m.validate_manifest(p.parent/'manifest.json');item=next(e for e in manifest['sources'] if e['symbol']=='csa2');print(json.dumps({'bytes':cubin.stat().st_size,'sha256':m.sha256(cubin),'kernels':m.elf_kernels(cubin),'required_entries':m.select_entries(item,m.elf_kernels(cubin)),'generator_sha256':m.sha256(p)},sort_keys=True))
PY
```

GREEN: exit 0. Actual cubin format/sections/symbols pass and resolve exactly
`{"sparse_attn_kernel__kernel": "sparse_attn_kernel__kernel"}`. Bytes and full
SHA match the captured identity above. Current generator SHA is
`7a88c070fd75b92ea3245d27265d8eadd9e931d1d2d78a84d8dcee3e0b612cd4`;
input manifest and frozen sources are unchanged. The generator change naturally
changes future recipe identities; old candidate identities do not transfer.

Self-review checked that all existing structural checks remain, unknown headers
fail closed, no virtual-architecture decoding remains, legacy code/pins and
frozen/native math are unchanged, and the committed fixture has portable actual
header provenance rather than a private report dependency. Full actual cubin
bytes are **not** committed. The controller must rerun real source generation
and establish the supported contract on all 27 outputs; any different header
remains a preserved failure requiring evidence-based revision. Linked builds,
both-host comparison and GPU/ABI/numerical qualification remain separate gates.
No SSH, GPU, model, service or subagent work occurred. The controller's plan
edit is preserved and excluded from the fix commit.

## Fix round 3: complete observed headers and both Engram hash exports

Base: `914a7da`. The controller's actual CPU-only diagnostic compile of all
27 source records completed in 17.623s. Evidence is
`task-7c-all27-elf-diagnostic.json`; every full cubin was recovered and
hash/size-verified under `task-7c-all27-diagnostic-cubins/cubins/`.
NVIDIA CUDA 13.0.88 cuobjdump reports ABI 8, sm 121 and toolkit 13.0 for all
27, with full flags `0x06007902` (six locals), `0x09007902` (Engram hash) and
`0x0a007902` (20 generated residents). The controller approved only these
three exact contracts with OSABI `0x41`/ABI `8`; this supersedes round 2's
single-flag policy. No virtual-architecture interpretation is introduced.
All prior ELF header, section, defined kernel/export and signature checks remain.

Portable actual-header fixtures for Engram hash and reindex join the original
csa2 fixture. They preserve original 64-byte headers, complete original cubin
size/SHA and NVIDIA reader provenance. Tests cover all three unchanged headers
and OSABI/ABI/flag mutations. Complete real cubins stay uncommitted scratch
evidence. The current generator SHA is
`5c63be53ecf47b7daaf0c2f9d7e8ff8e0593c62b02ad1cc39bf02d6a4b9455f2`.

New source-only target/CTest `mirage_deepseek_v41_engram_hash_driver_test`
depends directly on the always-run AOT verifier and generated Engram header.
It uses CUDA driver module loading, both exact generated name constants,
both `cuModuleGetFunction`/`cuFuncLoad` calls, and the production six/eight
argument arrays and launch geometry. The original calls are `(start,count)`
`(0,8)` then `(8,3)` with persistent cache and pad 2. All 528 original hashes,
64 cache positions and eight front/back guards are checked. The expected
cache is independently updated by token-map lookup and masks; no new hash
oracle or replacement runtime kernels are introduced. Fixture validation
precedes CUDA initialization; no missing-GPU skip is allowed. Its summary
records actual embedded full cubin SHA, exact entry names, original fixture
SHA values and positive load/launch/comparison counts. `--negative` perturbs
one loaded reference after validation and must fail with exit 2 after the
same four launches. Real negative/positive GPU evidence remains the controller's
gate, not a result of these CPU tests.

The public fixture directory contains the exact original receipt plus ten
original parameter/input/output files (525435 bytes total), copied only after
matching every original SHA/size. Receipt SHA is
`2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536`.
Its original DeepSeek commit, source/tokenizer digests and provenance are
preserved in `receipt.json`; the fixture README links the existing MIT license.
Original prefill masks include a barrier, decode masks are all ones, and the
split exercises persistent cache and boundary padding. Fixture reader code
uses the existing FP8 gate's SHA-256 implementation and standard C++20.

Exact actual-corpus RED/GREEN command, from this worktree, before/after the
three-contract change:

```sh
python3 - <<'PY'
from pathlib import Path
import json,importlib.util
p=Path('runtime/backends/deepseek_v41_ffn/aot/generate.py');s=importlib.util.spec_from_file_location('aot',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);contract=m.validate_manifest(p.parent/'manifest.json');expected={v['symbol']:v for v in contract['sources']};evidence=json.loads(Path('.superpowers/sdd/2026-10-07-v41-nvfp4/task-7c-all27-elf-diagnostic.json').read_text());root=Path('.superpowers/sdd/2026-10-07-v41-nvfp4/task-7c-all27-diagnostic-cubins/cubins');accepted=[];rejected=[]
for item in evidence['artifacts']:
 cubin=root/(item['symbol']+'.cubin');assert cubin.stat().st_size==item['bytes'] and m.sha256(cubin)==item['sha256']
 try:m.select_entries(expected[item['symbol']],m.elf_kernels(cubin));accepted.append(item['symbol'])
 except ValueError as exc:rejected.append({'symbol':item['symbol'],'flags':item['flags'],'error':str(exc)})
print(json.dumps({'accepted':len(accepted),'rejected':rejected},indent=2));assert not rejected
PY
```

RED: exit 1, accepted 20/rejected 7 (Engram hash and six locals) under the old
single-flag contract. GREEN: exit 0, accepted 27/rejected none. Every corpus
artifact's complete SHA/size was checked before parsing and exact required
export selection. This is real compiled-byte offline validation, not a fresh
public generator/CMake or GPU result.

Exact focused test commands and results:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k 'actual_cuda13 or cuda13_header'
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_engram_hash_fixture.py -q
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k test_cmake_source_graph_has_no_private_inputs
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_engram_hash_fixture.py tests/test_deepseek_v41_resident_aot.py -q -k 'hash_fixture or actual_cuda13 or cuda13_header or cmake or driver_gate or candidate_build or compiler_failure or engram_receipt'
```

First RED: 2 failed, 25 passed, 39 deselected in 0.14s (authentic new headers
rejected). Second RED: 6 errors in 0.11s (missing new fixture reader); amended
GREEN: 6 passed in 2.27s, compiling the actual helper with local g++ C++20,
Wall/Wextra/Werror and rejecting changed golden bytes, truncation, missing mask,
changed receipt and symlink. Third RED: 1 failed, 66 deselected in 2.73s
(absent new target). Final combined GREEN: **43 passed, 30 deselected in 53.56s**,
exit 0. This includes graph verifier/header edges, source-only target exclusion
in legacy mode, authentic header mutations, substantive fixture rejection,
candidate orchestration/compiler rejection and Engram receipt binding.
The copied local CMake stub graph test lowers only its fixture minimum for
installed CMake 3.22; it is explicitly no supported-CMake/native build proof.

Changed files are the generator, backend CMake, new driver and fixture helper,
resident AOT tests, new fixture CPU tests, two portable ELF header fixtures,
the original 11-file public literal fixture with README, operations docs and
this report. Self-review checked production ABI widths/order/geometry against
the existing plugin and gate recipe; persistent-cache updates, every original
expected hash and guards; generated name/full-cubin hash binding; direct
verifier/header dependency; fail-closed unknown headers and original fixture
validation. Legacy mode, frozen CUDA sources/native math and frontend/deploy
schema are unchanged. No source weights, models, services, SSH, local CUDA/GPU,
network fetching or subagents were used. The controller's plan edit is preserved
and excluded from staging. `git diff --check` passed.

Remaining gates: supported public CMake/compiler integration on both independent
hosts; complete source generator receipts and full-file/artifact comparisons;
real load/ABI/numerical tests including normal/negative Engram driver runs;
and all other resident/native/whole-model qualification. The controller has
prepared both public toolchains and owns these actual gates. CPU/static success
does not promote a candidate receipt or establish production readiness.

## Fix round 4/5 — fresh Make output rules and Ninja directory skeleton

Fresh escalated implementer, base `7a76660951ea82457bfc39ec2266484b8bda0d70`,
2026-10-08. The controller's retained public-build receipts showed both
supported public toolchains configure successfully, then Make stop before
AOT generation because `resident-aot/cubins/wo_b.cubin` had no production rule.
The round changes only the backend generation graph, one output-directory
compatibility check, and focused CPU orchestration tests.

All 27 cubins are now explicit outputs of the same custom command as
`artifacts.json`, instead of Make-invisible byproducts. The receipt/cubin
file dependencies, always-run verifier and existing standalone consumer
verifier edges remain in place. A missing cubin causes complete regeneration;
a cached changed cubin or extracted header fails verification.

Executing Ninja exposed another cold-build issue: it creates the declared
cubins' parent directory before invoking generation, leaving an empty
`resident-aot/cubins` tree which the existing ownership guard rejected.
The controller ruled to accept exactly that empty, nonsymlink child under
an otherwise empty, already checked output root. The guard still rejects
other entries, a regular file named `cubins`, nonempty cubins and cubins
symlinks. Source/dependency overlap and output-root symlink checks precede
this allowance. No artifact receipt, ABI, ELF, hash or qualification check
was weakened. No kernel math, frozen inputs or legacy behavior changed.

The new parametrized regression executes real `cmake --build --parallel 4`
with both Unix Makefiles and Ninja, from an absent artifact directory. It
uses the existing deliberately synthetic nvcc/ELF fixture and runs the real
generator, verifier and all 27 embedding commands. It checks compile counts,
receipt hashes against all files and generated headers, unchanged cached
receipt bytes/mtime with no recompiles, full regeneration after deleting
`wo_b.cubin`, and failures after cubin/header mutation with original timestamps
restored. Separate negative tests preserve unowned files/directories/symlinks.
The existing static consumer-edge assertions remain effective.

TDD commands, from this worktree:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k 'cold_build and Makefiles'
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k cold_build
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k 'cold_build or build_directory_allowance or unrelated_output'
```

First RED (before production edits): **1 failed, 68 deselected in 2.63s**;
actual Make exit 2, `No rule to make target
'backend/resident-aot/cubins/wo_b.cubin', needed by
'backend/CMakeFiles/mirage_deepseek_v41_aot_verify'`.
Second RED (after OUTPUT fix, before empty-directory allowance): **1 failed,
1 passed, 67 deselected in 25.91s**; Make passed the complete regression,
Ninja failed in the actual generator with `ValueError: refusing to replace
an unrelated nonempty output directory`. Inspection established its sole
entry was the empty cubins directory created by Ninja.
Focused GREEN after the bounded allowance: **6 passed, 66 deselected in
47.78s**, exit 0. Subsequently added the fourth ownership-negative case
(regular file named cubins), and strengthened the other-directory case to
include an otherwise valid empty cubins sibling; complete final-suite evidence
follows below.

Local tools: CMake 3.22.1, GNU Make 4.3, Ninja 1.10.1. The existing copied
CMake harness lowers only the fixture minimum and maps uncompiled CUDA
translation units to CXX to configure without CUDA. This is actual build-graph
execution with synthetic compiler outputs, not supported public CMake/CUDA
build proof or GPU qualification. The controller owns fresh supported
public-toolchain builds and all GPU/ABI/numerical gates. No SSH, network,
GPU, model or service action was taken by this implementer.

Self-review: checked the narrow production diff and preserved target/file
edges, strict ownership and tampering checks, output/hash binding, no-op
cache behavior, missing-output recovery, and both build generators. The
controller-owned plan edit is excluded from staging. `git diff --check`
passed. Files changed: backend `CMakeLists.txt`, `aot/generate.py`,
`tests/test_deepseek_v41_resident_aot.py`, and this report.

Final complete focused CPU-suite command:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py tests/test_deepseek_v41_engram_hash_fixture.py -q
```

Result: **79 passed in 165.96s (0:02:45)**, exit 0, no warnings. This includes
all newly added cases and the existing manifest/ELF/export/receipt/compiler/
cache/legacy/consumer-edge and original Engram-fixture CPU contracts.
Remaining limitation: no actual CUDA compile or GPU gate was run locally;
the controller's fresh public Make builds must validate the committed change.

## Fix round 5/5 — compile the host-only Engram driver gate as C++

Base `e0c102e`, 2026-10-08. The controller reports both fresh supported public
Make builds now generate all 27 cubins and build serve/FP8 successfully,
then fail linking the Engram driver gate with unresolved
`__cudaUnregisterFatBinary`, `__cudaRegisterFatBinary` and
`__cudaRegisterFatBinaryEnd`. Those actual builds compiled the host-only
`.cu` gate with nvcc while its target disabled CUDA runtime linkage. Their
retained evidence belongs to the controller's
`task-7c-public-build-e0c102e-{host}.json`/remote build logs; this implementer
performed no SSH or actual CUDA compilation.

Renamed `tests/engram_hash_driver_test.cu` to `.cpp` byte-for-byte and selected
the new filename in CMake. The target now uses direct C++
`-Wall -Wextra -Werror`, retains C++20 and `CUDA::cuda_driver` linkage, and
has no CUDA-runtime property. No CUDA runtime or replacement kernels were
added. The original vector checks, exact receipt-bound export selection,
full cubin hash check, driver module/function loads and launches, cache and
guard checks, normal/negative behavior and generated-header/verifier edges
are unchanged.

Focused regression extends the existing graph test to require the `.cpp`
object under a CXX compiler rule with direct warning flags and no nvcc
`-Xcompiler` option; existing dependency and legacy exclusion assertions
remain. Local TDD commands:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k test_cmake_source_graph_has_no_private_inputs
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest tests/test_deepseek_v41_resident_aot.py -q -k 'test_cmake_source_graph_has_no_private_inputs or driver_gate'
```

RED: **1 failed, 72 deselected in 2.20s**, because the expected `.cpp` CXX
object was absent. GREEN: **2 passed, 71 deselected in 3.58s**, exit 0,
no warnings. These local CMake-stub checks verify target construction;
the controller's real toolchain supplies the actual link-failure RED and
must confirm the new executable links and later passes GPU gates. The
already-passing round-4 full CPU suite was not repeated for a filename/
compile-language-only correction, per controller scope.

Self-review compared the renamed source bytes against `git show HEAD` and
confirmed all 172 lines are identical. Only the target language/warning
configuration, regression and report changed. `git diff --check` passed.
The controller-owned plan edit remains excluded. No math, frozen fixture,
artifact admission, legacy, deployment or runtime logic changed.
