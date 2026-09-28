# Offline AOT execution export

Private F5 tool: authenticate an existing **complete** AOT evidence tree, then
publish a new execution-only tree without recompiling or changing its identity.
This does not accept or qualify a new numerical result.

```sh
mirage_aot_execution_export \
  --kind projection \
  --source /evidence/projection \
  --receipt-sha256 "$MAIN_VERIFIED_RECEIPT_SHA256" \
  --output /execution/new-projection

mirage_aot_execution_export \
  --kind routed \
  --source /evidence/routed \
  --receipt-sha256 "$MAIN_VERIFIED_ROUTED_RECEIPT_SHA256" \
  --output /execution/new-routed
```

The SHA must be an explicitly approved, independently obtained root pin, not a
hash silently discovered from the input's own sidecar. All four options are
mandatory. `--help` does not access evidence or create output. Exit 0 and the
single JSON result indicate successful validation and publication; failures
produce a diagnostic on stderr and no success JSON.

## Contract

- Source evidence is caller-owned and immutable for the export duration. The
  tool checks actual opened FDs with `O_NOFOLLOW`, `O_NONBLOCK`, and `fstat`
  before the legacy full reader touches the declared receipt/artifact closure.
  Source, child, and destination-parent paths reject symlink components and
  `..`; on macOS use the real `/private/tmp` path, not its `/tmp` symlink.
- The original projection full reader validates all ten artifact roles. Routed
  export also invokes the original root full reader and both original child
  full readers, checking the child's projection kind, target, receipt SHA, and
  launch-recipe binding against the parent. Merely valid child JSON hashes are
  insufficient. TMA extents, including **192-byte w13 / 64-byte w2** input scales,
  retain the shared readers' complete v1 validation.
- Each projection keeps only `kernel_source`, `kernel_cubin`, and the three
  original license artifacts. A routed root keeps only `glue_source`,
  `glue_cubin`, and its three licenses, plus both projection children under
  their original relative directory names. Copying is role-based, not a glob.
- `receipt.json` and `receipt.sha256` preserve their exact bytes, including
  whitespace and whether the digest has a trailing newline. Numerical/build
  witness metadata remains in the unchanged receipt; the witness payloads do
  not appear in the export. Complete source evidence is never deleted or moved.
- The destination must not exist and must be outside the source tree. A new
  mode-0700 staging directory is created in the destination parent. Copied
  files are written with `O_EXCL`, fsynced, and reread/hash-checked; receipt files
  follow payloads. Child and root directories are fsynced. The new execution
  readers validate the staged root and children; the original full readers
  must reject it specifically because a numerical witness is missing.
- All original receipt bytes/pins are checked again before publication.
  Publication is a same-filesystem **no-replace atomic rename**
  (`renameat2(RENAME_NOREPLACE)` on Linux, `renameatx_np(RENAME_EXCL)` on macOS),
  followed by parent-directory fsync. A prepublication exception cleans only
  this invocation's private staging tree. A crash can leave an unpublished
  staging directory; this tool does not offer crash resume. If parent fsync
  fails after rename, it reports failure and leaves the complete published tree
  for inspection rather than deleting it.

FD checks and before/after hashes detect the covered mutations; this is not a
claim that the legacy pathname readers withstand a concurrently malicious
writer. Keep source trees and the output parent exclusively controlled during
export. There is no shared ABI/schema change, optional validation bypass, Python
runtime dependency, GPU action, weight repack, JIT, or source-checkpoint access.

## Build and host tests

Main owns shared CMake integration. The executable consists of `main.cpp` and
links the existing `mirage_deepgemm_aot_receipt` and
`mirage_deepgemm_aot_routed_receipt` targets, their SHA-256 dependency, and the
already-pinned nlohmann JSON headers. Add the existing `runtime/src` private
include directory for `sha256.hpp`; CUDA headers/libraries are not required.
The shared SHA target links a matching OpenSSL 3.x Crypto SDK; select it with
`OPENSSL_ROOT_DIR`. Link that target directly when including its private header.
Do not download a different JSON library or rebuild kernels for this tool.

Suggested integration, with paths resolved by Main's existing build:

```cmake
add_executable(mirage_aot_execution_export aot_execution_export/main.cpp)
target_compile_features(mirage_aot_execution_export PRIVATE cxx_std_20)
target_include_directories(mirage_aot_execution_export PRIVATE ../../src)
target_link_libraries(mirage_aot_execution_export PRIVATE
  mirage_deepgemm_aot_receipt mirage_deepgemm_aot_routed_receipt mirage_sha256)
target_compile_options(mirage_aot_execution_export PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
```

Offline host tests execute the real binary and shared readers through the CLI:

```sh
MIRAGE_AOT_EXECUTION_EXPORT=/build/mirage_aot_execution_export \
  python3 runtime/experiments/glm_moe_dsa/aot_execution_export/tests/test_export.py -v
```

The test binary variable is required: a missing binary is an error, not a skip.
Fixtures use the existing report's schema metadata with synthetic bytes and
new explicit test pins; they are **not** historical or new CUDA numerical
evidence. Expected file sets and receipt bytes are independently checked.
Tests cover routed child closure, wrong/resealed pins and contracts, source
Oracle corruption, the obsolete 52-byte scale, FIFO/nonregular/symlink/traversal
rejection, source-tree isolation, existing-output preservation, and a real
`RLIMIT_FSIZE` write failure without publication. Every subprocess has a finite
five-second timeout. Run Release and ASan/UBSan variants; Linux execution and
the final native Driver's minimal-mount validation remain Main's acceptance.
