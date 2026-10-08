# V4.1 NVFP4 public resident build

The resident AOT source build produces **GPU-unqualified candidates**. It compiles
21 frozen sources and six existing local cubin groups, preserves complete cubin
bytes, and records full SHA-256 identities in `artifacts.json`. Legacy numerical
qualification does not transfer to these artifacts. Native NVFP4 projection
still uses `sm_121a`; the 27 resident cubins use `sm_121`.

## Public inputs

Use Python 3.10+, CMake 3.24+, CUDA nvcc **13.0.88**, and host g++ **13.3.0**.
Frozen source, source/header hashes, historical cubin pins, attribution and
license texts are shipped in
`runtime/backends/deepseek_v41_ffn/aot/manifest.json`. Frozen bytes are compiled
directly: no Torch, TileLang import, generator oracle, weights or GPU is needed.

Acquire the official TileLang **0.1.12 aarch64** wheel explicitly into your
operator-selected dependency cache (the following command accesses the network).
The build itself is offline and never installs or executes the wheel:

```sh
curl --fail --location \
  https://files.pythonhosted.org/packages/fb/a4/ff0b14d00d29fe418063cd97490f55aa9cad6f981a6fbbf29124b024637d/tilelang-0.1.12-cp38-abi3-manylinux_2_34_aarch64.whl \
  --output /deps/tilelang-0.1.12-cp38-abi3-manylinux_2_34_aarch64.whl
printf '%s  %s\n' \
  a1701eba4ad603d73f1b128b88f6a2350f1b1161729e5b2d1e540a1ec7a82d52 \
  /deps/tilelang-0.1.12-cp38-abi3-manylinux_2_34_aarch64.whl | sha256sum --check
```

The exact wheel is **46,281,933 bytes**. Its public PyPI metadata URL and recorded
metadata digest are in the input manifest. The manifest retains the original
provenance status, which predates the controller's later CPU-only all-21 compile
experiment. Complete wheel identity is checked before every extraction. Only
`tilelang/src/tl_templates/`, `tilelang/3rdparty/cutlass/include/` and wheel license
texts are extracted. Every selected path, size and hash is inventoried; unsafe,
duplicate, missing or modified archive/cache inputs fail. The wheel includes all
45 template files and 797 CUTLASS include files. The CUTLASS tree is distinct from
`MIRAGE_CUTLASS_SOURCE_DIR`, the separately pinned native NVFP4 dependency.

Distribution includes exact DeepSeek MIT and TileLang MIT texts, the verbatim
CUTLASS BSD-3-Clause notice, and the selected headers' leading copyright/license
notices, including one Apache-2.0 header. All extracted headers retain their full
original notices. `gemm_down`'s malformed historical source digest is recorded
explicitly beside the correction based on recovered bytes; historical cubin
pins remain unchanged.

The toolkit/compiler must be supplied by the operator. Public NVIDIA sbsa
Ubuntu24.04 package metadata establishes the following available inputs:

| Package | Version | SHA-256 of `.deb` |
| --- | --- | --- |
| cuda-nvcc-13-0 | 13.0.88-1 | `9b61d13de85452e0575960d12256ac4d5eee4233a4b79fe390fcd844f919a595` |
| cuda-crt-13-0 | 13.0.88-1 | `7b088928a7d88da7f022db96df591a1275e962e3efca75d4e1f349a66af620d4` |
| cuda-cccl-13-0 | 13.0.85-1 | `48b2246a7b865ab69ec559221cabe066518d51380df5f11ab878fb84a4ab79fd` |
| cuda-cudart-dev-13-0 | 13.0.96-1 | `83aa49a6e65819fe1d1f75c2377bd9ded6772fd3e771f5579597fe6fdc2c75cc` |

Their URL pattern is
`https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/<package>_<version>_arm64.deb`.
These records establish availability of named inputs, **not a complete installed
toolchain recipe**. Host package authority, complete dependency closure and a
clean public toolchain build remain release gates. The historical private image
ID is not a public dependency. Provide `/deps/toolchain.json` containing actual
immutable package archive or image input digests, for example the schema below
with real operator-verified values:

```json
{
  "schema": "mirage.v41.aot-toolchain.v1",
  "inputs": [
    {"name": "actual-package-or-immutable-image", "sha256": "<64 lowercase hex digits>"}
  ]
}
```

This operator attestation is retained and hashed; the generator also hashes the
actual nvcc/g++ executables, toolkit executables, host helper executables and all
compiler-reported consumed headers. A version string or operator attestation
alone does not establish an immutable distribution recipe. Supply explicit host
standard-header roots (typically `/usr/include` and `/usr/lib/gcc`); dependencies
outside declared repository, wheel, toolkit and host roots fail. Ambient
TileLang/CUTLASS headers in other roots are rejected.

## Offline generation and embedding

From the repository root, with your explicit toolchain/cache paths:

```sh
python3 runtime/backends/deepseek_v41_ffn/aot/generate.py build \
  --manifest runtime/backends/deepseek_v41_ffn/aot/manifest.json \
  --tilelang-wheel /deps/tilelang-0.1.12-cp38-abi3-manylinux_2_34_aarch64.whl \
  --nvcc /usr/local/cuda/bin/nvcc --host-cxx /usr/bin/g++-13 \
  --toolkit-root /usr/local/cuda \
  --host-include-root /usr/include --host-include-root /usr/lib/gcc \
  --toolchain-provenance /deps/toolchain.json --output /build/resident-aot
python3 runtime/backends/deepseek_v41_ffn/aot/generate.py verify \
  --manifest runtime/backends/deepseek_v41_ffn/aot/manifest.json \
  --artifacts /build/resident-aot/artifacts.json
```

Each compiler/dependency command is an argument array with explicit `-ccbin`.
The frozen recipe retains `--cubin -O3 -lineinfo -arch=sm_121 -std=c++20`, and the
local groups retain their existing `-cubin --std=c++20 -O3 -arch=sm_121` flags.
The explicit environment clears ambient compiler flags/include overrides and
records PATH, locale and temporary directory. Each process has a 120-second
limit, a process-group kill on timeout, an 8-GiB address-space bound, and a
256-MiB file-size bound. Logs above 16 MiB fail. Complete commands, versions,
paths and dependency files are retained for diagnostics. No subprocess uses a
shell.

Compilation uses the stable exclusive sibling directory `.<output-name>.pending`,
so identical container paths avoid an extra random staging-path difference. A
preexisting pending directory fails without overwriting evidence; use a fresh
output root or archive failed evidence before retrying. This supports later
measured byte comparisons without asserting reproducibility. A failed attempt
invalidates the previous success receipt. A completed candidate
directory is published atomically only after all 27 cubins and input identities
are validated. The generator refuses to replace an unrelated nonempty directory.
Its `headers/` cache is checked against the whole pinned wheel on rebuild;
`verify` rechecks its inventory, input pins, tool/header identities and cubins.
Use the same declared toolchain for verification; copying just cubins is
insufficient to reproduce the complete receipt/input contract.

The stdlib structural validator checks little-endian ELF64, CUDA ELF machine,
the pinned CUDA 13 resident header contract (OSABI `0x41`, ABI `8`, complete
`e_flags` in `0x06007902`, `0x09007902`, `0x0a007902`), and required defined CUDA kernel functions in executable
sections. NVIDIA's actual CUDA 13.0.88 `cuobjdump` identifies this header as
`sm=121`, toolkit `13.0` for all three values across the complete 27-cubin
diagnostic corpus (six locals, Engram hash, and 20 generated residents). The
reader accepts only these observed contracts and
rejects other ABI/flag values; it does not infer virtual-architecture semantics
from the flags. All 27 real source-built outputs must establish this contract
before the integrated build gate closes. It checks both Engram mangled
signatures, including argument
types, and rejects missing or ambiguous matches. Their exact selected names are
stored in the receipt and generated embedding header, then used by source-mode
resident loading. Legacy mode keeps its original names. No runtime fuzzy lookup
or user-supplied expected hashes are accepted. Structural checks do not validate
launch parameter ABI or numerical correctness; actual driver loading/execution
is a later gate.

`recipe_id` hashes domain-separated canonical UTF-8 JSON (sorted keys, separators
`,`/`:`, no ASCII escaping), including the complete input manifest, generator,
wheel/header inventory, actual tools, provenance and consumed-header identities.
`artifact_set_id` binds that recipe ID and the sorted full artifact records,
including exact selected entry names. Absolute commands/paths live in provenance;
omitting them from the recipe is not an equivalence claim. Full artifact hashes
bind path-dependent output differences. Receipts always say
`cpu_build=passed`, `gpu_execution=not_run`. They cannot award admission or
production readiness.

## CMake source and legacy modes

Select `MIRAGE_V41_AOT_MODE=source` explicitly for public NVFP4 builds. The backend
builds and verifies the receipt, then validates every input and passes each actual
full cubin hash to the existing embedding script. Generated headers preserve the
embedding ABI and source/cubin SHA constants. The FP8 GEMV test checks on-disk
cubins against those same embedded hashes before executing its existing numerical
gate; CTest receives the public flat cubin directory.

Example configuration (also provide normal runtime dependencies offline):

```sh
cmake -S runtime -B /build/runtime -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=121-real \
  -DMIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN=ON -DMIRAGE_BUILD_DEEPSEEK_V41_NVFP4=ON \
  -DMIRAGE_NVFP4_CODE_ARCH=sm_121a -DMIRAGE_CUTLASS_SOURCE_DIR=/deps/native-cutlass \
  -DMIRAGE_V41_AOT_MODE=source \
  -DMIRAGE_V41_AOT_ARTIFACT_DIR=/build/runtime-resident-aot \
  -DMIRAGE_V41_AOT_TILELANG_WHEEL=/deps/tilelang-0.1.12-cp38-abi3-manylinux_2_34_aarch64.whl \
  -DMIRAGE_V41_AOT_HOST_CXX=/usr/bin/g++-13 \
  -DMIRAGE_V41_AOT_TOOLKIT_ROOT=/usr/local/cuda \
  '-DMIRAGE_V41_AOT_HOST_INCLUDE_ROOTS=/usr/include;/usr/lib/gcc' \
  -DMIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE=/deps/toolchain.json \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/nlohmann-json-3.12.0
cmake --build /build/runtime --target mirage_deepseek_v41_aot_verify
cmake --build /build/runtime --target mirage_deepseek_v41_ffn_plugin mirage_deepseek_v41_fp8_gemv_test
```

The AOT backend makes no network request. The runtime's existing generic
nlohmann-json fallback must be satisfied with an installed package or an explicit
offline source cache as above. Native CUTLASS acquisition/pinning is a separate
input contract.

The compatibility default is `MIRAGE_V41_AOT_MODE=legacy`. Supply
`MIRAGE_V41_AOT_LEGACY_EVIDENCE_ROOT` with historical evidence to use it. All 21
historical frozen-cubin pins and six original local-cubin checks remain effective;
legacy source-built local rules remain unchanged. Invalid mode or missing source
inputs fail without fallback. Source mode does not evaluate historical report
file dependencies. Both modes copy public license files under their correct
names, including `TileLang-MIT.txt`.

## Remaining real gates

Offline fake-compiler tests establish orchestration and rejection behavior only.
The controller's all-21 scratch compiles establish source/header availability;
clean integrated CMake, all six local cubin builds, and linked native/frontend
builds still require real toolchain checks. Independently build both hosts from
arbitrary clean paths, retain exact local artifacts, compare full hashes and
normalized loadable-code identities with explained differences, then execute
bounded module/function loads, dynamic shared-memory setup and numerical/ABI
checks for all residents and native `sm_121a` code. No matching recipe, SASS or
allocated-section digest inherits historical qualification.

Task 7d owns linked output identities, the separate `release_build_id`, pair
host/rank assignments and schema2 release/readiness binding. The existing target
`build_id` retains its package-compiler meaning. GPU qualification and model/client
performance/promotion records must bind the exact independently built binaries;
this candidate receipt does not complete those gates or serve a model.

## Exact Engram hash driver gate

Source mode also builds `mirage_deepseek_v41_engram_hash_driver_test`, independently
bound to the always-run AOT verifier and generated Engram hash header. It loads
the exact embedded cubin, resolves and `cuFuncLoad`s both generated export names,
then launches the six-argument `update_cache` and eight-argument `hash_ngrams`
interfaces. The original split calls are start/count `0/8` then `8/3`, with
persistent cache, pad `2`, both layers and all 24 columns. Inputs and expected
hash arrays come verbatim from the original SHA-pinned oracle receipt under
`tests/fixtures/deepseek_v41_engram_hash/`; no new hashing oracle, model, shard,
service, framework or tokenizer execution is needed. All 11 fixture file
sizes/hashes are verified before CUDA initialization.

Within the controller's authorized bounded GPU window, on each independent host:

```sh
cmake --build /build/runtime --target mirage_deepseek_v41_engram_hash_driver_test
# First prove a perturbed reference is detected: require exit 2 and a hash mismatch.
timeout --signal=TERM --kill-after=10s 300s \
  /build/runtime/backends/deepseek_v41_ffn/mirage_deepseek_v41_engram_hash_driver_test \
  --fixture=tests/fixtures/deepseek_v41_engram_hash --negative \
  --summary=/build/engram-hash-negative.json
# Then require exit 0 and every mismatch/guard count zero.
timeout --signal=TERM --kill-after=10s 300s \
  /build/runtime/backends/deepseek_v41_ffn/mirage_deepseek_v41_engram_hash_driver_test \
  --fixture=tests/fixtures/deepseek_v41_engram_hash \
  --summary=/build/engram-hash.json
```

The normal summary must report two cases, two launches of each export, four
executed kernels, 528 checked hash values, 64 checked cache positions, eight
guard checks, and zero hash/cache mismatches and guard violations. It records
the actual embedded whole-cubin SHA, both exact entry names and every fixture
hash. Device/load/launch/synchronization failure is failure, never a skip.
The `--negative` option intentionally changes one loaded expected hash after
fixture validation; it never awards qualification. Default CTest invokes only
the normal gate with the shipped fixture. Legacy mode has no new target or test.

Retain the source revision, AOT receipt/artifact-set identity, executable full
hash, GPU/driver/host identity, argv, raw logs and bounded-control records alongside
both result summaries. This gate closes coverage of both hash exports only;
all other required resident/native, independent-build and model/promotion gates
remain separate. Offline fixture/header/graph tests cannot establish GPU results.
