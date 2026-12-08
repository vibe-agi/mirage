# V4.1 NVFP4 public resident build

For configuration-selected compatible base and optional replacement weights,
see [model compositions](model-compositions.md) before preparing a new stage.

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

## Public offline local build and ordered pair release

`PYTHONDONTWRITEBYTECODE=1 python3 -m runtime.experiments.deepseek_v41.nvfp4.build --config <config.json> --output <new-directory>` has two schema-1 modes. `local` compiles the pinned native and Rust serving artifacts in networkless, read-only, nonroot arm64 containers with 6 CPUs and bounded memory. `pair` verifies copied receipt and artifact bytes without contacting either host. Both produce candidates. GPU evidence for a newly compiled binary starts at `not_run`; the earlier Task 7c gate receipts apply only to their exact earlier hashes. The host driver and injected `libcuda.so.1` are deployment prerequisites and are never satisfied by the CUDA link stubs.

The committed [`toolchain_authority/index.json`](../../runtime/experiments/deepseek_v41/nvfp4/toolchain_authority/index.json) pins the official CUDA arm64 child digest/config/rootfs, all 19 NVIDIA and 137 Ubuntu snapshot `.deb` URLs, sizes, versions and SHA-256 values, the full 7,934-file native CUTLASS tree at `0b55a2f691d69981583568fd9eb69687b1f0de8a`, JSON 3.12.0, TileLang wheel 0.1.12, Rust 1.93.1 components and all 259 Cargo.lock crates. The data files beside the index are the public recipe; no `.superpowers` path is used by production commands. The official CUDA base origin is `nvidia/cuda@sha256:351f28235bee49fbfd8eb97819e8e24934ca33b369edc9656c6d5668bc64ed6c`, Linux/arm64, with config `sha256:bd59924159b366ede44d333b4ba86e8f0021529336f488a7b3506f8f919a0a5e`. Independent derived image IDs may differ.

Acquisition happens before offline compilation. Download the selected `.deb` records into `<downloads>/nvidia/<Filename>` and `<downloads>/ubuntu/<Filename>` from each record's `public_url`, the official JSON archive into `<downloads>/json.tar.xz`, the indexed wheel into `<downloads>/tilelang.whl`, and the three Rust `.tar.xz` components by their `xz_url` filename. Use a network client with an explicit timeout and verify each complete size/hash before publication; the following small acquisition loop is one reproducible option:

```sh
export MIRAGE_DOWNLOADS=/path/to/new-download-cache
timeout --signal=TERM --kill-after=10s 3600s python3 - <<'PY'
import hashlib,json,os,pathlib,urllib.request
from runtime.experiments.deepseek_v41.nvfp4.toolchain import selected_debs
from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY
root=pathlib.Path(os.environ['MIRAGE_DOWNLOADS']); authority=json.loads(AUTHORITY.read_text())
rust=json.loads((AUTHORITY.parent/'rust-public-authority.json').read_text())
items=[(root/group/pathlib.PurePosixPath(row['Filename']).name,row['public_url'],int(row['Size']),row['SHA256']) for group,row in selected_debs()]
items += [(root/'tilelang.whl',authority['tilelang_wheel']['url'],authority['tilelang_wheel']['bytes'],authority['tilelang_wheel']['sha256'])]
items += [(root/'json.tar.xz',authority['json_source']['url'],None,authority['json_source']['sha256'])]
items += [(root/pathlib.Path(rust['artifacts'][part]['xz_url']).name,rust['artifacts'][part]['xz_url'],None,rust['artifacts'][part]['xz_hash']) for part in ('rustc','rust-std','cargo')]
for path,url,size,want in items:
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  pending=path.with_name(path.name+'.pending'); h=hashlib.sha256(); count=0
  with urllib.request.urlopen(url,timeout=30) as response,pending.open('xb') as out:
   while block:=response.read(1<<20): out.write(block);h.update(block);count+=len(block)
  if (size is not None and count!=size) or h.hexdigest()!=want: raise ValueError(f'download differs: {url}')
  pending.rename(path)
 h=hashlib.sha256(path.read_bytes()).hexdigest()
 if h!=want or (size is not None and path.stat().st_size!=size): raise ValueError(f'cache differs: {path}')
PY
python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain \
  --downloads "$MIRAGE_DOWNLOADS" --output /path/to/new-verification
```

Pull the arm64 child by the exact digest with the host's normal Docker registry access, then pass its *local config/image ID* to the offline image preparation command. This command checks the official rootfs diff IDs, simulates APT with no download, rejects removals and undeclared versions, installs only the selected local archives in a new networkless container with empty APT sources, creates `/opt/nccl/include` and `/opt/nccl/lib` links, verifies nvcc/g++/CMake/NCCL/NVTX, commits the disposable image, and writes `install-completion.json`, `installed-image.id` and `dpkg-inventory.tsv` under a fresh output path. It does not install host packages.

```sh
docker pull --platform linux/arm64 nvidia/cuda@sha256:351f28235bee49fbfd8eb97819e8e24934ca33b369edc9656c6d5668bc64ed6c
python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain \
  --downloads "$MIRAGE_DOWNLOADS" \
  --base-image sha256:bd59924159b366ede44d333b4ba86e8f0021529336f488a7b3506f8f919a0a5e \
  --output /path/to/new-installed-toolchain
```

Acquire native CUTLASS from `https://github.com/NVIDIA/cutlass.git` at the indexed commit and verify the entire exported file tree against `cutlass-public-full-inventory.json`. These commands use caller-selected fresh paths and finite network bounds:

```sh
export MIRAGE_CUTLASS_REPO=/path/to/new-cutlass-checkout
export MIRAGE_CUTLASS_EXPORT=/path/to/new-cutlass-export
timeout --signal=TERM --kill-after=10s 900s git clone --no-checkout https://github.com/NVIDIA/cutlass.git "$MIRAGE_CUTLASS_REPO"
timeout --signal=TERM --kill-after=10s 900s git -C "$MIRAGE_CUTLASS_REPO" fetch --depth 1 origin 0b55a2f691d69981583568fd9eb69687b1f0de8a
mkdir "$MIRAGE_CUTLASS_EXPORT"
set -o pipefail
git -C "$MIRAGE_CUTLASS_REPO" archive 0b55a2f691d69981583568fd9eb69687b1f0de8a | tar -x -C "$MIRAGE_CUTLASS_EXPORT"
python3 - <<'PYCODE'
import json,os,pathlib
from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY,verify_tree
root=pathlib.Path(os.environ['MIRAGE_CUTLASS_EXPORT'])
full=json.loads((AUTHORITY.parent/'cutlass-public-full-inventory.json').read_text())
rows=sorted(({'path':x['path'],'bytes':x['bytes'],'sha256':x['sha256']} for x in full),key=lambda x:x['path'])
assert len(rows)==7934
print(verify_tree(root,rows))
PYCODE
```

Use the verified download cache and installed image to extract JSON, install the three Rust components with `--disable-ldconfig`, and capture exact tree inventories. These preparation containers are networkless, read only, nonroot and CPU bounded; the Rust prefix is the sole writable mount:

```sh
export MIRAGE_IMAGE_ID="$(cat /path/to/new-installed-toolchain/installed-image.id)"
python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain \
  --downloads "$MIRAGE_DOWNLOADS" --language-image "$MIRAGE_IMAGE_ID" \
  --output /path/to/new-language-inputs
```

The Rust installer always uses `/opt/rust-1.93.1` inside the disposable image, while the host `--output` remains configurable. Rust's `install.log` and component manifests embed that container prefix, and the pinned 125-file installed-tree identity includes them. They contain no host output path; a fresh output at a different host location can reproduce the same tree bytes. The launch and completion receipts record this fixed prefix and the observed Rust/Cargo versions.

The public frontend requires Cargo.lock's exact 259 crates. The separate network acquisition command runs pinned Cargo `fetch --locked` with a task-local Cargo home, retaining its official sparse index cache and checking every crate archive against `cargo-lock-inventory.json`. Pinned Cargo then makes a fresh `--locked --offline --versioned-dirs` vendor tree in a networkless image and verifies every `.cargo-checksum.json` entry:

```sh
timeout --signal=TERM --kill-after=10s 3600s \
  python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain \
  --fetch-crates --vendor-source /path/to/verified-source-export \
  --rust-prefix /path/to/new-language-inputs/rust-1.93.1 \
  --crate-cache /path/to/new-cargo-home \
  --output /path/to/new-crate-acquisition-receipt
python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain \
  --downloads "$MIRAGE_DOWNLOADS" --language-image "$MIRAGE_IMAGE_ID" \
  --vendor-source /path/to/verified-source-export \
  --rust-prefix /path/to/new-language-inputs/rust-1.93.1 \
  --crate-cache /path/to/new-cargo-home \
  --output /path/to/new-vendor-inputs
```

The wheel is read only for AOT headers/license extraction and never installed or imported. NumPy/Torch/model data are outside this compiler-only path.

A local config uses exactly `schema_version`, `mode="local"`, `host_id`, `rank`, `source`, `inputs_manifest`, `toolchain`, `dependencies`, and `bounds`. `source` has `origin`, full `revision`, a gzip tar `export` file descriptor, and a `tree` `{root,inventory}`. Each file descriptor is `{path,bytes,sha256}`. A tree inventory is `{"schema_version":1,"files":[{"path":"relative/regular-file","bytes":N,"sha256":"..."},...]}` sorted by path, with an exact file set. The source archive and expanded tree are verified against the same inventory. `inputs_manifest` is a pinned JSON file with `schema_version`, `authority_index_sha256`, `source_inventory_sha256`, `dependency_identities`, and `toolchain_receipt_sha256`; its values must equal the actual verified bytes. `toolchain` has `image_id`, `receipt` (the install completion descriptor), `dpkg_inventory`, `install_launch` descriptors and `deb_roots` mapping `nvidia` and `ubuntu` to directories containing all 156 selected public archives. Local admission hashes every selected archive, checks exact installed versions against a live networkless dpkg query, and verifies that the derived image extends the official pinned arm64 base layers. `dependencies` has `cutlass`, `json`, `rust`, and `vendor` tree descriptors plus file descriptors `wheel`, `provenance`, `vendor_receipt`, `json_archive`, `rustc_archive`, `rust-std_archive`, `cargo_archive`, `language_receipt`, and `language_launch`. The official JSON/Rust archives, language installation command/version receipt and pinned extracted tree identities are checked before compilation. `bounds` has positive finite `native_outer_seconds` and `rust_outer_seconds` (at most 2400). Unknown keys and ambient compiler policy overrides are rejected. Source/dependency mounts are read only; the only writable mount is the fresh output directory.

The native configure uses CMake Release, `g++-13`, CUDA 13 nvcc, architecture `121a`, layer0 FFN/NVFP4/CUDA platform/CUDART ON, routed/RDMA OFF, source-mode `sm_121` resident AOT, the verified CUTLASS/JSON/wheel and `/opt/nccl`. It builds the serve binary, FP8/Engram/descriptor/FFN gate binaries and the 7d1 target/session/cursor CPU tests. It reruns the existing source AOT validator and the three relevant CTest cases. Cargo builds `mirage-model-server` with `--locked --offline --release`, then runs the exact child schema and health CPU tests. The build retains every resolved ELF library byte under `runtime-libraries/` and records deterministic NEEDED/resolution/byte identities in `runtime-closure.json`. It inventories the native compiler executables, consumed host/toolkit headers, explicitly invoked native build tools and the complete resolved library closure inside the offline image, then compares every observed size and SHA-256 with a regular file extracted from one of the exact selected public `.deb` archives. The resulting `native-consumed-files.json` and selected-archive origin mapping are sealed into the local identity. Raw `ldd` addresses are retained separately in `runtime-ldd-observation.json` outside the local build ID. Unresolved `libcuda.so.1` is a separate host prerequisite; runtime CUDA link stubs are rejected. `local-build.json` is durably published with Linux no-replace rename only after all commands and artifact checks pass. Failed pending output and logs remain for diagnosis; use a new output path for retry.

A pair config uses exactly `schema_version`, `mode="pair"`, ordered `hosts` (rank 0 then 1), `packages`, `common`, `comparison`, and `target_inputs`. Each host supplies `host_id`, `rank`, a pinned `local_receipt` descriptor and `{root,inventory}` artifact bundle. The bundle inventory lists exactly ten executables, 27 cubins, the verified source AOT receipt, deterministic runtime closure receipt, all copied runtime libraries, and the native consumed-file receipt, with full hashes and sizes. Pair admission checks exact CPU command completion, source AOT recipe/provenance/ELF entry contracts, selected-archive file-origin mapping, and those actual bytes; execution timing and raw `ldd` observations stay outside release identity. Each package supplies `rank`, `root` (the finalized native `model/` directory), full tree `inventory`, original expert producer `build_id`, and `package_sha256` equal to the native consumed `model.index.json` **file-byte** SHA-256. Pair admission parses and verifies the portable native package/index/plan joins, every native-declared package file hash against the verified full tree inventory, stage `package-identity.json`, `kernel-layout.json`, `overlay-manifest.json`, and complementary rank owners. `common.source` is the pinned original `source-verification.json`; `common.layout` is the pinned kernel-layout document; `common.overlay` is the pinned full patch file; `common.tokenizer` is the original pinned tokenizer file. These content facts must join both package roots. `comparison` pins a review evidence file and declares `pending` or `reviewed`; a rebuilt binary requires fresh evidence. `target_inputs` is `null` until both native model indices and activation files are final. At that point supply a pinned complete 16-field schema-1 target descriptor and two ordered file descriptors each for `model_indices` and `activations`; the pure `derive_target` helper emits schema 2 with the pair's `release_build_id`, retaining the package `build_id` and using native file-byte hashes. Native integer fields must be JSON integers. Profile canonical JSON hashes remain separate. The pair ID excludes target/generation fields, wall-clock observations and future promotion status, preventing an identity cycle. The release remains a candidate until exact-artifact qualification and full-model gates are attached by later tasks.

The public source origin remains an explicit input. An authenticated `git archive` export can prove local compilation of that byte tree, but it does not prove anonymous GitHub acquisition; the observed anonymous API request returned 404 on 2026-10-08. Record the actual source export/origin scope before claiming clean-checkout public reproduction. No registry or repository visibility change is part of this build command.

## Public model, tokenizer and literal inputs

The lifecycle commands below construct a **bounded candidate**. They do not
publish a business endpoint or award performance/promotion qualification.
Use caller-selected absolute paths, Python 3.12 on both hosts, strict SSH host
keys, and retain each controlling login while its user manager has `Linger=no`.
The observed user-systemd capability is a prerequisite; the new lease/late-cancel
implementation still needs the separate harmless both-host CPU proof before GPU
or model work. A promoted persistent service additionally needs a recorded user
manager lifetime policy. `purpose="promoted"` currently fails closed pending the
actual Task8/9 receipt integration; `qualified=true` is not an override.

Acquire the exact NVIDIA source through the public authenticated producer. Its
committed `source_authority/` tree records official source file identities; no
historical probe directory supplies authority. Obtain the tokenizer from the same
pinned NVIDIA revision, independently of any old service configuration:

```sh
v41_source=/path/to/new-nvidia-source
v41_tokenizer=/path/to/tokenizer.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.acquire \
  --revision 3431dde3247c13b5957f682b1e3c6fcae2566079 --output "$v41_source"
curl --fail --location --connect-timeout 15 --max-time 180 \
  https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4/resolve/3431dde3247c13b5957f682b1e3c6fcae2566079/tokenizer.json \
  --output "$v41_tokenizer"
printf '%s  %s\n' c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b "$v41_tokenizer" | sha256sum --check
```

Tokenizer size is 6,367,257 bytes. Copy it independently to each runtime host and
check its complete hash there. Acquire the fixed overlay file
`wo_b_l10_35.safetensors` from
`drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed` revision
`87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`; its full SHA-256 must be
`5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`.
`prepare` verifies its header, tensor closure, source and output bytes through the
existing overlay converter. The patch SHA is the target's `overlay_sha256`;
the overlay content manifest has a separate canonical digest.

Public literal fixtures are delivered in
`tests/fixtures/deepseek_v41_engram_hash/` (the original receipt and eleven files)
and `tests/fixtures/deepseek_v41_rope/` (the unchanged 512-byte and 131,328-byte
frozen prefixes). The small preparation command verifies and lays them out in the
existing stage consumer's required paths. It does not run Torch or a GPU:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.literals fixtures \
  --output /path/to/new-literal-evidence
python3 -m runtime.experiments.deepseek_v41.nvfp4.literals acquire-wheels \
  --output /path/to/new-literal-wheels --seconds 3600
```

`literal_wheels.json` pins all 29 actual official URLs, filenames, versions, full
sizes and hashes: 2,862,299,923 bytes, including Torch `2.13.0+cu130` and its 28
resolved dependencies for CPython 3.12/Linux aarch64. Install those already
verified wheel files with the target interpreter's
`python3 -m pip install --no-index --no-deps --target /path/to/new-torch-prefix /path/to/new-literal-wheels/*.whl`.
Use the declared prefix in that job's `PYTHONPATH`; record the interpreter,
installed inventory and immutable runtime image. No package resolver or network
fetch belongs in the GPU job.

Under a separately established finite owner/guard on SM 12.1, run:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.literals generate \
  --source /path/to/new-nvidia-source \
  --evidence /path/to/new-literal-evidence \
  --output /path/to/new-literals/full-rope-p1048576.bin
```

This calls the unchanged `compile_deepseek_v41_rope_literal` using the public
config/index/header inspection contract. It verifies the 268,435,456-byte full
hash `05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8`, both frozen
prefixes and direct 65,536/131,072-position generations before publishing the
existing receipt format. This literal-only job makes no claim to have rehashed
all source model payloads or executed the model. The externally owned GPU window
is required; the literal command itself does not install a supervisor.

## Stage materialization and destination publication

Extract the unchanged declared JSON in public `nvfp4/probe.cu` through the existing
layout validator. This declaration has canonical layout identity
`297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510`.
This command performs no GPU execution; the actual component gates remain separate.
A `kernel-layout.synthetic.json` fixture is never a deployment input. Plan once,
then use the exact physical manifest and each explicit rank plan:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.literals layout \
  --output /path/to/new-kernel-layout.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage plan \
  --source /path/to/source --layout /path/to/new-kernel-layout.json \
  --tokenizer /path/to/tokenizer.json --output /path/to/new-stage-inputs
python3 -m runtime.experiments.deepseek_v41.nvfp4.build_package \
  --source /path/to/source --layout /path/to/new-kernel-layout.json --rank 0 \
  --physical-manifest /path/to/new-stage-inputs/physical-manifest.json \
  --rank-plan /path/to/new-stage-inputs/rank0/plan.json --output /path/to/new-expert-rank0
python3 -m runtime.experiments.deepseek_v41.nvfp4.build_package \
  --source /path/to/source --layout /path/to/new-kernel-layout.json --rank 1 \
  --physical-manifest /path/to/new-stage-inputs/physical-manifest.json \
  --rank-plan /path/to/new-stage-inputs/rank1/plan.json --output /path/to/new-expert-rank1
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage assemble \
  --source /path/to/source --inputs /path/to/new-stage-inputs --rank 0 \
  --expert-package /path/to/new-expert-rank0 --literal-evidence /path/to/literal-evidence \
  --rope-literal /path/to/full-rope-p1048576.bin --output /path/to/base-pair/rank0
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage assemble \
  --source /path/to/source --inputs /path/to/new-stage-inputs --rank 1 \
  --expert-package /path/to/new-expert-rank1 --literal-evidence /path/to/literal-evidence \
  --rope-literal /path/to/full-rope-p1048576.bin --output /path/to/base-pair/rank1
```

Assembly leaves payload mount placeholders. For each rank, explicitly materialize
the declared `mounts.json` entries before binding. This public helper performs
full-size/hash checks and independent regular-file copies, rejects relative path
escapes/duplicate targets/symlink traversal, and checks available disk space:

```sh
python3 - /path/to/base-pair/rank0 <<'PY'
import json,sys
from pathlib import Path
from runtime.experiments.deepseek_v41.nvfp4.deploy import materialize_stage
stage=Path(sys.argv[1])
materialize_stage(stage,json.loads((stage/'mounts.json').read_text())['mounts'])
PY
```

Repeat for rank1. Read each host's current `/proc/meminfo` `MemTotal` independently
and convert kB to bytes. The initially observed totals were 130,663,170,048 and
130,663,165,952 bytes; these are observations, not constants to reuse at admission.
The following arguments stand for the newly observed decimal byte values:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage bind \
  --stage /path/to/base-pair/rank0 --rank 0 --resident-states 4 --mem-total-bytes "$v41_rank0_mem_bytes"
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage bind \
  --stage /path/to/base-pair/rank1 --rank 1 --resident-states 4 --mem-total-bytes "$v41_rank1_mem_bytes"
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage check-pair --stage /path/to/base-pair
python3 -m runtime.experiments.deepseek_v41.nvfp4.prepare \
  --stage /path/to/base-pair --patch /path/to/wo_b_l10_35.safetensors --rank 0 \
  --resident-states 4 --rank0-mem-total-bytes "$v41_rank0_mem_bytes" \
  --rank1-mem-total-bytes "$v41_rank1_mem_bytes" --output /path/to/new-overlay-pair
```

`--rank 0` selects a returned profile; both ranks are published. Neither command
starts a model or transports Worker payloads. Copy portable files independently
to the destination host before destination finalization, preserving provenance
as evidence. A transported binding or completion receipt is not local authority.
The deployment helper copies into a fresh rank root, omits old binding/profile/
publication, fully verifies the new payloads with `bind_model_package`, derives
and writes new activation/budget/profile documents from that host's actual
MemTotal, validates them, writes `destination-completion.json` last, and uses an
atomic no-replace directory publication. The original remains sealed.

Unchanged Head rank0 can use `reuse_same_path=true`: source and final runtime path
must be identical, its complete package is verified at initial acceptance, and
its exact binding/profile/current allocation must still validate. The whole rank
root is mounted read only at that same absolute path. Acceptance is stored in the
new generation outside the sealed rank. Repeated validation/start checks the
pinned acceptance and binding file bytes, native file stat identities, all
metadata/profile joins and current MemTotal without scanning hundreds of GB of
unchanged packs again. A changed payload identity, binding, profile or metadata
fails admission. Fresh destination binding supplies full-byte verification after
transport; no copied success claim waives it.

## Final generation configuration and commands

Create a draft JSON with `schema_version=1`,
`kind="mirage.v41.nvfp4.generation-draft"`, the pinned `release` descriptor,
ordered `hosts`, schema1 `target` inputs, `component_evidence` descriptor,
`resident_states=4`, `active_limit=4`, `positions=[1048576,1048576,1048576,1048576]`,
`physical_lanes=1`, `scheduling` equal to `prepare.SCHEDULING`, `tp_port`,
`purpose="candidate"`, `qualification=null`, a short `request={"prompt":"Say OK.","max_tokens":4}`,
and integer `bounds` such as
`{"activation_seconds":300,"ready_seconds":600,"request_seconds":30,"qualification_seconds":900}`.
The schema1 target contains the existing sixteen native allow-listed fields,
retaining the package compiler `build_id`. Its two package/activation arrays are
replaced with the finalized native-consumed file-byte hashes. Preparation adds
the schema2 pair `release_build_id`, new nonzero 64-hex generation/connection IDs,
and domain-separated immutable generation digest. Drafts cannot launch.

Every host record supplies these configuration fields:

| Fields | Required meaning |
| --- | --- |
| `rank`, `host_id`, `stage`, `artifact_root` | Explicit ordered rank and assigned final rank/build roots. |
| `build_host` | The same independently verified host record accepted by `build` pair mode: local receipt and exact artifact-bundle inventory, with paths local to this host. |
| `finalization` | `source_stage`, `reuse_same_path`, independently observed `mem_total_bytes`, `source_verification` file descriptor, and `package={inventory,build_id,package_sha256}`. The package inventory is portable `model/` content. |
| `transport` | `{kind:"local"}` or `{kind:"ssh",destination:"user@host",known_hosts:"/absolute/pinned-known-hosts"}`. SSH always uses BatchMode and StrictHostKeyChecking=yes. |
| `python`, `container_python`, `source_root`, `state_root` | Explicit interpreters, public source/import root, and dedicated mode-0700 owned durable state root outside all sealed packages. No `/home/mirage` assumption. |
| `native`, `frontend`, `image_id` | Exact assigned executable paths and full `sha256:` runtime image identity. |
| `driver`, `driver_version` | Full real host libcuda descriptor and exact `/proc/driver/nvidia/version` text (trimmed). Never compiler link stubs. |
| `container_runtime`, `container_runtime_version` | Real NVIDIA container-runtime/toolkit executable descriptor and its exact successful `--version` stdout (trimmed), recorded separately from the driver and compiler image. |
| `runtime_driver` | The runtime-visible regular libcuda path/size/hash; bytes must match the host driver descriptor. |
| `runtime_driver_libraries` | Explicit list of `{host_file:{path,bytes,sha256},runtime_path}` for any additional injected driver libraries. Each is independently pinned; unknown mapped executable libraries fail. |
| `local_address`, `peer_address`, `links`, `network_env` | Chosen private addresses, required interface names, and explicit NCCL/runtime library policy. Socket TP2/NCCL uses host networking and reserves both `tp_port` and `tp_port+1`; optional RDMA remains disabled with `NCCL_IB_DISABLE="1"`. |
| `tokenizer`, `peer_key_file` | Pinned tokenizer path and protected nonzero **32-byte binary** peer key. The latter must have exact mode0600 and suitable owner on both hosts. |
| `server_addr`, `api_token_file` | Rank0 candidate HTTP address and protected supplied-token file. Use a distinct candidate port; no active client setting is published. |

`network_env` admits only `NCCL_SOCKET_IFNAME`, `NCCL_IB_DISABLE`, `NCCL_PROTO`,
`NCCL_RUNTIME_CONNECT`, `NCCL_MAX_NCHANNELS`, and `LD_LIBRARY_PATH`. Freeze deliberate
values, for example NCCL Simple/runtime-connect0/max-channels16 and the chosen
interface. Runtime child policy comes from explicit configuration, not ambient
`MIRAGE_*` overrides. Both public build receipts, all source/overlay/package
identities, and the final target are cross-checked. Host-local file descriptors
are verified on that host, not by assuming a remote receipt is a local rank tree.

Protect the supplied API token and new peer key before preparation. Never put
secret contents or secret digests in the draft, target, receipts or logs. The API
key is read locally into only the frontend child's environment; the peer key is
mounted read only without changing its required mode. The lease key is newly
created in protected mutable state and never enters the immutable generation.

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.deploy prepare \
  --manifest /path/to/draft.json --state-dir /path/to/new-preparation-state \
  --output /path/to/generation.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.deploy validate \
  --manifest /path/to/generation.json --state-dir /path/to/new-run-state
python3 -m runtime.experiments.deepseek_v41.nvfp4.deploy start \
  --manifest /path/to/generation.json --state-dir /path/to/new-run-state
python3 -m runtime.experiments.deepseek_v41.nvfp4.deploy status \
  --manifest /path/to/generation.json --state-dir /path/to/new-run-state
python3 -m runtime.experiments.deepseek_v41.nvfp4.deploy stop \
  --manifest /path/to/generation.json --state-dir /path/to/new-run-state --reason bounded-proof-complete
```

Preparation installs the byte-pinned standalone guard under each protected host
state root. Start first validates all frozen joins and actual local facts, then
persists ownership routes and a controller intent. Both generation-specific user
units (`Restart=no`, `KillMode=control-group`, independent `ExecStopPost`) exist
before rank1 starts and then rank0/frontend. The owned attach bridge attaches
before rank0 emits its single cursor-ready line. Native side slots/aux positions,
speculation/lookahead/overlap/joint rows are explicitly zero; checkpoints are
8 main/4 auxiliary. Frontend admission uses the configured active count,
quantum4096 and fixed duty50, with explicit finite cursor timeouts.

Diagnostic generations may select existing adaptive scheduling and optionally
add `scheduling.contended_quantum`: a strict integer (not boolean), positive and
no greater than `scheduling.quantum`, valid only with `prefill_mode=adaptive`.
For example, quantum32768/contended8192 selects32768 for idle prefill and8192
when decode is ready or admission is pending. The launcher emits
`MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM` only when supplied and verifies its
exact `resident.adaptive_prefill.fixed_contended_tokens` health readback. Omission
keeps the existing adaptive estimator and accepts the old health shape. Candidate
manifests retain their exact scheduling schema and reject this optional field;
`prepare.SCHEDULING` is unchanged. This diagnostic control is an input-token
budget, not exchange preemption or a wall-clock latency guarantee; repeated
smaller exchanges can increase expert loading work.

The controller continues after the start CLI returns. Increasing authenticated
host-local leases expire after30 seconds and terminally close execution
authority. Replay, wrong generation/boot, out-of-order and post-expiry renewal
fail. Status never renews. A delayed native entry checks the durable cancellation
fence and assigned artifacts before execution. Each host independently samples
GPU temperature, MemAvailable, hardware thermal counter and required links.
Admission requires known telemetry. During a run, a missing sample can use only
the last actually valid observation for at most5 seconds; unknown values remain
null and do not refresh that timestamp. Counter resets fail closed. Stops occur
at temperature>=85C, MemAvailable<=8GiB, a hardware counter increase, reboot/link
loss, or critical telemetry older than5 seconds.

Readiness requires actual live original CID/PID/boot/executable/mapped-library
observations on both hosts, schema2 health equality, capacity/active scheduling
checks, and a terminal authenticated real response with nonzero generated tokens.
A fake backend or HTTP200 is insufficient. `request.json`, `health.json`,
`host-observations.json`, and the final stop receipts retain the exact evidence.
The controller always stops at its qualification bound; stop the candidate as
soon as the one bounded proof is retained. Do not fill full1M banks, run long
soaks or search concurrency. N=1..8 and active=1..N are configuration ranges;
a change requires fresh derived profiles and a fresh generation, not edits to a
sealed manifest. Four banks/active4 is the first comparison setting.

Stop persists a single first-stop+130s deadline, dispatches both host cleanups
within that same interval, and does not require the frontend, model packages,
HTTP or compiled build tree. Exact-CID removal continues even if frontend PID
capture/signalling fails. Only observed absence/death of originals plus terminal
launch work produces `confirmed_stopped=true`; uncertainty remains
`stop_unconfirmed` and blocks reuse. A later stop can reconcile it but never
resets the deadline or claims unobserved cleanup completed in time.

If the controller/source checkout is unavailable, use each host's already
installed public guard directly (the exact paths are in `ownership.json` and the
final host records). Dispatch **both** commands concurrently with the remaining
shared130s budget; independent lease owners remain the last cleanup authority:

```sh
/path/to/python /path/to/state-root/guard-FULL_SHA.py cleanup \
  --state-dir /path/to/state-root/GENERATION_ID --remaining 120
```

Do not use process-name cleanup or restore historical services. A missing
prelaunch directory is handled by a durable tombstone under the host ownership
lock, so a delayed initialization cannot launch after cancellation. Uncertain
Docker create remains unconfirmed even if an immediate name lookup finds no
container. Retain exact IDs and investigate/reconcile under the original bounds.

## Exact component admission and remaining proof

Before model preparation/start, each newly built host must have the actual five
gates: `fp8` exit0, `engram-negative` exit2, `engram` exit0, `descriptor` exit0 and
`nvfp4-ffn` exit0. Use the exact independently built artifact roots and the public
fixture/cubin paths shown earlier. The raw invocation suffixes are:

```text
mirage_deepseek_v41_fp8_gemv_test --cubins=<assigned-cubin-root> --repeats=1 --plugin-cases=3
mirage_deepseek_v41_engram_hash_driver_test --fixture=<public-fixture-root> --summary=<new-summary.json> --negative
mirage_deepseek_v41_engram_hash_driver_test --fixture=<public-fixture-root> --summary=<new-summary.json>
mirage_deepseek_v41_nvfp4_descriptor_contract_test
mirage_deepseek_v41_nvfp4_ffn_test
```

Each execution needs its own bounded guard and confirmed exact-CID cleanup. The
new `component_evidence` descriptor points to schema1
`kind="mirage.v41.nvfp4.component-admission"`, with two ordered `hosts`.
Each host has `rank`, `host_id`, `local_build_id`, `artifact_bundle_id`,
`aot_artifact_set_id`, the same explicit runtime/driver observations as the
candidate, and a `gates` object containing exactly those five names. This can be
assembled before a pair release exists; generation validation later joins the
exact local/artifact/AOT IDs through that release.

Each gate contains pinned file descriptors named `executable`, `launch`,
`completion`, `guard`, `telemetry`, `stop`, `stdout`, `stderr`, and `summary`
(`null` except for the two Engram gates). `launch` records the five host/build/
bundle IDs, `executable_sha256`, actual `argv`, full `cid`, `boot_id`, and host-local
`started_at`. `completion` records `executed=true`, actual `container_exit_code`,
`oom_killed=false`, `container_stopped=true`, and `ended_at`. `guard` records actual
`exit_code`, `child_stopped=true`, `stop_reason=null`, `timeout=false`. `stop`
records that exact `cid` and `confirmed_stopped=true`. `telemetry` is JSONL of the
public guard sample objects, with at least before/after coverage, a stable boot,
known critical values and no gap>5s. All timestamps use the same host clock.
These are observed execution facts, never defaults to manufacture around an
unexecuted gate.

Validation checks raw file hashes, artifact bytes, real expected exits and
closure, then the actual native output contracts: FP8's96 cases/700416 values,
three plugin cases/15360 values and zero mismatches/guards; original Engram's
four launches/528 hashes/64 cache values/eight guards with zero violations;
the negative gate's exact one hash mismatch/exit2; both actual module/function
loads, pinned cubin and all original fixture hashes; exact descriptor/FFN PASS
output from their assigned executables. A caller-provided `passed=true` alone is
not evidence. Earlier79af074 component records cannot qualify540dfce or another
new artifact set.

CPU fake tests cover contracts and failure paths only. Actual user-unit/runner/
controller/SSH-loss/late-launch cleanup on both hosts, renewed component GPU
execution, the bounded real request and independent finally-stop remain separate
operational receipts. Task8/9 still owns matched performance and promotion;
Task10 still owns clean source-export reproduction. At promotion, Task9 must
establish `0.0.0.0:18971`, supplied-token auth, health, external generation and
cache continuation before publishing client settings
`CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576` and
`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`. Preserve the client alias
`deepseek-v4.1-flash`; candidate construction publishes neither those settings nor
an active business endpoint.

The rank0 host frontend uses the public build's retained runtime closure. During
preparation, exact regular-file SONAME copies are installed under protected
`state_root/frontend-runtime-<closure-receipt-sha256>`. Admission checks those
bytes and runs the retained AArch64 loader with `--inhibit-cache --library-path`
and `--list`; every resolved library must be the exact retained file. Launch
uses that loader explicitly. The original frontend process identity therefore
pins the loader executable; the live mapping gate separately requires the
assigned frontend binary and only pinned runtime-library bytes. The host's
system loader/libc are not admitted as substitutes. No native rebuild is needed.

The generation host record also contains a `seccomp_policy` file descriptor
(`path`, `bytes`, full file `sha256`), populated by preparation. Its protected
file derives from the pinned official [Moby default policy](../../runtime/experiments/deepseek_v41/nvfp4/seccomp/README.md)
by adding only `io_uring_setup`, `io_uring_enter` and `io_uring_register`. Docker
create selects that file explicitly; exact ownership inspection verifies its
compact JSON content alongside nonroot, read-only, cap-drop and
no-new-privileges settings. Changes to the file fail admission. This is a
per-container policy; no privileged/unconfined container or daemon/host policy
change is needed.

Before native/model exec, the standalone entry runs a five-second io_uring
prerequisite: create a two-entry ring, register `/dev/null`, enter with no work,
unregister and close both descriptors. A denied/failed syscall prevents model
launch. Operators can run the same `python3 <installed-guard> io-probe` as the
command in a separately owned, bounded prerequisite container using the exact
image, nonroot identity, derived seccomp, read-only and cap-drop settings; retain
its stdout/exit and exact-CID cleanup evidence. This source change does not claim
that actual probe has passed on either host.

Frontend authority and durable launch-intent publication now share the
cancellation lock. Delayed spawn/capture remains pending, and a child captured
after cancellation is immediately signaled by its original identity. A lost
Docker-create response can close only after positive owned full-CID recovery,
successful exact removal/verified absence, and disappearance of the original
submitter identity. Absence alone still leaves that create unconfirmed.

The shared standalone `guard.initialize` observes only the selected immutable
image's `Id` and `Config.Labels` with a three-second bound before creating the
generation directory or unit. It freezes `{image_id, labels}` as `image_labels`
in the durable intent. Deployment, harmless CPU proof and finite-component
adapters all receive this behavior automatically: pass the exact full `image`
ID and the explicit launch `labels`; do not invent or remove inherited labels.
If an adapter supplies `image_labels`, it must exactly match the observation.
The public `guard.observe_image_labels(image_id)` exposes the same bounded read
for preflight; it never collects image environment values.

Container ownership compares the exact effective `mirage.*` map: inherited image
labels merged with explicit intent labels, with explicit values taking
precedence as Docker does. This permits a pinned image's inherited build-job
label while rejecting missing or changed inherited ownership labels and foreign
ownership labels. Non-`mirage.*` vendor labels retain their previous
non-authoritative status. Cleanup uses the frozen provenance record and the
original full image/CID/name/boot/command/mount/security joins; it needs neither
the source checkout nor another image inspection. Old incomplete intents do not
gain this provenance retroactively—use new generation attempts after review.

## Supervisor and host prerequisites (diagnostic service)

`runtime/experiments/deepseek_v41/nvfp4/supervisor.py` runs on the Head as the user unit
`mirage-supervisor.service` (unit file alongside, installed in `~/.config/systemd/user/` and enabled).

What it does:
- After 3 failed `/healthz` checks, 20 s apart, it waits until the Worker and both Docker daemons answer.
- It stops the current generation through `deploy stop`.
- It starts the configured operator (`supervisor/config.json`) only if both hosts' guards record `confirmed_stopped`.
- It waits for fresh temperature readings from both GPUs at or below 65 C for 60 s before restarting. Hot or
  unavailable readings reset the wait. This does not change GPU clocks, power settings, prefill duty or the
  existing 85 C guard threshold.
- It never restarts while a start is in progress or a stop is uncertain, and allows at most 3 starts per rolling
  hour. Attempts, including failed launches, persist in `supervisor/recovery.json` across supervisor restarts.
  Once the oldest attempt expires it retries automatically; cleanup is not blocked by the start budget.
- `supervisor.pause` in the base directory disables it indefinitely during manual maintenance. Remove the marker
  to resume. Automatic cooling and backoff do not create that marker and need no manual resume.
- `KillMode=process` keeps the generation's controller alive across supervisor restarts.
- Log: `supervisor/supervisor.log`. Current state: `supervisor/status.json`, including cooling temperatures or
  `retry_at` when waiting for the restart budget or a cleanup retry.

Host prerequisite: user lingering (`loginctl enable-linger null`) on both hosts. The guard runs both ranks as
`systemd --user` units; without lingering they die when the last login session ends, and nothing can start
after a reboot until someone logs in.

Guard behavior relied on here (2026-10-11 fixes):
- Concurrent cleanups (ExecStopPost and controller stop) serialize, and a confirmed stop is never downgraded.
- After a reboot, a previous-boot generation is confirmed once its exited container is removed by exact CID.
- Before these fixes, either race could leave a state root refusing all new generations until a reboot.
- A renewal that fails or times out no longer stops the generation. The controller gives up only after a rank's
  renewals have failed for 15 s (half the lease).
- The guard accepts any strictly newer authenticated sequence within 16 steps, so retries stay valid and replays
  are still rejected.
- The supervisor allows 3 starts per hour. Its durable attempt history prevents a systemd restart from bypassing
  that limit; `KillMode=process` still keeps the generation running during supervisor-only updates.

Serving container and decode settings (2026-10-12):
- The serving container gets `--shm-size 256m` (`deploy.SHM_SIZE`). Each NCCL communicator keeps a ~34 MB proxy
  pool in `/dev/shm`, and Docker's 64 MB default holds only one.
- `MIRAGE_V41_SHARED_SPLIT=1` must be set on both ranks or neither. With it, the one-token shared expert computes
  column halves per rank and gathers them on a second NCCL communicator; output bits are unchanged.
- If the ranks disagree on the flag, the bootstrap rejects it with "TP2 SPMD NCCL identity differs".

## TP2 column-split (colsplit2) stages, release and generation

Design: `docs/superpowers/plans/2026-10-12-v41-expert-column-split.md`. A colsplit2 rank stage is the EP2
overlay stage of the same rank with its routed Experts replaced by rank r's column half of all 384 Experts
(W1/W3 rows `[1152 r, +1152)`, W2 rows `[2560 r, +2560)`; 15,360 blocks of 9,957,376 B, 152.9 GB per rank).
`runtime/experiments/deepseek_v41/nvfp4/colsplit.py` derives both stages from the verified EP2 pair in one
pass:
- Every EP2 block is checked against its index hash, every operand against its own hash, and every permuted
  block scale against its logical checkpoint-source hash; each half must be whole 128-row scale tiles.
- Each colsplit block is a literal byte cut of its EP2 block (`colsplit_block`). Its tensor records name row
  sub-ranges of the same checkpoint tensors.
- The resident package, Engram tables and overlay documents are independent O_DIRECT byte copies (no hard
  links, no dirty page cache).
- The Plan selects `deepseek_v41.nvfp4_routed_expert.colsplit2.v1` with whole-range ownership. `kernel-layout.json`
  is the colsplit2 layout derived from the EP2 layout (`297ec0ff…` → `474ecaef…`). `colsplit-provenance.json`
  joins every EP2 input to the outputs.
- Each stage is bound and profiled (ring and minimum cache 384 slots; the same Arena bytes in twice the slots).

The EP2 stages are read only and stay valid; rolling back is starting the EP2 operator again.

Inputs on the Head (`B=/home/mirage/mirage-nvfp4-20261008`, `S` = the source tree with this code):
- `$B/full-nvfp4-overlay-ea69a7b/rank0`: the production rank-0 stage.
- `$B/full-nvfp4-overlay-ea69a7b/rank1`: the Head copy of the Worker's rank-1 stage. Its model index
  `9de740a1…` is the one the Worker's `worker-rank1-portable-ea69a7b` is accepted with.
- `$B/full-resident-assemble-ea69a7b/rank0/source-verification.json` (`15bba6f9…`): the release's common source
  receipt.
- MemTotal: read each host's `/proc/meminfo` again. Observed: Head 130,663,170,048 B, Worker 130,663,165,952 B.

```sh
export PYTHONPATH=$S/src:$S
# 1. Head: derive, bind and profile both colsplit2 stages (resumable: rerun the same command after a crash).
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit derive-pair \
  --rank0 $B/full-nvfp4-overlay-ea69a7b/rank0 --rank1 $B/full-nvfp4-overlay-ea69a7b/rank1 \
  --source-verification $B/full-resident-assemble-ea69a7b/rank0/source-verification.json \
  --rank0-mem-total-bytes 130663170048 --rank1-mem-total-bytes 130663165952 --resident-states 4 \
  --output $B/colsplit2-ea69a7b > $B/colsplit2-ea69a7b.json 2> $B/colsplit2-ea69a7b.log
# 2. Head, optional: independent re-read of every block against its EP2 source (both ranks concurrently).
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit verify --pair $B/colsplit2-ea69a7b --rank 0 &
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit verify --pair $B/colsplit2-ea69a7b --rank 1 &
wait
# 3. Head: the ordered-pair release (the EP2 pair config's hosts, comparison and common inputs; the
#    colsplit2 packages and layout).
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit pair-config \
  --base-config $B/task7d4-actual-release-inputs-pairjoin/pair-config.json --pair $B/colsplit2-ea69a7b \
  --output $B/colsplit2-ea69a7b-inputs/pair-config.json
PYTHONDONTWRITEBYTECODE=1 python3 -m runtime.experiments.deepseek_v41.nvfp4.build \
  --config $B/colsplit2-ea69a7b-inputs/pair-config.json --output $B/colsplit2-ea69a7b-ordered-pair
# 4. Head: the Worker finalization input and the operator generation draft.
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit finalize-config \
  --release $B/colsplit2-ea69a7b-ordered-pair/release.json --pair $B/colsplit2-ea69a7b \
  --transfer-stage $B/colsplit2-ea69a7b-transfer/rank1 --worker-stage $B/colsplit2-ea69a7b-worker/rank1 \
  --worker-mem-total-bytes 130663165952 --resident-states 4 --active-limit 4 \
  --output $B/colsplit2-ea69a7b-inputs/finalize-rank1.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit draft \
  --base-draft $B/task7d4-actual-release-inputs-pairjoin/generation-draft-unresolved.json \
  --pair $B/colsplit2-ea69a7b --worker-stage $B/colsplit2-ea69a7b-worker/rank1 \
  --worker-mem-total-bytes 130663165952 --output $B/colsplit2-ea69a7b-inputs/generation-draft-unresolved.json
# 5. Head -> Worker: the portable rank-1 stage (160 GB) and the finalization input.
K="-o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$B/first-model-smoke-known-hosts"
ssh $K mirage@198.51.100.21 mkdir -p $B/colsplit2-ea69a7b-transfer $B/colsplit2-ea69a7b-inputs
scp $K -r $B/colsplit2-ea69a7b/rank1 mirage@198.51.100.21:$B/colsplit2-ea69a7b-transfer/   # or rsync -a -e "ssh $K"
scp $K $B/colsplit2-ea69a7b-inputs/finalize-rank1.json mirage@198.51.100.21:$B/colsplit2-ea69a7b-inputs/
# 6. Worker (the source tree S is present there too): copy into the final stage, bind and profile locally.
python3 -m runtime.experiments.deepseek_v41.nvfp4.colsplit finalize \
  --config $B/colsplit2-ea69a7b-inputs/finalize-rank1.json
rm -rf $B/colsplit2-ea69a7b-transfer   # after finalize succeeded
```

Then make an operator copy for the colsplit2 generation. Its `start()` loads two fixed inputs; replace them
with `colsplit2-ea69a7b-inputs/generation-draft-unresolved.json` and
`colsplit2-ea69a7b-ordered-pair/release.json`. Rank 0 runs the Head stage `$B/colsplit2-ea69a7b/rank0` in
place. Rank 1 runs the finalized `$B/colsplit2-ea69a7b-worker/rank1`. Both drafts reuse their stage path, and
host preparation runs `deploy._rank_acceptance` on each host. The draft target names the colsplit2 kernel,
layout `474ecaef…` and 9,957,376-byte blocks. `build.derive_target` admits exactly that allow-list
(`build.COLSPLIT_TARGET`).

Disk and time (estimates from sizes and single-core SHA-256 rates; not measured on the Sparks):

| Step | Host | Disk | Time |
| --- | --- | --- | --- |
| 1 derive-pair | Head | +522 GB (rank 0 362 GB: experts 153, Engram 203, resident 6.5; rank 1 160 GB) | 25–35 min |
| 2 verify | Head | none | 10–15 min per rank, concurrent |
| 3 release | Head | small | about 10 min (hashes both package trees) |
| 5 transfer | Head→Worker | +160 GB Worker | 3–5 min at 0.5–1 GB/s over ssh |
| 6 finalize | Worker | +160 GB (transfer copy removed afterwards) | 6–10 min |

Steps 1–5 need no GPU. Step 1 reads about 0.5 TB and writes about 0.5 TB with O_DIRECT, and binding reads the
outputs through the page cache (clean pages). Step 6 copies through the page cache like any destination
finalization, so run it with the Worker's service stopped.

Production since 2026-10-12: colsplit2 (TP2 routed-expert column split).
- Current promoted source: tag `v41-prod-20261012-prefill-gate`. Read the exact operator from
  `$B/supervisor/config.json` and its `latest-<tag>-rank{0,1}/diagnostic-build.json` receipts for source/ELF pins.
- Operator `llc2-<source-tag>-operator.py`, stages `colsplit2-ea69a7b/rank0` (Head) and
  `colsplit2-ea69a7b-worker/rank1` (Worker), release `colsplit2-ea69a7b-ordered-pair`.
- Rollback: pause the supervisor, stop the generation, `llc2-76c5cbd13bf2-operator.py start` (EP2 stages untouched),
  and point `supervisor/config.json` back at it.
- Before any start that follows large copies or builds, run `bash /data/mirage/dropcache.sh` on both hosts.
- The deployed colsplit2 stages' activation, memory-budget and profile documents were re-derived in place with the
  8 GiB host reserve. Their `publication.json` / `destination-completion.json` receipts predate those documents.
- Production runbook and the exact host tools (build, gates, token A/B, operator generation, benchmarks, cleanup,
  rollback): `runtime/experiments/deepseek_v41/nvfp4/ops/README.md`. The initial colsplit deployment is tagged
  `v41-prod-20261012-colsplit2` (`7f43478`).
