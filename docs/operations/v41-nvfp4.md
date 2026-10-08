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
