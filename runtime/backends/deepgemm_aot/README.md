# DeepGEMM AOT backend — fixed M=1 projection bundles

This directory freezes the two non-accumulating FP8/UE8M0 normal-NT projection
primitives needed by the bounded routed-Expert gate at decode `M=1`:

```text
[1, 6144] FP8 activation @ [4096, 6144] FP8 weight.T -> [1, 4096] BF16  (w13)
[1, 2048] FP8 activation @ [6144, 2048] FP8 weight.T -> [1, 6144] BF16  (w2)
```

Pinned DeepGEMM applies its small-M A/B swap, so the emitted kernels receive
effective `(m,n,k)=(4096,1,6144)` and `(6144,1,2048)`. Both consume the existing
38,043,648-byte Mirage Expert Block directly: `w13` begins at byte 0 and `w2`
at byte 25,362,432, with their packed-I32 UE8M0 scale views at bytes 25,165,824
and 37,945,344. There is no online repack.

The standalone projections are **not** a complete routed Expert. The private
`routed/` backend composes them with AOT quantization, SwiGLU/requantization and
route-order reduction under a separate receipt and numerical gate.

## Architecture identity

The target device has CUDA compute capability 12.1 (`sm_121`, NVIDIA GB10), but
the pinned DeepGEMM generator deliberately compiles its reusable Blackwell
family binary as `compute_120f` / `sm_120f` when NVCC is at least 12.9. The
receipt records both facts separately and rejects any other combination.
The offline publisher also inspects the produced cubin with pinned
`cuobjdump`: it accepts exactly one `sm_120` ELF image and rejects embedded
PTX. This closes the otherwise-hidden Driver-JIT fallback path.

The offline source/data path is pinned to:

- [vLLM `487ecf187d3dfe74d2cf6119a92881dba403c219`](https://github.com/vllm-project/vllm/tree/487ecf187d3dfe74d2cf6119a92881dba403c219), Apache-2.0;
- [DeepGEMM `8b1392b978f5a03c828dd1711090d7fb50958b8a`](https://github.com/deepseek-ai/DeepGEMM/tree/8b1392b978f5a03c828dd1711090d7fb50958b8a), MIT;
- [CUTLASS `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`](https://github.com/NVIDIA/cutlass/tree/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8), BSD-3-Clause.

No upstream source is copied here. The offline publisher copies all three
license files into every generated bundle and records the exact revisions,
loaded DeepGEMM extension hash, vLLM wrapper/quantizer hashes, generated source
hash, cubin hash, sanitized build-log hash, compiler-command hash, NVCC/toolkit/
driver versions, symbol, tile, launch geometry, TMA recipes and 18-argument ABI.

NVCC 13 puts two non-semantic random tags into anonymous local-object names in
the cubin string table, so DeepGEMM's otherwise identical output changes hash.
The publisher validates DeepGEMM's exact printed NVCC argv without executing
it as a shell command. It then requires exactly the pinned set of `STB_LOCAL`
`STT_OBJECT` names, proves every changed byte lies inside an ELF `SHT_STRTAB`,
and replaces only those equal-length tags with tags derived from the generated
source SHA-256. Kernel entry names and executable bytes are untouched. The
canonical cubin is inspected again and must pass the real CUDA numerical gate.
Volatile device addresses, generator cache keys and compile/load timings are
replaced by explicit placeholders in the evidence log; kernel configuration,
warnings, resource use, compiler command and normalization count remain
visible.

## Offline / online boundary

`tools/freeze_w2_m1_bundle.py` is the historical stable entry point for both
`--projection w13` and `--projection w2`; it is the only Python path. In a
fresh cache it:

1. verifies the pinned source revisions and official layer-3/expert-0 Block;
2. freezes deterministic BF16, packed FP8/UE8M0 inputs and upstream BF16 output,
   including the complete four-row-aligned TMA scale footprint (192 bytes for
   `w13`, 64 bytes for `w2`);
3. verifies the installed vLLM wrapper/quantizer bytes against the pinned
   checkout, resolves vLLM's external-or-vendored DeepGEMM module, and invokes
   it once with NVCC (NVRTC is forced off);
4. rejects split-K, any second generated kernel, or any change to the exact
   pinned NVCC option vector;
5. canonicalizes only verified local-object names in ELF string tables, then
   verifies one `sm_120` ELF and no PTX again;
6. atomically publishes source, reproducible cubin, evidence, licenses and
   receipt.

`DriverKernelBundle` is the online path. It verifies all content before CUDA,
loads the re-hashed cubin bytes with `cuModuleLoadData`, resolves the frozen
symbol, and launches through `cuLaunchKernelEx`. Each launch creates only five
stack `CUtensorMap` descriptors plus stack kernel arguments. It performs no
Python/PyTorch/vLLM call, compilation, JIT, file I/O, repack, heap allocation or
CUDA allocation.

The bundle owns a CUDA module in the context current at `activate()`. Its
launches and destruction must run while that same context is current; the
owning `ModelSession` is responsible for this ordering. The conformance
harness destroys the bundle before its stream and primary context.

## DGX three-step gate

The following runs on Head after setting paths to the already-built bounded
Package and clean pinned source checkouts. The DeepGEMM checkout must have its
CUTLASS submodule initialized.

```bash
export MIRAGE_ROOT="$HOME/Code/github/vibe-agi/mirage"
export P4_PACKAGE=/tmp/mirage-review.qOMHVS/p4-layer3-experts0-7
export AOT_OUT=/tmp/mirage-deepgemm-aot-w2-m1
export AOT_PROJECTION=w2
export VLLM_SOURCE=/tmp/vllm-487ecf187
export DEEPGEMM_SOURCE=/tmp/deepgemm-8b1392b97
export PINNED_IMAGE_TAG='ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3'
export PINNED_IMAGE_ID='sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa'
export CMAKE_TOOL_ROOT=/tmp/mirage-m4-probe.MlaMFN/artifacts/cmake-tool
export NLOHMANN_SOURCE=/tmp/mirage-review.qOMHVS/build-root/_deps/nlohmann_json-src
export AOT_BUILD=/tmp/mirage-deepgemm-aot-build
test "$(docker image inspect "$PINNED_IMAGE_TAG" --format '{{.Id}}')" = \
  "$PINNED_IMAGE_ID"
test -x "$CMAKE_TOOL_ROOT/bin/cmake"
test -f "$NLOHMANN_SOURCE/single_include/nlohmann/json.hpp"
mkdir -p "$AOT_BUILD"
```

1. Generate and atomically freeze the AOT bundle and numerical Oracle:

```bash
docker run --rm --gpus all --network host --ipc host \
  --user "$(id -u):$(id -g)" \
  -v "$MIRAGE_ROOT:/mirage:ro" \
  -v "$P4_PACKAGE:/package:ro" \
  -v "$(dirname "$AOT_OUT"):/out" \
  -v "$VLLM_SOURCE:/vllm-src:ro" \
  -v "$DEEPGEMM_SOURCE:/deepgemm-src:ro" \
  --entrypoint python3 "$PINNED_IMAGE_ID" \
  /mirage/runtime/backends/deepgemm_aot/tools/freeze_w2_m1_bundle.py \
  --projection "$AOT_PROJECTION" \
  --package-root /package \
  --output "/out/$(basename "$AOT_OUT")" \
  --vllm-source-root /vllm-src \
  --deepgemm-source-root /deepgemm-src \
  --cuda-home /usr/local/cuda \
  --reference-image-id "$PINNED_IMAGE_ID"
```

2. Build the pure C++ CUDA Driver harness (no CUDA-language/JIT target). The
reference image intentionally does not contain CMake, so mount an offline
CMake tool root and the already-verified nlohmann/json 3.12.0 source instead
of downloading build dependencies inside the container:

```bash
docker run --rm --gpus all --network host \
  --user "$(id -u):$(id -g)" \
  -v "$MIRAGE_ROOT:/mirage:ro" \
  -v "$AOT_BUILD:/build" \
  -v "$CMAKE_TOOL_ROOT:/opt/cmake-tool:ro" \
  -v "$NLOHMANN_SOURCE:/opt/nlohmann-json:ro" \
  -e PYTHONPATH=/opt/cmake-tool \
  --entrypoint bash "$PINNED_IMAGE_ID" -lc \
  'export PATH=/opt/cmake-tool/bin:$PATH
   cmake -S /mirage/runtime/backends/deepgemm_aot \
     -B /build \
     -DCMAKE_BUILD_TYPE=Release \
     -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/opt/nlohmann-json \
     -DMIRAGE_DEEPGEMM_AOT_ENABLE_CUDA_DRIVER=ON && \
   cmake --build /build -j"$(nproc)" && \
   ctest --test-dir /build --output-on-failure'
```

3. Execute against the original Package bytes. Expert 0 is the first Block in
the bounded Package, hence offset 0:

```bash
docker run --rm --gpus all --network host \
  --user "$(id -u):$(id -g)" \
  -v "$AOT_BUILD:/build:ro" \
  -v "$AOT_OUT:/bundle:ro" \
  -v "$P4_PACKAGE:/package:ro" \
  -v /tmp:/results \
  --entrypoint /build/mirage_deepgemm_aot_w2_m1_harness "$PINNED_IMAGE_ID" \
  /bundle /package/experts.pack 0 \
  /results/mirage-w2-m1.bf16.raw /results/mirage-w2-m1.json
```

The harness target retains its historical `w2` name, but derives all input,
scale and output extents from the validated receipt and accepts either fixed
projection. Acceptance is finite output, cosine similarity at least `0.9999`,
maximum absolute BF16 error at most `0.01`, and a machine-readable
`status: pass`.

## Host-only checks

```bash
cmake -S runtime/backends/deepgemm_aot \
  -B /tmp/mirage-deepgemm-aot-host -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-deepgemm-aot-host -j 4
ctest --test-dir /tmp/mirage-deepgemm-aot-host --output-on-failure
python3 -m unittest \
  runtime/backends/deepgemm_aot/tools/test_freeze_w2_m1_bundle.py
```
