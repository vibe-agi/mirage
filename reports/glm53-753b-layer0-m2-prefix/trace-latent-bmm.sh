#!/bin/sh
# Diagnostic only: same native source, explicit online NVTX ranges, no speed claim.
set -eu
MIRAGE_BMM_BUILD=${1:?existing /tmp/mirage-latent-m2-native.* directory}
case "$MIRAGE_BMM_BUILD" in /tmp/mirage-latent-m2-native.*) ;; *) exit 2 ;; esac
test -d "$MIRAGE_BMM_BUILD"
test ! -e "$MIRAGE_BMM_BUILD/trace-build"
test ! -e "$MIRAGE_BMM_BUILD/m2-trace.log"
docker run --rm --pull=never --network none --gpus all --memory 96g --memory-swap 96g \
  --security-opt seccomp=unconfined \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$MIRAGE_BMM_BUILD,dst=/build" \
  --mount type=bind,src=/tmp/mirage-routed-package.9A9F8n/build-tools,dst=/build-tools,readonly \
  --mount type=bind,src=/tmp/mirage-latent-m2-measure.0cFijP,dst=/measure-m2,readonly \
  --mount type=bind,src=/tmp/mirage-prefix-closure.1RqYrt/prefix0-build/model,dst=/package,readonly \
  --mount type=bind,src=/opt/nvidia/nsight-systems/2025.3.2,dst=/nsys,readonly \
  --mount type=bind,src=/usr/local/cuda-13.0/include/nvtx3,dst=/nvtx/nvtx3,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    export PATH=/build-tools/cmake/data/bin:/nsys/target-linux-sbsa-armv8:$PATH
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/source/src
    export CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1
    cmake -S /source/runtime/backends/glm_moe_dsa_resident/latent_bmm -B /build/trace-build \
      -DCMAKE_BUILD_TYPE=Release -DMIRAGE_GLM_MOE_DSA_LATENT_BMM_ENABLE_CUDA=ON \
      "-DCMAKE_CXX_FLAGS=-DMIRAGE_LATENT_BMM_TRACE -I/nvtx"
    cmake --build /build/trace-build -j 6
    ctest --test-dir /build/trace-build --no-tests=error --output-on-failure
    sha256sum /build/trace-build/mirage_glm_moe_dsa_latent_bmm_native_probe
    nsys --version
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --cuda-memory-usage=true --cuda-trace-all-apis=true --force-overwrite=false \
      --output=/build/m2-trace \
      python3 /source/runtime/backends/glm_moe_dsa_resident/latent_bmm/tools/verify_m2_probe.py \
      --reference-a /measure-m2/a --reference-b /measure-m2/b --package-root /package \
      --probe /build/trace-build/mirage_glm_moe_dsa_latent_bmm_native_probe \
      --output /build/m2-trace-result
    nsys export --type=sqlite --force-overwrite=false --output=/build/m2-trace.sqlite \
      /build/m2-trace.nsys-rep
  ' > "$MIRAGE_BMM_BUILD/m2-trace.log" 2>&1
