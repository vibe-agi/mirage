#!/bin/sh
# Standalone build only; never writes the old accepted binaries or Packages.
set -eu
MIRAGE_QB_BUILD=${1:?fresh existing /tmp/mirage-qb-m2-native.* directory}
case "$MIRAGE_QB_BUILD" in /tmp/mirage-qb-m2-native.*) ;; *) exit 2 ;; esac
test -d "$MIRAGE_QB_BUILD"
docker run --rm --pull=never --network none \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$MIRAGE_QB_BUILD,dst=/build" \
  --mount type=bind,src=/tmp/mirage-routed-package.9A9F8n/build-tools,dst=/build-tools,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    export PYTHONDONTWRITEBYTECODE=1
    export PATH=/build-tools/cmake/data/bin:$PATH
    for variant in release-a release-b sanitized; do
      test ! -e /build/$variant
      if test "$variant" = sanitized; then
        set -- -DCMAKE_BUILD_TYPE=Debug \
          "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
          "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined"
      else
        set -- -DCMAKE_BUILD_TYPE=Release
      fi
      cmake -S /source/runtime/backends/glm_moe_dsa_resident/q_b -B /build/$variant \
        -DMIRAGE_GLM_MOE_DSA_Q_B_ENABLE_CUDA=ON \
        -DMIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR=/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include "$@"
      cmake --build /build/$variant -j 6
      ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        ctest --test-dir /build/$variant --no-tests=error --output-on-failure
    done
    for module in gemm quant gemm_m2 quant_m2; do
      cmp /build/release-a/q_b_$module.cubin /build/release-b/q_b_$module.cubin
      cmp /build/release-a/q_b_$module.cubin /build/sanitized/q_b_$module.cubin
      sha256sum /build/release-a/q_b_$module.cubin
    done
  ' > "$MIRAGE_QB_BUILD/build.log" 2>&1
