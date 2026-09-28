#!/bin/sh
set -eu
MIRAGE_BMM_BUILD=${1:?fresh existing native build directory}
MIRAGE_NATIVE_KIND=${2:-latent_bmm}
case "$MIRAGE_NATIVE_KIND:$MIRAGE_BMM_BUILD" in
  latent_bmm:/tmp/mirage-latent-m2-native.*|query_rope:/tmp/mirage-query-rope-m2-native.*|sparse_mla:/tmp/mirage-sparse-mla-m2-native.*|indexer_select:/tmp/mirage-indexer-m2-native.*) ;;
  *) exit 2 ;;
esac
test -d "$MIRAGE_BMM_BUILD"
docker run --rm --pull=never --network none \
  -e MIRAGE_NATIVE_KIND="$MIRAGE_NATIVE_KIND" \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$MIRAGE_BMM_BUILD,dst=/build" \
  --mount type=bind,src=/tmp/mirage-routed-package.9A9F8n/build-tools,dst=/build-tools,readonly \
  --mount type=bind,src=/tmp/mirage-layer0-reference.63xssP,dst=/old,readonly \
  --mount type=bind,src=/tmp/mirage-shared-indexer.JnEuvN,dst=/shared,readonly \
  --mount type=bind,src=/tmp/mirage-flashinfer-sparse-source.QtJBm2/include,dst=/flashinfer-include,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    export PATH=/build-tools/cmake/data/bin:$PATH
    for variant in release sanitized; do
      test ! -e /build/$variant
      if test "$variant" = sanitized; then
        set -- -DCMAKE_BUILD_TYPE=Debug \
          "-DCMAKE_CXX_FLAGS_DEBUG=-O1 -g" \
          "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
          "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined"
      else
        set -- -DCMAKE_BUILD_TYPE=Release
      fi
      if test "$MIRAGE_NATIVE_KIND" = latent_bmm; then
        set -- "$@" -DMIRAGE_GLM_MOE_DSA_LATENT_BMM_ENABLE_CUDA=ON
        probe=mirage_glm_moe_dsa_latent_bmm_native_probe
      elif test "$MIRAGE_NATIVE_KIND" = query_rope; then
        set -- "$@" -DMIRAGE_GLM_MOE_DSA_QUERY_ROPE_ENABLE_CUDA=ON \
          -DMIRAGE_QUERY_ROPE_CAPTURE_DIR=/old/query-rope-measurement-bound \
          -DMIRAGE_SHARED_INDEXER_CAPTURE_DIR=/shared
        probe=mirage_glm_moe_dsa_query_rope_plugin_probe
      elif test "$MIRAGE_NATIVE_KIND" = sparse_mla; then
        set -- "$@" -DMIRAGE_GLM_MOE_DSA_SPARSE_MLA_ENABLE_CUDA=ON \
          -DMIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR=/flashinfer-include
        probe=mirage_glm_moe_dsa_sparse_mla_native_probe
      else
        set -- "$@" -DMIRAGE_GLM_MOE_DSA_INDEXER_SELECT_ENABLE_CUDA=ON \
          -DMIRAGE_INDEXER_SELECT_SCHEDULE_CUBIN=/old/sparse-mla-measurement/deepgemm-cache/cache/kernel.sm120_paged_mqa_logits_metadata.dcd1e7a7524085575e263523b08f28ce/kernel.cubin \
          -DMIRAGE_INDEXER_SELECT_LOGITS_CUBIN=/old/sparse-mla-measurement/deepgemm-cache/cache/kernel.sm120_fp8_paged_mqa_logits.4d5cc3a8cb2a486c11258fbdc2fadefa/kernel.cubin \
          -DMIRAGE_INDEXER_SELECT_TOPK_CUBIN=/old/topk-original-sm120/_C_stable_libtorch.abi3.147.sm_120.cubin
        probe=mirage_glm_moe_dsa_indexer_select_native_probe
      fi
      cmake -S /source/runtime/backends/glm_moe_dsa_resident/$MIRAGE_NATIVE_KIND -B /build/$variant "$@"
      cmake --build /build/$variant -j 6
      ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        ctest --test-dir /build/$variant --no-tests=error --output-on-failure
      sha256sum /build/$variant/$probe
      ldd /build/$variant/$probe
    done
    sha256sum /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublasLt.so.13
  ' > "$MIRAGE_BMM_BUILD/build.log" 2>&1
