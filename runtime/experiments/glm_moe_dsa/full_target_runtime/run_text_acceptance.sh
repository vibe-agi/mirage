#!/usr/bin/env bash
# Main-only bounded integration: the existing prefix0..3 Package is deliberately
# NOT a complete-model numerical Oracle. Run after build_native.sh MODE text.
# Mount /candidate, /support, /text-lib, /text-assets, /text-reference.json,
# /package, /ab, /w13 read-only; /work is the frozen build + new test outputs.
# Override the image entrypoint with /bin/bash; no vLLM service is involved.
set -eu
test "$#" -eq 1
mode=$1
case "$mode" in release|sanitized) ;; *) exit 2 ;; esac
export PATH=/support/build-tools/cmake/data/bin:$PATH
export CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1 CUDA_FORCE_PTX_JIT=0 LC_ALL=C
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
root="/work/$mode"
binary="$root/experiments/glm_moe_dsa/full_target_runtime/mirage_glm_moe_dsa_full_target_native"
test -x "$binary"
test ! -e "/work/$mode-text-tests.xml"
test ! -e "/work/$mode-text-generation.json"
library=/text-lib/libmirage_text_frontend.a
expected_library=304a1d3a29b8fde22ef1a16b97610c832ac20aba3161348aaf3a167b9b459030
test "$(sha256sum "$library" | cut -d ' ' -f 1)" = "$expected_library"
ctest --test-dir "$root" --no-tests=error --output-on-failure \
  --output-junit "/work/$mode-text-tests.xml"

# Independently exercise both official add-special/decode modes through the
# real Linux C ABI, in addition to the CLI's raw-completion bridge tests.
flags=(-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror)
# The shared hash uses the same explicitly selected native SDK at compile/link.
test -n "${OPENSSL_ROOT_DIR:-}"
test -f "$OPENSSL_ROOT_DIR/include/openssl/sha.h"
test -f "$OPENSSL_ROOT_DIR/lib/libcrypto.a"
if [ "$mode" = sanitized ]; then
  flags+=(-fsanitize=address,undefined -fno-omit-frame-pointer)
fi
g++ "${flags[@]}" \
  -I/candidate/runtime/modules/text_frontend/include \
  -I/candidate/runtime/src -I/support/nlohmann-json/include -I"$OPENSSL_ROOT_DIR/include" \
  /candidate/runtime/modules/text_frontend/tests/native_text_test.cpp \
  /candidate/runtime/src/sha256.cpp "$library" "$OPENSSL_ROOT_DIR/lib/libcrypto.a" \
  -lc -lm -lrt -lpthread -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc \
  -o "/work/$mode-native-text-oracle"
timeout --signal=TERM --kill-after=10s 60s "/work/$mode-native-text-oracle" \
  /text-assets 8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64 \
  /text-reference.json 7332daf830a7e83f5df01b27a7fbb74a7733196c5f863736d45a83dfacbdf2ab \
  > "/work/$mode-native-text-oracle.log" 2>&1
timeout --signal=TERM --kill-after=20s 600s "$binary" \
  /package/activation.json /ab/routed-stage-release \
  /w13/w13-stage-release-authenticated/child /ab/w2-stage-release/child \
  --prompt-text 'Hello, world!' --text-assets /text-assets \
  --text-metadata-sha256 8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64 \
  --max-new-tokens 3 --reset-replays 1 \
  > "/work/$mode-text-generation.json" 2> "/work/$mode-text-generation.stderr"
# The library was independently frozen/read-only before configure and remains
# immutable through link and execution. Keep identities for Main's raw audit.
test "$(sha256sum "$library" | cut -d ' ' -f 1)" = "$expected_library"
sha256sum "$library" "$binary" "/work/$mode-native-text-oracle" \
  "/work/$mode-text-tests.xml" "/work/$mode-text-generation.json"
ldd "$binary"
