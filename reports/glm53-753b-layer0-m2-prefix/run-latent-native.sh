#!/bin/sh
# Main-only, one bounded actual-Plugin case. Original references stay readonly.
set -eu
MIRAGE_BMM_BUILD=${1:?existing /tmp/mirage-latent-m2-native.* build}
MIRAGE_BMM_TOKENS=${2:?1 or 2}
MIRAGE_BMM_MODE=${3:?release or sanitized or memcheck}
MIRAGE_BMM_CAPACITY=${4:-$MIRAGE_BMM_TOKENS}
case "$MIRAGE_BMM_BUILD" in /tmp/mirage-latent-m2-native.*) ;; *) exit 2 ;; esac
case "$MIRAGE_BMM_TOKENS" in 1|2) ;; *) exit 2 ;; esac
case "$MIRAGE_BMM_CAPACITY" in 1|2) ;; *) exit 2 ;; esac
test "$MIRAGE_BMM_CAPACITY" -ge "$MIRAGE_BMM_TOKENS"
case "$MIRAGE_BMM_MODE" in release|sanitized|memcheck) ;; *) exit 2 ;; esac
test -d "$MIRAGE_BMM_BUILD"
MIRAGE_BMM_LABEL=m$MIRAGE_BMM_TOKENS-$MIRAGE_BMM_MODE
if test "$MIRAGE_BMM_CAPACITY" != "$MIRAGE_BMM_TOKENS"; then
  MIRAGE_BMM_LABEL=m$MIRAGE_BMM_TOKENS-c$MIRAGE_BMM_CAPACITY-$MIRAGE_BMM_MODE
fi
test ! -e "$MIRAGE_BMM_BUILD/$MIRAGE_BMM_LABEL.log"
docker run --rm --pull=never --network none --gpus all --memory 96g --memory-swap 96g \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$MIRAGE_BMM_BUILD,dst=/build" \
  --mount type=bind,src=/tmp/mirage-latent-m2-measure.0cFijP,dst=/measure-m2,readonly \
  --mount type=bind,src=/tmp/mirage-layer0-reference.63xssP/latent-bmm-measurement,dst=/measure-m1,readonly \
  --mount type=bind,src=/tmp/mirage-prefix-closure.1RqYrt/prefix0-build/model,dst=/package,readonly \
  --mount type=bind,src=/usr/local/cuda-13.0/compute-sanitizer,dst=/opt/compute-sanitizer,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    tokens=$1 mode=$2 label=$3 capacity=$4
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/source/src
    export PATH=/opt/compute-sanitizer:$PATH
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
    export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
    export CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1
    variant=release
    if test "$mode" = sanitized; then variant=sanitized; fi
    if test "$tokens" = 2; then
      verifier=verify_m2_probe.py
      set -- --reference-a /measure-m2/a --reference-b /measure-m2/b
    else
      verifier=verify_native_probe.py
      set -- --measurement /measure-m1 --capacity "$capacity"
    fi
    if test "$mode" = memcheck; then set -- "$@" --memcheck; fi
    ldd /build/$variant/mirage_glm_moe_dsa_latent_bmm_native_probe
    exec python3 /source/runtime/backends/glm_moe_dsa_resident/latent_bmm/tools/$verifier \
      --package-root /package --probe /build/$variant/mirage_glm_moe_dsa_latent_bmm_native_probe \
      --output /build/$label "$@"
  ' gate "$MIRAGE_BMM_TOKENS" "$MIRAGE_BMM_MODE" "$MIRAGE_BMM_LABEL" "$MIRAGE_BMM_CAPACITY" \
  > "$MIRAGE_BMM_BUILD/$MIRAGE_BMM_LABEL.log" 2>&1
