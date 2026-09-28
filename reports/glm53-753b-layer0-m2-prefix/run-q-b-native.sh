#!/bin/sh
# Main-only bounded GPU gate. Existing Packages and references are readonly.
set -eu
MIRAGE_QB_BUILD=${1:?existing native build directory}
MIRAGE_QB_TOKENS=${2:?1 or 2}
MIRAGE_QB_ROLE=${3:?q_b or indexer_q_b}
MIRAGE_QB_MODE=${4:?release or sanitized or memcheck}
case "$MIRAGE_QB_BUILD" in /tmp/mirage-qb-m2-native.*) ;; *) exit 2 ;; esac
case "$MIRAGE_QB_TOKENS" in 1|2) ;; *) exit 2 ;; esac
case "$MIRAGE_QB_ROLE" in q_b|indexer_q_b) ;; *) exit 2 ;; esac
case "$MIRAGE_QB_MODE" in release|sanitized|memcheck) ;; *) exit 2 ;; esac
test -d "$MIRAGE_QB_BUILD"
MIRAGE_QB_CASE=m$MIRAGE_QB_TOKENS-$MIRAGE_QB_ROLE-$MIRAGE_QB_MODE
test ! -e "$MIRAGE_QB_BUILD/$MIRAGE_QB_CASE.log"
docker run --rm --pull=never --network none --gpus all \
  --memory 96g --memory-swap 96g \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$MIRAGE_QB_BUILD,dst=/build" \
  --mount type=bind,src=/tmp/mirage-qb-indexer-m2-measure.ymrtVt,dst=/measure-m2,readonly \
  --mount type=bind,src=/tmp/mirage-layer0-reference.63xssP,dst=/measure-m1,readonly \
  --mount type=bind,src=/tmp/mirage-prefix-closure.1RqYrt/prefix0-build/model,dst=/package,readonly \
  --mount type=bind,src=/usr/local/cuda-13.0/compute-sanitizer,dst=/opt/compute-sanitizer,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    tokens=$1 role=$2 mode=$3 label=$4
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/source/src
    export PATH=/opt/compute-sanitizer:$PATH
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
    export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
    variant=release-a
    if test "$mode" = sanitized; then variant=sanitized; fi
    if test "$tokens" = 2; then
      measurement=/measure-m2/$role-a
    elif test "$role" = q_b; then
      measurement=/measure-m1/q-b-measurement-phased
    else
      measurement=/measure-m1/indexer-q-b-measurement
    fi
    set -- --tokens "$tokens"
    if test "$role" = indexer_q_b; then set -- "$@" --indexer; fi
    if test "$mode" = memcheck; then set -- "$@" --memcheck; fi
    exec python3 /source/runtime/backends/glm_moe_dsa_resident/q_b/tools/verify_native_probe.py \
      --measurement "$measurement" --package-root /package \
      --probe /build/$variant/mirage_glm_moe_dsa_q_b_native_probe \
      --build-dir /build/$variant --output /build/$label "$@"
  ' gate "$MIRAGE_QB_TOKENS" "$MIRAGE_QB_ROLE" "$MIRAGE_QB_MODE" "$MIRAGE_QB_CASE" \
  > "$MIRAGE_QB_BUILD/$MIRAGE_QB_CASE.log" 2>&1
