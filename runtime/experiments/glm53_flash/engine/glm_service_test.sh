#!/bin/bash
# glm_service.sh's environment handling, offline (memory M1's review fixes, docs/plans/glm-memory.md section 11.5). No
# host is contacted: `create` runs under `env -i` with a PATH whose ssh and scp are a shim that records every call and
# answers create's preflight (the image, the key, the front kind); the test refuses to run unless the shim is the ssh
# that PATH finds. Checks:
#   1. TEST_ENV="HASH_SERVE=1 IDX_RING_TRIP=prefill:2" (and =idle, idle:3) on a test prefix reaches every rank's docker
#      create as -e MIRAGE_GLM53_HASH_SERVE=... -e MIRAGE_GLM53_IDX_RING_TRIP=..., with IDX_RING=1 beside it;
#   2. TEST_ENV is refused, with no ssh call at all, for glm-srv, glm4-srv and glm-lc and with PFX unset (fp8, nvfp4);
#   3. any other name (IDX_RING_FAULT, IDX_RING, a bare word), an empty or unsafe value, and an IDX_RING value of more
#      than one word are refused with no ssh call;
#   4. TEST_ENV unset: no create carries HASH_SERVE or IDX_RING_TRIP; with BASE (an earlier glm_service.sh) given, the
#      recorded calls equal BASE's byte for byte, IDX_RING unset and (when BASE has the IDX_RING loop) IDX_RING=1.
#   glm_service_test.sh [BASE]      (GLM_SERVICE_SH=FILE tests another copy of the script; files go to a new directory
#                                    under $TMPDIR, kept)
# Exit 0 and "glm_service_test: PASS" when every check holds; 1 otherwise; 2 when it cannot run safely.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SVC=${GLM_SERVICE_SH:-$HERE/glm_service.sh}
BASE=${1:-}
W=$(mktemp -d "${TMPDIR:-/tmp}/glm_service_test.XXXXXX") || exit 2
mkdir -p "$W/shim"
cat > "$W/shim/ssh" <<'EOF'
#!/bin/bash
# the test's ssh / scp: one line per call (the words joined by \x1f), and the front kind create asks rank 0 for
printf '%s\x1f' "$@" >> "$SHIM_LOG"
printf '\n' >> "$SHIM_LOG"
case "${!#}" in *"from glm_parsers import"*) echo vendored;; esac
exit 0
EOF
cp "$W/shim/ssh" "$W/shim/scp"
chmod +x "$W/shim/ssh" "$W/shim/scp"
P="$W/shim:/usr/bin:/bin"
for t in ssh scp; do
  found=$(env -i PATH="$P" bash -c "type -P $t")
  [ "$found" = "$W/shim/$t" ] || { echo "glm_service_test: PATH finds $t at '$found', not the shim: not run"; exit 2; }
done
echo "files: $W"
n=0 bad=0
check() {  # OK DESCRIPTION
  n=$((n + 1))
  if [ "$1" = 1 ]; then echo "ok   $2"; else echo "BAD  $2"; bad=$((bad + 1)); fi
}
run() {  # LABEL SCRIPT FMT [NAME=VALUE ...]: SCRIPT create FMT, a clean environment plus the given variables
  local label=$1 script=$2 fmt=$3
  shift 3
  : > "$W/$label.calls"
  env -i PATH="$P" HOME="$W" TMPDIR="$W" SHIM_LOG="$W/$label.calls" "$@" bash "$script" create "$fmt" > "$W/$label.out" 2>&1
  echo $? > "$W/$label.rc"
}
rc() { cat "$W/$1.rc"; }
calls() { \grep -a -c . "$W/$1.calls"; }
creates() { tr '\037' ' ' < "$W/$1.calls" | \grep -a 'docker create --name'; }
creates_with() {  # LABEL WORDS: how many docker create calls hold WORDS
  creates "$1" | \grep -a -c -F -e "$2"
}

# 1. TEST_ENV on a test prefix
run t1 "$SVC" fp8 PFX=glmx IDX_RING=1 "TEST_ENV=HASH_SERVE=1 IDX_RING_TRIP=prefill:2"
check "$([ "$(rc t1)" = 0 ] && [ "$(creates t1 | wc -l)" -eq 4 ] &&
         [ "$(creates_with t1 ' -e MIRAGE_GLM53_IDX_RING=1 -e MIRAGE_GLM53_HASH_SERVE=1 -e MIRAGE_GLM53_IDX_RING_TRIP=prefill:2 ')" = 4 ] &&
         echo 1)" "PFX=glmx IDX_RING=1 TEST_ENV='HASH_SERVE=1 IDX_RING_TRIP=prefill:2': all 4 creates carry the three -e words"
run t1b "$SVC" fp8 PFX=glmx IDX_RING=1 "TEST_ENV=HASH_SERVE=idle IDX_RING_TRIP=idle:3"
check "$([ "$(rc t1b)" = 0 ] &&
         [ "$(creates_with t1b ' -e MIRAGE_GLM53_HASH_SERVE=idle -e MIRAGE_GLM53_IDX_RING_TRIP=idle:3 ')" = 4 ] && echo 1)" \
      "PFX=glmx TEST_ENV='HASH_SERVE=idle IDX_RING_TRIP=idle:3': all 4 creates"
run t1c "$SVC" nvfp4 PFX=glm4x IDX_RING=1 "TEST_ENV=IDX_RING_TRIP=7"
check "$([ "$(rc t1c)" = 0 ] && [ "$(creates_with t1c ' -e MIRAGE_GLM53_IDX_RING_TRIP=7 ')" = 4 ] &&
         [ "$(creates_with t1c 'HASH_SERVE')" = 0 ] && echo 1)" "PFX=glm4x (nvfp4) TEST_ENV=IDX_RING_TRIP=7: all 4 creates"

# 2. refused for the production prefixes, before any ssh
k=0
for args in "fp8 PFX=glm-srv" "nvfp4 PFX=glm4-srv" "fp8 PFX=glm-lc" "fp8" "nvfp4"; do
  k=$((k + 1))
  # shellcheck disable=SC2086
  run "p$k" "$SVC" $args "TEST_ENV=HASH_SERVE=1"
  check "$([ "$(rc p$k)" != 0 ] && [ "$(calls p$k)" = 0 ] && \grep -a -q 'production prefix' "$W/p$k.out" && echo 1)" \
        "TEST_ENV=HASH_SERVE=1 with create $args: refused, no ssh call"
done

# 3. other names, bad values, a multi-word IDX_RING: refused, before any ssh
k=0
for te in "IDX_RING_FAULT=nocarry" "IDX_RING=1" "HASH_SERVE=1 -e" "HASH_SERVE=" "HASH_SERVE=1;id" "IDX_RING_TRIP=1/2" \
          "HASH_SERVE=\$(id)" "MIRAGE_GLM53_HASH_SERVE=1" "SERVE_LOG=1"; do
  k=$((k + 1))
  run "n$k" "$SVC" fp8 PFX=glmx "TEST_ENV=$te"
  check "$([ "$(rc n$k)" != 0 ] && [ "$(calls n$k)" = 0 ] && echo 1)" "PFX=glmx TEST_ENV='$te': refused, no ssh call"
done
run i1 "$SVC" fp8 PFX=glmx "IDX_RING=1 -e MIRAGE_GLM53_HASH_SERVE=1"
check "$([ "$(rc i1)" != 0 ] && [ "$(calls i1)" = 0 ] && echo 1)" \
      "IDX_RING='1 -e MIRAGE_GLM53_HASH_SERVE=1' (the word-splitting route): refused, no ssh call"

# 3b. SNAP_POLICY / SNAP_STRIDE (opt-in tiered snapshot pool)
run s1 "$SVC" fp8 SNAP_POLICY=tiered SNAP_STRIDE=32768
check "$([ "$(rc s1)" = 0 ] && [ "$(creates s1 | wc -l)" -eq 4 ] &&
         [ "$(creates_with s1 ' -e MIRAGE_GLM53_SNAP_POLICY=tiered -e MIRAGE_GLM53_SNAP_STRIDE=32768 ')" = 4 ] && echo 1)" \
      "SNAP_POLICY=tiered SNAP_STRIDE=32768 (production glm-srv): all 4 creates carry both -e words"
run s2 "$SVC" fp8 "SNAP_POLICY=tiered -e MIRAGE_GLM53_HASH_SERVE=1"
check "$([ "$(rc s2)" != 0 ] && [ "$(calls s2)" = 0 ] && echo 1)" \
      "SNAP_POLICY='tiered -e ...' (unsafe word): refused, no ssh call"
run s3 "$SVC" fp8 "SNAP_STRIDE=32768;id"
check "$([ "$(rc s3)" != 0 ] && [ "$(calls s3)" = 0 ] && echo 1)" \
      "SNAP_STRIDE='32768;id' (unsafe word): refused, no ssh call"

# 4. TEST_ENV unset
run u0 "$SVC" fp8
run u1 "$SVC" fp8 IDX_RING=1
check "$([ "$(rc u0)" = 0 ] && [ "$(rc u1)" = 0 ] && [ "$(creates u0 | wc -l)" -eq 4 ] &&
         [ "$(creates_with u0 IDX_RING)" = 0 ] && [ "$(creates_with u1 ' -e MIRAGE_GLM53_IDX_RING=1 ')" = 4 ] &&
         [ "$( (creates u0; creates u1) | \grep -a -c -e HASH_SERVE -e IDX_RING_TRIP -e SNAP_POLICY -e SNAP_STRIDE)" = 0 ] && echo 1)" \
      "TEST_ENV unset (production glm-srv): 4 creates, IDX_RING=1 only when set, never HASH_SERVE, IDX_RING_TRIP, SNAP_POLICY or SNAP_STRIDE"
if [ -n "$BASE" ]; then
  run b0 "$BASE" fp8
  check "$([ "$(rc b0)" = 0 ] && cmp -s "$W/u0.calls" "$W/b0.calls" && echo 1)" \
        "IDX_RING unset: every recorded call == BASE's ($(calls u0) calls)"
  run b4 "$BASE" nvfp4 PFX=glm4x
  run u4 "$SVC" nvfp4 PFX=glm4x
  check "$([ "$(rc b4)" = 0 ] && cmp -s "$W/u4.calls" "$W/b4.calls" && echo 1)" \
        "nvfp4 PFX=glm4x, IDX_RING unset: every recorded call == BASE's"
  if \grep -a -q '^for v in IDX_RING; do' "$BASE"; then
    run b1 "$BASE" fp8 IDX_RING=1
    check "$([ "$(rc b1)" = 0 ] && cmp -s "$W/u1.calls" "$W/b1.calls" && echo 1)" \
          "IDX_RING=1: every recorded call == BASE's"
  fi
fi
echo "glm_service_test: $([ $bad = 0 ] && echo PASS || echo FAIL) ($n checks, $bad wrong)"
[ $bad = 0 ]
