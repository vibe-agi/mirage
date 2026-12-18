#!/bin/bash
# The native GLM service (RED-SNOW 5.3 Flash on glm_engine) as four containers the monitor switches like the sglang
# stack's (docker start / stop): glm-srv-r{rank} (prefix configurable), image = the Mirage GLM image (Dockerfile,
# image_build.sh: Python + the front's packages, verbs; the engine binary runs there with the ring NCCL; no sglang).
# Override SSH_USER, HOSTS="node-0 node-1 node-2 node-3", W, MODEL, KEY, NCCL_LIB as needed.
# before roadmap #6 (the rollback; the old image runs either front, the new image only the front with glm_parsers.py).
# New releases pair the derivative weights with the neutral upstream chat protocol. GLM_TEMPLATE_FILE supplies
# the pinned file offline. GLM_CHECKPOINT_TEMPLATE=1 restores the checkpoint template for an older release.
# A plain `create` uses SAMPLING_DEFAULTS=model,
# MEDIA=1, PREFILL_CHUNK=1, SAMPLING=1, SLOTS=2). A rollback to an OLDER build passes that build's values explicitly:
# SAMPLING_DEFAULTS= (empty: no flag) for a front before 275c418f, MEDIA=0 for an engine before vision P2 (725326e0),
# PREFILL_CHUNK=0 for nvfp4 on an engine before 2b (f649a6e0), IMAGE / KEY as above for a front before roadmap #6,
# SLOTS=1 for an engine before roadmap #3's serving deploy.
# Rank 0 also runs glm_front.py: the OpenAI-compatible API on port 18971 (/healthz, /metrics as sglang's), the engine's
# cursor protocol on 127.0.0.1:18999.
#   glm_service.sh release             copy the current build (src/bin/glm_engine, glm_front.py + glm_media.py +
#                                       glm_parsers.py) into release/ on every host: what the containers run (a later
#                                       build changes nothing)
#   glm_service.sh create [fp8|nvfp4]   (re)create the containers, not started (prefix glm-srv / glm4-srv)
#   glm_service.sh start|stop|status [fp8|nvfp4]
set -euo pipefail
OP=${1:?create|start|stop|status}; FMT=${2:-fp8}
SSH_USER=${SSH_USER:-${USER:-mirage}}
if [ -n "${HOSTS:-}" ]; then
  read -r -a HOSTS <<< "$HOSTS"
else
  HOSTS=(node-0 node-1 node-2 node-3)
fi
# PFX: the container prefix (production: glm-srv / glm4-srv; a test stack its own, e.g. the concurrency window's glm-cc)
PFX=${PFX:-$([ "$FMT" = nvfp4 ] && echo glm4-srv || echo glm-srv)}
IMAGE=${IMAGE:-mirage-glm:py3.12.16-d9817cff8a52}  # image_build.sh tag
W=${W:-/home/$SSH_USER/glm-native}
REL=${REL:-$W/release}
NCCL_LIB=${NCCL_LIB:-/home/$SSH_USER/tp4-ring/bin/lib}
MODEL=${MODEL:-/home/$SSH_USER/models/GLM-5.3-Flash}
KEY=${KEY:-$W/api-key}  # API key file on rank 0 (mode 600)
B=${VERIFY:-8}
CTX=${CTX:-131072}
# FRONT_PORT: the OpenAI API port (production 18971; a test stack another, so no outside client reaches it)
FRONT_PORT=${FRONT_PORT:-18971}
# the drafter-confidence cutoff (plan log): FP8 steps cost more, so a higher cutoff pays off (window 13: FP8 short 61
# tok/s at 0.35 vs 57 at 0.2); NVFP4 best near 0.25 (window 14). Output is bit-exact to plain greedy at any cutoff.
TAU=${TAU:-$([ "$FMT" = nvfp4 ] && echo 0.25 || echo 0.35)}; CONF=${CONF:-0}
# PREFILL_CHUNK=1 (the default for both formats): kOpPrefill's MoE through the grouped GEMM (bitwise-equal output;
# fp8 deployed and idle-tested 2026-11-17, nvfp4 = roadmap 2b, deployed and idle-tested after its GPU gates);
# PREFILL_CHUNK=0 turns it off. An engine build before 2b refuses PREFILL_CHUNK=1 with nvfp4 at start-up.
PCHUNK=${PREFILL_CHUNK:-1}  # both formats (nvfp4: roadmap 2b, deployed and validated); PREFILL_CHUNK=0 turns it off
# Sampling (roadmap #2): SAMPLING=0 is the engine's kill switch (MIRAGE_GLM53_SAMPLING=0: no sampled graphs, the
# protocol advertises no sampling, the front decodes every request greedily); SAMPLE_CHECK=1 adds the lockstep digest
# check after every sampled decision (diagnostics). SAMPLING_DEFAULTS=greedy|model sets the front's
# --sampling-defaults (default model, production since 275c418f: an omitted temperature takes
# generation_config.json's, as the sglang service did; SAMPLING_DEFAULTS= (empty) passes no flag: a front before
# 275c418f has none, and the front's own default is greedy); STRICT_SAMPLING=1 rejects min_p / penalties. Every rank gets the same engine settings
# (the engine checks it).
# DRAFT_FP4=1 (default): the drafter's matrices in W4A16 (only the acceptance rate depends on them; plan log, window 12)
# MEDIA=1 (roadmap #4 phase 2; default 1, production since vision P2 725326e0; MEDIA=0 for an engine before it, e.g. a
# rollback): image input through rank 0's native vision tower: every rank gets
# MIRAGE_GLM53_MEDIA=1 (the engine advertises rgb8; rank 0 loads the 347 tower tensors from the mounted checkpoint,
# /model); the front sends each image's canvas (no --media-oracle-dir: that is the test-only embed_bf16 path). An
# engine build without the tower ignores the variable (text-only, as before).
SDEF=${SAMPLING_DEFAULTS-model}  # unset: model; set but empty: no --sampling-defaults flag (a front before 275c418f)
MEDIA=${MEDIA:-1}
# SLOTS (roadmap #3 phases 1 + 1b; default 2, production from its serving deploy): the engine's sequence slots
# (--slots) and, from 2 on, the 2-way joint verify of slots 0 and 1 (--joint 2: it needs the drafter and --verify 8).
# The front's EngineDriver runs min(the advertised slots, its --max-running 8) requests at once and queues up to 16
# more (beyond them: 429, Retry-After 5). SLOTS=1 passes neither flag: the single-slot engine, as before.
SLOTS=${SLOTS:-2}
SOPT=""
if [ "$SLOTS" != 1 ]; then SOPT="--slots $SLOTS --joint 2"; fi
# Fast prefill phase 1 (engine glm/prefill; unset = no flag at all, so production's container environment is
# unchanged): IDX_EXACT_PREFILL=1 / IDX_EXACT_DECODE=1 (the exact-order indexer for prefill / verify forwards),
# PREFILL_REM=chunk (a grouped command's < 16 remainder in the chunk), PREFILL_TAIL=last (logits for a grouped
# command's last sub-span only), CMD_TOKENS=1024|2048|4096|8192 (the command size); phase 2a: MHC_CHUNK=1 (both mHC
# pre-blocks of a grouped command once over the whole chunk). Phase 2b: GEMM_CHUNK=1 (the projections once over the chunk;
# needs MHC_CHUNK=1). Phase 2c: GATHER_BULK=1 (the chunk's TP gathers per 1,024-row
# group through the bulk ring; needs GEMM_CHUNK=1). Phase 2d: MOE_QSHARE=1 (the FP8 grouped MoE's gate / up
# quantizes each group once per CTA). Phase 2e: MLA_CHUNK=1 (the sparse MLA's projections per
# 512-row group; needs GEMM_CHUNK=1). Every rank gets the same values (the engine checks them
# at start-up). An engine before phase 1 / 2a ignores them.
# Idle-aware waiting (coolidle, docs/plans/glm-coolidle.md section 5; engine glm/coolidle; unset = no flag, as above):
# IDLE_PARK=1 (phase A: once the service is idle the proxies park and the follower main thread blocks; serving only)
# with its tunables IDLE_GRACE_MS, IDLE_NAP_US, IDLE_PARK_MS, IDLE_LINGER_US, IDLE_FOLLOW_WAIT, IDLE_RESERVE_CPUS; and
# the follow-ups' IDLE_BULK_DECODE (B), LONG_WAIT, LONG_WAIT_SPIN_US, LONG_WAIT_MIN_TOKENS (C), which an engine without
# them (phase A's included) ignores. Timing-only and rank-local: the start-up configuration check does not compare them.
FAST=""
for v in IDX_EXACT_PREFILL IDX_EXACT_DECODE PREFILL_REM PREFILL_TAIL CMD_TOKENS MHC_CHUNK GEMM_CHUNK GATHER_BULK MOE_QSHARE MLA_CHUNK \
         IDLE_PARK IDLE_GRACE_MS IDLE_NAP_US IDLE_PARK_MS IDLE_LINGER_US IDLE_FOLLOW_WAIT IDLE_RESERVE_CPUS IDLE_BULK_DECODE \
         LONG_WAIT LONG_WAIT_SPIN_US LONG_WAIT_MIN_TOKENS; do
  if [ -n "${!v:-}" ]; then FAST="$FAST -e MIRAGE_GLM53_$v=${!v}"; fi
done
# Fast prefill phase 3, build B1 (engine glm/prefill4; unset = no flag, as above): IDX_OWNER=1 (P3.1, the row-owner
# indexer: each rank runs the top-k selections of its quarter of a command's 16-row sub-spans and the lists are
# all-gathered on the bulk ring; needs IDX_EXACT_PREFILL=1, GEMM_CHUNK=1 and GATHER_BULK=1; composes cleanly with
# MLA_CHUNK=1) with IDX_OWNER_MIN_ROWS (the smallest command that engages it, default 64, at least 64), and MHC_TREE=1
# (P3.2 "K1": mhc_pre_partial on a transposed butterfly schedule; needs MHC_CHUNK=1). The engine's configuration check
# compares all three on every rank. An engine before B1 ignores them.
for v in IDX_OWNER IDX_OWNER_MIN_ROWS MHC_TREE; do
  if [ -n "${!v:-}" ]; then FAST="$FAST -e MIRAGE_GLM53_$v=${!v}"; fi
done
# ENGINE_EXTRA: more engine flags (production: none)
ENGINE="/rel/glm_engine --shard /shards --world ${#HOSTS[@]} --master ${HOSTS[0]}:29611 --max-tokens $CTX --serve-session --verify $B --verify-tau $TAU --conf-mode $CONF --draft /draft --experts $FMT $SOPT ${ENGINE_EXTRA:-}"
# Memory M1 (engine glm/memory, docs/plans/glm-memory.md section 2; unset = no flag): IDX_RING=1 keeps each slot's
# indexer entries in a 32-row ring per DSA layer (-5.93 GB per 1M slot per rank; the same outputs by design, gated by
# M1's window W1a). Every rank gets the same value (the start-up configuration check compares it). A value with any
# character but letters, digits and _ is refused (it would add words to the containers' arguments). An engine without
# M1 ignores it. Here, after ENGINE= (read only in common()), where neither glm/coolidle nor glm/prefill4 edits.
for v in IDX_RING; do
  if [ -n "${!v:-}" ]; then
    case "${!v}" in *[!A-Za-z0-9_]*) echo "glm_service: $v='${!v}' is not one word" >&2; exit 1;; esac
    FAST="$FAST -e MIRAGE_GLM53_$v=${!v}"
  fi
done
# Tiered per-slot snapshot pool (unset = legacy 8-slot shared baseline): SNAP_POLICY=tiered|legacy, SNAP_STRIDE=32768.
# Track P2 prefill rollback toggles (default ON 1 in engine when bulk fabric is active; unset = no flag, 0 = rollback):
# PF_OVERLAP=0|1, MHC_SP=0|1.
for v in SNAP_POLICY SNAP_STRIDE PF_OVERLAP MHC_SP; do
  if [ -n "${!v:-}" ]; then
    case "${!v}" in *[!A-Za-z0-9_]*) echo "glm_service: $v='${!v}' is not one word" >&2; exit 1;; esac
    FAST="$FAST -e MIRAGE_GLM53_$v=${!v}"
  fi
done
# TEST_ENV (test stacks only; memory M1's serving gates, glm-memory.md section 11.5): "NAME=VALUE ..." with NAME
# HASH_SERVE (1 | idle: the live state-hash lines) or IDX_RING_TRIP (n | <class>:n: a synthetic ring error), each passed
# as -e MIRAGE_GLM53_NAME=VALUE. Refused, before anything is touched: for the production prefixes glm-srv, glm4-srv
# and glm-lc (PFX unset is one of them), any other name (IDX_RING_FAULT is batch-only), and a value with any character
# but letters, digits and ':' (nothing changed: every refusal here comes before any ssh). Deliberately not a FAST list:
# the deploy tooling reads those, and a deployed Env never carries these names.
if [ -n "${TEST_ENV:-}" ]; then
  case "$PFX" in
    glm-srv|glm4-srv|glm-lc) echo "glm_service: TEST_ENV is refused for the production prefix $PFX" >&2; exit 1;;
  esac
  read -r -a TEST_WORDS <<< "$TEST_ENV"
  for w in "${TEST_WORDS[@]}"; do
    case "$w" in
      HASH_SERVE=*|IDX_RING_TRIP=*) ;;
      *) echo "glm_service: TEST_ENV admits HASH_SERVE and IDX_RING_TRIP only, not '$w'" >&2; exit 1;;
    esac
    case "${w#*=}" in
      ''|*[!A-Za-z0-9:]*) echo "glm_service: TEST_ENV's '$w' has an empty or unsafe value" >&2; exit 1;;
    esac
    FAST="$FAST -e MIRAGE_GLM53_$w"
  done
fi
common() {
  echo "--init --network host --ipc host --gpus all --ulimit memlock=-1 --device /dev/infiniband --cap-add IPC_LOCK" \
       "--user 1000:1000 -e HOME=/tmp -e LD_LIBRARY_PATH=/opt/tp4-nccl/lib -e LD_PRELOAD=/opt/tp4-nccl/lib/libnccl.so.2" \
       "-e NCCL_SOCKET_IFNAME=wlP9s9 -e NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1" \
       "-e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_SWITCHLESS_RING_ONLY=1" \
       "-e NCCL_ALGO=Ring -e NCCL_PROTO=^LL128 -e NCCL_MIN_NCHANNELS=2 -e NCCL_MAX_NCHANNELS=2 -e NCCL_NET_PLUGIN=none" \
       "-e NCCL_RUNTIME_CONNECT=0 -e NCCL_IB_DISABLE=0 -e NCCL_DEBUG=WARN -e MIRAGE_GLM53_DRAFT_FP4=${DRAFT_FP4:-1} -e MIRAGE_GLM53_PREFETCH=${PREFETCH:-1}" \
       "-e MIRAGE_GLM53_SERVE_HEARTBEAT=${SERVE_HEARTBEAT:-1} -e MIRAGE_V41_RDMA_GATHER_TIMEOUT_S=${RDMA_TIMEOUT_S:-300} -e MIRAGE_GLM53_SERVE_LOG=${SERVE_LOG:-0}" \
       "-e MIRAGE_GLM53_PREFILL_CHUNK=$PCHUNK -e MIRAGE_GLM53_SAMPLING=${SAMPLING:-1} -e MIRAGE_GLM53_SAMPLE_CHECK=${SAMPLE_CHECK:-0}" \
       "-e MIRAGE_GLM53_MEDIA=$MEDIA -e MIRAGE_GLM53_VISION_WEIGHTS=/model$FAST" \
       "-v $NCCL_LIB:/opt/tp4-nccl/lib:ro -v $W/shards:/shards:ro -v $REL:/rel:ro -v $W/draft-fp8:/draft:ro" \
       "--log-opt max-size=100m --log-opt max-file=3 --entrypoint bash"
}
case "$OP" in
  release)
    if [ "${GLM_CHECKPOINT_TEMPLATE:-0}" != 1 ]; then
      template_dir=$(mktemp -d)
      trap 'rm -f "$template_dir/glm53.jinja"; rmdir "$template_dir"' EXIT
      if [ -n "${GLM_TEMPLATE_FILE:-}" ]; then
        cp "$GLM_TEMPLATE_FILE" "$template_dir/glm53.jinja"
      else
        curl -fsSL --max-time 60 https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja -o "$template_dir/glm53.jinja"
      fi
      python3 - "$template_dir/glm53.jinja" <<'PY'
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4":
    sys.exit("GLM chat template does not match the pinned upstream version")
PY
    fi
    for r in 0 1 2 3; do
      ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[$r]} "mkdir -p $REL && cp $W/src/bin/glm_engine $REL/glm_engine.new && mv $REL/glm_engine.new $REL/glm_engine"
    done
    # glm_front.py imports glm_media.py (image preprocessing) and glm_parsers.py (the vendored sglang parsers) from its
    # own directory: they ship together
    if [ "${GLM_CHECKPOINT_TEMPLATE:-0}" != 1 ]; then
      scp -q "$template_dir/glm53.jinja" ${SSH_USER}@${HOSTS[0]}:$REL/glm53.jinja.new
      ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[0]} "mv $REL/glm53.jinja.new $REL/glm53.jinja"
    fi
    scp -q "$(dirname "$0")/glm_front.py" "$(dirname "$0")/glm_media.py" "$(dirname "$0")/glm_parsers.py" ${SSH_USER}@${HOSTS[0]}:$REL/
    ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[0]} "sha256sum $REL/glm_engine $REL/glm_front.py $REL/glm_media.py $REL/glm_parsers.py | cut -c1-16"
    ;;
  create)
    # Everything rank 0 needs is computed before any container is touched: a failure here (set -e) must not leave a
    # mixed stack (r1..r3 recreated, r0 old). --sampling-defaults only when SDEF is non-empty: a rollback to a front
    # that predates the flag passes SAMPLING_DEFAULTS= (empty). Plain `if`s, not `$([ ... ] && echo ...)`: under set -e
    # a false test as the last command of an assignment's substitution aborts the script (caught 2026-11-17 before
    # any deploy).
    FOPT=""
    if [ -n "$SDEF" ]; then FOPT="--sampling-defaults $SDEF"; fi
    if [ "${GLM_CHECKPOINT_TEMPLATE:-0}" != 1 ]; then
      ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[0]} "test -s $REL/glm53.jinja"
      FOPT="$FOPT --chat-template /rel/glm53.jinja --messages-thinking on"
    fi
    if [ "${STRICT_SAMPLING:-0}" = 1 ]; then FOPT="$FOPT --strict-sampling"; fi
    FRONT="env -u LD_PRELOAD CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 /rel/glm_front.py --model /model --engine-port 18999 --port $FRONT_PORT --served-model-name red-snow-5.3-flash-fp8 --api-key-file /run/api-key --max-context $CTX $FOPT"
    # Checked before any container is removed: the image on every host (docker create would try to pull it), the key a
    # non-empty file on rank 0 (a missing bind source becomes a root-owned directory; an empty key turns auth off), and
    # a front the image can run (the release's glm_front.py with its glm_parsers.py; a front that still imports sglang
    # only in the sglang image).
    for r in 0 1 2 3; do
      ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[$r]} "docker image inspect $IMAGE >/dev/null 2>&1" || { echo "glm_service: no image $IMAGE on ${HOSTS[$r]}: nothing changed" >&2; exit 1; }
    done
    ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[0]} "test -f $KEY && test -s $KEY" || { echo "glm_service: the key $KEY is not a non-empty file on ${HOSTS[0]}: nothing changed" >&2; exit 1; }
    FRONT_KIND=$(ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[0]} "if grep -q '^from glm_parsers import' $REL/glm_front.py; then test -f $REL/glm_parsers.py && echo vendored || echo vendored-missing; elif grep -q '^from sglang' $REL/glm_front.py; then echo sglang; else echo unknown; fi")
    case "$FRONT_KIND:$IMAGE" in
      vendored:*|sglang:*sglang*) ;;
      *) echo "glm_service: $REL/glm_front.py ($FRONT_KIND parsers) cannot run in $IMAGE: nothing changed" >&2; exit 1;;
    esac
    for r in 3 2 1; do
      ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[$r]} "docker rm -f $PFX-r$r >/dev/null 2>&1; docker create --name $PFX-r$r $(common) $IMAGE -c 'exec $ENGINE --rank $r' >/dev/null"
    done
    ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[0]} "docker rm -f $PFX-r0 >/dev/null 2>&1; docker create --name $PFX-r0 $(common) -v $MODEL:/model:ro -v $KEY:/run/api-key:ro $IMAGE -c '$ENGINE --rank 0 --serve-socket 18999 & e=\$!; $FRONT & f=\$!; wait -n; kill \$e \$f 2>/dev/null; exit 1' >/dev/null"
    echo "created $PFX-r0..3 ($FMT experts, verify $B, tau $TAU, confidence $CONF, context $CTX, grouped prefill $PCHUNK, sampling ${SAMPLING:-1}, front defaults ${SDEF:-none passed (the front default: greedy)}, media $MEDIA, slots $SLOTS${SOPT:+ ($SOPT)}, image $IMAGE, $FRONT_KIND parsers, key $KEY)";;
  start)
    for r in 3 2 1 0; do ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[$r]} "docker start $PFX-r$r >/dev/null"; done; echo started;;
  stop)
    for r in 0 1 2 3; do ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[$r]} "docker stop -t 20 $PFX-r$r >/dev/null 2>&1 || true"; done; echo stopped;;
  status)
    for r in 0 1 2 3; do ssh -o BatchMode=yes ${SSH_USER}@${HOSTS[$r]} "docker ps -a --filter name=$PFX-r$r --format '{{.Names}} {{.Status}}'"; done;;
esac
