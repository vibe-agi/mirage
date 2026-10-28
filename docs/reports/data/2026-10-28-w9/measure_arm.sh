#!/bin/bash
# measure_arm.sh ARM : window 9 (copy of window 7's) A/B measurement of the live service (run from the opt/round worktree).
# Order per arm: harness (1 run) -> prefill_probe 4K/16K/50K (+ follow-up) -> replays btool-17, btool-19, edit-00
# (record.py, cold sessions; TTFT = first event time; compared byte-wise with the reference replay) -> rank log lines.
set -u
ARM=${1:?arm}; ROUND=/workspace/github/vibe-agi/mirage/.worktrees/round
D=$(cd "$(dirname "$0")" && pwd); OUT=$D/arms/$ARM; mkdir -p "$OUT"
H0=null@spark-2a59; G=/home/null/tp4-gates; IDS=btool-17,btool-19,edit-00
source "$ROUND/runtime/experiments/deepseek_v41/tp4/ops/production.conf"
[[ ",${SKIP:-}," == *,harness,* ]] || (cd "$ROUND" && CONF=${CONF:-$ROUND/runtime/experiments/deepseek_v41/tp4/ops/production.conf} timeout 3000 python3 runtime/experiments/deepseek_v41/tp4/autoresearch/harness.py measure --runs 1 --label w9-$ARM 2>&1 | tail -1) > "$OUT/harness.json"
[[ ",${SKIP:-}," == *,harness,* ]] || echo "harness: $(cat "$OUT/harness.json" | cut -c1-300)"
[[ ",${SKIP:-}," == *,probe,* ]] || ssh -n -o BatchMode=yes $H0 "cd $G && rm -f runs/w9-$ARM-probe.json && timeout 3000 python3 prefill_probe.py --url http://$SERVER_ADDR --key-file $API_KEY_FILE --sizes 4000,16000,50000 --out runs/w9-$ARM-probe.json >/dev/null 2>&1; cat runs/w9-$ARM-probe.json" > "$OUT/probe.json"
[[ ",${SKIP:-}," == *,probe,* ]] || python3 - "$OUT/probe.json" <<'PY'
import json,sys
for r in json.load(open(sys.argv[1])): print("probe", r["size"], "cold", r["cold"], "follow", r["followup"])
PY
ssh -n -o BatchMode=yes $H0 "cd $G && rm -f runs/w9-$ARM-rep.jsonl && MIRAGE_TP4_RELEASE=$RELEASE_DIR MIRAGE_TP4_SERVER_ADDR=$SERVER_ADDR MIRAGE_TP4_RANK0_CONTAINER=mirage-$GENERATION-r0 timeout 3000 python3 record.py ref/requests_all.jsonl runs/w9-$ARM-rep.jsonl 1 $IDS >/dev/null 2>&1; python3 compare.py ref/rec-ref-39eab2c.jsonl runs/w9-$ARM-rep.jsonl $IDS | tail -1; python3 -c \"
import json
for l in open('runs/w9-$ARM-rep.jsonl'):
    r=json.loads(l); ev=r.get('events') or [[None]]
    print(json.dumps({'id':r['id'],'ttft_s':ev[0][0],'total_s':r['total_s'],'input_tokens':r['usage'].get('input_tokens'),'cache_read':r['usage'].get('cache_read_input_tokens'),'output_tokens':r['usage'].get('output_tokens'),'error':r.get('error')}))
\"" > "$OUT/replays.txt"
cat "$OUT/replays.txt"
ssh -n -o BatchMode=yes $H0 "docker logs mirage-$GENERATION-r0 2>&1 | grep -E 'v41_prefill_collectives|RDMA bulk gather|v41_prefill_subchunks|rdma_pinned=' | grep -v -i -E 'key|token=|secret' | cut -c1-600" > "$OUT/rank0-lines.txt"
echo "rank0 lines: $(wc -l < "$OUT/rank0-lines.txt")"
