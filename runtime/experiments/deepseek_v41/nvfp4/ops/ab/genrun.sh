#!/bin/bash
# genrun_cs.sh TAG MODE RUN [--env K=V ...]: --generate pair on build latest-TAG; MODE ep2 (production
# stages) or cs (colsplit2 stages); prints medians, token hash, proof and expert-store counters.
T=latest-$1; mode=$2; tag=$3; shift 3
B=/home/mirage/mirage-nvfp4-20261008
if [ "$mode" = cs ]; then S0="--stage-root $B/colsplit2-ea69a7b/rank0"; S1="--stage-root $B/colsplit2-ea69a7b-worker/rank1"; else S0=; S1=; fi
timeout 30 ssh -n -o BatchMode=yes mirage@node-1 "cd /home/mirage/claude-perf-20261011/prof && nohup python3 prof_launch.py --rank 1 --run $tag --ids ids.env --prompt prompt_ids.json --binary-root $B/$T-rank1 $S1 --env MIRAGE_V41_NVFP4_BATCHED_OWNER=1 $* --exec > run$tag-r1.log 2>&1 &"
timeout 1500 ssh -n -o BatchMode=yes mirage@node-0 "cd /home/mirage/claude-perf-20261011/prof && python3 prof_launch.py --rank 0 --run $tag --ids ids.env --prompt prompt_ids.json --binary-root $B/$T-rank0 $S0 --env MIRAGE_V41_NVFP4_BATCHED_OWNER=1 $* --exec > run$tag-r0.log 2>&1; echo \"$tag exit=\$? \$(grep -o -E 'cold_decode_median_ms=[0-9.]+ warm_decode_median_ms=[0-9.]+' run$tag-r0.log) gen=\$(grep -o -E 'generated=[0-9,]+' run$tag-r0.log | md5sum | cut -c1-8) \$(grep -o -E 'faults=[0-9]+|proof=[0-9]+' run$tag-r0.log | sort -u | tr '\n' ' ')\""
