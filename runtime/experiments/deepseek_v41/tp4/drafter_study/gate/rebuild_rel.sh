#!/bin/bash
# Sync the given worktree files to bc70's d1 tree, rebuild the serve, refresh d1/rel/{serve,target.json}, ring-copy.
set -eu
W=/workspace/github/vibe-agi/mirage/.claude/worktrees/agent-a6e7f4e00a4ab9b1e
cd "$W"
tar cf - "$@" | ssh -o BatchMode=yes null@spark-bc70 "cd /home/null/tp4-agents/d1/src && tar xf -"
ssh -o BatchMode=yes null@spark-bc70 '/home/null/tp4-agents/d1/build.sh mirage_deepseek_v41_serve 2>&1 | grep -E "error|build-status"'
ssh -o BatchMode=yes null@spark-bc70 'set -e; R=/home/null/tp4-agents/d1/rel; cp /home/null/tp4-agents/d1/out/native/experiments/deepseek_v41/layer0_ffn/mirage_deepseek_v41_serve $R/serve; chmod 755 $R/serve; rm -f $R/target.json; T=/home/null/tp4-pkg/overlay/target-stages; cd /home/null/tp4-agents/d1/src && PYTHONPATH=src:. python3 runtime/experiments/deepseek_v41/tp4/tp4_target.py --stage $T/rank0 --stage $T/rank1 --stage $T/rank2 --stage $T/rank3 --serve $R/serve --output $R/target.json | tail -1'
bash /tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/ring_copy.sh
