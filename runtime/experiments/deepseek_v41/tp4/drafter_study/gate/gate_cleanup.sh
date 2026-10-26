#!/bin/bash
for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do
  scp -q /tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/host_cleanup.sh "null@$h:/home/null/tp4-agents/d1/host_cleanup.sh"
  ssh -o BatchMode=yes "null@$h" bash /home/null/tp4-agents/d1/host_cleanup.sh
done
