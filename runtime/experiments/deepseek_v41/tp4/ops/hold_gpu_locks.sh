#!/bin/bash
# hold_gpu_locks.sh SECONDS : hold /home/null/tp4-agents/gpu.lock on every host for a live measurement or
# release window, so no agent/bench starts GPU work there. Builds stay possible (they take build.lock).
# Prints ALL_HELD once every host holds it; release early with `hold_gpu_locks.sh release`.
T=${1:-5400}
hosts=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)
if [ "$T" = release ]; then
  for h in "${hosts[@]}"; do ssh -n -o BatchMode=yes null@$h "pkill -f '[t]p4-gpu-hold'; pgrep -fa '[t]p4-gpu-hold' || echo \$(hostname) released"; done
  exit 0
fi
for h in "${hosts[@]}"; do
  ssh -o BatchMode=yes null@$h "exec flock /home/null/tp4-agents/gpu.lock bash -c 'echo held \$(hostname); exec -a \"sleep $T # tp4-gpu-hold\" sleep $T'" &
  until ssh -n -o BatchMode=yes null@$h "pgrep -f '^sleep [0-9]+ # [t]p4-gpu-hold' >/dev/null"; do sleep 3; done
done
echo ALL_HELD; wait
