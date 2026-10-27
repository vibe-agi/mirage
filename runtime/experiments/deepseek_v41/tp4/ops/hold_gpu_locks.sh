#!/bin/bash
# hold_gpu_locks.sh SECONDS : hold GPU_LOCK on every host for a live measurement or release window, so no
# agent/bench starts GPU work there. Builds stay possible (they take build.lock). Prints ALL_HELD once every
# host holds it; release early with `hold_gpu_locks.sh release`. Hosts and the lock path come from CONF
# (default ops/production.conf, rendered from the cluster file).
T=${1:-5400}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONF=${CONF:-$HERE/production.conf}
# shellcheck source=/dev/null
source "$CONF"
[ -n "${SSH_USER:-}" ] && [ -n "${GPU_LOCK:-}" ] && [ ${#HOSTS[@]} -gt 0 ] ||
  { echo "hold_gpu_locks: SSH_USER, GPU_LOCK and HOSTS must be set in $CONF" >&2; exit 2; }
mapfile -t hosts < <(printf '%s\n' "${HOSTS[@]}" | awk '!seen[$0]++')  # once per host (a pipeline on 4 Sparks repeats them)
if [ "$T" = release ]; then
  for h in "${hosts[@]}"; do ssh -n -o BatchMode=yes "$SSH_USER@$h" "pkill -f '[t]p4-gpu-hold'; pgrep -fa '[t]p4-gpu-hold' || echo \$(hostname) released"; done
  exit 0
fi
for h in "${hosts[@]}"; do
  ssh -o BatchMode=yes "$SSH_USER@$h" "exec flock $GPU_LOCK bash -c 'echo held \$(hostname); exec -a \"sleep $T # tp4-gpu-hold\" sleep $T'" &
  until ssh -n -o BatchMode=yes "$SSH_USER@$h" "pgrep -f '^sleep [0-9]+ # [t]p4-gpu-hold' >/dev/null"; do sleep 3; done
done
echo ALL_HELD; wait
