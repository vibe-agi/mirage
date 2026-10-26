#!/bin/bash
# 4-rank resident gate with the d1 serve. usage: run_gate.sh TAG [ENV=VALUE ...]
# Takes the four gpu.locks in order 2a59, 33bb, bc70, c4e4 (holder process on each host),
# drops caches, starts r3, r2, r1, r0, waits for rank 0's container to exit, saves logs,
# removes its own gate containers, releases the locks.
set -u
TAG=$1; shift
HOSTS=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)
D=/home/null/tp4-agents/d1
LOGDIR=/tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/gate-$TAG
mkdir -p "$LOGDIR"
# One gate runner at a time on this controller (two runners with one tag replaced each
# other's containers): an exclusive local lock taken before anything else, and no d1 gate
# container may exist on any host yet. A refused runner exits without cleanup (not its run).
exec 9> /tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/gate-runner.lock
flock -n 9 || { echo "another gate runner is active: abort"; exit 1; }
for h in "${HOSTS[@]}"; do
  n=$(ssh -o BatchMode=yes "null@$h" "docker ps -a --format '{{.Names}}' | grep -c '^d1-gate-'")
  [ "$n" = 0 ] || { echo "$h already has d1 gate containers: abort"; exit 1; }
done
for h in "${HOSTS[@]}"; do scp -q /tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/make_gate.py "null@$h:$D/make_gate.py"; done
# lock holders (released by killing them); cleanup also removes pending holders and gate containers
release() { bash /tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/gate_cleanup.sh; }
trap release EXIT
for h in "${HOSTS[@]}"; do
  ssh -o BatchMode=yes "null@$h" "mkdir -p $D; (setsid nohup flock -o /home/null/tp4-agents/gpu.lock sh -c 'echo \$PPID > $D/gate-lock.pid; exec sleep 7200' > /dev/null 2>&1 < /dev/null &); for i in \$(seq 1 3600); do [ -s $D/gate-lock.pid ] && kill -0 \$(cat $D/gate-lock.pid) 2>/dev/null && break; sleep 1; done; test -s $D/gate-lock.pid && echo locked-$h" | grep -q locked || { echo "lock on $h not acquired within 60 min: abort"; exit 1; }
  echo "locked-$h"
done
for r in 3 2 1 0; do
  ssh -o BatchMode=yes "null@${HOSTS[$r]}" "python3 $D/make_gate.py $r $TAG $*" || { echo "create r$r failed"; exit 1; }
done
for h in "${HOSTS[@]}"; do ssh -o BatchMode=yes "null@$h" 'sudo -n sh -c "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"'; done
for r in 3 2 1 0; do ssh -o BatchMode=yes "null@${HOSTS[$r]}" "docker start d1-gate-$TAG-r$r > /dev/null" && echo "started r$r"; sleep 2; done
# wait for rank 0 to exit (max 75 min)
for i in $(seq 1 450); do
  st=$(ssh -o BatchMode=yes null@spark-2a59 "docker inspect -f '{{.State.Running}}' d1-gate-$TAG-r0" 2>/dev/null)
  [ "$st" = "false" ] && break
  sleep 10
done
sleep 20
for r in 0 1 2 3; do
  ssh -o BatchMode=yes "null@${HOSTS[$r]}" "docker inspect -f '{{.State.ExitCode}} {{.State.Running}}' d1-gate-$TAG-r$r; docker logs d1-gate-$TAG-r$r > $D/gate-$TAG-r$r.log 2>&1; docker stop -t 30 d1-gate-$TAG-r$r > /dev/null 2>&1; docker rm d1-gate-$TAG-r$r > /dev/null 2>&1" > "$LOGDIR/exit-r$r.txt"
  scp -q "null@${HOSTS[$r]}:$D/gate-$TAG-r$r.log" "$LOGDIR/r$r.log"
done
echo "gate $TAG done: r0 exit $(cat $LOGDIR/exit-r0.txt)"
