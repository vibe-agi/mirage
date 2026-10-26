#!/bin/bash
# On a host: kill this agent's gpu.lock holder processes (cmdline names the d1 gate-lock marker) and
# children; orphaned "sleep 7200" holders of this agent's gate runs (parent 1, fd on gpu.lock,
# started after 2026-10-26 16:45 CST); remove this agent's gate containers; report.
M=/home/null/tp4-agents/d1/gate-lock
for p in $(pgrep -f "flock (-o )?/home/null/tp4-agents/gpu.lock sh -c echo") $(pgrep -x sh); do
  if tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "$M"; then pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; fi
done
since=$(date -d "2026-10-26 16:45:00 +0800" +%s)
for p in $(pgrep -x sleep); do
  [ "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" = "sleep 7200 " ] || continue
  [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] || continue
  ls -l /proc/$p/fd 2>/dev/null | grep -q "/home/null/tp4-agents/gpu.lock" || continue
  start=$(date -d "$(ps -o lstart= -p "$p")" +%s)
  if [ "$start" -ge "$since" ]; then kill "$p" && echo "$(hostname) killed orphan holder $p"; else echo "$(hostname) NOT killing older holder $p"; fi
done
sleep 1
rm -f "$M.pid"
for c in $(docker ps -a --format "{{.Names}}" | grep "^d1-gate-"); do docker rm -f "$c" > /dev/null; done
free=$(flock -n /home/null/tp4-agents/gpu.lock true && echo yes || echo no)
echo "$(hostname) containers=$(docker ps -a --format '{{.Names}}' | grep -c '^d1-gate-') gpu_lock_free=$free"
