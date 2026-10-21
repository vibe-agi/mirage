#!/bin/bash
# Host tuning for the TP4 decode path (autoresearch surface). Applied on every
# host with sudo; `revert` restores the defaults. Settings are not persistent
# across reboots unless `install` is used (writes a oneshot root unit).
#
#   host-tuning.sh apply   PROFILE   # PROFILE: cpu-perf | cpu-perf+gpu-lock | none
#   host-tuning.sh revert
#   host-tuning.sh show
set -euo pipefail
cmd=${1:-show}; profile=${2:-none}

show() {
  echo "$(hostname) governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)" \
       "idle_disabled=$(for d in /sys/devices/system/cpu/cpu0/cpuidle/state*/disable; do cat $d; done 2>/dev/null | tr '\n' ',')" \
       "gpu_clocks=$(nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks.mem --format=csv,noheader 2>/dev/null | tr -d ' ')"
}
cpu_perf() {
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo -n tee $g >/dev/null; done
  # keep only the shallowest idle state (C1): deeper states add wake-up latency to the NCCL proxy and the step thread
  for s in /sys/devices/system/cpu/cpu*/cpuidle/state[2-9]; do echo 1 | sudo -n tee $s/disable >/dev/null; done
}
cpu_default() {
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo schedutil | sudo -n tee $g >/dev/null 2>&1 || echo ondemand | sudo -n tee $g >/dev/null; done
  for s in /sys/devices/system/cpu/cpu*/cpuidle/state[2-9]; do echo 0 | sudo -n tee $s/disable >/dev/null; done
}
gpu_lock() { sudo -n nvidia-smi -lgc "$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | tr -d ' ')" >/dev/null; }
gpu_unlock() { sudo -n nvidia-smi -rgc >/dev/null; }

case "$cmd" in
  show) show ;;
  apply)
    case "$profile" in
      cpu-perf) cpu_perf ;;
      cpu-perf+gpu-lock) cpu_perf; gpu_lock ;;
      none) ;;
      *) echo "unknown profile $profile" >&2; exit 2 ;;
    esac
    show ;;
  revert) cpu_default; gpu_unlock; show ;;
  *) echo "usage: host-tuning.sh apply PROFILE | revert | show" >&2; exit 2 ;;
esac
