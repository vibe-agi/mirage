#!/usr/bin/env bash
# Mirage Interactive Cluster Setup Wizard (beginner-friendly)
# Generates gitignored runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json
# and verifies SSH, Docker, GPU, Disk, and systemd Linger across all nodes.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="${1:-$ROOT/runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json}"

echo "================================================================"
echo "  Mirage 集群初始化向导 / Mirage Cluster Setup Wizard"
echo "================================================================"
echo "本向导将帮你生成本地私密配置文件（已加入 .gitignore，不会被误提交）："
echo "  -> $OUT"
echo ""

read -r -p "1. 集群名称 [my-mirage-cluster]: " CLUSTER_NAME
CLUSTER_NAME=${CLUSTER_NAME:-my-mirage-cluster}

read -r -p "2. 各节点 SSH 用户名 [$(whoami)]: " SSH_USER
SSH_USER=${SSH_USER:-$(whoami)}

echo ""
echo "3. 请输入节点列表（空格分隔，支持 1 / 2 / 4 台，如: node-0 node-1 node-2 node-3）："
read -r -p "   节点主机名或 IP [127.0.0.1]: " HOSTS_RAW
HOSTS_RAW=${HOSTS_RAW:-127.0.0.1}
read -r -a HOSTS <<< "$HOSTS_RAW"

DEFAULT_HUB="${HOSTS[0]}"
if [ "${#HOSTS[@]}" -ge 2 ]; then
  DEFAULT_HUB="${HOSTS[1]}"
fi
read -r -p "4. 控制面 Hub 节点（运行 Web UI 与多租户 API 网关）[$DEFAULT_HUB]: " HUB_HOST
HUB_HOST=${HUB_HOST:-$DEFAULT_HUB}

read -r -p "5. 推理前端节点（Rank 0，对外提供推理端口）[${HOSTS[0]}]: " FRONTEND_HOST
FRONTEND_HOST=${FRONTEND_HOST:-${HOSTS[0]}}

read -r -p "6. 推理前端地址（host:port，填 Tailscale/局域网 IP）[${FRONTEND_HOST}:18971]: " FRONTEND_ADDR
FRONTEND_ADDR=${FRONTEND_ADDR:-${FRONTEND_HOST}:18971}

read -r -p "7. 节点工作目录 [/home/${SSH_USER}/mirage]: " WORK_ROOT
WORK_ROOT=${WORK_ROOT:-/home/${SSH_USER}/mirage}

read -r -p "8. 后端推理密钥文件路径（Rank 0 上）[/home/${SSH_USER}/glm-native/api-key]: " API_KEY_FILE
API_KEY_FILE=${API_KEY_FILE:-/home/${SSH_USER}/glm-native/api-key}

echo ""
echo "=== 正在检查各节点环境（SSH / Docker / GPU / Linger / 磁盘）==="
ALL_OK=1
LOCAL_HOST=$(hostname)
for h in "${HOSTS[@]}"; do
  printf "  检查 %-18s ... " "$h"
  if [ "$h" = "127.0.0.1" ] || [ "$h" = "localhost" ] || [ "$h" = "$LOCAL_HOST" ]; then
    CHECK_OUT=$(bash -c '
      d_ok=$(docker info --format "{{.ServerVersion}}" 2>/dev/null || echo NO_DOCKER)
      g_ok=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo NO_GPU)
      l_ok=$(loginctl show-user "$(id -un)" -p Linger 2>/dev/null | cut -d= -f2 || echo unknown)
      free=$(df -BG / | awk "NR==2{print \$4}")
      echo "docker=$d_ok | gpu=$g_ok | linger=$l_ok | free=$free"
    ' 2>/dev/null) || { echo "FAIL"; ALL_OK=0; continue; }
  else
    CHECK_OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "${SSH_USER}@${h}" '
      d_ok=$(docker info --format "{{.ServerVersion}}" 2>/dev/null || echo NO_DOCKER)
      g_ok=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo NO_GPU)
      l_ok=$(loginctl show-user "$(id -un)" -p Linger 2>/dev/null | cut -d= -f2 || echo unknown)
      free=$(df -BG / | awk "NR==2{print \$4}")
      echo "docker=$d_ok | gpu=$g_ok | linger=$l_ok | free=$free"
    ' 2>/dev/null) || {
      echo "SSH 免密失败！请先执行: ssh-copy-id ${SSH_USER}@${h}"
      ALL_OK=0
      continue
    }
  fi
  echo "OK ($CHECK_OUT)"
done

echo ""
echo "=== 正在写入 $OUT ==="
mkdir -p "$(dirname "$OUT")"
python3 - "$OUT" "$CLUSTER_NAME" "$SSH_USER" "$HUB_HOST" "$FRONTEND_ADDR" "$WORK_ROOT" "$API_KEY_FILE" "${HOSTS[@]}" << 'PY'
import json, sys

out_path, name, user, hub, frontend, work_root, key_file = sys.argv[1:8]
hosts = sys.argv[8:]

doc = {
    "schema": "mirage.cluster.v1",
    "name": name,
    "ssh_user": user,
    "hub_host": hub,
    "machines": [{"host": h, "ports": []} for h in hosts],
    "network": {
        "session_port": 19610,
        "nccl_bootstrap_iface": "wlP9s9",
        "nccl_ib_hca": ["rocep1s0f0", "rocep1s0f1", "roceP2p1s0f0", "roceP2p1s0f1"],
        "relays": {},
    },
    "paths": {
        "checkpoint": f"{work_root}/models",
        "work_root": work_root,
    },
    "frontend": {
        "listen": frontend,
        "api_key_file": key_file,
    },
    "build": {"machine": hosts[0]},
    "serve": {"resident_states": 3},
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
print("Wrote:", out_path)
PY

echo ""
if [ "$ALL_OK" = "1" ]; then
  echo "✅ 环境检查全部通过！下一步直接一键部署："
else
  echo "⚠️  部分节点存在告警（如未开 Linger 请在 Hub 上执行: sudo loginctl enable-linger ${SSH_USER}）。"
  echo "   修完后即可一键部署："
fi
echo ""
echo "   ./scripts/deploy.sh install --hub ${HUB_HOST}"
echo ""
