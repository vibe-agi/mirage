#!/usr/bin/env bash
# Mirage One-Command Production Deploy & Ops Wrapper
#
# Usage:
#   ./scripts/deploy.sh install [--cluster FILE] [--hub HOST] [--port 18980] [--gateway-port 18970]
#   ./scripts/deploy.sh update  [--cluster FILE] [--hub HOST]
#   ./scripts/deploy.sh status  [--cluster FILE] [--hub HOST]
#   ./scripts/deploy.sh cli     [--cluster FILE] [--hub HOST]   # install mirage-ctl on Hub
#   ./scripts/deploy.sh ssd-protect [--cluster FILE]            # disable dgx-dashboard + volatile journald
#   ./scripts/deploy.sh governor [--cluster FILE]               # install thermal governor on all nodes
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
ACTION=${1:-help}
shift || true

CLUSTER="$ROOT/runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json"
HUB=""
PORT="${PORT:-18980}"
GATEWAY_PORT="${GATEWAY_PORT:-18970}"

while [ $# -gt 0 ]; do
  case "$1" in
    --cluster) CLUSTER="$2"; shift 2 ;;
    --hub) HUB="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --gateway-port) GATEWAY_PORT="$2"; shift 2 ;;
    -h|--help) ACTION="help"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ "$ACTION" = "help" ] || [ "$ACTION" = "-h" ] || [ "$ACTION" = "--help" ]; then
  cat << 'EOF'
Mirage 一键部署脚本 / Mirage One-Command Deploy

常用命令:
  ./scripts/setup-cluster.sh                 第一步：交互式生成本地集群配置
  ./scripts/deploy.sh install                第二步：一键部署控制面 (:18980) + API 网关 (:18970) + 开机自恢复
  ./scripts/deploy.sh update                 热更新控制面代码（~1 秒重启，零中断正在跑的推理模型）
  ./scripts/deploy.sh status                 查看集群状态、模型与健康检查
  ./scripts/deploy.sh cli                    在 Hub 上安装 mirage-ctl 命令行工具
  ./scripts/deploy.sh ssd-protect            开启系统级 NVMe 寿命保护（停 dgx-dashboard + 日志纯内存化）
  ./scripts/deploy.sh governor               在全部节点安装 GPU 温控保护服务

可选参数:
  --cluster <path>        指定 cluster.json（默认 ops/cluster.local.json）
  --hub <hostname>        指定 Hub 节点（默认读取 cluster.json 中的 hub_host）
  --port <port>           Web 控制面端口（默认 18980）
  --gateway-port <port>   多租户 API 网关端口（默认 18970；传 0 禁用）
EOF
  exit 0
fi

if [ ! -f "$CLUSTER" ]; then
  echo "未找到集群配置: $CLUSTER" >&2
  echo "请先运行向导生成配置: ./scripts/setup-cluster.sh" >&2
  exit 1
fi

SSH_USER=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ssh_user"])' "$CLUSTER")
HOSTS_STR=$(python3 -c 'import json,sys; print(" ".join(m["host"] for m in json.load(open(sys.argv[1]))["machines"]))' "$CLUSTER")
read -r -a HOSTS <<< "$HOSTS_STR"
if [ -z "$HUB" ]; then
  HUB=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); ms=[m["host"] for m in d["machines"]]; print(d.get("hub_host") or (ms[1] if len(ms)>1 else ms[0]))' "$CLUSTER")
fi
RANK0="${HOSTS[0]}"
KEY_SRC=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print((d.get("frontend") or {}).get("api_key_file") or "")' "$CLUSTER")

INSTALL_SH="$ROOT/runtime/experiments/deepseek_v41/tp4/miraged/install.sh"

sync_upstream_key() {
  if [ -z "$KEY_SRC" ] || [ "$GATEWAY_PORT" = "0" ]; then
    return 0
  fi
  echo "=== 同步上游推理密钥到 Hub (mode 600，不回显密钥) ==="
  ssh -o BatchMode=yes -o ConnectTimeout=10 "${SSH_USER}@${HUB}" "
    set -euo pipefail
    mkdir -p /data/mirage/miraged
    if [ ! -s /data/mirage/miraged/upstream.key ]; then
      umask 077
      if [ '${RANK0}' = '${HUB}' ] && [ -f '${KEY_SRC}' ]; then
        cp '${KEY_SRC}' /data/mirage/miraged/upstream.key
      else
        ssh -o BatchMode=yes -o ConnectTimeout=10 '${SSH_USER}@${RANK0}' 'cat \"${KEY_SRC}\"' > /data/mirage/miraged/upstream.key 2>/dev/null || true
      fi
      chmod 600 /data/mirage/miraged/upstream.key 2>/dev/null || true
    fi
  " || true
}

install_cli_wrapper() {
  local hub_ip
  hub_ip=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "${SSH_USER}@${HUB}" 'tailscale ip -4 2>/dev/null | head -1 || hostname -I | awk "{print \$1}"')
  ssh -o BatchMode=yes -o ConnectTimeout=10 "${SSH_USER}@${HUB}" "
    mkdir -p ~/.local/bin
    cat > ~/.local/bin/mirage-ctl << 'EOF'
#!/usr/bin/env bash
export PYTHONPATH=/home/${SSH_USER}/miraged
export MIRAGE_HUB=http://${hub_ip}:${PORT}
exec /usr/bin/python3 -m miraged ctl \"\$@\"
EOF
    chmod +x ~/.local/bin/mirage-ctl
  "
  echo "✅ 已在 ${HUB} 安装 CLI: ~/.local/bin/mirage-ctl (hub=http://${hub_ip}:${PORT})"
}

case "$ACTION" in
  install)
    sync_upstream_key
    GATEWAY_PORT="$GATEWAY_PORT" bash "$INSTALL_SH" install "$CLUSTER" "$HUB" "$PORT"
    install_cli_wrapper
    HUB_IP=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "${SSH_USER}@${HUB}" 'tailscale ip -4 2>/dev/null | head -1 || hostname -I | awk "{print \$1}"')
    cat << EOF

================================================================
  🎉 Mirage 部署完成！
================================================================
  Web 控制台 (Studio):  http://${HUB_IP}:${PORT}
  OpenAI / Codex 网关:  http://${HUB_IP}:${GATEWAY_PORT}/v1
  Anthropic / Claude:   http://${HUB_IP}:${GATEWAY_PORT}

  下一步（30 秒接入 Claude Code / Codex）：
  1. 打开 http://${HUB_IP}:${PORT} -> Evolution Lab -> 点 Generate 生成你的个人 sk-mirage-... Token 并注册
  2. Claude Code 配置:
       export ANTHROPIC_BASE_URL=http://${HUB_IP}:${GATEWAY_PORT}
       export ANTHROPIC_API_KEY=sk-mirage-<你的Token>
  3. Codex / OpenAI SDK 配置:
       export OPENAI_BASE_URL=http://${HUB_IP}:${GATEWAY_PORT}/v1
       export OPENAI_API_KEY=sk-mirage-<你的Token>
  4. 随时在 Usage 页或运行 \`mirage-ctl usage\` 查看每人用量、缓存命中率、TTFT 与吞吐速度！
================================================================
EOF
    ;;
  update)
    GATEWAY_PORT="$GATEWAY_PORT" bash "$INSTALL_SH" update "$CLUSTER" "$HUB" "$PORT"
    ;;
  status)
    bash "$INSTALL_SH" status "$CLUSTER" "$HUB" "$PORT"
    ;;
  cli)
    install_cli_wrapper
    ;;
  ssd-protect)
    echo "=== 开启系统级 NVMe 寿命保护（停 dgx-dashboard/rsyslog + journald 纯内存 128M）==="
    for h in "${HOSTS[@]}"; do
      echo "  -> $h"
      ssh -o BatchMode=yes -o ConnectTimeout=10 "${SSH_USER}@${h}" '
        sudo -n systemctl disable --now dgx-dashboard.service dgx-dashboard-admin.service rsyslog.service 2>/dev/null || true
        sudo -n mkdir -p /etc/systemd/journald.conf.d
        sudo -n tee /etc/systemd/journald.conf.d/99-mirage-volatile.conf >/dev/null << "EOC"
[Journal]
Storage=volatile
RuntimeMaxUse=128M
RuntimeKeepFree=256M
ForwardToSyslog=no
EOC
        sudo -n systemctl restart systemd-journald
        sudo -n python3 -c "import os, shutil; p=\"/var/log/journal\"; shutil.rmtree(p) if os.path.isdir(p) else None"
      '
    done
    echo "✅ 全部节点已完成系统级 SSD 写盘优化！"
    ;;
  governor)
    echo "=== 在全部节点安装 GPU 温控保护服务 (mirage-thermal-governor) ==="
    GOV_DIR="$ROOT/runtime/experiments/deepseek_v41/tp4/ops/thermal"
    for h in "${HOSTS[@]}"; do
      echo "  -> $h"
      scp -q -o BatchMode=yes -o ConnectTimeout=10 \
        "$GOV_DIR/mirage-thermal-governor.py" \
        "$GOV_DIR/mirage-thermal-governor.service" \
        "${SSH_USER}@${h}:/tmp/"
      ssh -o BatchMode=yes -o ConnectTimeout=10 "${SSH_USER}@${h}" '
        sudo -n install -m 755 /tmp/mirage-thermal-governor.py /usr/local/sbin/mirage-thermal-governor.py
        sudo -n install -m 644 /tmp/mirage-thermal-governor.service /etc/systemd/system/mirage-thermal-governor.service
        rm -f /tmp/mirage-thermal-governor.py /tmp/mirage-thermal-governor.service
        sudo -n systemctl daemon-reload
        sudo -n systemctl enable --now mirage-thermal-governor.service
      '
    done
    echo "✅ 全部节点已启用 GPU 温控保护！"
    ;;
  *)
    echo "未知操作: $ACTION（运行 ./scripts/deploy.sh --help 查看用法）" >&2
    exit 2
    ;;
esac
