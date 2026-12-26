#!/usr/bin/env bash
# Deploy, update, inspect, or remove `miraged` (+ `miraged-autorestore.service`) on a hub Spark.
#
#   miraged/install.sh install CLUSTER.json HUB [PORT]
#   miraged/install.sh update  CLUSTER.json HUB [PORT]
#   miraged/install.sh status  CLUSTER.json HUB [PORT]
#   miraged/install.sh remove  CLUSTER.json HUB
#
# Supports side-by-side validation on e.g. PORT=18981 before cutting over 18980.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ACTION=${1:?usage: install.sh install|update|status|remove CLUSTER.json HUB [PORT]}
CLUSTER=${2:?cluster.json path}
HUB=${3:?hub hostname}
PORT=${4:-18980}
GATEWAY_PORT=${GATEWAY_PORT:-18970}

USER_=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['ssh_user'])" "$CLUSTER")
HOSTS=$(python3 -c "import json,sys; print(' '.join(m['host'] for m in json.load(open(sys.argv[1]))['machines']))" "$CLUSTER")
case " $HOSTS " in *" $HUB "*) ;; *) echo "install.sh: $HUB not in $CLUSTER ($HOSTS)" >&2; exit 2;; esac

DEST="/home/$USER_/miraged"
DATA="/data/mirage/miraged"
UNIT="miraged.service"
RESTORE_UNIT="miraged-autorestore.service"

on() { local h=$1; shift; ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$USER_@$h" "$@"; }

detect_hub_ip() {
  on "$HUB" 'ip=$(tailscale ip -4 2>/dev/null | head -n 1 || true); if [ -n "$ip" ]; then printf "%s\n" "$ip"; else hostname -I | awk "{print \$1}"; fi'
}

copy_files() {
  on "$HUB" "mkdir -p $DEST/miraged/ui/vendor $DATA/logs"
  tar -C "$HERE" -cf - \
    __init__.py __main__.py config.py store.py probe.py telemetry.py leases.py \
    models.py exl3.py exl3_repack.py tenants.py pricing.py anthropic_compat.py reasoning_guard.py gateway.py runtime.py jobs.py gates.py \
    evolution.py evo_pipeline.py expert_memory.py ergo_dspark_trainer.py router_telemetry.py trajectory_rsi.py daemon.py http_api.py cli.py autorestore.py \
    ui/index.html ui/app.css ui/app.js \
    ui/vendor/uPlot.iife.min.js ui/vendor/uPlot.min.css ui/vendor/uPlot.LICENSE \
    | ssh -o BatchMode=yes "$USER_@$HUB" "tar -C $DEST/miraged -xf -"
  scp -q -o BatchMode=yes "$CLUSTER" "$USER_@$HUB:$DEST/cluster.json"
}

trust_ssh() {
  on "$HUB" 'test -f ~/.ssh/id_ed25519 || ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C miraged@$(hostname)'
  local pub; pub=$(on "$HUB" 'cat ~/.ssh/id_ed25519.pub')
  for h in $HOSTS; do
    [ "$h" = "$HUB" ] && continue
    if ! on "$h" "grep -qxF '$pub' ~/.ssh/authorized_keys 2>/dev/null"; then
      on "$h" "mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '$pub' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
    fi
    if ! on "$HUB" "ssh-keygen -F $h >/dev/null"; then
      on "$HUB" "ssh-keyscan -T 5 -t ed25519 $h 2>/dev/null >> ~/.ssh/known_hosts"
    fi
    on "$HUB" "ssh -n -o BatchMode=yes -o ConnectTimeout=5 $USER_@$h true"
  done
}

install_units() {
  local addr; addr=$(detect_hub_ip)
  local ro_flag=""
  [ "${READ_ONLY:-0}" = "1" ] && ro_flag=" --read-only"
  local gw_flags=""
  if [ "$GATEWAY_PORT" != "0" ]; then
    gw_flags=" --gateway-listen $addr:$GATEWAY_PORT --upstream-key-file $DATA/upstream.key"
  fi
  ssh -o BatchMode=yes "$USER_@$HUB" "mkdir -p ~/.config/systemd/user && cat > ~/.config/systemd/user/$UNIT" <<EOF
[Unit]
Description=Mirage Control Plane (http://$addr:$PORT)
After=network-online.target
StartLimitIntervalSec=0

[Service]
WorkingDirectory=$DEST
ExecStart=/usr/bin/python3 -m miraged serve --cluster $DEST/cluster.json --db $DATA/miraged.db --log-dir $DATA/logs --listen $addr:$PORT$gw_flags$ro_flag
Restart=always
RestartSec=5
Nice=10
MemoryMax=300M

[Install]
WantedBy=default.target
EOF

  if [ "${READ_ONLY:-0}" != "1" ]; then
    ssh -o BatchMode=yes "$USER_@$HUB" "cat > ~/.config/systemd/user/$RESTORE_UNIT" <<EOF
[Unit]
Description=Mirage Boot Auto-Restore (via miraged desired_serving)
After=$UNIT
StartLimitIntervalSec=0

[Service]
Type=oneshot
TimeoutStartSec=1800
WorkingDirectory=$DEST
Environment=MIRAGED_HUB=http://$addr:$PORT
Environment=MIRAGED_CLUSTER=$DEST/cluster.json
ExecStart=/usr/bin/python3 -m miraged.autorestore

[Install]
WantedBy=default.target
EOF
    on "$HUB" "systemctl --user daemon-reload && systemctl --user enable $UNIT $RESTORE_UNIT && systemctl --user restart $UNIT"
  else
    on "$HUB" "systemctl --user daemon-reload && systemctl --user restart $UNIT"
  fi
  echo "Mirage Studio: http://$addr:$PORT  (http://$HUB:$PORT)"
}

status() {
  local addr; addr=$(detect_hub_ip)
  on "$HUB" "systemctl --user is-active $UNIT; systemctl --user show $UNIT -p MemoryCurrent; \
    curl -s -m 5 http://$addr:$PORT/api/overview | python3 -c 'import json,sys; d=json.load(sys.stdin); print(\"active:\", d[\"active_recipe_id\"], \"desired:\", (d.get(\"desired_serving\") or {}).get(\"recipe_id\"), \"lease:\", (d.get(\"lease\") or {}).get(\"kind\"), \"alerts:\", len(d[\"alerts\"]))'"
}

case "$ACTION" in
  install)
    on "$HUB" 'loginctl show-user $(id -un) -p Linger' | grep -F 'Linger=yes' >/dev/null \
      || { echo "install.sh: enable linger first: sudo loginctl enable-linger $USER_" >&2; exit 1; }
    copy_files; trust_ssh; install_units; sleep 3; status ;;
  update) copy_files; on "$HUB" "systemctl --user restart $UNIT"; sleep 3; status ;;
  status) status ;;
  remove)
    on "$HUB" "systemctl --user disable --now $UNIT $RESTORE_UNIT 2>/dev/null || true; rm -f ~/.config/systemd/user/$UNIT ~/.config/systemd/user/$RESTORE_UNIT; systemctl --user daemon-reload"
    echo "removed $UNIT and $RESTORE_UNIT (data kept at $DATA)" ;;
  *) echo "usage: install.sh install|update|status|remove CLUSTER.json HUB [PORT]" >&2; exit 2 ;;
esac
