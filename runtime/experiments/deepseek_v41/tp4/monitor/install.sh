#!/usr/bin/env bash
# Install, update or remove the Mirage monitor (collector + dashboard) as a systemd user unit on one hub host.
#
#   monitor/install.sh install CLUSTER.json HUB [PORT]   copy, set up hub->host ssh, start mirage-monitor.service
#   monitor/install.sh update  CLUSTER.json HUB          copy the code again and restart the unit (data kept)
#   monitor/install.sh status  CLUSTER.json HUB          unit state and the dashboard's /api/latest summary
#   monitor/install.sh remove  CLUSTER.json HUB          stop and remove the unit (database kept; delete it by hand)
#   monitor/install.sh enable-switch  CLUSTER.json HUB   create the control token on the hub (switching allowed)
#   monitor/install.sh disable-switch CLUSTER.json HUB   delete it (the dashboard only shows the backends again)
#
# The serving backends come from BACKENDS (default: backends.ours.json next to CLUSTER, when present), copied to the
# hub as backends.json; without it the monitor knows Mirage only. Switching needs the control token
# (~/.config/mirage-monitor/control-token on the hub, mode 600); install and update never create it, and the token is
# never printed: read it on the hub (ssh HUB cat ~/.config/mirage-monitor/control-token) and paste it into the page.
#
# Run from the operator machine (it needs ssh to every host). Nothing runs on the other hosts except the probe the
# hub streams over ssh (python3 from stdin, no files). The hub's ssh key is added to each host's authorized_keys and
# the hosts' keys to the hub's known_hosts; both are reported. Data: /data/mirage/monitor/monitor.db on the hub
# (never /tmp: the Sparks wipe it at boot). The dashboard listens on the hub's Tailscale address, port PORT (18980).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ACTION=${1:?usage: install.sh install|update|status|remove|enable-switch|disable-switch CLUSTER.json HUB [PORT]}
CLUSTER=${2:?cluster file}
HUB=${3:?hub host (one of the cluster machines)}
PORT=${4:-18980}
UNIT=mirage-monitor.service
DEST=/home/$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['ssh_user'])" "$CLUSTER")/mirage-monitor
DATA=/data/mirage/monitor
BACKENDS=${BACKENDS:-$(dirname "$CLUSTER")/backends.ours.json}
TOKEN=.config/mirage-monitor/control-token
USER_=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['ssh_user'])" "$CLUSTER")
HOSTS=$(python3 -c "import json,sys; print(' '.join(m['host'] for m in json.load(open(sys.argv[1]))['machines']))" "$CLUSTER")
case " $HOSTS " in *" $HUB "*) ;; *) echo "install.sh: $HUB is not a machine of $CLUSTER ($HOSTS)" >&2; exit 2;; esac
on() { local h=$1; shift; ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$USER_@$h" "$@"; }

copy() {
  on "$HUB" "mkdir -p $DEST/static $DATA"
  tar -C "$HERE" -cf - collector.py probe.py index.html static/uPlot.iife.min.js static/uPlot.min.css static/uPlot.LICENSE \
    | ssh -o BatchMode=yes "$USER_@$HUB" "tar -C $DEST -xf -"
  scp -q -o BatchMode=yes "$CLUSTER" "$USER_@$HUB:$DEST/cluster.json"
  if [ -f "$BACKENDS" ]; then
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['schema']=='mirage.backends.v1'" "$BACKENDS"
    scp -q -o BatchMode=yes "$BACKENDS" "$USER_@$HUB:$DEST/backends.json"
    echo "backends: $BACKENDS -> $HUB:$DEST/backends.json"
  else
    on "$HUB" "rm -f $DEST/backends.json"
    echo "backends: none ($BACKENDS absent): Mirage only"
  fi
}

trust() {
  # hub key -> every other host's authorized_keys; every other host's key -> hub's known_hosts
  on "$HUB" 'test -f ~/.ssh/id_ed25519 || ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C mirage-monitor@$(hostname)'
  local pub; pub=$(on "$HUB" 'cat ~/.ssh/id_ed25519.pub')
  for h in $HOSTS; do
    [ "$h" = "$HUB" ] && continue
    if on "$h" "grep -qxF '$pub' ~/.ssh/authorized_keys 2>/dev/null"; then
      echo "  $h: hub key already authorized"
    else
      on "$h" "mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '$pub' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
      echo "  $h: hub key added to authorized_keys"
    fi
    if on "$HUB" "ssh-keygen -F $h >/dev/null"; then
      echo "  $h: already in hub known_hosts"
    else
      on "$HUB" "ssh-keyscan -T 5 -t ed25519 $h 2>/dev/null >> ~/.ssh/known_hosts"
      echo "  $h: host key added to hub known_hosts"
    fi
    on "$HUB" "ssh -n -o BatchMode=yes -o ConnectTimeout=5 $USER_@$h true" \
      || { echo "install.sh: the hub cannot ssh to $h" >&2; exit 1; }
  done
}

unit() {
  local addr; addr=$(on "$HUB" 'tailscale ip -4 | head -1')
  ssh -o BatchMode=yes "$USER_@$HUB" "mkdir -p ~/.config/systemd/user && cat > ~/.config/systemd/user/$UNIT" <<EOF
[Unit]
Description=Mirage monitor: host + service metrics and dashboard (http://$addr:$PORT)
After=network-online.target

[Service]
ExecStart=/usr/bin/python3 $DEST/collector.py --cluster $DEST/cluster.json --db $DATA/monitor.db --listen $addr:$PORT
Restart=always
RestartSec=10
# Small and low priority: it shares the host with a serving rank.
Nice=10
MemoryMax=300M

[Install]
WantedBy=default.target
EOF
  on "$HUB" "systemctl --user daemon-reload && systemctl --user enable --now $UNIT"
  echo "dashboard: http://$addr:$PORT  (also http://$HUB:$PORT over Tailscale DNS)"
}

status() {
  on "$HUB" "systemctl --user is-active $UNIT; systemctl --user show $UNIT -p MemoryCurrent; \
    curl -s -m 5 http://\$(tailscale ip -4 | head -1):$PORT/api/latest | python3 -c 'import json,sys; d=json.load(sys.stdin); print(\"alerts:\", [a[\"what\"] for a in d[\"alerts\"]]); print(\"journal:\", d[\"journal\"]); b=d.get(\"backend\") or {}; print(\"backend:\", (b.get(\"status\") or {}).get(\"active\"), \"switching allowed:\", b.get(\"control\"))'"
}

case "$ACTION" in
  install)
    on "$HUB" 'loginctl show-user $(id -un) -p Linger' | grep -q yes \
      || { echo "install.sh: lingering is off for $USER_ on $HUB (the unit would stop at logout): sudo loginctl enable-linger $USER_" >&2; exit 1; }
    copy; echo "ssh trust:"; trust; unit; sleep 15; status ;;
  update) copy; on "$HUB" "systemctl --user restart $UNIT"; sleep 15; status ;;
  status) status ;;
  enable-switch)
    on "$HUB" "umask 077; mkdir -p \$(dirname ~/$TOKEN); test -s ~/$TOKEN || head -c 32 /dev/urandom | base64 | tr -d '/+=\n' > ~/$TOKEN; chmod 600 ~/$TOKEN"
    echo "switching enabled: control token in $HUB:~/$TOKEN (read it there; it is not printed)" ;;
  disable-switch)
    on "$HUB" "rm -f ~/$TOKEN"
    echo "switching disabled on $HUB" ;;
  remove) on "$HUB" "systemctl --user disable --now $UNIT; rm -f ~/.config/systemd/user/$UNIT; systemctl --user daemon-reload"
          echo "removed $UNIT on $HUB; kept $DEST and $DATA" ;;
  *) echo "usage: install.sh install|update|status|remove|enable-switch|disable-switch CLUSTER.json HUB [PORT]" >&2; exit 2 ;;
esac
