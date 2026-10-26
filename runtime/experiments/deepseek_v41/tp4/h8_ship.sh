#!/bin/bash
# D4 H8: ship bc70's FP8-head drafter files (h8_bc70.sh dspark 0 1 2 3 / src) to the four hosts over
# the ring (the m12_ship.sh transport: bc70 serves on its two ring links, spark-33bb and spark-c4e4
# fetch, spark-c4e4 relays rank 0's tar to spark-2a59). Runs from the operator's machine in a window;
# every file is sha256-checked on arrival.
#
#   h8_ship.sh
#
# Per host it writes only $DST (/home/null/tp4-dspark-h8/ship): rank$r-dspark-h8.tar(.sha256)
# (~2.4 GB) and h8-src.tgz(.sha256). CPU/disk/network only. Then run h8_host.sh RANK on every host.
set -euo pipefail
SHIP=${SHIP:-/home/null/tp4-agents/d1/h8/ship}   # on bc70 (h8_bc70.sh)
DST=${DST:-/home/null/tp4-dspark-h8/ship}        # on every host
PORT=${PORT:-47813}
sshn() { ssh -n -o BatchMode=yes "null@$1" "${@:2}"; }

files_for() { echo "rank$1-dspark-h8.tar rank$1-dspark-h8.tar.sha256 h8-src.tgz h8-src.tgz.sha256"; }
check_bc70() {
  for r in 0 1 2 3; do sshn spark-bc70 "cd $SHIP && sha256sum -c --quiet rank$r-dspark-h8.tar.sha256" ||
    { echo "bc70: rank$r tar digest differs" >&2; exit 1; }; done
  sshn spark-bc70 "cd $SHIP && sha256sum -c --quiet h8-src.tgz.sha256" || { echo "bc70: h8-src.tgz missing" >&2; exit 1; }
}
for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do
  if sshn "$h" "docker ps --format '{{.Names}}' | grep -q mirage-tp4"; then echo "$h: a rank container is up: run in a window" >&2; exit 3; fi
done
serve() {  # host dir ip...
  sshn "$1" "cd $2 && for ip in ${*:3}; do nohup timeout 1800 python3 -m http.server $PORT --bind \$ip >/dev/null 2>&1 & done; sleep 1"
}
# The bracket keeps pkill from matching the remote shell running this very command.
stop_serving() { for h in spark-bc70 spark-c4e4; do sshn "$h" "pkill -f 'http.server ${PORT%?}[${PORT: -1}]' || true"; done; }
fetch() {  # host ip files...
  local host=$1 ip=$2; shift 2
  sshn "$host" "set -e; mkdir -p $DST; cd $DST; for f in $*; do curl -sf --noproxy '*' -m 1500 -o \$f.part http://$ip:$PORT/\$f && mv \$f.part \$f; done
    for s in *.sha256; do sha256sum -c --quiet \$s; done; echo $host: \$(ls | tr '\n' ' ')"
}

trap stop_serving EXIT
check_bc70
sshn spark-bc70 "set -e; mkdir -p $DST; for f in $(files_for 2); do cp -p $SHIP/\$f $DST/\$f; done; cd $DST; for s in *.sha256; do sha256sum -c --quiet \$s; done; echo spark-bc70: \$(ls | tr '\n' ' ')"
serve spark-bc70 "$SHIP" 10.10.23.31 10.10.34.31
fetch spark-33bb 10.10.23.31 $(files_for 1)
fetch spark-c4e4 10.10.34.31 $(files_for 3) rank0-dspark-h8.tar rank0-dspark-h8.tar.sha256
serve spark-c4e4 "$DST" 10.10.14.41
fetch spark-2a59 10.10.14.41 $(files_for 0)
sshn spark-c4e4 "rm -f $DST/rank0-dspark-h8.tar $DST/rank0-dspark-h8.tar.sha256"
echo "shipped: every host holds its rank's tar and h8-src.tgz under $DST; next: h8_host.sh RANK on each"
