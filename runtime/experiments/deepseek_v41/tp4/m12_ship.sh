#!/bin/bash
# M12: ship bc70's prepared files to the four hosts over the ring (docs/plans/deepseek-v41-dspark-m12-bf16-head.md).
# Runs from the operator's machine (ssh to every host; the bulk goes over the ring links by HTTP, as
# redeploy.sh release step 1: bc70 serves on its two ring links, spark-33bb and spark-c4e4 fetch,
# spark-c4e4 relays rank 0's tar to spark-2a59). Every file is sha256-checked on arrival.
#
#   m12_ship.sh            (after m12_bc70.sh dspark 0 1 2 3 / stages / src)
#
# Per host it writes only $DST (/home/null/tp4-dspark-m12/ship): rank$r-dspark-m12.tar(.sha256)
# (~2.5 GB), m12-src.tgz(.sha256), m12-digests.txt, and unpacks m12-src.tgz to $HOST_SRC on the three
# other hosts when absent. CPU/disk/network only.
set -euo pipefail
SHIP=${SHIP:-/home/null/tp4-agents/m12/ship}     # on bc70 (m12_bc70.sh)
DST=${DST:-/home/null/tp4-dspark-m12/ship}       # on every host
PORT=${PORT:-47812}
HOST_SRC=${HOST_SRC:-/home/null/tp4-agents/m12/src}   # the M12 tree each host runs m12_host.sh from
                                                     # (bc70: the build tree already there)
sshn() { ssh -n -o BatchMode=yes "null@$1" "${@:2}"; }

files_for() { echo "rank$1-dspark-m12.tar rank$1-dspark-m12.tar.sha256 m12-src.tgz m12-src.tgz.sha256 m12-digests.txt"; }
check_bc70() {
  for r in 0 1 2 3; do sshn spark-bc70 "cd $SHIP && sha256sum -c --quiet rank$r-dspark-m12.tar.sha256" ||
    { echo "bc70: rank$r tar digest differs" >&2; exit 1; }; done
  sshn spark-bc70 "cd $SHIP && sha256sum -c --quiet m12-src.tgz.sha256 && test -s m12-digests.txt" || { echo "bc70: src/digests missing" >&2; exit 1; }
}
serve() {  # host dir ip...
  sshn "$1" "cd $2 && for ip in ${*:3}; do nohup timeout 1800 python3 -m http.server $PORT --bind \$ip >/dev/null 2>&1 & done; sleep 1"
}
# The bracket keeps pkill from matching the remote shell running this very command.
stop_serving() { for h in spark-bc70 spark-c4e4; do sshn "$h" "pkill -f 'http.server ${PORT%?}[${PORT: -1}]' || true"; done; }
fetch() {  # host ip files...
  local host=$1 ip=$2; shift 2
  sshn "$host" "set -e; mkdir -p $DST; cd $DST; for f in $*; do curl -sf --noproxy '*' -m 1500 -o \$f.part http://$ip:$PORT/\$f && mv \$f.part \$f; done
    for s in *.sha256; do sha256sum -c --quiet \$s; done; echo $host: \$(ls | tr '\n' ' ')
    if [ ! -f $HOST_SRC/src/mirage/adapters/deepseek_v41_tp_profile.py ]; then mkdir -p $HOST_SRC && tar xzf m12-src.tgz -C $HOST_SRC; fi
    grep -q 'TP4_DSPARK_RESERVE_BYTES = 2_649_623_144' $HOST_SRC/src/mirage/adapters/deepseek_v41_tp_profile.py && echo $host: M12 tree at $HOST_SRC"
}

trap stop_serving EXIT
check_bc70
# bc70 (rank 2): a local copy (not a link: the ship dir is bc70's build output)
sshn spark-bc70 "set -e; mkdir -p $DST; for f in $(files_for 2); do cp -p $SHIP/\$f $DST/\$f; done; cd $DST; for s in *.sha256; do sha256sum -c --quiet \$s; done; echo spark-bc70: \$(ls | tr '\n' ' ')"
serve spark-bc70 "$SHIP" 10.10.23.31 10.10.34.31
fetch spark-33bb 10.10.23.31 $(files_for 1)
fetch spark-c4e4 10.10.34.31 $(files_for 3) rank0-dspark-m12.tar rank0-dspark-m12.tar.sha256
serve spark-c4e4 "$DST" 10.10.14.41
fetch spark-2a59 10.10.14.41 $(files_for 0)
sshn spark-c4e4 "rm -f $DST/rank0-dspark-m12.tar $DST/rank0-dspark-m12.tar.sha256"
echo "shipped: every host holds its rank's tar, m12-src.tgz and m12-digests.txt under $DST"
