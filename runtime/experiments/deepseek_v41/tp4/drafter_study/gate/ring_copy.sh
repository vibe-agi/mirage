#!/bin/bash
# Copy d1/rel/{serve,target.json} from bc70 to every host over the ring (port 47812, own dir).
set -eu
REL=/home/null/tp4-agents/d1/rel
sha_s=$(ssh -o BatchMode=yes null@spark-bc70 "sha256sum $REL/serve | cut -d' ' -f1")
sha_t=$(ssh -o BatchMode=yes null@spark-bc70 "sha256sum $REL/target.json | cut -d' ' -f1")
serve_on() { ssh -o BatchMode=yes "null@$1" "cd $REL && for ip in $2; do nohup timeout 600 python3 -m http.server 47812 --bind \$ip >/dev/null 2>&1 & done; sleep 1"; }
fetch() { ssh -o BatchMode=yes "null@$1" "mkdir -p $REL && for f in serve target.json; do curl -sf --noproxy '*' -m 300 -o $REL/\$f http://$2:47812/\$f; done; chmod 755 $REL/serve; sha256sum $REL/serve $REL/target.json | cut -d' ' -f1 | tr '\n' ' '"; }
serve_on spark-bc70 "10.10.23.31 10.10.34.31"
for spec in "spark-33bb 10.10.23.31" "spark-c4e4 10.10.34.31"; do
  set -- $spec
  got=$(fetch "$1" "$2"); [ "$got" = "$sha_s $sha_t " ] || { echo "copy to $1 differs: $got" >&2; exit 1; }
done
serve_on spark-c4e4 "10.10.14.41"
got=$(fetch spark-2a59 10.10.14.41); [ "$got" = "$sha_s $sha_t " ] || { echo "copy to 2a59 differs: $got" >&2; exit 1; }
for h in spark-bc70 spark-c4e4; do ssh -o BatchMode=yes "null@$h" "pkill -f 'http.server 4781[2]' || true"; done
echo "rel on every host serve=$sha_s target=$sha_t"
