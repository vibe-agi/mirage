#!/bin/bash
# arm.sh LABEL "ENV=V ENV2=V2" : one A/B arm on the live service: recreate the containers with the conf plus extra
# rank env (empty: the conf as is, i.e. the production control), one warm-up harness run, then 3 clean harness
# runs (clean_runs.py) and 2 clean sampled runs (sampled_runs.py). Same binary, env switches only; restore
# production at the end with an arm whose extra env is "" (or redeploy.sh restart). Writes the arm's conf next to
# the scratch logs in ${AR_TMP:-/tmp}/arm-LABEL.conf. CONF (default ops/production.conf) is the base.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
label=${1:?label}; extra=${2:-}
base=${CONF:-$HERE/../ops/production.conf}
conf=${AR_TMP:-/tmp}/arm-$label.conf
python3 - "$base" "$conf" "$extra" <<'PY'
import re, sys
src, dst, extra = sys.argv[1:4]
s = open(src).read()
if extra.strip():
    m = re.search(r"^EXTRA_RANK_ENV=\((.*?)\)$", s, re.M)
    assert m, "EXTRA_RANK_ENV not found"
    s = s[:m.start()] + "EXTRA_RANK_ENV=(" + m.group(1) + " " + extra + ")" + s[m.end():]
open(dst, "w").write(s)
PY
t0=$(date +%s)
CONF=$conf bash "$HERE/redeploy.sh" restart 2>&1 | grep -E "ready|fail" | tail -1
echo "arm $label: restart $(( $(date +%s) - t0 )) s, extra env: ${extra:-(none)}"
cd "$HERE"
python3 clean_runs.py "$label-warm" 1 "warm-up after restart" | grep summary >/dev/null
python3 clean_runs.py "$label" 3 "arm: ${extra:-production}" | grep summary
python3 sampled_runs.py "s-$label" 2
