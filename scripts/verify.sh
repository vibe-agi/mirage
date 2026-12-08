#!/usr/bin/env bash
# Mirage One-Command Post-Deploy Health & Gateway Verification
set -euo pipefail

HUB_URL="${1:-${MIRAGE_HUB:-http://127.0.0.1:18980}}"
GW_URL="${2:-${HUB_URL/:18980/:18970}}"

echo "=== 1. Control Plane (/api/overview) ==="
curl -fsS "$HUB_URL/api/overview" | python3 -c '
import json, sys
d = json.load(sys.stdin)
h = d.get("health") or {}
de = d.get("disk_endurance") or {}
print("  cluster=%s active=%s health=%s alerts=%d" % (
    d["cluster"]["name"], d.get("active_recipe_id"), h.get("status"), len(d.get("alerts") or [])
))
print("  nvme_endurance_level=%s proc_writes=%sMB ram_pts=%s" % (
    de.get("level"), de.get("process_write_mb"), de.get("ram_points_buffered")
))
for n in d.get("hosts") or []:
    g = n.get("gpu") or {}; m = n.get("mem") or {}; dk = n.get("disk") or {}
    print("  - %-12s online=%s gpu=%sC mem_free=%sGiB disk_free=%sGiB" % (
        n["host"], n["online"], g.get("temp_c"), m.get("available_gib"), dk.get("root_free_gib")
    ))
'

echo "=== 2. Multi-Tenant API Gateway (/health) ==="
curl -fsS "$GW_URL/health" | python3 -c '
import json, sys
d = json.load(sys.stdin)
gw = d.get("gateway") or {}
print("  gateway=%s url=%s upstream=%s key_ok=%s" % (
    d.get("status"), gw.get("openai_base_url"), gw.get("upstream"), gw.get("upstream_key_configured")
))
'

echo "=== 3. Gateway Auth Fail-Closed Check (expect HTTP 401) ==="
CODE=$(curl -sS -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer sk-invalid-smoke-check" \
  -H "Content-Type: application/json" \
  "$GW_URL/v1/chat/completions" \
  -d '{"model":"smoke","messages":[{"role":"user","content":"hi"}]}')
if [ "$CODE" = "401" ]; then
  echo "  ✅ Unauthorized token rejected cleanly (HTTP 401)"
else
  echo "  ❌ Expected HTTP 401, got HTTP $CODE" >&2
  exit 1
fi

echo "✅ All Mirage health checks passed!"
