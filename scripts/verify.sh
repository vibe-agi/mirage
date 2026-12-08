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
print(f"  cluster={d[\"cluster\"][\"name\"]} active={d.get(\"active_recipe_id\")} health={h.get(\"status\")} alerts={len(d.get(\"alerts\") or [])}")
print(f"  nvme_endurance_level={de.get(\"level\")} proc_writes={de.get(\"process_write_mb\")}MB ram_pts={de.get(\"ram_points_buffered\")}")
for n in d.get("hosts") or []:
    g = n.get("gpu") or {}; m = n.get("mem") or {}; dk = n.get("disk") or {}
    print(f"  - {n[\"host\"]:12s} online={n[\"online\"]} gpu={g.get(\"temp_c\")}C mem_free={m.get(\"available_gib\")}GiB disk_free={dk.get(\"root_free_gib\")}GiB")
'

echo "=== 2. Multi-Tenant API Gateway (/health) ==="
curl -fsS "$GW_URL/health" | python3 -c '
import json, sys
d = json.load(sys.stdin)
gw = d.get("gateway") or {}
print(f"  gateway={d.get(\"status\")} url={gw.get(\"openai_base_url\")} upstream={gw.get(\"upstream\")} key_ok={gw.get(\"upstream_key_configured\")}")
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
