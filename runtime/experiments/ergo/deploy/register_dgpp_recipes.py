#!/usr/bin/env python3
"""Register Mirage dgpp EXL3 artifacts & recipes into a miraged HTTP endpoint or local store."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def post_json(base_url: str, path: str, payload: dict) -> dict:
    url = base_url.rstrip("/") + path
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(len(raw)),
            "X-Mirage-Control": "1",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    p = argparse.ArgumentParser(description="Register dgpp EXL3 recipes in miraged")
    p.add_argument("--catalog", default=str(Path(__file__).with_name("recipes_dgpp_exl3.json")))
    p.add_argument("--miraged-url", default="http://100.64.0.10:18980")
    p.add_argument("--binary-sha256", default="", help="Override engine_release artifact SHA256")
    p.add_argument("--binary-size", type=int, default=0, help="Override engine_release artifact byte size")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cat = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    for art in cat["artifacts"]:
        payload = dict(art)
        if payload["artifact_id"] == "art-dgpp-serve-nccl":
            if args.binary_sha256:
                payload["sha256"] = args.binary_sha256
            if args.binary_size > 0:
                payload["size_bytes"] = args.binary_size
        if args.dry_run:
            print(f"[dry-run] POST /api/artifacts {payload['artifact_id']}")
        else:
            res = post_json(args.miraged_url, "/api/artifacts", payload)
            art_obj = res.get("artifact") if isinstance(res.get("artifact"), dict) else res
            print(f"artifact {payload['artifact_id']}: {art_obj.get('acceptance_status', 'ok')}")

    for rcp in cat["recipes"]:
        if args.dry_run:
            print(f"[dry-run] POST /api/recipes {rcp['recipe_id']}")
        else:
            res = post_json(args.miraged_url, "/api/recipes", rcp)
            rcp_obj = res.get("recipe") if isinstance(res.get("recipe"), dict) else res
            adm = (rcp_obj.get("admission") or {})
            print(f"recipe {rcp['recipe_id']}: admitted={adm.get('admitted')} ({adm.get('reason')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
