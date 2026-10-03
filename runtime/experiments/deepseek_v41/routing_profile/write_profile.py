#!/usr/bin/env python3
"""Write the prewarm popularity profile the V4.1 Expert store (V7) consumes.

Schema "mirage-expert-profile-v1" (agreed with V7): one JSON file for both owners; for each owner,
`order` lists all 7,680 (layer, global expert_id) keys of its Expert-ID range in descending prewarm
priority (ties by key ascending) and `weight` the matching normalized routing frequency. The store
prewarms the first `prewarm_blocks` keys of the owner entry whose [expert_id_begin, expert_id_end)
equals its pool range; the other fields are informational.

Weighting: "all" (every traced token), "decode" (decode steps only) or "mixed:W" (all + W x decode).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import arena_replay as ar
import trace_data as td

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"


def counts_for(segments, owner: int, weighting: str) -> np.ndarray:
    if weighting in ("all", "decode"):
        return ar.popularity(segments, owner, weighting)
    if weighting.startswith("mixed:"):
        w = float(weighting.split(":", 1)[1])
        all_counts = ar.popularity(segments, owner, "all")
        decode = ar.popularity(segments, owner, "decode")
        return np.where(all_counts >= 0, all_counts + w * np.maximum(decode, 0), -1.0)
    raise ValueError(f"unknown weighting {weighting}")


def build(segments, weighting: str, source: dict, recommended: dict | None) -> dict:
    owners = []
    for owner in (0, 1):
        counts = counts_for(segments, owner, weighting)
        order = ar.profile_order(counts)
        total = float(sum(counts[k] for k in order)) or 1.0
        owners.append(
            {
                "owner": owner,
                "expert_id_begin": owner * td.OWNER_EXPERTS,
                "expert_id_end": (owner + 1) * td.OWNER_EXPERTS,
                "order": [[k // td.EXPERTS, k % td.EXPERTS] for k in order],
                "weight": [round(float(counts[k]) / total, 9) for k in order],
            }
        )
        keys = {tuple(pair) for pair in owners[-1]["order"]}
        assert len(keys) == td.LAYERS * td.OWNER_EXPERTS
        assert all(owner * 192 <= e < owner * 192 + 192 for _, e in keys)
    profile = {
        "schema": "mirage-expert-profile-v1",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layers": td.LAYERS,
        "experts_per_layer": td.EXPERTS,
        "owner_expert_count": td.OWNER_EXPERTS,
        "source": dict(source, weighting=weighting),
        "owners": owners,
    }
    if recommended:
        profile["recommended_slots"] = recommended
    return profile


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--weighting", default="all")
    parser.add_argument("--recommended", default="", help="owner0=S0,owner1=S1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    windows = td.load_windows(args.trace, args.windows)
    segments = td.session_segments(windows)
    tokens = int(sum(len(s.roles) for s in segments))
    decode = int(sum(td.decode_mask(s.roles).sum() for s in segments))
    source = {
        "corpus": "v10 Claude-Code-like windows (M9 Claude Code 2.1.283 sessions + this project's "
        "Claude Code subagent sessions), official V4.1 encoding.py + tokenizer",
        "windows": len(windows),
        "sessions": len({s.session for s in segments}),
        "tokens": tokens,
        "decode_tokens": decode,
    }
    recommended = (
        dict(item.split("=") for item in args.recommended.split(","))
        if args.recommended
        else None
    )
    if recommended:
        recommended = {k: int(v) for k, v in recommended.items()}
    profile = build(segments, args.weighting, source, recommended)
    payload = json.dumps(profile, sort_keys=True, separators=(",", ":")) + "\n"
    args.out.write_text(payload)
    print(
        f"{args.out}: {len(payload)} bytes sha256 {hashlib.sha256(payload.encode()).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
