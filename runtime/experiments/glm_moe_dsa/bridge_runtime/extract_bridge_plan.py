"""Extract the official layer-3 FFN seam from an authenticated complete Plan.

Offline only. No checkpoint, Resident payload, native backend, or route is
invented here. The public complete-Plan validator is the source of truth.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from mirage.errors import MirageError
from mirage.model_package import validate_model_plan

KIND = "glm-moe-dsa-layer3-bridge-plan"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
MAX_ARTIFACT_BYTES = 128 * 1024
NODE_IDS = (
    "layer.3.router_gate",
    "layer.3.router_topk",
    "layer.3.routed_expert",
    "layer.3.shared_expert",
)
VIEW_IDS = frozenset(
    (
        "resident.layer.3.router.weight",
        "resident.layer.3.router.correction_bias",
        "resident.layer.3.shared.gate_up.weight",
        "resident.layer.3.shared.gate_up.inverse_scale",
        "resident.layer.3.shared.down.weight",
        "resident.layer.3.shared.down.inverse_scale",
    )
)


class BridgePlanError(MirageError):
    """The authenticated complete Plan does not close the requested seam."""


def _digest(value: str) -> str:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise BridgePlanError("expected Plan SHA-256 must be lowercase hex")
    return value


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise BridgePlanError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise BridgePlanError(f"non-finite JSON constant: {value}")


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def extract(payload: bytes, expected_plan_sha256: str) -> dict[str, Any]:
    """Validate the *entire* source, then extract without tensor reinterpretation.

    Only seam roles, local liveness, and dependencies crossing the seam change.
    Original rows and source ordinals accompany the executable projection so a
    reviewer can distinguish those changes from shape/stride/workspace drift.
    """
    if not 0 < len(payload) <= MAX_SOURCE_BYTES:
        raise BridgePlanError("complete Plan size is outside the bounded reader")
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != _digest(expected_plan_sha256):
        raise BridgePlanError("complete Plan SHA-256 differs")
    try:
        source = json.loads(
            payload, object_pairs_hook=_pairs, parse_constant=_reject_constant
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BridgePlanError(f"complete Plan JSON is malformed: {exc}") from exc
    validation = validate_model_plan(source)
    expected_identity = {
        "model_id": "zai-org/GLM-5.3",
        "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
        "target_sm": "sm_121",
        "checkpoint_storage_dtype": "fp8",
    }
    if any(
        source["identity"][key] != value for key, value in expected_identity.items()
    ):
        raise BridgePlanError("Plan does not bind the pinned official FP8 Target")
    if validation.max_sessions != 1 or not 2 <= validation.max_positions <= 128:
        raise BridgePlanError("Bridge requires one session and 2..128 positions")

    node_set = set(NODE_IDS)
    selected = [
        (index, row)
        for index, row in enumerate(source["nodes"])
        if row["node_id"] in node_set
    ]
    if tuple(row["node_id"] for _, row in selected) != NODE_IDS:
        raise BridgePlanError("four Bridge nodes are missing or out of source order")
    node_ordinals = [index for index, _ in selected]
    if node_ordinals != list(range(node_ordinals[0], node_ordinals[0] + 4)):
        raise BridgePlanError("Bridge nodes are not a contiguous source subgraph")
    nodes = [copy.deepcopy(row) for _, row in selected]
    domains = [
        (index, row)
        for index, row in enumerate(source["routed_domains"])
        if row["router_node_id"] in node_set or row["expert_node_id"] in node_set
    ]
    if (
        len(domains) != 1
        or domains[0][1]["layer_id"] != 3
        or domains[0][1]["router_node_id"] != NODE_IDS[1]
        or domains[0][1]["expert_node_id"] != NODE_IDS[2]
    ):
        raise BridgePlanError("Bridge routed domain does not close")
    used_views = {item for node in nodes for item in node["resident_views"]}
    if used_views != VIEW_IDS:
        raise BridgePlanError(
            "Bridge must retain exactly the six official Resident views"
        )
    view_rows = [
        (index, row)
        for index, row in enumerate(source["resident_operands"])
        if row["view_id"] in used_views
    ]
    used_buffers = {
        item
        for node in nodes
        for role in ("inputs", "outputs", "mutable_state")
        for item in node[role]
    }
    buffer_rows = [
        (index, row)
        for index, row in enumerate(source["buffers"])
        if row["buffer_id"] in used_buffers
    ]
    produced = {
        item: ordinal for ordinal, node in enumerate(nodes) for item in node["outputs"]
    }
    consumed = {item for node in nodes for item in node["inputs"]}
    # External state is retained and marked as needing an explicit fixture;
    # stripping a former writer must never silently turn its value into zero.
    external_state = [
        row["buffer_id"] for _, row in buffer_rows if row["storage"] == "session-state"
    ]
    external_inputs = [
        row["buffer_id"]
        for _, row in buffer_rows
        if row["buffer_id"] in consumed
        and row["buffer_id"] not in produced
        and row["buffer_id"] not in external_state
    ]
    bridge_outputs = list(nodes[-1]["outputs"])
    if external_inputs != ["activation.layer.3.ffn_input"] or bridge_outputs != [
        "activation.layer.3.ffn_output"
    ]:
        raise BridgePlanError("Bridge external FFN input/output seam differs")

    cut_dependencies: list[dict[str, str]] = []
    for node in nodes:
        for dependency in node["dependencies"]:
            if dependency not in node_set:
                cut_dependencies.append(
                    {"node_id": node["node_id"], "dependency": dependency}
                )
        node["dependencies"] = [
            item for item in node["dependencies"] if item in node_set
        ]
    buffers = []
    for _, original in buffer_rows:
        row = copy.deepcopy(original)
        key = row["buffer_id"]
        if key in external_inputs:
            row["storage"], row["initialization"] = "input", "caller"
        elif key in bridge_outputs:
            row["storage"], row["initialization"] = "output", "undefined"
        uses = [
            ordinal
            for ordinal, node in enumerate(nodes)
            if key in node["inputs"] or key in node["mutable_state"]
        ]
        if key in bridge_outputs:
            uses.append(len(nodes))
        if not uses:
            raise BridgePlanError(f"Bridge buffer is not consumed: {key}")
        row["live_from"] = produced.get(key, 0)
        row["live_through"] = max(row["live_from"], *uses)
        buffers.append(row)

    artifact = {
        "schema_version": 1,
        "kind": KIND,
        "status": "extracted-not-executed",
        "source_plan_sha256": actual_sha256,
        "source_plan_bytes": len(payload),
        "source_ordinals": {
            "nodes": node_ordinals,
            "buffers": [index for index, _ in buffer_rows],
            "resident_operands": [index for index, _ in view_rows],
            "routed_domain": domains[0][0],
        },
        "source_rows": {
            "nodes": [row for _, row in selected],
            "buffers": [row for _, row in buffer_rows],
            "resident_operands": [row for _, row in view_rows],
        },
        "boundary": {
            "input_buffers": external_inputs,
            "output_buffers": bridge_outputs,
            "state_fixture_buffers": external_state,
            "cut_dependencies": cut_dependencies,
        },
        "projection": {
            "identity": source["identity"],
            "limits": source["limits"],
            "buffers": buffers,
            "resident_operands": [row for _, row in view_rows],
            "nodes": nodes,
            "routed_domains": [domains[0][1]],
            "output_buffers": bridge_outputs,
        },
    }
    if len(_canonical(artifact)) > MAX_ARTIFACT_BYTES:
        raise BridgePlanError("extracted Bridge artifact exceeds its size limit")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new artifact file; existing files are never replaced",
    )
    args = parser.parse_args()
    try:
        with args.plan.open("rb") as stream:
            payload = stream.read(MAX_SOURCE_BYTES + 1)
        artifact = extract(payload, args.expected_plan_sha256)
        encoded = _canonical(artifact)
        with args.output.open("xb") as stream:
            stream.write(encoded)
        print(
            json.dumps(
                {
                    "status": "extracted-not-executed",
                    "artifact_sha256": hashlib.sha256(encoded).hexdigest(),
                    "artifact_bytes": len(encoded),
                    "source_plan_sha256": artifact["source_plan_sha256"],
                },
                sort_keys=True,
            )
        )
    except (OSError, MirageError) as exc:
        parser.exit(1, f"Bridge extraction failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
