"""Export every pinned Resident shared Expert into one Worker pack."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).resolve().parent.parent)]

from mirage.errors import MirageError
from mirage.model_package import _parse_resident_index, _validate_model_plan_internal
from export_attention_output_tp_rank1 import (
    ExportError,
    _SafeReader,
    _destination,
    _publish,
    _read_metadata,
    _safe_child,
    _safe_path,
    _sha256,
    _source_view,
    _write_all,
)


PACK = "shared_experts.pack"
RECEIPT = "receipt.json"
KERNEL_ID = "glm_moe_dsa.fp8_shared_expert.v1"
ROLES = (
    "gate_up.weight",
    "gate_up.inverse_scale",
    "down.weight",
    "down.inverse_scale",
)
_VIEW = re.compile(
    r"resident\.layer\.(0|[1-9][0-9]*)\.shared\."
    r"(gate_up|down)\.(weight|inverse_scale)\Z"
)
_NODE = re.compile(r"layer\.(0|[1-9][0-9]*)\.shared_expert\Z")
_ZEROES = bytes(1024 * 1024)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ExportError("Resident shared-Expert Worker export: " + message)


def _views_by_layer(
    views: dict[str, dict[str, object]], label: str
) -> dict[int, dict[str, dict[str, object]]]:
    result: dict[int, dict[str, dict[str, object]]] = {}
    for view_id, view in views.items():
        match = _VIEW.fullmatch(view_id)
        if match is None:
            continue
        layer = int(match.group(1))
        role = f"{match.group(2)}.{match.group(3)}"
        roles = result.setdefault(layer, {})
        _require(role not in roles, f"duplicate {label} layer {layer} {role}")
        roles[role] = view
    _require(result, f"{label} has no shared-Expert views")
    for layer, roles in result.items():
        _require(
            tuple(role for role in ROLES if role in roles) == ROLES
            and len(roles) == len(ROLES),
            f"{label} layer {layer} shared-Expert view closure differs",
        )
    return result


def _same_descriptor(
    plan: dict[str, object], resident: dict[str, object], label: str
) -> None:
    for field in (
        "view_id",
        "dtype",
        "element_bytes",
        "shape",
        "element_strides",
        "bytes",
    ):
        resident_value = resident["length"] if field == "bytes" else resident[field]
        _require(plan[field] == resident_value, f"{label} Plan/Resident {field} differs")


def _matrix(view: dict[str, object], role: str, layer: int) -> tuple[int, int]:
    shape = view["shape"]
    _require(
        isinstance(shape, list) and len(shape) == 2,
        f"layer {layer} {role} is not a matrix",
    )
    rows, columns = int(shape[0]), int(shape[1])
    if role.endswith("weight"):
        _require(
            view["dtype"] == "fp8_e4m3"
            and view["element_bytes"] == 1
            and view["element_strides"] == [columns, 1]
            and view["length"] == rows * columns,
            f"layer {layer} {role} is not contiguous FP8",
        )
    else:
        _require(
            view["dtype"] == "int32"
            and view["element_bytes"] == 4
            and view["element_strides"] == [1, rows]
            and view["length"] == rows * columns * 4,
            f"layer {layer} {role} is not column-major INT32",
        )
    return rows, columns


def _geometry(views: dict[str, dict[str, object]], layer: int) -> None:
    gate_rows, hidden = _matrix(views[ROLES[0]], ROLES[0], layer)
    _require(gate_rows % 2 == 0, f"layer {layer} gate/up rows must be even")
    intermediate = gate_rows // 2
    gate_scale = _matrix(views[ROLES[1]], ROLES[1], layer)
    down = _matrix(views[ROLES[2]], ROLES[2], layer)
    down_scale = _matrix(views[ROLES[3]], ROLES[3], layer)
    _require(
        gate_scale == (gate_rows, (hidden + 511) // 512)
        and down == (hidden, intermediate)
        and down_scale == (hidden, (intermediate + 511) // 512),
        f"layer {layer} shared-Expert operand geometry differs",
    )


def _inventory(
    plan: dict[str, object], resident: dict[str, object]
) -> list[dict[str, object]]:
    plan_layers = _views_by_layer(plan["operands"], "Plan")
    resident_layers = _views_by_layer(resident["views"], "Resident index")
    _require(
        set(plan_layers) == set(resident_layers),
        "Plan/Resident shared-Expert layer sets differ",
    )

    nodes: dict[int, dict[str, object]] = {}
    for node in plan["nodes"].values():
        match = _NODE.fullmatch(str(node["node_id"]))
        selected = [view_id for view_id in node["resident_views"] if _VIEW.fullmatch(view_id)]
        if match is None and node["kernel_id"] != KERNEL_ID and not selected:
            continue
        _require(match is not None, f"shared-Expert node ID differs: {node['node_id']}")
        layer = int(match.group(1))
        _require(layer not in nodes, f"duplicate shared-Expert node for layer {layer}")
        expected = [f"resident.layer.{layer}.shared.{role}" for role in ROLES]
        _require(
            node["node_kind"] == "resident"
            and node["operation_id"] == node["node_id"]
            and node["kernel_id"] == KERNEL_ID
            and node["resident_views"] == expected,
            f"layer {layer} shared-Expert node contract differs",
        )
        nodes[layer] = node

    _require(set(nodes) == set(plan_layers), "shared-Expert node/layer closure differs")
    result: list[dict[str, object]] = []
    for layer in sorted(nodes):
        node = nodes[layer]
        views = resident_layers[layer]
        for role in ROLES:
            view_id = f"resident.layer.{layer}.shared.{role}"
            _same_descriptor(plan_layers[layer][role], views[role], f"layer {layer} {role}")
            consumers = [
                candidate["node_id"]
                for candidate in plan["nodes"].values()
                if view_id in candidate["resident_views"]
            ]
            _require(
                consumers == [node["node_id"]],
                f"layer {layer} {role} consumer is not unique",
            )
        _geometry(views, layer)
        result.append({"layer_id": layer, "node": node, "views": views})
    return result


def _write_padding(stream, count: int, digest) -> None:
    while count:
        payload = _ZEROES[: min(count, len(_ZEROES))]
        _write_all(stream, payload, "alignment padding")
        digest.update(payload)
        count -= len(payload)


def export_shared_experts(
    *,
    plan_path: Path,
    plan_sha256: str,
    resident_index_path: Path,
    resident_index_sha256: str,
    output: Path,
) -> dict[str, object]:
    plan_path = _safe_path(plan_path)
    resident_index_path = _safe_path(resident_index_path)
    output = _safe_path(output)
    _require(output.parent.is_dir(), "output parent must already exist")
    _require(not os.path.lexists(output), f"output already exists: {output}")

    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        with ExitStack() as stack:
            plan_reader = stack.enter_context(closing(_SafeReader(plan_path)))
            index_reader = stack.enter_context(closing(_SafeReader(resident_index_path)))
            plan_payload, plan_value = _read_metadata(plan_reader, plan_sha256, "Model Plan")
            index_payload, index_value = _read_metadata(
                index_reader, resident_index_sha256, "Resident index"
            )
            _summary, plan = _validate_model_plan_internal(plan_value)
            resident_identity, resident = _parse_resident_index(index_value)
            _require(plan["identity"] == resident_identity, "Plan/Resident identity differs")
            root = resident["root"]
            _require(root["plan_sha256"] == plan_sha256, "Resident Plan SHA-256 differs")
            inventory = _inventory(plan, resident)

            relative = Path(str(root["pack_relative_path"]))
            pack_reader = stack.enter_context(
                closing(_SafeReader(_safe_child(resident_index_path.parent, relative)))
            )
            _require(
                pack_reader.identity.size == resident["pack_bytes"],
                "Resident pack size differs from index",
            )

            blocks: list[dict[str, object]] = []
            pack_hash = hashlib.sha256()
            cursor = data_bytes = padding_bytes = 0
            with (staging / PACK).open("xb", buffering=0) as destination:
                for item in inventory:
                    layer = int(item["layer_id"])
                    node = item["node"]
                    operands: list[dict[str, object]] = []
                    for ordinal, role in enumerate(ROLES):
                        source = item["views"][role]
                        alignment = int(source["alignment"])
                        padding = (-cursor) % alignment
                        _write_padding(destination, padding, pack_hash)
                        cursor += padding
                        padding_bytes += padding
                        payload = pack_reader.read_exact(
                            int(source["offset"]),
                            int(source["length"]),
                            f"layer {layer} {role}",
                        )
                        _require(
                            _sha256(payload) == source["sha256"],
                            f"layer {layer} {role} SHA-256 differs",
                        )
                        pack_reader.verify_unchanged()
                        offset = cursor
                        _write_all(destination, payload, f"layer {layer} {role}")
                        pack_hash.update(payload)
                        cursor += len(payload)
                        data_bytes += len(payload)
                        descriptor = _destination(
                            file=PACK,
                            offset=offset,
                            payload=payload,
                            dtype=str(source["dtype"]),
                            element_bytes=int(source["element_bytes"]),
                            shape=list(source["shape"]),
                            element_strides=list(source["element_strides"]),
                        )
                        descriptor.update(
                            {"view_id": source["view_id"], "alignment": alignment}
                        )
                        operands.append(
                            {
                                "ordinal": ordinal,
                                "role": role,
                                "source": _source_view(source),
                                "destination": descriptor,
                            }
                        )
                    blocks.append(
                        {
                            "layer_id": layer,
                            "node_id": node["node_id"],
                            "operation_id": node["operation_id"],
                            "kernel_id": node["kernel_id"],
                            "operands": operands,
                        }
                    )
                destination.flush()
                os.fsync(destination.fileno())

            _require(
                (staging / PACK).stat().st_size == cursor
                and data_bytes + padding_bytes == cursor
                and blocks[-1]["operands"][-1]["destination"]["offset"]
                + blocks[-1]["operands"][-1]["destination"]["length"]
                == cursor,
                "output pack byte closure differs",
            )
            pack_reader.verify_unchanged()
            plan_reader.verify_unchanged()
            index_reader.verify_unchanged()
            receipt: dict[str, object] = {
                "schema_version": 1,
                "kind": "mirage.shared_expert_worker_export",
                "identity": plan["identity"].to_dict(),
                "source": {
                    "plan": {
                        "file": plan_path.name,
                        "bytes": len(plan_payload),
                        "sha256": plan_sha256,
                    },
                    "resident_index": {
                        "file": resident_index_path.name,
                        "bytes": len(index_payload),
                        "sha256": resident_index_sha256,
                        "compiler_id": root["compiler_id"],
                        "build_contract_sha256": root["build_contract_sha256"],
                    },
                    "resident_pack": {
                        "relative_path": relative.as_posix(),
                        "declared_bytes": resident["pack_bytes"],
                        "declared_sha256": root["pack_sha256"],
                        "opened_bytes": pack_reader.identity.size,
                        "full_sha256_verified": False,
                        "selected_views_sha256_verified": True,
                    },
                },
                "blocks": blocks,
                "pack": {
                    "file": PACK,
                    "data_bytes": data_bytes,
                    "padding_bytes": padding_bytes,
                    "pack_bytes": cursor,
                    "sha256": pack_hash.hexdigest(),
                },
            }
            receipt_payload = (
                json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True) + "\n"
            ).encode()
            with (staging / RECEIPT).open("xb", buffering=0) as receipt_out:
                _write_all(receipt_out, receipt_payload, RECEIPT)
                receipt_out.flush()
                os.fsync(receipt_out.fileno())
            _require(
                {entry.name for entry in staging.iterdir()} == {PACK, RECEIPT},
                "output file closure differs",
            )
            pack_reader.verify_unchanged()
            plan_reader.verify_unchanged()
            index_reader.verify_unchanged()
        _publish(staging, output)
        return receipt
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--resident-index", type=Path, required=True)
    parser.add_argument("--resident-index-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = export_shared_experts(
        plan_path=args.plan,
        plan_sha256=args.plan_sha256,
        resident_index_path=args.resident_index,
        resident_index_sha256=args.resident_index_sha256,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(_safe_path(args.output)),
                "blocks": len(receipt["blocks"]),
                "pack_bytes": receipt["pack"]["pack_bytes"],
                "pack_sha256": receipt["pack"]["sha256"],
                "receipt_sha256": _sha256(
                    (_safe_path(args.output) / RECEIPT).read_bytes()
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExportError, MirageError, OSError) as error:
        print(f"Resident shared-Expert Worker export failed: {error}", file=sys.stderr)
        raise SystemExit(1)
