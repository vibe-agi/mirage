"""Export the rank-1 vocabulary rows of one pinned Resident LM head."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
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


WEIGHT_PACK = "rank1.weight.pack"
RECEIPT = "receipt.json"
VIEW_ID = "resident.lm_head.weight"
NODE_ID = "model.lm_head"


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ExportError("Resident LM-head TP2 export: " + message)


def _same_descriptor(plan: dict[str, object], resident: dict[str, object]) -> None:
    for field in (
        "view_id",
        "dtype",
        "element_bytes",
        "shape",
        "element_strides",
        "bytes",
    ):
        resident_value = resident["length"] if field == "bytes" else resident[field]
        _require(plan[field] == resident_value, f"Plan/Resident {field} differs")


def _inventory(
    plan: dict[str, object], resident: dict[str, object]
) -> tuple[dict[str, object], dict[str, object], int, int]:
    plan_view = plan["operands"].get(VIEW_ID)
    resident_view = resident["views"].get(VIEW_ID)
    _require(plan_view is not None, f"Plan has no {VIEW_ID}")
    _require(resident_view is not None, f"Resident index has no {VIEW_ID}")
    _same_descriptor(plan_view, resident_view)

    node = plan["nodes"].get(NODE_ID)
    consumers = [
        value for value in plan["nodes"].values() if VIEW_ID in value["resident_views"]
    ]
    _require(node is not None and consumers == [node], f"{NODE_ID} is not unique")
    _require(
        node["node_id"] == NODE_ID
        and node["operation_id"] == NODE_ID
        and node["node_kind"] == "resident"
        and node["resident_views"] == [VIEW_ID],
        f"{NODE_ID} node/view closure differs",
    )

    shape = resident_view["shape"]
    _require(isinstance(shape, list) and len(shape) == 2, "LM-head weight is not 2D")
    rows, columns = int(shape[0]), int(shape[1])
    _require(rows > 0 and rows % 2 == 0 and columns > 0, "LM-head rows must be positive and even")
    _require(
        resident_view["dtype"] == "bf16"
        and resident_view["element_bytes"] == 2
        and resident_view["element_strides"] == [columns, 1]
        and resident_view["length"] == rows * columns * 2,
        "LM-head weight must be contiguous BF16 [rows, columns]",
    )
    return node, resident_view, rows, columns


def export_rank1(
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
            node, source, rows, columns = _inventory(plan, resident)

            relative = Path(str(root["pack_relative_path"]))
            pack = stack.enter_context(
                closing(_SafeReader(_safe_child(resident_index_path.parent, relative)))
            )
            _require(
                pack.identity.size == resident["pack_bytes"],
                "Resident pack size differs from index",
            )
            payload = pack.read_exact(
                int(source["offset"]), int(source["length"]), "LM-head weight"
            )
            _require(_sha256(payload) == source["sha256"], "LM-head weight SHA-256 differs")
            half = rows // 2
            rank1 = payload[half * columns * 2 :]
            _require(len(rank1) == half * columns * 2, "TP2 rank-1 extent differs")

            with (staging / WEIGHT_PACK).open("xb", buffering=0) as stream:
                _write_all(stream, rank1, WEIGHT_PACK)
                stream.flush()
                os.fsync(stream.fileno())

            destination = _destination(
                file=WEIGHT_PACK,
                offset=0,
                payload=rank1,
                dtype="bf16",
                element_bytes=2,
                shape=[half, columns],
                element_strides=[columns, 1],
            )
            pack.verify_unchanged()
            plan_reader.verify_unchanged()
            index_reader.verify_unchanged()
            receipt: dict[str, object] = {
                "schema_version": 1,
                "kind": "mirage.resident_lm_head_tp2_rank1_export",
                "tp_size": 2,
                "rank": 1,
                "identity": plan["identity"].to_dict(),
                "node": {
                    "node_id": node["node_id"],
                    "operation_id": node["operation_id"],
                    "kernel_id": node["kernel_id"],
                },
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
                        "opened_bytes": pack.identity.size,
                        "full_sha256_verified": False,
                        "selected_view_sha256_verified": True,
                    },
                    "view": _source_view(source),
                },
                "row_split": {
                    "axis": 0,
                    "source_rows": rows,
                    "columns": columns,
                    "ranks": [
                        {"rank": 0, "first_row": 0, "row_count": half},
                        {"rank": 1, "first_row": half, "row_count": half},
                    ],
                },
                "output": destination,
            }
            receipt_payload = (
                json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True) + "\n"
            ).encode()
            with (staging / RECEIPT).open("xb", buffering=0) as stream:
                _write_all(stream, receipt_payload, RECEIPT)
                stream.flush()
                os.fsync(stream.fileno())
            _require(
                {entry.name for entry in staging.iterdir()} == {WEIGHT_PACK, RECEIPT},
                "output file closure differs",
            )
            plan_reader.verify_unchanged()
            index_reader.verify_unchanged()
            pack.verify_unchanged()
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
    receipt = export_rank1(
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
                "weight_bytes": receipt["output"]["length"],
                "weight_sha256": receipt["output"]["sha256"],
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
        print(f"Resident LM-head TP2 export failed: {error}", file=sys.stderr)
        raise SystemExit(1)
