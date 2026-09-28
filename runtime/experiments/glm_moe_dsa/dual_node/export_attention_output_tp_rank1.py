"""Offline TP=2 rank-1 export for every Resident attention O-projection.

The Plan and Resident index are externally SHA-pinned.  Their complete v1
contracts are validated, but the large Resident pack is intentionally not
rehashed: only the selected O-projection views are read and SHA-verified.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).resolve().parent.parent)]

from mirage.errors import MirageError
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity, _ReaderBase
from mirage.model_package import _parse_resident_index, _validate_model_plan_internal
from attention_output_tp_probe import slice_column_major_rows


MAX_METADATA_BYTES = 128 * 1024**2
WEIGHT_PACK = "rank1.weight.pack"
SCALE_PACK = "rank1.inverse_scale.pack"
RECEIPT = "receipt.json"
_VIEW = re.compile(
    r"resident\.layer\.(0|[1-9][0-9]*)\.attention_output\."
    r"(weight|inverse_scale)\Z"
)
_SHA = re.compile(r"[0-9a-f]{64}\Z")


class ExportError(RuntimeError):
    pass


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ExportError("Resident O-projection TP2 export: " + message)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _digest(value: object, label: str) -> str:
    _require(
        type(value) is str and _SHA.fullmatch(value) is not None,
        f"invalid {label}",
    )
    return value


def _safe_path(path: Path) -> Path:
    raw = Path(path).expanduser()
    _require(".." not in raw.parts, f"path traversal rejected: {path}")
    absolute = raw.absolute()
    # Canonical system aliases such as macOS /var -> /private/var are safe once
    # resolved. Other caller-supplied symlink components remain forbidden.
    _require(not absolute.is_symlink(), f"symlink rejected: {path}")
    _require(
        not any(
            part.is_symlink() and part.parent != Path("/")
            for part in absolute.parents
        ),
        f"symlink rejected: {path}",
    )
    return absolute.resolve(strict=False)


def _safe_child(parent: Path, relative: Path) -> Path:
    _require(
        not relative.is_absolute() and ".." not in relative.parts and relative.parts,
        "Resident pack path is unsafe",
    )
    current = parent
    for part in relative.parts:
        current = current / part
        _require(not current.is_symlink(), f"symlink rejected: {current}")
    return _safe_path(current)


class _SafeReader(BufferedPreadReader):
    """BufferedPreadReader with no-follow and retained pathname closure."""

    def __init__(self, path: Path) -> None:
        _ReaderBase.__init__(
            self,
            _safe_path(path),
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )

    def verify_unchanged(self) -> None:
        super().verify_unchanged()
        current = _safe_path(self.path).lstat()
        _require(
            stat.S_ISREG(current.st_mode)
            and LocalFileIdentity.from_stat(current) == self.identity,
            f"retained FD/path identity changed: {self.path}",
        )


def _read_metadata(
    reader: _SafeReader, expected_sha256: str, label: str
) -> tuple[bytes, dict[str, object]]:
    _require(
        0 < reader.identity.size <= MAX_METADATA_BYTES,
        f"{label} size is outside the metadata bound",
    )
    payload = reader.read_exact(0, reader.identity.size, label)
    reader.verify_unchanged()
    _require(
        _sha256(payload) == _digest(expected_sha256, f"{label} SHA-256 pin"),
        f"{label} SHA-256 differs",
    )

    def unique_pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            _require(key not in result, f"{label} contains a duplicate JSON field")
            result[key] = value
        return result

    try:
        value = json.loads(payload, object_pairs_hook=unique_pairs)
        _require(type(value) is dict, f"{label} root must be an object")
        json.dumps(value, allow_nan=False)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ExportError(f"Resident O-projection TP2 export: invalid {label}") from error
    return payload, value


def _views_by_layer(
    views: dict[str, dict[str, object]], label: str
) -> dict[int, dict[str, dict[str, object]]]:
    result: dict[int, dict[str, dict[str, object]]] = {}
    for view_id, view in views.items():
        match = _VIEW.fullmatch(view_id)
        if match is None:
            continue
        layer, role = int(match.group(1)), match.group(2)
        roles = result.setdefault(layer, {})
        _require(role not in roles, f"duplicate {label} layer {layer} {role}")
        roles[role] = view
    _require(result, f"{label} has no attention-output views")
    for layer, roles in result.items():
        _require(
            set(roles) == {"weight", "inverse_scale"},
            f"{label} layer {layer} attention-output view pair is incomplete",
        )
    layers = sorted(result)
    _require(
        layers == list(range(layers[0], layers[-1] + 1)),
        f"{label} attention-output layers are not contiguous",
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


def _geometry(
    weight: dict[str, object], scale: dict[str, object], layer: int
) -> tuple[int, int, int]:
    weight_shape = weight["shape"]
    scale_shape = scale["shape"]
    _require(
        isinstance(weight_shape, list)
        and len(weight_shape) == 2
        and isinstance(scale_shape, list)
        and len(scale_shape) == 2,
        f"layer {layer} O-projection operands must be matrices",
    )
    rows, columns = int(weight_shape[0]), int(weight_shape[1])
    scale_rows, scale_columns = int(scale_shape[0]), int(scale_shape[1])
    _require(rows % 2 == 0, f"layer {layer} output rows must be even for TP2")
    _require(
        weight["dtype"] in {"fp8_e4m3", "fp8_e4m3fn"}
        and weight["element_bytes"] == 1
        and weight["element_strides"] == [columns, 1]
        and weight["length"] == rows * columns,
        f"layer {layer} weight is not contiguous FP8 [rows, columns]",
    )
    _require(
        scale_rows == rows
        and scale["dtype"] == "int32"
        and scale["element_bytes"] == 4
        and scale["element_strides"] == [1, rows]
        and scale["length"] == rows * scale_columns * 4,
        f"layer {layer} inverse scale is not column-major INT32 [rows, columns]",
    )
    return rows, columns, scale_columns


def _inventory(
    plan: dict[str, object], resident: dict[str, object]
) -> list[dict[str, object]]:
    plan_layers = _views_by_layer(plan["operands"], "Plan")
    resident_layers = _views_by_layer(resident["views"], "Resident index")
    _require(
        set(plan_layers) == set(resident_layers),
        "Plan/Resident attention-output layer sets differ",
    )
    selected_view_ids = {
        str(view["view_id"])
        for roles in plan_layers.values()
        for view in roles.values()
    }
    result: list[dict[str, object]] = []
    for layer in sorted(plan_layers):
        plan_roles, resident_roles = plan_layers[layer], resident_layers[layer]
        for role in ("weight", "inverse_scale"):
            _same_descriptor(
                plan_roles[role], resident_roles[role], f"layer {layer} {role}"
            )
        rows, columns, scale_columns = _geometry(
            resident_roles["weight"], resident_roles["inverse_scale"], layer
        )
        expected = {str(value["view_id"]) for value in plan_roles.values()}
        nodes = [
            node
            for node in plan["nodes"].values()
            if set(node["resident_views"]) & expected
        ]
        _require(len(nodes) == 1, f"layer {layer} O-projection node is not unique")
        node = nodes[0]
        _require(
            node["node_kind"] == "resident"
            and set(node["resident_views"]) == expected
            and not (set(node["resident_views"]) - selected_view_ids),
            f"layer {layer} O-projection node/view closure differs",
        )
        result.append(
            {
                "layer_id": layer,
                "node_id": node["node_id"],
                "kernel_id": node["kernel_id"],
                "rows": rows,
                "columns": columns,
                "scale_columns": scale_columns,
                "weight": resident_roles["weight"],
                "inverse_scale": resident_roles["inverse_scale"],
            }
        )
    return result


def _write_all(stream, payload: bytes, label: str) -> None:
    view = memoryview(payload)
    while view:
        written = stream.write(view)
        _require(written is not None and written > 0, f"short write: {label}")
        view = view[written:]


def _source_view(view: dict[str, object]) -> dict[str, object]:
    return {
        field: view[field]
        for field in (
            "view_id",
            "offset",
            "length",
            "dtype",
            "element_bytes",
            "shape",
            "element_strides",
            "alignment",
            "sha256",
            "sources",
            "source_set_sha256",
        )
    }


def _destination(
    *,
    file: str,
    offset: int,
    payload: bytes,
    dtype: str,
    element_bytes: int,
    shape: list[int],
    element_strides: list[int],
) -> dict[str, object]:
    return {
        "file": file,
        "offset": offset,
        "length": len(payload),
        "sha256": _sha256(payload),
        "dtype": dtype,
        "element_bytes": element_bytes,
        "shape": shape,
        "element_strides": element_strides,
    }


def _publish(staging: Path, output: Path) -> None:
    directory = os.open(staging, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    _require(not os.path.lexists(output), f"output already exists: {output}")
    staging.replace(output)
    try:
        parent = os.open(output.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        try:
            output.replace(staging)
        except OSError as error:
            raise ExportError(
                f"Resident O-projection TP2 export: publish durability failed; untrusted root: {output}"
            ) from error
        raise


def export_rank1(
    *,
    plan_path: Path,
    plan_sha256: str,
    resident_index_path: Path,
    resident_index_sha256: str,
    output: Path,
) -> dict[str, object]:
    """Export immutable aggregate rank-1 packs from a pinned Resident Package."""
    plan_path = _safe_path(plan_path)
    resident_index_path = _safe_path(resident_index_path)
    output = _safe_path(output)
    _require(output.parent.is_dir(), "output parent must already exist")
    _require(not os.path.lexists(output), f"output already exists: {output}")

    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent)
    )
    try:
        with ExitStack() as stack:
            plan_reader = stack.enter_context(closing(_SafeReader(plan_path)))
            index_reader = stack.enter_context(closing(_SafeReader(resident_index_path)))
            plan_payload, plan_value = _read_metadata(
                plan_reader, plan_sha256, "Model Plan"
            )
            index_payload, index_value = _read_metadata(
                index_reader, resident_index_sha256, "Resident index"
            )
            _plan_summary, plan = _validate_model_plan_internal(plan_value)
            resident_identity, resident = _parse_resident_index(index_value)
            _require(
                plan["identity"] == resident_identity,
                "Plan/Resident identity differs",
            )
            root = resident["root"]
            _require(root["plan_sha256"] == plan_sha256, "Resident Plan SHA-256 differs")
            inventory = _inventory(plan, resident)

            relative = Path(str(root["pack_relative_path"]))
            pack_path = _safe_child(resident_index_path.parent, relative)
            pack = stack.enter_context(closing(_SafeReader(pack_path)))
            _require(
                pack.identity.size == resident["pack_bytes"],
                "Resident pack size differs from index",
            )

            layers: list[dict[str, object]] = []
            weight_hash, scale_hash = hashlib.sha256(), hashlib.sha256()
            weight_offset = scale_offset = 0
            with (staging / WEIGHT_PACK).open("xb", buffering=0) as weight_out, (
                staging / SCALE_PACK
            ).open("xb", buffering=0) as scale_out:
                for item in inventory:
                    layer = int(item["layer_id"])
                    rows, columns = int(item["rows"]), int(item["columns"])
                    scale_columns = int(item["scale_columns"])
                    half = rows // 2
                    weight = item["weight"]
                    scale = item["inverse_scale"]
                    weight_payload = pack.read_exact(
                        int(weight["offset"]), int(weight["length"]),
                        f"layer {layer} attention-output weight",
                    )
                    _require(
                        _sha256(weight_payload) == weight["sha256"],
                        f"layer {layer} weight SHA-256 differs",
                    )
                    scale_payload = pack.read_exact(
                        int(scale["offset"]), int(scale["length"]),
                        f"layer {layer} attention-output inverse scale",
                    )
                    _require(
                        _sha256(scale_payload) == scale["sha256"],
                        f"layer {layer} inverse-scale SHA-256 differs",
                    )
                    rank1_weight = weight_payload[half * columns :]
                    rank1_scale = slice_column_major_rows(
                        scale_payload,
                        rows=rows,
                        columns=scale_columns,
                        first_row=half,
                        row_count=half,
                        element_bytes=4,
                    )
                    _require(
                        len(rank1_weight) == half * columns
                        and len(rank1_scale) == half * scale_columns * 4,
                        f"layer {layer} TP2 rank-1 extent differs",
                    )
                    _write_all(weight_out, rank1_weight, f"layer {layer} weight")
                    _write_all(scale_out, rank1_scale, f"layer {layer} inverse scale")
                    weight_hash.update(rank1_weight)
                    scale_hash.update(rank1_scale)
                    layers.append(
                        {
                            "layer_id": layer,
                            "node_id": item["node_id"],
                            "kernel_id": item["kernel_id"],
                            "tp2_rows": [
                                {"rank": 0, "first_row": 0, "row_count": half},
                                {"rank": 1, "first_row": half, "row_count": half},
                            ],
                            "source": {
                                "weight": _source_view(weight),
                                "inverse_scale": _source_view(scale),
                            },
                            "rank1": {
                                "weight": _destination(
                                    file=WEIGHT_PACK,
                                    offset=weight_offset,
                                    payload=rank1_weight,
                                    dtype=str(weight["dtype"]),
                                    element_bytes=1,
                                    shape=[half, columns],
                                    element_strides=[columns, 1],
                                ),
                                "inverse_scale": _destination(
                                    file=SCALE_PACK,
                                    offset=scale_offset,
                                    payload=rank1_scale,
                                    dtype="int32",
                                    element_bytes=4,
                                    shape=[half, scale_columns],
                                    element_strides=[1, half],
                                ),
                            },
                        }
                    )
                    weight_offset += len(rank1_weight)
                    scale_offset += len(rank1_scale)
                weight_out.flush()
                os.fsync(weight_out.fileno())
                scale_out.flush()
                os.fsync(scale_out.fileno())

            _require(
                (staging / WEIGHT_PACK).stat().st_size == weight_offset
                and (staging / SCALE_PACK).stat().st_size == scale_offset,
                "published pack extents differ",
            )
            pack.verify_unchanged()
            plan_reader.verify_unchanged()
            index_reader.verify_unchanged()

            receipt: dict[str, object] = {
                "schema_version": 1,
                "kind": "mirage.resident_attention_output_tp2_rank1_export",
                "tp_size": 2,
                "rank": 1,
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
                        "opened_bytes": pack.identity.size,
                        "full_sha256_verified": False,
                        "selected_view_sha256_verified": True,
                    },
                },
                "layer_ids": [item["layer_id"] for item in layers],
                "layers": layers,
                "outputs": {
                    "weight": {
                        "file": WEIGHT_PACK,
                        "bytes": weight_offset,
                        "sha256": weight_hash.hexdigest(),
                    },
                    "inverse_scale": {
                        "file": SCALE_PACK,
                        "bytes": scale_offset,
                        "sha256": scale_hash.hexdigest(),
                    },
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
                {entry.name for entry in staging.iterdir()}
                == {WEIGHT_PACK, SCALE_PACK, RECEIPT},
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
    result = {
        "output": str(_safe_path(args.output)),
        "layers": len(receipt["layers"]),
        "weight_bytes": receipt["outputs"]["weight"]["bytes"],
        "inverse_scale_bytes": receipt["outputs"]["inverse_scale"]["bytes"],
        "receipt_sha256": _sha256((_safe_path(args.output) / RECEIPT).read_bytes()),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExportError, MirageError, OSError) as error:
        print(f"Resident O-projection TP2 export failed: {error}", file=sys.stderr)
        raise SystemExit(1)
