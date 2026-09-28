"""Export the frozen supplied-token 0..6 Worker routes; never decode telemetry.

Only first-pass logical Expert IDs leave the source archive. Output consists
of existing trace/layout JSON plus a private source-binding manifest. No Torch,
CUDA, checkpoint loading, training, or hidden/residual/cache payload is exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "src"))
from mirage.io_reader import BufferedPreadReader
from mirage.model import Candidate, EventKey, ExpertKey, RouteEvent
from mirage.trace_io import load_manifest, load_trace, write_trace

sys.path.insert(0, str(_REPO / "runtime/backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

RECEIPT_SHA256 = "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64"
RAW_SHA256 = "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856"
RAW_BYTES = 68231832
BLOCK_BYTES = 38043648
EXPERT_ORACLE_SHA256 = (
    "40d1d4009d18c9338b613ed10a2607fad67b0b2a28c58f580dfa50fde12f3301"
)
_EXPERT_ORACLE = _REPO / "reports/glm53-753b-layer3-expert0-package-oracle.json"
_LAYERS = (3, 4, 5, 6)
_REQUEST_ID = "glm53-supplied-prefix:" + RECEIPT_SHA256 + ":first"
_FILES = {"events.jsonl", "layout.json", "manifest.json"}


def _path(path):
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("parent traversal is forbidden")
    path = path.absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("symlink path is forbidden")
    return path


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _same(actual, expected, label):
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError(label + " differs")


def _json(raw):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("duplicate JSON key: " + name)
            result[name] = value
        return result

    def invalid(value):
        raise ValueError("nonfinite JSON number: " + value)

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def _integer(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(label + " must be a nonnegative integer")
    return value


def _read(reader, path, maximum, expected_sha):
    _path(path)
    if not 0 < reader.identity.size <= maximum:
        raise ValueError("bounded source size differs: " + path.name)
    raw = reader.read_exact(0, reader.identity.size, path.name)
    reader.verify_unchanged()
    # Also reject pathname replacement while the original descriptor is retained.
    if type(reader.identity).from_stat(path.stat()) != reader.identity:
        raise ValueError("source path identity changed: " + path.name)
    _path(path)
    if _sha(raw) != expected_sha:
        raise ValueError(path.name + " identity differs from the frozen source")
    return raw


def _routes(receipt, raw):
    for name, expected in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-prefix-sequence-reference",
        "status": "diagnostic-profile-pending-not-mirage-accepted",
    }.items():
        _same(receipt[name], expected, "frozen receipt " + name)
    for name, expected in {
        "layer_ids": list(range(7)),
        "consecutive_supplied_tokens": True,
        "native_kv_retained_between_tokens": True,
        "same_allocation_reset_replay": True,
        "generated_tokens": False,
        "full_model": False,
        "all_seven_layers_remain_loaded": True,
    }.items():
        _same(receipt["scope"][name], expected, "frozen scope " + name)
    _same(
        receipt["implementation"]["route_ids_capture_enabled"],
        True,
        "route observer enabled",
    )
    _same(
        receipt["fixed_gate"]["route_ids_validated_and_reset_compared"],
        True,
        "original route gate",
    )
    _same(receipt["target"]["model_id"], "zai-org/GLM-5.3", "original model")
    _same(
        receipt["target"]["revision"],
        "187fb9fff6319062325ff825627ef6db084d9bc6",
        "original model revision",
    )
    fixture = receipt["fixture"]
    _same(fixture["token_ids"], list(range(42, 107)), "public supplied token sequence")
    _same(fixture["max_positions"], 128, "original position capacity")
    _same(fixture["reset_count"], 1, "original reset count")
    _same(fixture["reset_replay_bitwise_equal"], True, "original reset comparison")
    _same(
        _sha(aot.canonical_json(fixture["token_ids"])),
        fixture["token_ids_sha256"],
        "token sequence hash",
    )
    first = fixture["first"]
    _same(len(first), 65, "first-pass position count")
    _same(
        _sha(aot.canonical_json(first)),
        fixture["first_sha256"],
        "first-pass metadata hash",
    )
    _same(
        fixture["first_sha256"],
        fixture["reset_replay_sha256"],
        "original reset metadata equality",
    )
    _same(
        receipt["artifacts"]["first"],
        {"file": "first.safetensors", "bytes": RAW_BYTES, "sha256": RAW_SHA256},
        "original first artifact",
    )
    _same(len(raw), RAW_BYTES, "original archive bytes")
    header_bytes = struct.unpack_from("<Q", raw)[0]
    if not 0 < header_bytes <= 8 * 1024**2 or 8 + header_bytes >= len(raw):
        raise ValueError("invalid SafeTensors header extent")
    header = _json(raw[8 : 8 + header_bytes])
    if type(header) is not dict:
        raise ValueError("SafeTensors header must be an object")
    body_offset = 8 + header_bytes
    body_bytes = len(raw) - body_offset
    expected_tensors = {}
    route_metadata = {}
    # Numeric source chronology, not SafeTensors' lexical key order.
    for position, step in enumerate(first):
        _same(
            [step["position"], step["token_id"]],
            [position, 42 + position],
            "source event position/token",
        )
        _same(len(step["layers"]), 7, "source prefix length")
        for layer_id, layer in enumerate(step["layers"]):
            _same(layer["layer_id"], layer_id, "original global layer ID")
            _same(
                layer["is_moe"], layer_id in _LAYERS, "source dense/MoE classification"
            )
            tensors = layer["tensors"]
            _same(
                "route_ids" in tensors,
                layer_id in _LAYERS,
                "exact Expert route coverage",
            )
            for name, metadata in tensors.items():
                key = f"position.{position}.layer.{layer_id}.{name}"
                if key in expected_tensors:
                    raise ValueError("duplicate source tensor")
                expected_tensors[key] = metadata
            if layer_id in _LAYERS:
                route_metadata[(position, layer_id)] = tensors["route_ids"]
    _same(
        sorted(header), sorted(expected_tensors), "complete source tensor-key closure"
    )
    _same(len(header), 3185, "original snapshot count")
    widths = {
        "torch.int32": ("I32", 4),
        "torch.bfloat16": ("BF16", 2),
        "torch.uint8": ("U8", 1),
    }
    extents = []
    for name, entry in header.items():
        _same(
            sorted(entry),
            ["data_offsets", "dtype", "shape"],
            "SafeTensors tensor fields",
        )
        expected = expected_tensors[name]
        dtype, width = widths[expected["dtype"]]
        _same(entry["dtype"], dtype, "source tensor dtype")
        _same(entry["shape"], expected["shape"], "source tensor shape")
        if type(entry["shape"]) is not list:
            raise ValueError("tensor shape must be an array")
        shape = [_integer(value, "tensor dimension") for value in entry["shape"]]
        offsets = entry["data_offsets"]
        if type(offsets) is not list or len(offsets) != 2:
            raise ValueError("invalid tensor offset pair")
        start, end = [_integer(value, "tensor offset") for value in offsets]
        if (
            not 0 <= start < end <= body_bytes
            or end - start != math.prod(shape) * width
        ):
            raise ValueError("tensor extent outside complete archive: " + name)
        extents.append((start, end))
    cursor = 0
    for start, end in sorted(extents):
        if start != cursor:
            raise ValueError("source tensor extents overlap or contain gaps")
        cursor = end
    _same(cursor, body_bytes, "complete SafeTensors physical coverage")
    events, routes = [], []
    for (position, layer_id), expected in route_metadata.items():
        key = f"position.{position}.layer.{layer_id}.route_ids"
        entry = header[key]
        _same(
            [entry["dtype"], entry["shape"], expected["finite"]],
            ["I32", [1, 8], True],
            "actual Expert route tensor",
        )
        start, end = entry["data_offsets"]
        payload = raw[body_offset + start : body_offset + end]
        _same(len(payload), 32, "Expert route byte count")
        _same(_sha(payload), expected["sha256"], "Expert route tensor SHA")
        ids = struct.unpack("<8i", payload)
        if len(set(ids)) != 8 or any(not 0 <= value < 256 for value in ids):
            raise ValueError(
                "Expert route contains duplicate or out-of-range logical IDs"
            )
        sample = expected["sample"]
        if (
            type(sample) is not list
            or len(sample) != 8
            or any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value != expert
                for value, expert in zip(sample, ids)
            )
        ):
            raise ValueError("Expert route sample differs from its complete raw row")
        events.append(
            RouteEvent(
                EventKey(_REQUEST_ID, position, layer_id),
                tuple(
                    Candidate(expert, float(8 - rank))
                    for rank, expert in enumerate(ids)
                ),
                frozenset(ids),
            )
        )
        routes.append(
            {
                "tensor_name": key,
                "token_index": position,
                "supplied_token_id": 42 + position,
                "layer_id": layer_id,
                "dtype": "I32",
                "shape": [1, 8],
                "bytes": 32,
                "data_offsets": [start, end],
                "file_offset": body_offset + start,
                "sha256": _sha(payload),
                "ordered_expert_ids": list(ids),
            }
        )
    _same(len(events), 260, "exported first-pass event count")
    return events, routes, header_bytes


def export_worker_routes(reference_dir, output_dir) -> dict:
    """Convert only the pinned first pass and atomically publish three files.

    As with the accepted AOT publisher, competing publishers targeting one
    final name must be externally serialized. This does not modify the source.
    """
    reference, output = _path(reference_dir), _path(output_dir)
    if output.exists():
        raise ValueError("output must be a fresh nonexistent directory")
    if not reference.is_dir() or not output.parent.is_dir():
        raise ValueError("reference and output parent must be existing directories")
    with ExitStack() as stack:
        receipt_path = reference / "receipt.json"
        _path(receipt_path)
        receipt_reader = BufferedPreadReader(receipt_path)
        stack.callback(receipt_reader.close)
        receipt_bytes = _read(receipt_reader, receipt_path, 8 * 1024**2, RECEIPT_SHA256)
        receipt = _json(receipt_bytes)
        raw_path = _path(reference / "first.safetensors")
        raw_reader = BufferedPreadReader(raw_path)
        stack.callback(raw_reader.close)
        _same(raw_reader.identity.size, RAW_BYTES, "original archive size")
        raw = _read(raw_reader, raw_path, RAW_BYTES, RAW_SHA256)
        events, routes, header_bytes = _routes(receipt, raw)
        oracle_reader = BufferedPreadReader(_path(_EXPERT_ORACLE))
        stack.callback(oracle_reader.close)
        oracle_bytes = _read(
            oracle_reader, _EXPERT_ORACLE, 1024**2, EXPERT_ORACLE_SHA256
        )
        oracle = _json(oracle_bytes)
        _same(
            oracle["expert"]["stored_bytes"],
            BLOCK_BYTES,
            "fixed final Expert Block size",
        )
        _same(
            oracle["target"]["revision"],
            receipt["target"]["revision"],
            "Expert layout Target revision",
        )
        experts = [
            {"layer_id": layer, "expert_id": expert, "resident_bytes": BLOCK_BYTES}
            for layer in _LAYERS
            for expert in range(256)
        ]
        layout = {
            "schema_version": 1,
            "target": {"id": receipt["target"]["model_id"]},
            "experts": experts,
        }
        implementation = receipt["implementation"]
        manifest = {
            "schema_version": 1,
            "kind": "frozen-worker-causal-route-export",
            "export_completed": True,
            "scope": "supplied-token-prefix-0-6",
            "phase": "supplied_tokens",
            "capture": "first",
            "request_id": _REQUEST_ID,
            "request_id_is_synthetic_capture_identity": True,
            "timing_available": False,
            "decode_trace": False,
            "generated_tokens": False,
            "full_model": False,
            "independent_request_population": False,
            "source_payloads_copied": False,
            "cannot_extrapolate_75_layers": True,
            "cache_hit_rate_measured": False,
            "router_scores_observed": False,
            "id_semantics": "logical Target Expert IDs captured before EPLB mapping",
            "score_semantics": "synthetic 8..1 ordinal preserving captured column order; not Router scores, weights, probabilities or a sorted-score claim",
            "target": {
                **receipt["target"],
                "repository": "https://huggingface.co/zai-org/GLM-5.3",
            },
            "upstream": {
                "repository": "https://github.com/vllm-project/vllm",
                "revision": implementation["vllm_revision"],
            },
            "original_worker": {
                "image_id": implementation["image_id"],
                "image_binding_sha256": implementation["image_binding_sha256"],
                "sequence_runner_sha256": implementation["runner_sha256"],
                "profile_sha256": _sha(
                    aot.canonical_json(implementation["worker_reference_profile"])
                ),
            },
            "source_receipt": {
                "file": "receipt.json",
                "bytes": len(receipt_bytes),
                "sha256": RECEIPT_SHA256,
            },
            "source_archive": {
                "file": "first.safetensors",
                "bytes": RAW_BYTES,
                "sha256": RAW_SHA256,
                "header_bytes": header_bytes,
                "tensor_snapshots": 3185,
            },
            "reset_replay": {
                "exported": False,
                "raw_read_by_this_export": False,
                "source_declares_same_allocation_reset": True,
                "artifact_sha256_from_receipt": receipt["artifacts"]["reset-replay"][
                    "sha256"
                ],
                "independent_request": False,
            },
            "moe_layers": list(_LAYERS),
            "position_count": 65,
            "position_range_inclusive": [0, 64],
            "demands_per_position": 32,
            "supplied_tokens": receipt["fixture"]["token_ids"],
            "supplied_tokens_sha256": receipt["fixture"]["token_ids_sha256"],
            "layout_basis": {
                "bytes_per_expert": BLOCK_BYTES,
                "expert_keys": 1024,
                "full_domain_bytes": 38956695552,
                "full_domain_GiB": 36.28125,
                "scope": "fixed final FP8 Block format applied structurally to layers 3..6 and logical IDs 0..255; not full-Build physical verification",
                "oracle_file": str(_EXPERT_ORACLE.relative_to(_REPO)),
                "oracle_sha256": EXPERT_ORACLE_SHA256,
                "capture_sha_is_not_weight_sha": True,
            },
            "statistics": {
                "route_events": 260,
                "expert_demands": 2080,
                "route_tensor_bytes": 8320,
                "unique_expert_keys": len(
                    {
                        (e.key.layer_id, value)
                        for e in events
                        for value in e.selected_expert_ids
                    }
                ),
                "unique_experts_by_layer": {
                    str(layer): len(
                        {
                            value
                            for e in events
                            if e.key.layer_id == layer
                            for value in e.selected_expert_ids
                        }
                    )
                    for layer in _LAYERS
                },
            },
            "routes": routes,
            "exporter_source_sha256": _sha(Path(__file__).read_bytes()),
        }
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output.name}.worker-routes-", dir=output.parent)
        )
        try:
            write_trace(staging / "events.jsonl", events)
            (staging / "layout.json").write_bytes(aot.canonical_json(layout) + b"\n")
            manifest["artifacts"] = [
                aot.artifact_receipt(
                    name.removesuffix(".jsonl").removesuffix(".json"), name, staging
                )
                for name in ("events.jsonl", "layout.json")
            ]
            (staging / "manifest.json").write_bytes(
                aot.canonical_json(manifest) + b"\n"
            )
            # Complete all source checks/closes before the last output
            # validation and publication. No source cleanup follows success.
            _read(receipt_reader, receipt_path, 8 * 1024**2, RECEIPT_SHA256)
            _read(raw_reader, raw_path, RAW_BYTES, RAW_SHA256)
            _read(oracle_reader, _EXPERT_ORACLE, 1024**2, EXPERT_ORACLE_SHA256)
            stack.close()
            _same(
                sorted(p.name for p in staging.iterdir()),
                sorted(_FILES),
                "exact export file closure",
            )
            expected_outputs = [
                (row["file"], row["sha256"]) for row in manifest["artifacts"]
            ]
            expected_outputs.append(
                ("manifest.json", _sha(aot.canonical_json(manifest) + b"\n"))
            )
            for filename, digest in expected_outputs:
                path = _path(staging / filename)
                reader = BufferedPreadReader(path)
                try:
                    payload = _read(reader, path, 1024**2, digest)
                finally:
                    reader.close()
                if filename == "events.jsonl":
                    rows = [_json(line) for line in payload.splitlines()]
                    _same(len(rows), 260, "serialized event row count")
                    for row in rows:
                        _same(
                            sorted(row),
                            [
                                "layer_id",
                                "request_id",
                                "router_scores",
                                "selected_expert_ids",
                                "token_index",
                                "top_expert_ids",
                            ],
                            "existing trace fields only",
                        )
                elif filename == "layout.json":
                    _same(_json(payload), layout, "exact layout content")
            _same(
                load_trace(staging / "events.jsonl", role="target") == tuple(events),
                True,
                "serialized route events",
            )
            loaded = load_manifest(staging / "layout.json")
            if loaded.resident_bytes != {
                ExpertKey(layer, expert): BLOCK_BYTES
                for layer in _LAYERS
                for expert in range(256)
            }:
                raise ValueError("serialized ExpertLayout differs")
            _path(staging)
            _path(output)
            aot.publish_staging_directory(staging, output)
        except BaseException:
            # This invocation owns only its private staging directory. Keep
            # the publisher's original indeterminate-root error if cleanup fails.
            try:
                shutil.rmtree(staging)
            except OSError:
                pass
            raise
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export_worker_routes(args.reference_dir, args.output)
    except Exception as error:  # noqa: BLE001 -- conversion failure is never a partial acceptance
        print(
            json.dumps({"export_completed": False, "error": str(error)}),
            file=sys.stderr,
        )
        return 1
    # The manifest is the sole success record; no fallible output after publish.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
