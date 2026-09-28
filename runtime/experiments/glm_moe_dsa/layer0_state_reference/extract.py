"""Extract six frozen position-0/layer-0 states for offline comparison only.

expected.bin is not native input. This tool does not invoke Torch, CUDA,
checkpoint loading or any numerical implementation. Successful CLI is quiet.
"""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
import export_causal_routes as frozen

RECEIPT_SHA256 = "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64"
RAW_SHA256 = "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856"
RAW_BYTES = 68231832
EXPECTED_BYTES = 145920
_STATES = (
    ("input_hidden", "BF16", [1, 6144], 12288),
    ("hidden", "BF16", [1, 6144], 12288),
    ("residual", "BF16", [1, 6144], 12288),
    ("model.layers.0.self_attn.attn", "U8", [2, 64, 656], 83968),
    ("model.layers.0.self_attn.indexer.k_cache", "U8", [2, 64, 132], 16896),
    ("topk", "I32", [2048], 8192),
)
_HELPERS = {
    "runtime/experiments/glm_moe_dsa/export_causal_routes.py": "3c0ca79d6096cc2c16ca5edffbdb81743aab4f33714bf2d5fc10cd3060bef85a",
    "src/mirage/io_reader.py": "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
    "runtime/backends/deepgemm_aot/tools/aot_freeze_support.py": "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
}


def _select(receipt, raw):
    for key, value in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-prefix-sequence-reference",
        "status": "diagnostic-profile-pending-not-mirage-accepted",
    }.items():
        frozen._same(receipt[key], value, "original receipt " + key)
    frozen._same(receipt["scope"]["layer_ids"], list(range(7)), "original prefix")
    frozen._same(
        [receipt["scope"]["generated_tokens"], receipt["scope"]["full_model"]],
        [False, False],
        "original bounded supplied-token scope",
    )
    frozen._same(receipt["target"]["model_id"], "zai-org/GLM-5.3", "original model")
    frozen._same(
        receipt["target"]["revision"],
        "187fb9fff6319062325ff825627ef6db084d9bc6",
        "original revision",
    )
    fixture = receipt["fixture"]
    frozen._same(fixture["token_ids"], list(range(42, 107)), "original supplied tokens")
    frozen._same(len(fixture["first"]), 65, "first capture length")
    first = fixture["first"][0]
    frozen._same(
        [first["position"], first["token_id"]], [0, 42], "selected position/token"
    )
    layer = first["layers"][0]
    frozen._same(
        [layer["layer_id"], layer["is_moe"], layer["input_residual_is_none"]],
        [0, False, True],
        "selected original dense layer",
    )
    frozen._same(
        receipt["artifacts"]["first"],
        {"file": "first.safetensors", "bytes": RAW_BYTES, "sha256": RAW_SHA256},
        "first artifact binding",
    )
    frozen._same(len(raw), RAW_BYTES, "complete original raw size")
    header_bytes = struct.unpack_from("<Q", raw)[0]
    if not 0 < header_bytes <= 8 * 1024**2 or 8 + header_bytes >= len(raw):
        raise ValueError("invalid SafeTensors header extent")
    header = frozen._json(
        raw[8 : 8 + header_bytes]
    )  # Rejects duplicate keys at every depth.
    if type(header) is not dict or len(header) != 3185:
        raise ValueError("original SafeTensors key count differs")
    base = 8 + header_bytes
    body_bytes = len(raw) - base
    widths = {"BF16": 2, "U8": 1, "I32": 4}
    extents = []
    for name, entry in header.items():
        frozen._same(
            sorted(entry),
            ["data_offsets", "dtype", "shape"],
            "SafeTensors tensor fields",
        )
        if entry["dtype"] not in widths or type(entry["shape"]) is not list:
            raise ValueError("unknown original tensor dtype/shape: " + name)
        shape = [frozen._integer(x, "tensor dimension") for x in entry["shape"]]
        offsets = entry["data_offsets"]
        if type(offsets) is not list or len(offsets) != 2:
            raise ValueError("invalid tensor offset pair: " + name)
        start, end = [frozen._integer(x, "tensor offset") for x in offsets]
        if (
            not 0 <= start < end <= body_bytes
            or end - start != math.prod(shape) * widths[entry["dtype"]]
        ):
            raise ValueError("tensor extent outside archive or shape: " + name)
        extents.append((start, end))
    cursor = 0
    for start, end in sorted(extents):
        if start != cursor:
            raise ValueError("tensor extents overlap or contain gaps")
        cursor = end
    frozen._same(cursor, body_bytes, "complete original physical extent closure")
    frozen._same(
        sorted(layer["tensors"]),
        sorted(state[0] for state in _STATES),
        "six original layer0 tensor roles",
    )
    parts, states, output_offset = [], [], 0
    for role, dtype, shape, size in _STATES:
        key = "position.0.layer.0." + role
        entry, expected = header[key], layer["tensors"][role]
        torch_dtype = {
            "BF16": "torch.bfloat16",
            "U8": "torch.uint8",
            "I32": "torch.int32",
        }[dtype]
        frozen._same(
            [
                entry["dtype"],
                entry["shape"],
                expected["dtype"],
                expected["shape"],
                expected["finite"],
            ],
            [dtype, shape, torch_dtype, shape, True],
            "selected state physical metadata " + role,
        )
        start, end = entry["data_offsets"]
        value = raw[base + start : base + end]
        frozen._same(
            [len(value), frozen._sha(value)],
            [size, expected["sha256"]],
            "selected state bytes/SHA " + role,
        )
        if dtype == "BF16" and any(
            (value[i] | value[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, size, 2)
        ):
            raise ValueError("nonfinite selected BF16 state: " + role)
        states.append(
            {
                "role": role,
                "source_tensor": key,
                "dtype": dtype,
                "shape": shape,
                "source_data_offsets": [start, end],
                "source_file_offset": base + start,
                "bytes": size,
                "sha256": frozen._sha(value),
                "output_offset": output_offset,
            }
        )
        output_offset += size
        parts.append(value)
    expected = b"".join(parts)
    frozen._same(
        [output_offset, len(expected)],
        [EXPECTED_BYTES, EXPECTED_BYTES],
        "fixed six-state output extent",
    )
    return expected, states, header_bytes


def extract_layer0_state_reference(reference_dir, output_dir) -> dict:
    """Publish expected.bin + receipt.json after all source FDs close successfully.

    As in the frozen AOT publisher, competing publishers to one final name
    must be externally serialized. No expected bytes are native inputs.
    """
    reference, output = frozen._path(reference_dir), frozen._path(output_dir)
    if output.exists():
        raise ValueError("output must be a fresh nonexistent directory")
    if not reference.is_dir() or not output.parent.is_dir():
        raise ValueError("reference and output parent must be existing directories")
    with ExitStack() as stack:
        retained = []

        def read(path, maximum, digest):
            path = frozen._path(path)
            reader = frozen.BufferedPreadReader(path)
            stack.callback(reader.close)
            value = frozen._read(reader, path, maximum, digest)
            retained.append((reader, path, maximum, digest))
            return value

        for name, digest in _HELPERS.items():
            read(frozen._REPO / name, 1024**2, digest)
        # Read the executing script through the same regular-FD boundary.
        script_path = frozen._path(Path(__file__))
        script_reader = frozen.BufferedPreadReader(script_path)
        stack.callback(script_reader.close)
        if not 0 < script_reader.identity.size < 1024**2:
            raise ValueError("extractor source size differs")
        script = script_reader.read_exact(
            0, script_reader.identity.size, "extractor source"
        )
        script_sha = frozen._sha(script)
        frozen._read(script_reader, script_path, 1024**2, script_sha)
        retained.append((script_reader, script_path, 1024**2, script_sha))
        encoded = read(reference / "receipt.json", 8 * 1024**2, RECEIPT_SHA256)
        raw = read(reference / "first.safetensors", RAW_BYTES, RAW_SHA256)
        original = frozen._json(encoded)
        expected, states, header_bytes = _select(original, raw)
        result = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-layer0-state-extraction",
            "extraction_completed": True,
            "scope": "frozen supplied-token Worker first capture, position0 layer0 only",
            "position": 0,
            "layer_id": 0,
            "supplied_token_id": 42,
            "capture": "first",
            "expected_only": True,
            "native_input_authorized": False,
            "reference_rerun": False,
            "native_execution_performed": False,
            "mirage_runtime_qualified": False,
            "target": original["target"],
            "original_reference_status": original["status"],
            "source_receipt": {
                "file": "receipt.json",
                "bytes": len(encoded),
                "sha256": RECEIPT_SHA256,
            },
            "source_archive": {
                "file": "first.safetensors",
                "bytes": RAW_BYTES,
                "sha256": RAW_SHA256,
                "header_bytes": header_bytes,
                "tensor_snapshots": 3185,
            },
            "original_worker": {
                "image_id": original["implementation"]["image_id"],
                "vllm_revision": original["implementation"]["vllm_revision"],
                "sequence_runner_sha256": original["implementation"]["runner_sha256"],
                "profile_sha256": frozen._sha(
                    frozen.aot.canonical_json(
                        original["implementation"]["worker_reference_profile"]
                    )
                ),
            },
            "extractor_source_sha256": script_sha,
            "helper_source_sha256": dict(_HELPERS),
            "byte_order": "unchanged little-endian source storage",
            "states": states,
            "artifact": {
                "file": "expected.bin",
                "bytes": EXPECTED_BYTES,
                "sha256": frozen._sha(expected),
            },
        }
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output.name}.layer0-states-", dir=output.parent)
        )
        try:
            (staging / "expected.bin").write_bytes(expected)
            result_bytes = frozen.aot.canonical_json(result) + b"\n"
            (staging / "receipt.json").write_bytes(result_bytes)
            for reader, path, maximum, digest in retained:
                frozen._read(reader, path, maximum, digest)
            stack.close()
            frozen._same(
                sorted(p.name for p in staging.iterdir()),
                ["expected.bin", "receipt.json"],
                "output file closure",
            )
            for name, value in (
                ("expected.bin", expected),
                ("receipt.json", result_bytes),
            ):
                path = frozen._path(staging / name)
                reader = frozen.BufferedPreadReader(path)
                try:
                    frozen._read(reader, path, len(value), frozen._sha(value))
                finally:
                    reader.close()
            frozen._path(staging)
            frozen._path(output)
            frozen.aot.publish_staging_directory(staging, output)
        except BaseException:
            try:
                shutil.rmtree(staging)
            except OSError:
                pass  # Preserve the original failure, including an indeterminate-root error.
            raise
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        extract_layer0_state_reference(args.reference_dir, args.output)
    except Exception as error:  # noqa: BLE001 -- failed extraction is never acceptance
        print(f"layer0 state extraction failed: {error}", file=sys.stderr)
        return 1
    return 0  # No fallible output or source cleanup after publication.


if __name__ == "__main__":
    raise SystemExit(main())
