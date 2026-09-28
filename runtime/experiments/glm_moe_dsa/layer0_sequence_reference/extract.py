"""Extract frozen layer0 states at supplied positions 0..64 for offline comparison.

expected.bin is never native input. No Torch, CUDA, checkpoint loading or
numerical implementation runs here. Successful CLI publication is quiet.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layer0_state_reference import extract as first_frame

frozen = first_frame.frozen
RECEIPT_SHA256 = "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64"
RAW_SHA256 = "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856"
RAW_BYTES = 68231832
FRAME_BYTES = 145920
EXPECTED_BYTES = 9484800
_STATES = (
    ("input_hidden", "BF16", (1, 6144), 12288),
    ("hidden", "BF16", (1, 6144), 12288),
    ("residual", "BF16", (1, 6144), 12288),
    ("model.layers.0.self_attn.attn", "U8", (2, 64, 656), 83968),
    ("model.layers.0.self_attn.indexer.k_cache", "U8", (2, 64, 132), 16896),
    ("topk", "I32", (2048,), 8192),
)
_HELPERS = {
    "runtime/experiments/glm_moe_dsa/layer0_state_reference/extract.py": "e06e8711b4a3d5b2750bb769e28e174b7ec35e0055cd67633afaabab9d305f0d",
    "runtime/experiments/glm_moe_dsa/export_causal_routes.py": "3c0ca79d6096cc2c16ca5edffbdb81743aab4f33714bf2d5fc10cd3060bef85a",
    "src/mirage/io_reader.py": "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
    "runtime/backends/deepgemm_aot/tools/aot_freeze_support.py": "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
}


def _sequence(original, raw):
    # The frozen validator closes all 3185 physical extents and verifies frame0.
    # Parse only the small validated header again, never reread the archive per frame.
    frame0, _, header_bytes = first_frame._select(original, raw)
    header = frozen._json(raw[8 : 8 + header_bytes])
    base = 8 + header_bytes
    fixture = original["fixture"]
    frozen._same(
        [
            fixture["max_positions"],
            fixture["block_size"],
            fixture["reset_count"],
            fixture["reset_replay_bitwise_equal"],
        ],
        [128, 64, 1, True],
        "original sequence/reset contract",
    )
    frozen._same(
        frozen._sha(frozen.aot.canonical_json(fixture["first"])),
        fixture["first_sha256"],
        "original first metadata SHA",
    )
    frozen._same(
        fixture["first_sha256"],
        fixture["reset_replay_sha256"],
        "original reset metadata equality",
    )
    for name in (
        "consecutive_supplied_tokens",
        "native_kv_retained_between_tokens",
        "same_allocation_reset_replay",
    ):
        frozen._same(original["scope"][name], True, "original scope " + name)
    for role, _, shape, size in _STATES[3:5]:
        layout = fixture["cache_layouts"][role]
        fields = (
            "shape",
            "dtype",
            "storage_block_size",
            "kernel_block_size",
            "logical_pages",
            "physical_blocks_per_logical_page",
            "page_size_bytes",
            "max_positions",
        )
        frozen._same(
            [layout[field] for field in fields],
            [list(shape), "torch.uint8", 64, 64, 2, 1, size // 2, 128],
            "original complete physical cache layout " + role,
        )
    frozen._same(
        original["fixed_gate"]["completed_cache_tiles_preserved"],
        True,
        "original completed-cache-page gate",
    )
    previous_caches = {}
    parts, positions, output_offset = [], [], 0
    for position, step in enumerate(fixture["first"]):
        frozen._same(
            [step["position"], step["token_id"], len(step["layers"])],
            [position, position + 42, 7],
            "selected position/token/prefix",
        )
        layer = step["layers"][0]
        frozen._same(
            [
                layer["layer_id"],
                layer["is_moe"],
                layer["input_residual_is_none"],
                layer["indexer_source_layer"],
            ],
            [0, False, True, 0],
            "selected original dense/full layer",
        )
        frozen._same(
            sorted(layer["tensors"]),
            sorted(s[0] for s in _STATES),
            "six original layer0 tensor roles",
        )
        frame_parts, states = [], []
        for role, dtype, shape, size in _STATES:
            key = f"position.{position}.layer.0.{role}"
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
                [dtype, list(shape), torch_dtype, list(shape), True],
                "selected state physical metadata " + key,
            )
            start, end = entry["data_offsets"]
            value = raw[base + start : base + end]
            digest = frozen._sha(value)
            frozen._same(
                [len(value), digest],
                [size, expected["sha256"]],
                "selected state bytes/SHA " + key,
            )
            if dtype == "BF16" and any(
                (value[i] | value[i + 1] << 8) & 0x7F80 == 0x7F80
                for i in range(0, size, 2)
            ):
                raise ValueError("nonfinite selected BF16 state: " + key)
            descriptor = {
                "role": role,
                "source_tensor": key,
                "dtype": dtype,
                "shape": list(shape),
                "source_data_offsets": [start, end],
                "source_file_offset": base + start,
                "bytes": size,
                "sha256": digest,
                "output_offset": output_offset,
            }
            if dtype == "U8":
                # Native packing within a page stays opaque. Inspect full physical
                # snapshots, never synthesize bytes or assume per-token row packing.
                page_bytes = fixture["cache_layouts"][role]["page_size_bytes"]
                history_bytes = (position // 64) * page_bytes
                future_start = (position // 64 + 1) * page_bytes
                if (
                    history_bytes
                    and value[:history_bytes] != previous_caches[role][:history_bytes]
                ):
                    raise ValueError("completed cache history page changed: " + key)
                if any(value[future_start:]):
                    raise ValueError("unwritten future cache page is not zero: " + key)
                descriptor["cache_page_checks"] = {
                    "completed_history_bytes": history_bytes,
                    "unwritten_future_bytes": size - future_start,
                    "history_byte_exact": True,
                    "unwritten_future_zero": True,
                }
                previous_caches[role] = value
            states.append(descriptor)
            output_offset += size
            frame_parts.append(value)
        frame = b"".join(frame_parts)
        frozen._same(len(frame), FRAME_BYTES, "fixed six-state frame extent")
        if position == 0:
            frozen._same(frozen._sha(frame), frozen._sha(frame0), "frozen first frame")
        positions.append(
            {
                "position": position,
                "supplied_token_id": position + 42,
                "output_offset": position * FRAME_BYTES,
                "bytes": FRAME_BYTES,
                "sha256": frozen._sha(frame),
                "states": states,
            }
        )
        parts.append(frame)
    expected = b"".join(parts)
    frozen._same(
        [len(positions), output_offset, len(expected)],
        [65, EXPECTED_BYTES, EXPECTED_BYTES],
        "complete sequence extent",
    )
    return expected, positions, header_bytes


def extract_layer0_sequence_reference(reference_dir: Path, output_dir: Path) -> dict:
    """Publish only after all input FDs reverify and close successfully.

    Competing publishers to one final name must be externally serialized,
    as required by the frozen AOT publisher. Returned metadata is caller-owned.
    """
    reference, output = frozen._path(reference_dir), frozen._path(output_dir)
    if output.exists():
        raise ValueError("output must be a fresh nonexistent directory")
    if not reference.is_dir() or not output.parent.is_dir():
        raise ValueError("reference and output parent must be existing directories")
    with ExitStack() as stack:
        retained = []

        def read(path, maximum, digest=None):
            path = frozen._path(path)
            reader = frozen.BufferedPreadReader(path)
            stack.callback(reader.close)
            if digest is None:
                if not 0 < reader.identity.size < maximum:
                    raise ValueError("extractor source size differs")
                digest = frozen._sha(
                    reader.read_exact(0, reader.identity.size, path.name)
                )
            value = frozen._read(reader, path, maximum, digest)
            retained.append((reader, path, maximum, digest))
            return value

        for name, digest in _HELPERS.items():
            read(frozen._REPO / name, 1024**2, digest)
        script = read(Path(__file__), 1024**2)
        encoded = read(reference / "receipt.json", 8 * 1024**2, RECEIPT_SHA256)
        raw = read(reference / "first.safetensors", RAW_BYTES, RAW_SHA256)
        original = frozen._json(encoded)
        expected, positions, header_bytes = _sequence(original, raw)
        result = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-layer0-sequence-state-extraction",
            "extraction_completed": True,
            "scope": "frozen supplied-token Worker first capture, positions0..64 layer0 only",
            "phase": "supplied_tokens",
            "layer_id": 0,
            "capture": "first",
            "positions_count": 65,
            "bytes_per_position": FRAME_BYTES,
            "expected_only": True,
            "native_input_authorized": False,
            "generated_tokens": False,
            "full_model": False,
            "reference_rerun": False,
            "native_execution_performed": False,
            "mirage_runtime_qualified": False,
            "target": copy.deepcopy(original["target"]),
            "original_reference_status": original["status"],
            "original_scope": copy.deepcopy(original["scope"]),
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
                **copy.deepcopy(original["implementation"]),
                "profile_sha256": frozen._sha(
                    frozen.aot.canonical_json(
                        original["implementation"]["worker_reference_profile"]
                    )
                ),
            },
            "source_first_metadata_sha256": original["fixture"]["first_sha256"],
            "source_reset_replay_metadata_sha256": original["fixture"][
                "reset_replay_sha256"
            ],
            "extractor_source_sha256": frozen._sha(script),
            "helper_source_sha256": dict(_HELPERS),
            "byte_order": "unchanged little-endian source storage",
            "cache_layouts": {
                role: copy.deepcopy(original["fixture"]["cache_layouts"][role])
                for role, _, _, _ in _STATES[3:5]
            },
            "cache_validation": {
                "full_snapshots_sha_verified": 130,
                "pre_step_raw_available": False,
                "initial_state_provenance": "pinned Worker reset zeroed and checked entire caches before first pass; no pre-step raw exported",
                "within_page_packing": "opaque; all bytes retained and matched to each original tensor SHA",
                "completed_history_pages_byte_exact": True,
                "unwritten_future_pages_zero": True,
            },
            "positions": positions,
            "artifact": {
                "file": "expected.bin",
                "bytes": EXPECTED_BYTES,
                "sha256": frozen._sha(expected),
            },
        }
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output.name}.layer0-sequence-", dir=output.parent
            )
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
                pass  # Preserve the original failure, including an untrusted-root error.
            raise
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        extract_layer0_sequence_reference(args.reference_dir, args.output)
    except Exception as error:  # noqa: BLE001 -- failed extraction is never acceptance
        print(f"layer0 sequence extraction failed: {error}", file=sys.stderr)
        return 1
    return 0  # No fallible output or source cleanup after publication.


if __name__ == "__main__":
    raise SystemExit(main())
