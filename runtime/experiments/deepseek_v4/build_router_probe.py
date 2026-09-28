"""Build the direct source operands for the bounded V4 layer-0 hash Router."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from array import array
from pathlib import Path

from mirage.adapters.deepseek_v4 import inspect_deepseek_v4_text
from mirage.inspection import inspect_model
from mirage.source_reader import SourceTensorReader
from runtime.backends.deepgemm_aot.tools.aot_freeze_support import (
    publish_staging_directory,
)


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fp32_router_weight(bf16: bytes) -> bytes:
    if sys.byteorder != "little" or len(bf16) % 2:
        raise ValueError("Router BF16 conversion requires aligned little-endian input")
    words = array("H")
    words.frombytes(bf16)
    return array("I", (word << 16 for word in words)).tobytes()


def validate_hash_table(payload: bytes, experts: int, top_k: int) -> None:
    if sys.byteorder != "little" or len(payload) % (top_k * 8):
        raise ValueError("hash Router table shape/endian differs")
    ids = array("q")
    ids.frombytes(payload)
    for start in range(0, len(ids), top_k):
        row = ids[start:start + top_k]
        if len(set(row)) != top_k or any(not 0 <= item < experts for item in row):
            raise ValueError(f"hash Router table row {start // top_k} differs")


def build(model: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Router probe output must be a new child directory")
    config_raw = (model / "config.json").read_bytes()
    inspection = inspect_model(model, hash_router=True)
    contract = inspect_deepseek_v4_text(json.loads(config_raw), inspection)
    roles = ("router.weight", "router.tid2eid")
    sources = {item.role: item.tensor for item in contract.source_tensors
               if item.layer_id == 0 and item.role in roles}
    if set(sources) != set(roles):
        raise ValueError("layer-0 hash Router source roles differ")
    staging = Path(tempfile.mkdtemp(prefix=".v4-router-probe-", dir=output.parent))
    try:
        pack = bytearray()
        views = []
        with SourceTensorReader(model, inspection.shard_file_bytes,
                                tuple(sources[role] for role in roles)) as reader:
            for role in roles:
                record = sources[role]
                value = reader.read(record)
                if role == "router.tid2eid":
                    validate_hash_table(value.payload, contract.num_experts,
                                        contract.top_k)
                payload = (fp32_router_weight(value.payload)
                           if role == "router.weight" else value.payload)
                offset = len(pack)
                pack.extend(payload)
                views.append({"role": ("router.weight_fp32" if role == "router.weight" else role),
                              "source_role": role, "offset": offset,
                              "bytes": len(payload),
                              "dtype": ("F32" if role == "router.weight" else record.dtype),
                              "shape": list(record.shape),
                              "conversion": ("bf16-bits-to-fp32-little-endian"
                                             if role == "router.weight" else "identity"),
                              "sha256": sha(payload),
                              "source": value.identity.to_dict()})
        (staging / "router.pack").write_bytes(pack)
        receipt = {
            "schema_version": 1, "kind": "deepseek-v4-layer0-hash-router-direct-probe",
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "config_sha256": sha(config_raw),
            "source_layout_sha256": inspection.layout_sha256,
            "router_content_sha256": inspection.router_content_sha256,
            "pack_sha256": sha(pack), "pack_bytes": len(pack),
            "views": views, "script_sha256": sha(Path(__file__).read_bytes()),
        }
        (staging / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        staging.chmod(0o755)
        publish_staging_directory(staging, output)
        print(json.dumps({"pack_sha256": receipt["pack_sha256"],
                          "pack_bytes": len(pack), "views": len(views)}, sort_keys=True))
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.model, args.output)
