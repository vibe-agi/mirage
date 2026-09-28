"""Build aligned direct HC operands for the official V4 layer-0 native gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from mirage.adapters.deepseek_v4 import inspect_deepseek_v4_text
from mirage.inspection import inspect_model
from mirage.source_reader import SourceTensorReader
from runtime.backends.deepgemm_aot.tools.aot_freeze_support import publish_staging_directory


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build(model: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("HC output must be a new child directory")
    config_raw = (model / "config.json").read_bytes()
    inspection = inspect_model(model, hash_router=False)
    contract = inspect_deepseek_v4_text(json.loads(config_raw), inspection)
    roles = tuple(role for side in ("attn", "ffn") for role in
                  (f"hc.{side}.fn", f"hc.{side}.scale", f"hc.{side}.base",
                   f"{side}_norm"))
    sources = {item.role: item.tensor for item in contract.source_tensors
               if item.layer_id == 0 and item.role in roles}
    if set(sources) != set(roles):
        raise ValueError("layer-0 HC source roles differ")
    staging = Path(tempfile.mkdtemp(prefix=".v4-hc-probe-", dir=output.parent))
    try:
        pack = bytearray()
        views = []
        with SourceTensorReader(model, inspection.shard_file_bytes,
                                tuple(sources[role] for role in roles)) as reader:
            for role in roles:
                value = reader.read(sources[role])
                pack.extend(bytes(-len(pack) % 256))
                offset = len(pack)
                pack.extend(value.payload)
                views.append({"role": role, "offset": offset,
                              "bytes": len(value.payload),
                              "dtype": sources[role].dtype,
                              "shape": list(sources[role].shape),
                              "sha256": value.identity.sha256,
                              "source": value.identity.to_dict()})
        (staging / "hc.pack").write_bytes(pack)
        receipt = {"schema_version": 1, "kind": "deepseek-v4-layer0-hc-direct-probe",
                   "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                   "config_sha256": sha(config_raw),
                   "source_layout_sha256": inspection.layout_sha256,
                   "pack_sha256": sha(pack), "pack_bytes": len(pack),
                   "views": views, "script_sha256": sha(Path(__file__).read_bytes())}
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
