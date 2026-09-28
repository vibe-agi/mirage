"""Build direct layer-0 Attention operands for native numerical gates."""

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
from runtime.backends.deepgemm_aot.tools.aot_freeze_support import (
    publish_staging_directory,
)


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build(model: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Attention probe output must be a new child directory")
    config_raw = (model / "config.json").read_bytes()
    inspection = inspect_model(model, hash_router=False)
    contract = inspect_deepseek_v4_text(json.loads(config_raw), inspection)
    fp8_roles = tuple(f"attention.{projection}.{kind}" for projection in
                      ("wq_a", "wq_b", "wkv", "wo_b") for kind in ("weight", "scale"))
    raw_roles = fp8_roles + ("attention.q_norm", "attention.kv_norm", "attention.sink")
    source_roles = raw_roles + ("attention.wo_a.weight", "attention.wo_a.scale")
    sources = {item.role: item.tensor for item in contract.source_tensors
               if item.layer_id == 0 and item.role in source_roles}
    if set(sources) != set(source_roles):
        raise ValueError("layer-0 Attention source roles differ")
    staging = Path(tempfile.mkdtemp(prefix=".v4-attention-probe-", dir=output.parent))
    try:
        pack = bytearray()
        views = []
        with SourceTensorReader(model, inspection.shard_file_bytes,
                                tuple(sources[role] for role in source_roles)) as reader:
            for role in raw_roles:
                record = sources[role]
                value = reader.read(record)
                offset = len(pack)
                pack.extend(value.payload)
                views.append({"role": role, "offset": offset,
                              "bytes": len(value.payload), "dtype": record.dtype,
                              "shape": list(record.shape),
                              "sha256": value.identity.sha256,
                              "source": value.identity.to_dict()})
            weight = reader.read(sources["attention.wo_a.weight"])
            scale = reader.read(sources["attention.wo_a.scale"])
            if (sources["attention.wo_a.weight"].shape != (8192, 4096) or
                    sources["attention.wo_a.scale"].shape != (64, 32)):
                raise ValueError("layer-0 WO-A conversion shape differs")
            import torch  # noqa: PLC0415 - offline conversion, never online
            w = torch.frombuffer(bytearray(weight.payload), dtype=torch.uint8)
            w = w.view(torch.float8_e4m3fn).reshape(8192, 4096)
            s = torch.frombuffer(bytearray(scale.payload), dtype=torch.uint8)
            s = s.view(torch.float8_e8m0fnu).reshape(64, 32)
            converted = (w.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() *
                         s[:, None, :, None].float())
            converted = converted.flatten(2, 3).flatten(0, 1).bfloat16()
            payload = converted.contiguous().view(torch.uint8).numpy().tobytes()
            offset = len(pack)
            pack.extend(payload)
            views.append({"role": "attention.wo_a.weight_bf16", "offset": offset,
                          "bytes": len(payload), "dtype": "BF16", "shape": [8192, 4096],
                          "sha256": sha(payload),
                          "conversion": "official block-FP8 scale to BF16",
                          "sources": [weight.identity.to_dict(), scale.identity.to_dict()]})
        (staging / "attention.pack").write_bytes(pack)
        receipt = {
            "schema_version": 1, "kind": "deepseek-v4-layer0-attention-direct-probe",
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "config_sha256": sha(config_raw),
            "source_layout_sha256": inspection.layout_sha256,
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
