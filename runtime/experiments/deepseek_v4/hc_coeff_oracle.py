"""Freeze official V4 Sinkhorn pre/post/comb from admitted layer-0 HC mixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(model: Path, hc_reference: Path, hc_package: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("HC coefficient output must be a new child directory")
    reference_raw = (hc_reference / "receipt.json").read_bytes()
    reference = json.loads(reference_raw)
    package_raw = (hc_package / "receipt.json").read_bytes()
    package = json.loads(package_raw)
    packed = (hc_package / "hc.pack").read_bytes()
    if (reference.get("kind") != "deepseek-v4-layer0-hc-tp1-oracle" or
            package.get("kind") != "deepseek-v4-layer0-hc-direct-probe" or
            len(packed) != package["pack_bytes"] or sha(packed) != package["pack_sha256"]):
        raise ValueError("HC source/reference identity differs")
    reference_rows = {item["role"]: item for item in reference["artifacts"]}
    views = {item["role"]: item for item in package["views"]}

    def tensor(directory: Path, role: str, shape: tuple[int, ...], rows, payload: bytes | None = None):
        row = rows[role]
        if payload is None:
            payload = (directory / f"{role}.bin").read_bytes()
        if (row["dtype"] not in ("float32", "F32") or row["shape"] != list(shape) or
                len(payload) != row["bytes"] or sha(payload) != row["sha256"]):
            raise ValueError(f"HC FP32 operand differs: {role}")
        return torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(shape).to("cuda")

    def packed_tensor(role: str, shape: tuple[int, ...]):
        row = views[role]
        payload = packed[row["offset"]:row["offset"] + row["bytes"]]
        return tensor(hc_package, role, shape, views, payload)

    sys.path.insert(0, str(model / "inference"))
    import kernel as official  # noqa: PLC0415 - pinned offline reference

    artifacts = {}
    for side in ("attn", "ffn"):
        mixes = tensor(hc_reference, f"{side}_mixes_fp32", (1, 1, 24), reference_rows)
        scale = packed_tensor(f"hc.{side}.scale", (3,))
        base = packed_tensor(f"hc.{side}.base", (24,))
        pre, post, comb = official.hc_split_sinkhorn(mixes, scale, base, 4, 20, 1e-6)
        for role, value in ((f"{side}_post_fp32", post),
                            (f"{side}_comb_fp32", comb)):
            expected = tensor(hc_reference, role, tuple(value.shape), reference_rows)
            if raw(value) != raw(expected):
                raise ValueError(f"official Sinkhorn {role} differs from HC reference")
        artifacts[f"{side}_pre_coeff_fp32"] = pre
        artifacts[f"{side}_post_fp32"] = post
        artifacts[f"{side}_comb_fp32"] = comb
    output.mkdir()
    entries = []
    for role, value in artifacts.items():
        payload = raw(value)
        (output / f"{role}.bin").write_bytes(payload)
        entries.append({"role": role, "dtype": "float32", "shape": list(value.shape),
                        "bytes": len(payload), "sha256": sha(payload)})
    receipt = {"schema_version": 1, "kind": "deepseek-v4-layer0-hc-sinkhorn-oracle",
               "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
               "hc_reference_receipt_sha256": sha(reference_raw),
               "hc_package_receipt_sha256": sha(package_raw),
               "official_kernel_sha256": sha((model / "inference/kernel.py").read_bytes()),
               "script_sha256": sha(Path(__file__).read_bytes()), "artifacts": entries}
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({row["role"]: row["sha256"] for row in entries
                      if row["role"].endswith("pre_coeff_fp32")}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("hc_reference", type=Path)
    parser.add_argument("hc_package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.hc_reference, args.hc_package, args.output)
