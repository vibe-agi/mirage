"""Publish a rank-local NVFP4 package stage after immutable source checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from mirage.adapters.deepseek_v41_nvfp4_pack import KERNEL_ID, QUANTIZATION_ID, load_nvfp4_kernel_layout
from mirage.adapters.deepseek_v41_nvfp4 import MODEL_ID, REVISION
from mirage.errors import MirageError


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""): d.update(chunk)
    return d.hexdigest()


def build_package(source: Path, layout: Path, rank: int, output: Path) -> dict[str, object]:
    if rank not in (0, 1): raise MirageError("rank must be 0 or 1")
    loaded = load_nvfp4_kernel_layout(layout)
    # The generic resident/expert publication wiring is not available in this
    # standalone CLI yet.  Refuse before creating a stage rather than ever
    # publishing an empty directory that looks runtime-ready.
    raise MirageError("NVFP4 package builder is unavailable until resident/expert publication is wired")
    source = source.expanduser().resolve(); output = output.expanduser().resolve()
    receipt_path = source / "acquisition.json"
    if not receipt_path.is_file(): raise MirageError("source acquisition receipt is missing")
    try: receipt = json.loads(receipt_path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc: raise MirageError("invalid source acquisition receipt") from exc
    if receipt.get("model_id") != MODEL_ID or receipt.get("revision") != REVISION:
        raise MirageError("source identity is not the pinned NVIDIA snapshot")
    gate = source / "task2-gate.json"
    if not gate.is_file(): raise MirageError("recorded Task 2 gate is missing")
    try: gate_value = json.loads(gate.read_bytes())
    except (OSError, json.JSONDecodeError) as exc: raise MirageError("invalid Task 2 gate") from exc
    if gate_value.get("qualified") is not True: raise MirageError("Task 2 gate does not authorize publication")
    files = receipt.get("files")
    if not isinstance(files, list) or not files: raise MirageError("source receipt has no verified files")
    expected = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"} | {
        f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)}
    if {item.get("path") for item in files if isinstance(item, dict)} != expected:
        raise MirageError("source receipt does not contain the complete pinned file set")
    for item in files:
        if not isinstance(item, dict): raise MirageError("source receipt file entry is malformed")
        path = source / str(item.get("path", ""))
        if not path.is_file() or path.stat().st_size != item.get("bytes") or _sha(path) != item.get("sha256"):
            raise MirageError(f"source mutation or partial download: {path.name}")
    # A runtime package cannot be produced from metadata alone.  The full
    # audited build inputs are deliberately required before creating a stage.
    for required in ("rank-plan.json", "physical-manifest.json"):
        if not (source / required).is_file():
            raise MirageError(f"complete build input is missing: {required}")
    if output.exists(): raise MirageError("refusing to overwrite an existing package")
    parent = output.parent; parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=parent))
    try:
        (stage / "expert").mkdir()
        identity = {"schema_version": 1, "kind": "deepseek-v41-nvfp4-rank-package",
                    "model_id": MODEL_ID, "revision": REVISION, "tp_rank": rank,
                    "target_sm": "sm_121", "code_arch": loaded.code_arch,
                    "kernel_id": KERNEL_ID, "quantization_id": QUANTIZATION_ID,
                    "layout_sha256": loaded.layout_sha256}
        (stage / "plan.json").write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n")
        memory = {"logical_source_bytes": sum(int(x["bytes"]) for x in files),
                  "stored_block_bytes": 0, "arena_slot_bytes": 19_906_584,
                  "scratch_bytes": 52_480, "host_headroom_bytes": 8 * 1024**3}
        (stage / "memory-receipt.json").write_text(json.dumps(memory, sort_keys=True, indent=2) + "\n")
        (stage / "source-receipt.json").write_bytes(receipt_path.read_bytes())
        with (stage / "publication.json").open("w") as f:
            json.dump({"atomic": True, "kernel_id": KERNEL_ID, "layout_sha256": loaded.layout_sha256}, f, sort_keys=True, indent=2); f.write("\n")
        for path in stage.rglob("*"):
            if path.is_file():
                with path.open("rb") as f: os.fsync(f.fileno())
        os.replace(stage, output)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True); raise
    return identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True); parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_package(args.source, args.layout, args.rank, args.output), sort_keys=True, indent=2))


if __name__ == "__main__": main()
