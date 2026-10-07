"""Resumable, immutable acquisition of the pinned NVIDIA NVFP4 snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from mirage.adapters.deepseek_v41_nvfp4 import (MODEL_ID, REVISION, SHARD_HEADERS_SHA256,
    CONFIG_CANONICAL_SHA256, QUANTIZATION_METADATA_SHA256, ORIGINAL_INDEX_SHA256)
from mirage.errors import MirageError

DEFAULT_ENDPOINT = "https://hf-mirror.com"
SHARD_COUNT = 48


def _authoritative_files() -> dict[str, dict[str, object]]:
    """Read Task 1's immutable source-tree/metadata, never an output receipt."""
    root = Path(__file__).resolve().parents[4]
    metadata = root / ".superpowers/sdd/2026-10-07-v41-nvfp4/source-metadata/receipt.json"
    tree = root / ".superpowers/sdd/2026-10-07-v41-nvfp4/source-tree.json"
    try:
        receipt = json.loads(metadata.read_bytes()); entries = json.loads(tree.read_bytes())
    except (OSError, ValueError) as exc:
        raise MirageError("Task 1 pinned source provenance is unavailable") from exc
    result = {name: dict(item) for name, item in receipt.get("files", {}).items()}
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = item.get("path")
        if not isinstance(name, str) or (not name.endswith(".safetensors") and name not in result):
            continue
        result.setdefault(name, {"bytes": item.get("size")})
        lfs = item.get("lfs")
        if isinstance(lfs, dict) and isinstance(lfs.get("oid"), str):
            result[name]["lfs_oid"] = lfs["oid"]
            result[name]["lfs_size"] = lfs.get("size")
    for i in range(1, SHARD_COUNT + 1):
        name = f"model-{i:05d}-of-{SHARD_COUNT:05d}.safetensors"
        if name not in result or not result[name].get("lfs_oid"):
            raise MirageError(f"Task 1 source-tree is missing LFS provenance for {name}")
    return result


def _header_digest(path: Path, expected_size: int) -> str:
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise MirageError(f"safetensors header is truncated: {path.name}")
        header_size = int.from_bytes(raw, "little")
        if header_size <= 0 or header_size > 8 * 1024 * 1024 or 8 + header_size > expected_size:
            raise MirageError(f"safetensors header extent is invalid: {path.name}")
        return hashlib.sha256(stream.read(header_size)).hexdigest()


def _verify_pinned_file(path: Path, name: str, expected: dict[str, object]) -> None:
    size = expected.get("bytes")
    if type(size) is not int or path.stat().st_size != size:
        raise MirageError(f"source extent differs from Task 1 for {name}")
    if name == "config.json":
        value = json.loads(path.read_bytes()); canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest() != CONFIG_CANONICAL_SHA256:
            raise MirageError("downloaded config does not match pinned source")
    elif name == "hf_quant_config.json":
        value = json.loads(path.read_bytes()); canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest() != QUANTIZATION_METADATA_SHA256:
            raise MirageError("downloaded quantization metadata does not match pinned source")
    elif name == "model.safetensors.index.json":
        if _sha(path) != ORIGINAL_INDEX_SHA256:
            raise MirageError("downloaded index differs from pinned original index")
    else:
        if _sha(path) != str(expected["lfs_oid"]):
            raise MirageError(f"downloaded LFS object differs from pinned source: {name}")
        if _header_digest(path, size) != SHARD_HEADERS_SHA256.get(name):
            raise MirageError(f"downloaded shard header differs from pinned source: {name}")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise MirageError(f"refusing to overwrite immutable source file: {path.name}")
        return
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def required_disk_bytes(source_bytes: int, final_bytes: int | None = None) -> dict[str, int]:
    if not isinstance(source_bytes, int) or source_bytes < 0:
        raise MirageError("source bytes must be non-negative")
    final = source_bytes if final_bytes is None else final_bytes
    if not isinstance(final, int) or final < 0:
        raise MirageError("final bytes must be non-negative")
    return {"logical_source_bytes": source_bytes, "temporary_bytes": source_bytes,
            "final_package_bytes": final, "required_free_bytes": source_bytes + final}


def acquire(revision: str, output: Path, endpoint: str = DEFAULT_ENDPOINT) -> dict[str, object]:
    if revision != REVISION:
        raise MirageError("NVFP4 acquisition requires the pinned revision")
    output = output.expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    gate_path = output / "task2-gate.json"
    if not gate_path.is_file():
        raise MirageError("recorded Task 2 gate is required before full acquisition")
    try: gate = json.loads(gate_path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc: raise MirageError("invalid Task 2 gate") from exc
    if (gate.get("qualified") is not True or gate.get("task2_commit") != "8310200"
            or gate.get("hardware_runtime_sm") != "sm_121"
            or gate.get("shard_headers_sha256") != SHARD_HEADERS_SHA256):
        raise MirageError("Task 2 gate does not authorize native acquisition")
    prior_path = output / "acquisition.json"
    prior = None
    if prior_path.exists():
        try: prior = json.loads(prior_path.read_bytes())
        except (OSError, json.JSONDecodeError) as exc: raise MirageError("invalid acquisition receipt") from exc
        if prior.get("model_id") != MODEL_ID or prior.get("revision") != revision:
            raise MirageError("source acquisition identity differs")
        for item in prior.get("files", []):
            path = output / str(item.get("path", ""))
            if not path.is_file() or path.stat().st_size != item.get("bytes") or _sha(path) != item.get("sha256"):
                raise MirageError(f"source mutation detected: {path.name}")
    authoritative = _authoritative_files()
    endpoint = endpoint.rstrip("/")
    names = ["config.json", "hf_quant_config.json", "model.safetensors.index.json"] + [
        f"model-{i:05d}-of-{SHARD_COUNT:05d}.safetensors" for i in range(1, SHARD_COUNT + 1)]
    downloaded: list[dict[str, object]] = []
    for name in names:
        target = output / name
        url = f"{endpoint}/{MODEL_ID}/resolve/{revision}/{name}"
        partial = target.with_name(target.name + ".partial")
        expected = authoritative.get(name)
        if not isinstance(expected, dict):
            raise MirageError(f"Task 1 provenance has no expected identity for {name}")
        if target.exists() and prior is None:
            raise MirageError(f"refusing unverified pre-existing source file: {name}")
        if target.exists():
            _verify_pinned_file(target, name, expected)
            downloaded.append({"path": name, "bytes": target.stat().st_size, "sha256": _sha(target), "resumed": False,
                               "lfs_oid": expected.get("lfs_oid")})
            continue
        start = partial.stat().st_size if partial.exists() else 0
        request = Request(url, headers={"User-Agent": "mirage-nvfp4-acquire", "Accept-Encoding": "identity"})
        if start: request.add_header("Range", f"bytes={start}-")
        try:
            with urlopen(request, timeout=120) as response, partial.open("ab") as stream:
                status = getattr(response, "status", 200)
                if start and status != 206:
                    raise MirageError(f"unexpected resume response for {name}")
                if start:
                    content_range = response.headers.get("Content-Range", "")
                    try:
                        unit, span = content_range.split(" ", 1); extent, total_text = span.split("/", 1)
                        begin, end = (int(x) for x in extent.split("-", 1)); total = int(total_text)
                    except (ValueError, AttributeError):
                        raise MirageError(f"resume Content-Range is malformed for {name}")
                    if unit != "bytes" or begin != start or end < begin or total != int(expected["bytes"]):
                        raise MirageError(f"resume Content-Range differs from expected extent for {name}")
                    length = int(response.headers.get("Content-Length", "-1"))
                    if length != end - begin + 1 or end + 1 != total:
                        raise MirageError(f"resume response does not close expected extent for {name}")
                elif status != 200:
                    raise MirageError(f"unexpected initial response for {name}")
                shutil.copyfileobj(response, stream, length=8 * 1024 * 1024); stream.flush(); os.fsync(stream.fileno())
        except Exception as exc:
            raise MirageError(f"NVFP4 acquisition interrupted at {name}; rerun to resume") from exc
        os.replace(partial, target)
        if target.stat().st_size != int(expected["bytes"]):
            raise MirageError(f"downloaded response did not reach expected final size for {name}")
        _verify_pinned_file(target, name, expected)
        downloaded.append({"path": name, "bytes": target.stat().st_size, "sha256": _sha(target), "resumed": bool(start),
                           "lfs_oid": expected.get("lfs_oid")})
    receipt = {"schema_version": 1, "kind": "deepseek-v41-nvfp4-source-acquisition",
               "model_id": MODEL_ID, "revision": revision, "endpoint": endpoint,
               "payload_verified": True, "source_tree": "task1-pinned", "files": downloaded,
               "disk": required_disk_bytes(sum(int(x["bytes"]) for x in downloaded))}
    _atomic(output / "acquisition.json", (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    args = parser.parse_args()
    print(json.dumps(acquire(args.revision, args.output, args.endpoint), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
