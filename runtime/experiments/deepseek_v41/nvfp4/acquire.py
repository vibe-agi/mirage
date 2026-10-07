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
    CONFIG_CANONICAL_SHA256, QUANTIZATION_METADATA_SHA256)
from mirage.errors import MirageError

DEFAULT_ENDPOINT = "https://hf-mirror.com"
SHARD_COUNT = 48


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
    endpoint = endpoint.rstrip("/")
    names = ["config.json", "hf_quant_config.json", "model.safetensors.index.json"] + [
        f"model-{i:05d}-of-{SHARD_COUNT:05d}.safetensors" for i in range(1, SHARD_COUNT + 1)]
    downloaded: list[dict[str, object]] = []
    for name in names:
        target = output / name
        url = f"{endpoint}/{MODEL_ID}/resolve/{revision}/{name}"
        partial = target.with_name(target.name + ".partial")
        if target.exists() and prior is None:
            raise MirageError(f"refusing unverified pre-existing source file: {name}")
        if target.exists():
            downloaded.append({"path": name, "bytes": target.stat().st_size, "sha256": _sha(target), "resumed": False})
            continue
        start = partial.stat().st_size if partial.exists() else 0
        request = Request(url, headers={"User-Agent": "mirage-nvfp4-acquire", "Accept-Encoding": "identity"})
        if start: request.add_header("Range", f"bytes={start}-")
        try:
            with urlopen(request, timeout=120) as response, partial.open("ab") as stream:
                if start and getattr(response, "status", 200) != 206:
                    raise MirageError(f"unexpected resume response for {name}")
                if start and response.headers.get("Content-Range", "").split(" ", 1)[-1].split("-", 1)[0] != str(start):
                    raise MirageError(f"resume Content-Range differs for {name}")
                shutil.copyfileobj(response, stream, length=8 * 1024 * 1024); stream.flush(); os.fsync(stream.fileno())
        except Exception as exc:
            raise MirageError(f"NVFP4 acquisition interrupted at {name}; rerun to resume") from exc
        os.replace(partial, target)
        downloaded.append({"path": name, "bytes": target.stat().st_size, "sha256": _sha(target), "resumed": bool(start)})
    try:
        config = json.loads((output / "config.json").read_bytes())
        quant = json.loads((output / "hf_quant_config.json").read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise MirageError("downloaded source metadata is invalid") from exc
    canonical = lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(canonical(config)).hexdigest() != CONFIG_CANONICAL_SHA256:
        raise MirageError("downloaded config does not match pinned source")
    if hashlib.sha256(canonical(quant)).hexdigest() != QUANTIZATION_METADATA_SHA256:
        raise MirageError("downloaded quantization metadata does not match pinned source")
    receipt = {"schema_version": 1, "kind": "deepseek-v41-nvfp4-source-acquisition",
               "model_id": MODEL_ID, "revision": revision, "endpoint": endpoint,
               "files": downloaded, "disk": required_disk_bytes(sum(int(x["bytes"]) for x in downloaded))}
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
