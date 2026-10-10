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
from mirage.model_composition import Nvfp4SourceLock, source_receipt_bytes

DEFAULT_ENDPOINT = "https://hf-mirror.com"
SHARD_COUNT = 48

# These are the immutable Task 1 authority identities.  The gate is allowed to
# travel with a source staging directory, but it is not allowed to define its
# own authority: every value below is re-read from the public source_authority
# controller receipt/tree and compared with these pins before a download starts.
CONTROLLER_PROVENANCE_SHA256 = "f0ae0a4369fb0c34cc7b0d6b3611b93046b1ad7482683ad7c30f0c77a2548f52"
SOURCE_TREE_SHA256 = "16d2224dbac7ac078d29d1afe501597e80aa5939437afb8a6cd9b48514b0892d"
SOURCE_METADATA_SHA256 = "5917ac641a9a36e464b385e29ee862739468b30a189bb95781eddc2b9d87f0ab"
CONTROLLER_SOURCE_RECEIPT_SHA256 = SOURCE_METADATA_SHA256

_CONTROLLER_FIELDS = {
    "passed": True,
    "exact_headers": 48,
    "index_sha256": ORIGINAL_INDEX_SHA256,
    "controller_source_receipt_sha256": CONTROLLER_SOURCE_RECEIPT_SHA256,
    "weight_payload_verified": False,
}


def _authority_root() -> Path:
    return Path(__file__).resolve().parent / "source_authority"


def _read_authority() -> tuple[dict[str, object], bytes, bytes, bytes]:
    """Load and digest Task 1 authority files before reading any gate."""
    root = _authority_root()
    controller_path = root / "task-1-controller-provenance.json"
    tree_path = root / "source-tree.json"
    metadata_path = root / "source-metadata/receipt.json"
    try:
        controller_raw = controller_path.read_bytes()
        tree_raw = tree_path.read_bytes()
        metadata_raw = metadata_path.read_bytes()
        controller = json.loads(controller_raw)
        metadata = json.loads(metadata_raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MirageError("Task 1 pinned source provenance is unavailable") from exc
    if hashlib.sha256(controller_raw).hexdigest() != CONTROLLER_PROVENANCE_SHA256:
        raise MirageError("Task 1 controller provenance digest differs")
    if hashlib.sha256(tree_raw).hexdigest() != SOURCE_TREE_SHA256:
        raise MirageError("Task 1 source-tree digest differs")
    if hashlib.sha256(metadata_raw).hexdigest() != SOURCE_METADATA_SHA256:
        raise MirageError("Task 1 source-metadata digest differs")
    if controller != _CONTROLLER_FIELDS:
        raise MirageError("Task 1 controller provenance fields differ")
    if (metadata.get("model_id") != MODEL_ID or metadata.get("revision") != REVISION
            or not isinstance(metadata.get("files"), dict)):
        raise MirageError("Task 1 source metadata identity differs")
    return controller, controller_raw, tree_raw, metadata_raw


def _validate_controller_gate(gate: object) -> dict[str, object]:
    """Validate a Task 2 gate against fixed Task 1 controller evidence.

    A gate containing only the historical qualification fields is deliberately
    rejected.  The provenance and source digests make a copied/edited output
    directory unable to impersonate a different source tree.
    """
    if not isinstance(gate, dict):
        raise MirageError("Task 2 gate must be an object")
    _read_authority()
    required = {
        "qualified": True,
        "task2_commit": "8310200",
        "hardware_runtime_sm": "sm_121",
        "shard_headers_sha256": SHARD_HEADERS_SHA256,
        "controller_provenance_sha256": CONTROLLER_PROVENANCE_SHA256,
        "controller_source_receipt_sha256": CONTROLLER_SOURCE_RECEIPT_SHA256,
        "source_tree_sha256": SOURCE_TREE_SHA256,
        "source_metadata_sha256": SOURCE_METADATA_SHA256,
    }
    for field, expected in required.items():
        if gate.get(field) != expected:
            raise MirageError(f"Task 2 gate {field} is not bound to Task 1 authority")
    # The gate may carry the complete controller object for audit readability;
    # if present it must be byte-for-byte the pinned object.
    if "controller_provenance" in gate and gate["controller_provenance"] != _CONTROLLER_FIELDS:
        raise MirageError("Task 2 gate controller provenance content differs")
    return dict(gate)


def _authoritative_files() -> dict[str, dict[str, object]]:
    """Read Task 1's immutable source-tree/metadata, never an output receipt."""
    _controller, _controller_raw, tree_raw, metadata_raw = _read_authority()
    try:
        receipt = json.loads(metadata_raw); entries = json.loads(tree_raw)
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


def _verify_pinned_file(path: Path, name: str, expected: dict[str, object]) -> str:
    """Verify pinned identity and return the raw digest computed in this call."""
    size = expected.get("bytes")
    if type(size) is not int or path.stat().st_size != size:
        raise MirageError(f"source extent differs from Task 1 for {name}")
    if name == "config.json":
        raw = path.read_bytes()
        value = json.loads(raw); canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest() != CONFIG_CANONICAL_SHA256:
            raise MirageError("downloaded config does not match pinned source")
        actual_sha = hashlib.sha256(raw).hexdigest()
    elif name == "hf_quant_config.json":
        raw = path.read_bytes()
        value = json.loads(raw); canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest() != QUANTIZATION_METADATA_SHA256:
            raise MirageError("downloaded quantization metadata does not match pinned source")
        actual_sha = hashlib.sha256(raw).hexdigest()
    elif name == "model.safetensors.index.json":
        actual_sha = _sha(path)
        if actual_sha != ORIGINAL_INDEX_SHA256:
            raise MirageError("downloaded index differs from pinned original index")
    else:
        actual_sha = _sha(path)
        if actual_sha != str(expected["lfs_oid"]):
            raise MirageError(f"downloaded LFS object differs from pinned source: {name}")
        if _header_digest(path, size) != SHARD_HEADERS_SHA256.get(name):
            raise MirageError(f"downloaded shard header differs from pinned source: {name}")
    return actual_sha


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


def acquire(revision: str, output: Path, endpoint: str = DEFAULT_ENDPOINT, *, source_lock: Nvfp4SourceLock | None = None) -> dict[str, object]:
    if source_lock is not None:
        if revision != source_lock.revision:
            raise MirageError('acquisition revision differs from selected source lock')
        from .stage import load_verified_nvfp4_source
        verified = load_verified_nvfp4_source(output,source_lock=source_lock)
        receipt = verified.receipt
        _atomic(output/'acquisition.json',source_receipt_bytes(source_lock))
        return receipt
    if revision != REVISION:
        raise MirageError("NVFP4 acquisition requires the pinned revision")
    output = output.expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    gate_path = output / "task2-gate.json"
    if not gate_path.is_file():
        raise MirageError("recorded Task 2 gate is required before full acquisition")
    try: gate = json.loads(gate_path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc: raise MirageError("invalid Task 2 gate") from exc
    gate = _validate_controller_gate(gate)
    # Establish the authority and complete allowed file set before consuming any
    # receipt paths. A receipt records history; it never supplies source identity.
    authoritative = _authoritative_files()
    names = ["config.json", "hf_quant_config.json", "model.safetensors.index.json"] + [
        f"model-{i:05d}-of-{SHARD_COUNT:05d}.safetensors" for i in range(1, SHARD_COUNT + 1)]
    for name in names:
        expected = authoritative.get(name)
        if not isinstance(expected, dict) or type(expected.get("bytes")) is not int:
            raise MirageError(f"Task 1 provenance has no expected identity for {name}")
    prior_path = output / "acquisition.json"
    if prior_path.exists():
        try: prior = json.loads(prior_path.read_bytes())
        except (OSError, json.JSONDecodeError) as exc: raise MirageError("invalid acquisition receipt") from exc
        if (not isinstance(prior, dict) or prior.get("schema_version") != 1 or
                prior.get("kind") != "deepseek-v41-nvfp4-source-acquisition" or
                prior.get("source_tree") != "task1-pinned" or
                prior.get("model_id") != MODEL_ID or prior.get("revision") != revision or
                prior.get("payload_verified") is not True or
                prior.get("gate_sha256") != _sha(gate_path) or
                prior.get("controller_provenance_sha256") != CONTROLLER_PROVENANCE_SHA256 or
                prior.get("controller_source_receipt_sha256") != CONTROLLER_SOURCE_RECEIPT_SHA256 or
                prior.get("source_tree_sha256") != SOURCE_TREE_SHA256 or
                prior.get("source_metadata_sha256") != SOURCE_METADATA_SHA256):
            raise MirageError("source acquisition identity differs")
        prior_files = prior.get("files")
        if (not isinstance(prior_files, list) or len(prior_files) != len(names) or
                any(not isinstance(item, dict) or not isinstance(item.get("path"), str)
                    for item in prior_files) or
                {item["path"] for item in prior_files} != set(names)):
            raise MirageError("source acquisition receipt file set differs")
        for item in prior_files:
            name = item["path"]
            expected = authoritative[name]
            path = output / name
            if (type(item.get("bytes")) is not int or item["bytes"] != expected["bytes"] or
                    item.get("lfs_oid") != expected.get("lfs_oid") or
                    type(item.get("resumed")) is not bool):
                raise MirageError(f"source acquisition file identity differs: {name}")
            if not path.is_file():
                raise MirageError(f"source mutation detected: {name}")
            _verify_pinned_file(path, name, expected)
            if _sha(path) != item.get("sha256"):
                raise MirageError(f"source mutation detected: {name}")
        if prior.get("disk") != required_disk_bytes(sum(authoritative[name]["bytes"] for name in names)):
            raise MirageError("source acquisition disk accounting differs")
        # Preserve recorded endpoint/resume provenance and immutable receipt bytes.
        return prior
    endpoint = endpoint.rstrip("/")
    downloaded: list[dict[str, object]] = []
    for name in names:
        target = output / name
        url = f"{endpoint}/{MODEL_ID}/resolve/{revision}/{name}"
        partial = target.with_name(target.name + ".partial")
        expected = authoritative[name]
        if target.exists():
            # An interrupted acquisition may have published verified progress
            # before its final receipt. Re-establish pinned identity in full.
            _verify_pinned_file(target, name, expected)
            downloaded.append({"path": name, "bytes": target.stat().st_size, "sha256": _sha(target), "resumed": False,
                               "lfs_oid": expected.get("lfs_oid")})
            continue
        start = partial.stat().st_size if partial.exists() else 0
        if start > expected["bytes"]:
            raise MirageError(f"partial source extent exceeds Task 1 for {name}")
        if start < expected["bytes"]:
            request = Request(url, headers={"User-Agent": "mirage-nvfp4-acquire", "Accept-Encoding": "identity"})
            if start: request.add_header("Range", f"bytes={start}-")
            try:
                with urlopen(request, timeout=120) as response:
                    status = getattr(response, "status", 200)
                    length = int(response.headers.get("Content-Length", "-1"))
                    if start and status != 206:
                        raise MirageError(f"unexpected resume response for {name}")
                    if start:
                        content_range = response.headers.get("Content-Range", "")
                        try:
                            unit, span = content_range.split(" ", 1); extent, total_text = span.split("/", 1)
                            begin, end = (int(x) for x in extent.split("-", 1)); total = int(total_text)
                        except (ValueError, AttributeError):
                            raise MirageError(f"resume Content-Range is malformed for {name}")
                        if unit != "bytes" or begin != start or end < begin or total != expected["bytes"]:
                            raise MirageError(f"resume Content-Range differs from expected extent for {name}")
                        if length != end - begin + 1 or end + 1 != total:
                            raise MirageError(f"resume response does not close expected extent for {name}")
                    elif status != 200 or response.headers.get("Content-Range") is not None:
                        raise MirageError(f"unexpected initial response for {name}")
                    if length != expected["bytes"] - start:
                        raise MirageError(f"response Content-Length differs from expected extent for {name}")
                    with partial.open("ab") as stream:
                        shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
                        stream.flush(); os.fsync(stream.fileno())
            except Exception as exc:
                raise MirageError(f"NVFP4 acquisition interrupted at {name}; rerun to resume") from exc
        # Complete leftovers need no EOF range request. Verify the partial before
        # atomic publication; link refuses to overwrite any concurrent final file.
        _verify_pinned_file(partial, name, expected)
        os.link(partial, target)
        partial.unlink()
        downloaded.append({"path": name, "bytes": target.stat().st_size, "sha256": _sha(target), "resumed": bool(start),
                           "lfs_oid": expected.get("lfs_oid")})
    receipt = {"schema_version": 1, "kind": "deepseek-v41-nvfp4-source-acquisition",
               "model_id": MODEL_ID, "revision": revision, "endpoint": endpoint,
               "payload_verified": True, "source_tree": "task1-pinned",
               "controller_provenance_sha256": CONTROLLER_PROVENANCE_SHA256,
               "controller_source_receipt_sha256": CONTROLLER_SOURCE_RECEIPT_SHA256,
               "source_tree_sha256": SOURCE_TREE_SHA256,
               "source_metadata_sha256": SOURCE_METADATA_SHA256,
               "gate_sha256": _sha(gate_path), "files": downloaded,
               "disk": required_disk_bytes(sum(int(x["bytes"]) for x in downloaded))}
    _atomic(output / "acquisition.json", (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--composition-lock",type=Path)
    args = parser.parse_args()
    from mirage.model_composition import load_composition_lock
    source_lock = load_composition_lock(args.composition_lock).source if args.composition_lock else None
    print(json.dumps(acquire(args.revision, args.output, args.endpoint,source_lock=source_lock), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
