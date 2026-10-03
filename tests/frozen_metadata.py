"""Read original model metadata from the repository, verifying its raw identity."""

from __future__ import annotations

import gzip
import hashlib
import json
import zlib
from pathlib import Path

_REPOSITORY = Path(__file__).resolve().parents[1]
_MANIFEST = _REPOSITORY / "tests/fixtures/model_metadata/manifest.json"


def read_frozen(relative_name: str) -> bytes:
    """Return verified, uncompressed bytes for a registered logical fixture name."""
    fixtures = json.loads(_MANIFEST.read_bytes())["fixtures"]
    if relative_name not in fixtures:
        raise FileNotFoundError(f"frozen metadata is not registered: {relative_name}")
    entry = fixtures[relative_name]
    path = _REPOSITORY / entry["repository_file"]
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"missing frozen metadata {relative_name}: {path}"
        ) from error
    if entry["compression"] == "gzip":
        try:
            raw = gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as error:
            raise ValueError(
                f"invalid gzip frozen metadata {relative_name}: {path}"
            ) from error
    elif entry["compression"] != "none":
        raise ValueError(
            f"unsupported compression for frozen metadata {relative_name}: {path}"
        )
    if len(raw) != entry["raw_bytes"]:
        raise ValueError(
            f"frozen metadata length mismatch for {relative_name}: {path}; "
            f"expected {entry['raw_bytes']}, got {len(raw)}"
        )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["raw_sha256"]:
        raise ValueError(
            f"frozen metadata SHA-256 mismatch for {relative_name}: {path}; "
            f"expected {entry['raw_sha256']}, got {digest}"
        )
    return raw


def materialize_frozen(relative_name: str, destination: Path) -> Path:
    """Write verified original bytes for APIs that require a filesystem path."""
    raw = read_frozen(relative_name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    return destination
