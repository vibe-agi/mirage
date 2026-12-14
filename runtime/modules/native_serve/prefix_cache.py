"""Worker-local NVMe prefix cache namespace derivation & lockstep H/I/W protocol helpers."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Tuple, Union


TokenEntry = Union[int, Tuple[bytes, int]]


@dataclass
class PrefixDiskStats:
    """Counters for worker-local NVMe prefix cache lookups, hits, and writes."""

    hits: int = 0
    hit_tokens: int = 0
    writes: int = 0
    failures: int = 0


def derive_prefix_namespace(
    tag: bytes,
    binary_path: Union[str, Path],
    layout: str,
    manifest_sha256: str,
    draft: bool,
) -> "hashlib._Hash":
    """Return a SHA-256 base hasher scoping NVMe prefix cache entries to exact binary/layout/weights."""
    binary_digest = hashlib.sha256(Path(binary_path).read_bytes()).digest()
    return hashlib.sha256(
        tag
        + binary_digest
        + layout.encode("ascii")
        + manifest_sha256.encode("ascii")
        + bytes([int(bool(draft))])
    )


def compute_prefix_key(
    namespace: "hashlib._Hash",
    tokens: Iterable[TokenEntry],
) -> str:
    """Compute hex SHA-256 prefix key for a sequence of int tokens and/or (digest, patch_idx) entries."""
    h = namespace.copy()
    for entry in tokens:
        if isinstance(entry, int):
            h.update(struct.pack("<Bi", 0, entry))
        else:
            digest, idx = entry
            h.update(struct.pack("<Bi", 1, idx))
            h.update(digest)
    return h.hexdigest()


def run_disk_protocol(
    exec_all: Callable[[Callable[[int, object], bytes]], List[bytes]],
    op: str,
    key: str,
) -> bool:
    """Run lockstep H (has) / I (import) / W (write) prefix-cache op across all worker ranks.

    `key` may be either a bare hex digest or a space-delimited worker record such as
    ``"<slot> <pos> <sha256_hex>"``; control characters (CR/LF/NUL) are rejected.
    """
    if op not in ("H", "I", "W"):
        raise ValueError(f"unsupported prefix-cache op: {op!r}")
    if not key or any(ord(c) < 32 or ord(c) == 127 for c in key):
        raise ValueError(f"invalid prefix-cache key: {key!r}")
    answers = exec_all(lambda _i, stage: stage.call(f"{op} {key}", count=1))
    ok_word = struct.pack("<i", 1)
    return bool(answers) and all(raw == ok_word for raw in answers)
