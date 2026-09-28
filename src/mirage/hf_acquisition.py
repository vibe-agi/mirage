"""Strict local closure verification for a frozen Hugging Face snapshot."""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .hf_snapshot import HfSnapshotReceipt

_HASH_CHUNK_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class HfAcquisitionVerification:
    schema_version: int
    source: str
    snapshot_manifest_sha256: str
    hash_mode: str
    file_count: int
    repository_bytes: int
    content_verified_files: int
    content_verified_bytes: int
    content_manifest_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolved_file(
    path: Path,
    *,
    snapshot_root: Path,
    allowed_content_roots: tuple[Path, ...],
) -> Path:
    if not path.is_file():
        raise MirageError(f"snapshot file is missing or not regular: {path}")
    resolved = path.resolve(strict=True)
    if not any(_inside(resolved, root) for root in allowed_content_roots):
        raise MirageError(f"snapshot file resolves outside approved roots: {path}")
    if path.is_symlink() and _inside(resolved, snapshot_root):
        return resolved
    if path.is_symlink() and not any(
        root != snapshot_root and _inside(resolved, root)
        for root in allowed_content_roots
    ):
        raise MirageError(f"snapshot symlink has no explicit content root: {path}")
    return resolved


def _hash_file(path: Path, *, git_blob: bool) -> str:
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hf_snapshot(
    root: Path,
    receipt: HfSnapshotReceipt,
    *,
    hash_mode: str = "all",
    allowed_content_roots: tuple[Path, ...] = (),
) -> HfAcquisitionVerification:
    """Verify that ``root`` is exactly and immutably described by ``receipt``.

    ``metadata`` hashes every non-LFS file plus the receipt's content identities;
    it is useful during acquisition. ``all`` additionally streams every LFS file
    and is the only mode accepted before Build.
    """
    if hash_mode not in {"metadata", "all"}:
        raise MirageError(f"unsupported Hugging Face verification mode: {hash_mode}")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise MirageError(f"snapshot root is not a directory: {root}")
    approved = tuple(
        dict.fromkeys(
            [root, *(item.resolve(strict=True) for item in allowed_content_roots)]
        )
    )
    expected = {item.path: item for item in receipt.files}
    observed: set[str] = set()
    for directory, names, filenames in os.walk(root, followlinks=False):
        base = Path(directory)
        for name in (*names, *filenames):
            candidate = base / name
            if candidate.is_dir() and not candidate.is_symlink():
                continue
            observed.add(candidate.relative_to(root).as_posix())
    missing = sorted(set(expected) - observed)
    unexpected = sorted(observed - set(expected))
    if missing or unexpected:
        raise MirageError(
            "snapshot file closure differs: "
            f"missing={missing[:3]} unexpected={unexpected[:3]}"
        )

    identity_by_path = {item.path: item for item in receipt.content_identities}
    content_rows: list[tuple[str, str]] = []
    verified_files = 0
    verified_bytes = 0
    for relative, record in sorted(expected.items()):
        logical = root / relative
        resolved = _resolved_file(
            logical,
            snapshot_root=root,
            allowed_content_roots=approved,
        )
        size = resolved.stat().st_size
        if size != record.size:
            raise MirageError(
                f"snapshot file size differs for {relative}: "
                f"{size} != {record.size}"
            )
        must_hash = hash_mode == "all" or record.lfs_sha256 is None
        identity = identity_by_path.get(relative)
        if must_hash:
            if record.lfs_sha256 is None:
                observed_digest = _hash_file(resolved, git_blob=True)
                expected_digest = record.git_blob_sha1
                algorithm = "git-sha1"
            else:
                observed_digest = _hash_file(resolved, git_blob=False)
                expected_digest = record.lfs_sha256
                algorithm = "sha256"
            if observed_digest != expected_digest:
                raise MirageError(f"snapshot {algorithm} differs for {relative}")
            content_rows.append((relative, observed_digest))
            verified_files += 1
            verified_bytes += record.size
        elif logical.is_symlink() and resolved.name != record.lfs_sha256:
            raise MirageError(f"snapshot cache object identity differs for {relative}")
        if identity is not None:
            raw_sha256 = _hash_file(resolved, git_blob=False)
            if raw_sha256 != identity.sha256:
                raise MirageError(f"snapshot content identity differs for {relative}")

    manifest = hashlib.sha256()
    for relative, digest in content_rows:
        manifest.update(relative.encode())
        manifest.update(b"\0")
        manifest.update(digest.encode())
        manifest.update(b"\n")
    return HfAcquisitionVerification(
        schema_version=1,
        source=receipt.source,
        snapshot_manifest_sha256=receipt.manifest_sha256,
        hash_mode=hash_mode,
        file_count=receipt.file_count,
        repository_bytes=receipt.repository_bytes,
        content_verified_files=verified_files,
        content_verified_bytes=verified_bytes,
        content_manifest_sha256=manifest.hexdigest(),
    )
