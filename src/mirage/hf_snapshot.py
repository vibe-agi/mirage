"""Portable receipts for immutable Hugging Face model snapshots."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from .errors import MirageError
from .hf_inspection import (
    _DEFAULT_ENDPOINT,
    _REPO_PATTERN,
    _normalize_endpoint,
    _request,
    _resolve_url,
)

_SHA1_LENGTH = 40
_SHA256_LENGTH = 64
DEFAULT_IDENTITY_FILES = (
    "LICENSE",
    "README.md",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


@dataclass(frozen=True)
class HfSnapshotFile:
    path: str
    size: int
    git_blob_sha1: str
    lfs_sha256: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class HfContentIdentity:
    path: str
    size: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class HfSnapshotReceipt:
    schema_version: int
    source: str
    model_id: str
    revision: str
    license_tag: str
    file_count: int
    repository_bytes: int
    manifest_sha256: str
    files: tuple[HfSnapshotFile, ...]
    content_identities: tuple[HfContentIdentity, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "model_id": self.model_id,
            "revision": self.revision,
            "license_tag": self.license_tag,
            "file_count": self.file_count,
            "repository_bytes": self.repository_bytes,
            "manifest_sha256": self.manifest_sha256,
            "files": [item.to_dict() for item in self.files],
            "content_identities": [
                item.to_dict() for item in self.content_identities
            ],
        }


def load_hf_snapshot_receipt(path: Path) -> HfSnapshotReceipt:
    """Load and fully revalidate a portable v1 snapshot receipt."""
    try:
        raw = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise MirageError(f"missing Hugging Face snapshot receipt: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(
            f"invalid Hugging Face snapshot receipt: {exc.msg}"
        ) from exc
    if not isinstance(raw, dict):
        raise MirageError("Hugging Face snapshot receipt must be an object")
    expected_fields = {
        "schema_version",
        "source",
        "model_id",
        "revision",
        "license_tag",
        "file_count",
        "repository_bytes",
        "manifest_sha256",
        "files",
        "content_identities",
    }
    if set(raw) != expected_fields:
        raise MirageError("Hugging Face snapshot receipt fields differ from v1")
    if raw.get("schema_version") != 1:
        raise MirageError("unsupported Hugging Face snapshot receipt version")
    model_id = raw.get("model_id")
    revision = raw.get("revision")
    source = raw.get("source")
    license_tag = raw.get("license_tag")
    if not isinstance(model_id, str) or _REPO_PATTERN.fullmatch(model_id) is None:
        raise MirageError("invalid Hugging Face snapshot receipt model_id")
    if not isinstance(revision, str) or not revision:
        raise MirageError("invalid Hugging Face snapshot receipt revision")
    if source != f"hf://{model_id}@{revision}":
        raise MirageError("Hugging Face snapshot receipt source drift")
    if not isinstance(license_tag, str):
        raise MirageError("invalid Hugging Face snapshot receipt license_tag")

    raw_files = raw.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise MirageError("Hugging Face snapshot receipt has no files")
    files: list[HfSnapshotFile] = []
    paths: set[str] = set()
    for index, item in enumerate(raw_files):
        location = f"files[{index}]"
        if not isinstance(item, dict) or set(item) != {
            "path",
            "size",
            "git_blob_sha1",
            "lfs_sha256",
        }:
            raise MirageError(f"invalid Hugging Face snapshot receipt {location}")
        item_path = _safe_path(item.get("path"), f"{location}.path")
        if item_path in paths:
            raise MirageError(f"duplicate Hugging Face snapshot path: {item_path}")
        paths.add(item_path)
        size = _non_negative_int(item.get("size"), f"{location}.size")
        git_blob_sha1 = _hex_digest(
            item.get("git_blob_sha1"),
            _SHA1_LENGTH,
            f"{location}.git_blob_sha1",
        )
        raw_lfs = item.get("lfs_sha256")
        lfs_sha256 = (
            None
            if raw_lfs is None
            else _hex_digest(raw_lfs, _SHA256_LENGTH, f"{location}.lfs_sha256")
        )
        files.append(HfSnapshotFile(item_path, size, git_blob_sha1, lfs_sha256))
    if files != sorted(files, key=lambda item: item.path):
        raise MirageError("Hugging Face snapshot receipt files are not sorted")

    raw_content = raw.get("content_identities")
    if not isinstance(raw_content, list):
        raise MirageError("invalid Hugging Face snapshot content identities")
    content: list[HfContentIdentity] = []
    content_paths: set[str] = set()
    by_path = {item.path: item for item in files}
    for index, item in enumerate(raw_content):
        location = f"content_identities[{index}]"
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
            raise MirageError(f"invalid Hugging Face snapshot receipt {location}")
        item_path = _safe_path(item.get("path"), f"{location}.path")
        if item_path in content_paths or item_path not in by_path:
            raise MirageError(f"invalid Hugging Face content identity path: {item_path}")
        content_paths.add(item_path)
        size = _non_negative_int(item.get("size"), f"{location}.size")
        if size != by_path[item_path].size:
            raise MirageError(f"Hugging Face content identity size differs: {item_path}")
        content.append(
            HfContentIdentity(
                item_path,
                size,
                _hex_digest(item.get("sha256"), _SHA256_LENGTH, f"{location}.sha256"),
            )
        )

    file_count = _non_negative_int(raw.get("file_count"), "file_count")
    repository_bytes = _non_negative_int(
        raw.get("repository_bytes"), "repository_bytes"
    )
    if file_count != len(files) or repository_bytes != sum(item.size for item in files):
        raise MirageError("Hugging Face snapshot receipt aggregate drift")
    manifest_payload = json.dumps(
        [item.to_dict() for item in files], separators=(",", ":"), sort_keys=True
    ).encode()
    manifest_sha256 = _hex_digest(
        raw.get("manifest_sha256"), _SHA256_LENGTH, "manifest_sha256"
    )
    if hashlib.sha256(manifest_payload).hexdigest() != manifest_sha256:
        raise MirageError("Hugging Face snapshot receipt manifest hash mismatch")
    return HfSnapshotReceipt(
        schema_version=1,
        source=source,
        model_id=model_id,
        revision=revision,
        license_tag=license_tag,
        file_count=file_count,
        repository_bytes=repository_bytes,
        manifest_sha256=manifest_sha256,
        files=tuple(files),
        content_identities=tuple(content),
    )


def _hex_digest(value: object, length: int, location: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise MirageError(f"invalid Hugging Face {location}")
    return value


def _safe_path(value: object, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise MirageError(f"invalid Hugging Face {location}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise MirageError(f"unsafe Hugging Face {location}: {value}")
    return value


def _non_negative_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MirageError(f"invalid Hugging Face {location}")
    return value


def _snapshot_api_url(endpoint: str, repo: str, revision: str) -> str:
    encoded_repo = "/".join(
        urllib.parse.quote(part, safe="") for part in repo.split("/")
    )
    encoded_revision = urllib.parse.quote(revision, safe="")
    return f"{endpoint}/api/models/{encoded_repo}/revision/{encoded_revision}?blobs=true"


def freeze_hf_snapshot(
    repo: str,
    revision: str,
    *,
    endpoint: str = _DEFAULT_ENDPOINT,
    identity_files: tuple[str, ...] = DEFAULT_IDENTITY_FILES,
) -> HfSnapshotReceipt:
    """Freeze a pinned public snapshot without storing its transport origin."""
    if _REPO_PATTERN.fullmatch(repo) is None:
        raise MirageError(f"invalid Hugging Face repository: {repo}")
    if not revision:
        raise MirageError("Hugging Face revision must be non-empty")
    endpoint = _normalize_endpoint(endpoint)
    try:
        raw = json.loads(_request(_snapshot_api_url(endpoint, repo, revision)))
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Hugging Face snapshot metadata: {exc.msg}") from exc
    if not isinstance(raw, dict):
        raise MirageError("Hugging Face snapshot metadata must be an object")
    observed_revision = raw.get("sha")
    if observed_revision != revision:
        raise MirageError(
            "Hugging Face snapshot revision drift: "
            f"expected {revision}, observed {observed_revision}"
        )
    model_id = raw.get("modelId", raw.get("id"))
    if model_id != repo:
        raise MirageError(
            f"Hugging Face snapshot model drift: expected {repo}, observed {model_id}"
        )
    raw_siblings = raw.get("siblings")
    if not isinstance(raw_siblings, list) or not raw_siblings:
        raise MirageError("Hugging Face snapshot has no files")

    files: list[HfSnapshotFile] = []
    paths: set[str] = set()
    for index, sibling in enumerate(raw_siblings):
        location = f"siblings[{index}]"
        if not isinstance(sibling, dict):
            raise MirageError(f"Hugging Face {location} must be an object")
        path = _safe_path(sibling.get("rfilename"), f"{location}.rfilename")
        if path in paths:
            raise MirageError(f"duplicate Hugging Face snapshot path: {path}")
        paths.add(path)
        size = _non_negative_int(sibling.get("size"), f"{location}.size")
        blob = _hex_digest(
            sibling.get("blobId"), _SHA1_LENGTH, f"{location}.blobId"
        )
        raw_lfs = sibling.get("lfs")
        lfs_sha256: str | None = None
        if raw_lfs is not None:
            if not isinstance(raw_lfs, dict):
                raise MirageError(f"Hugging Face {location}.lfs must be an object")
            lfs_size = _non_negative_int(
                raw_lfs.get("size"), f"{location}.lfs.size"
            )
            if lfs_size != size:
                raise MirageError(f"Hugging Face LFS size differs for {path}")
            lfs_sha256 = _hex_digest(
                raw_lfs.get("sha256"),
                _SHA256_LENGTH,
                f"{location}.lfs.sha256",
            )
        files.append(HfSnapshotFile(path, size, blob, lfs_sha256))
    files.sort(key=lambda item: item.path)

    content_identities: list[HfContentIdentity] = []
    by_path = {item.path: item for item in files}
    for path in identity_files:
        path = _safe_path(path, "identity file")
        record = by_path.get(path)
        if record is None:
            raise MirageError(f"Hugging Face identity file is missing: {path}")
        payload = _request(_resolve_url(repo, revision, path, endpoint))
        if len(payload) != record.size:
            raise MirageError(f"Hugging Face identity file size differs: {path}")
        content_identities.append(
            HfContentIdentity(path, len(payload), hashlib.sha256(payload).hexdigest())
        )

    manifest_value = [item.to_dict() for item in files]
    manifest_payload = json.dumps(
        manifest_value, separators=(",", ":"), sort_keys=True
    ).encode()
    card_data = raw.get("cardData")
    license_tag = card_data.get("license", "") if isinstance(card_data, dict) else ""
    if not isinstance(license_tag, str):
        license_tag = str(license_tag)
    return HfSnapshotReceipt(
        schema_version=1,
        source=f"hf://{repo}@{revision}",
        model_id=repo,
        revision=revision,
        license_tag=license_tag,
        file_count=len(files),
        repository_bytes=sum(item.size for item in files),
        manifest_sha256=hashlib.sha256(manifest_payload).hexdigest(),
        files=tuple(files),
        content_identities=tuple(content_identities),
    )
