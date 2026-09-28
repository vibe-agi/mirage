"""Machine-local binding for a complete portable Model Package v1."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .io_reader import LocalFileIdentity
from .model_package import (
    ModelPackageFile,
    describe_model_package_files,
    verify_model_package,
)

MODEL_BINDING_KIND_V1 = "mirage-model-local-binding"
_BINDING_FIELDS = frozenset(
    (
        "schema_version",
        "binding_kind",
        "model_index_sha256",
        "content_verified",
        "files",
    )
)
_FILE_FIELDS = frozenset(
    (
        "file_id",
        "role",
        "relative_path",
        "content_sha256",
        "content_bytes",
        "file",
    )
)
_LOCAL_FILE_FIELDS = frozenset(("device", "inode", "size", "mtime_ns", "ctime_ns"))


@dataclass(frozen=True)
class ModelBindingFile:
    file_id: str
    role: str
    relative_path: str
    content_sha256: str
    content_bytes: int
    file: LocalFileIdentity

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["file"] = asdict(self.file)
        return value


@dataclass(frozen=True)
class ModelLocalBindingReceipt:
    schema_version: int
    binding_kind: str
    model_index_sha256: str
    content_verified: bool
    files: tuple[ModelBindingFile, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "binding_kind": self.binding_kind,
            "model_index_sha256": self.model_index_sha256,
            "content_verified": self.content_verified,
            "files": [item.to_dict() for item in self.files],
        }

    @classmethod
    def from_dict(cls, value: object) -> ModelLocalBindingReceipt:
        root = _object(value, "root", _BINDING_FIELDS)
        schema = _u64(root["schema_version"], "schema_version", positive=True)
        if schema != 1 or root["binding_kind"] != MODEL_BINDING_KIND_V1:
            raise MirageError("unsupported Model Local Binding schema/kind")
        verified = root["content_verified"]
        if not isinstance(verified, bool):
            raise MirageError("Model Local Binding content_verified must be boolean")
        raw_files = root["files"]
        if not isinstance(raw_files, list) or not raw_files:
            raise MirageError("Model Local Binding files must be a non-empty array")
        files: list[ModelBindingFile] = []
        for index, raw_value in enumerate(raw_files):
            location = f"files[{index}]"
            raw = _object(raw_value, location, _FILE_FIELDS)
            raw_file = _object(raw["file"], f"{location}.file", _LOCAL_FILE_FIELDS)
            local = LocalFileIdentity(
                device=_u64(raw_file["device"], f"{location}.file.device"),
                inode=_u64(raw_file["inode"], f"{location}.file.inode"),
                size=_u64(raw_file["size"], f"{location}.file.size"),
                mtime_ns=_u64(raw_file["mtime_ns"], f"{location}.file.mtime_ns"),
                ctime_ns=_u64(raw_file["ctime_ns"], f"{location}.file.ctime_ns"),
            )
            content_bytes = _u64(raw["content_bytes"], f"{location}.content_bytes")
            if local.size != content_bytes:
                raise MirageError(
                    f"Model Local Binding {location} size accounting differs"
                )
            files.append(
                ModelBindingFile(
                    file_id=_string(raw["file_id"], f"{location}.file_id"),
                    role=_string(raw["role"], f"{location}.role"),
                    relative_path=_relative(
                        raw["relative_path"], f"{location}.relative_path"
                    ),
                    content_sha256=_digest(
                        raw["content_sha256"], f"{location}.content_sha256"
                    ),
                    content_bytes=content_bytes,
                    file=local,
                )
            )
        if len({item.file_id for item in files}) != len(files):
            raise MirageError("Model Local Binding contains duplicate file IDs")
        if len({item.relative_path for item in files}) != len(files):
            raise MirageError("Model Local Binding contains duplicate file paths")
        return cls(
            schema_version=1,
            binding_kind=MODEL_BINDING_KIND_V1,
            model_index_sha256=_digest(
                root["model_index_sha256"], "model_index_sha256"
            ),
            content_verified=verified,
            files=tuple(files),
        )


@dataclass(frozen=True)
class ModelBindingValidation:
    model_index_sha256: str
    files: int
    content_bytes: int
    roles: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["roles"] = list(self.roles)
        return value


def _object(
    value: object,
    location: str,
    fields: frozenset[str],
) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise MirageError(f"Model Local Binding {location} must be an object")
    keys = frozenset(value)
    missing = fields - keys
    unknown = keys - fields
    if missing:
        raise MirageError(
            f"Model Local Binding {location} is missing: {', '.join(sorted(missing))}"
        )
    if unknown:
        raise MirageError(
            f"Model Local Binding {location} has unknown fields: "
            f"{', '.join(sorted(unknown))}"
        )
    return value


def _string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MirageError(f"Model Local Binding {location} must be a string")
    return value


def _digest(value: object, location: str) -> str:
    result = _string(value, location)
    if len(result) != 64 or any(item not in "0123456789abcdef" for item in result):
        raise MirageError(f"Model Local Binding {location} must be a SHA-256")
    return result


def _u64(value: object, location: str, *, positive: bool = False) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
        or value >= 1 << 64
    ):
        raise MirageError(f"Model Local Binding {location} is outside uint64")
    return value


def _relative(value: object, location: str) -> str:
    raw = _string(value, location)
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise MirageError(f"Model Local Binding {location} is not a safe relative path")
    return path.as_posix()


def _read_binding_json(path: Path) -> object:
    def reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise MirageError(
                    f"Model Local Binding contains duplicate JSON field: {key}"
                )
            result[key] = value
        return result

    try:
        return json.loads(path.read_bytes(), object_pairs_hook=reject_duplicate_fields)
    except FileNotFoundError as exc:
        raise MirageError(f"Model Local Binding is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Model Local Binding: {exc.msg}") from exc


def load_model_binding_receipt(path: Path) -> ModelLocalBindingReceipt:
    """Load one machine-local binding receipt without touching package files."""
    return ModelLocalBindingReceipt.from_dict(
        _read_binding_json(path.expanduser().resolve())
    )


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _bound_path(package_root: Path, relative_path: str) -> Path:
    path = (package_root / relative_path).resolve()
    if not path.is_relative_to(package_root):
        raise MirageError("Model Local Binding package path escapes root")
    return path


def bind_model_package(
    package_root: Path,
    receipt_path: Path,
    *,
    expected_model_index_sha256: str,
) -> ModelLocalBindingReceipt:
    """Verify a portable package and atomically bind its current local files."""
    package_root = package_root.expanduser().resolve()
    expected = _digest(expected_model_index_sha256, "expected_model_index_sha256")
    contracts = describe_model_package_files(package_root)
    if contracts[0].sha256 != expected:
        raise MirageError("Model Package root differs from requested identity")
    receipt_target = receipt_path.expanduser().resolve()
    package_paths = {
        _bound_path(package_root, contract.relative_path) for contract in contracts
    }
    if receipt_target in package_paths:
        raise MirageError("Model Local Binding cannot overwrite a package file")

    handles: list[tuple[ModelPackageFile, int, Path, LocalFileIdentity]] = []
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        for contract in contracts:
            path = _bound_path(package_root, contract.relative_path)
            try:
                descriptor = os.open(path, flags)
            except OSError as exc:
                raise MirageError(
                    f"cannot bind Model Package file: {path}: {exc}"
                ) from exc
            observed = os.fstat(descriptor)
            if not stat.S_ISREG(observed.st_mode):
                os.close(descriptor)
                raise MirageError(f"Model Package file is not regular: {path}")
            identity = LocalFileIdentity.from_stat(observed)
            if identity.size != contract.bytes:
                os.close(descriptor)
                raise MirageError(
                    f"Model Package file size differs: {contract.relative_path}"
                )
            handles.append((contract, descriptor, path, identity))

        verification = verify_model_package(package_root)
        if verification.model_index_sha256 != expected:
            raise MirageError("verified Model Package root identity differs")

        files: list[ModelBindingFile] = []
        for contract, descriptor, path, identity in handles:
            after = LocalFileIdentity.from_stat(os.fstat(descriptor))
            try:
                current = LocalFileIdentity.from_stat(path.stat())
            except FileNotFoundError as exc:
                raise MirageError(
                    f"Model Package file vanished while binding: {path}"
                ) from exc
            if after != identity or current != identity:
                raise MirageError(
                    f"Model Package file changed while binding: {contract.relative_path}"
                )
            files.append(
                ModelBindingFile(
                    file_id=contract.file_id,
                    role=contract.role,
                    relative_path=contract.relative_path,
                    content_sha256=contract.sha256,
                    content_bytes=contract.bytes,
                    file=identity,
                )
            )
        receipt = ModelLocalBindingReceipt(
            schema_version=1,
            binding_kind=MODEL_BINDING_KIND_V1,
            model_index_sha256=expected,
            content_verified=True,
            files=tuple(files),
        )
        _write_json_atomic(receipt_target, receipt.to_dict())
        return receipt
    finally:
        for _contract, descriptor, _path, _identity in handles:
            os.close(descriptor)


def validate_model_binding(
    package_root: Path,
    receipt: ModelLocalBindingReceipt,
    *,
    expected_model_index_sha256: str,
) -> ModelBindingValidation:
    """Validate package topology and current local identities without rehashing packs."""
    package_root = package_root.expanduser().resolve()
    expected = _digest(expected_model_index_sha256, "expected_model_index_sha256")
    if not receipt.content_verified:
        raise MirageError("Model Local Binding did not verify package content")
    if receipt.model_index_sha256 != expected:
        raise MirageError("Model Local Binding root identity differs")
    contracts = describe_model_package_files(package_root)
    if contracts[0].sha256 != expected:
        raise MirageError("Model Package root differs from Activation identity")
    expected_files = {item.file_id: item for item in contracts}
    observed_files = {item.file_id: item for item in receipt.files}
    if set(expected_files) != set(observed_files):
        raise MirageError("Model Local Binding file closure differs")

    content_bytes = 0
    roles: set[str] = set()
    for file_id, contract in expected_files.items():
        bound = observed_files[file_id]
        if (
            bound.role != contract.role
            or bound.relative_path != contract.relative_path
            or bound.content_sha256 != contract.sha256
            or bound.content_bytes != contract.bytes
        ):
            raise MirageError(f"Model Local Binding portable fact differs: {file_id}")
        path = _bound_path(package_root, bound.relative_path)
        try:
            observed = path.stat()
        except FileNotFoundError as exc:
            raise MirageError(f"bound Model Package file is missing: {path}") from exc
        if not stat.S_ISREG(observed.st_mode):
            raise MirageError(f"bound Model Package file is not regular: {path}")
        if LocalFileIdentity.from_stat(observed) != bound.file:
            raise MirageError(f"stale local file identity: {file_id}")
        if content_bytes >= 1 << 64 or contract.bytes > (1 << 64) - 1 - content_bytes:
            raise MirageError("Model Local Binding aggregate bytes overflow uint64")
        content_bytes += contract.bytes
        roles.add(contract.role)
    return ModelBindingValidation(
        model_index_sha256=expected,
        files=len(contracts),
        content_bytes=content_bytes,
        roles=tuple(sorted(roles)),
    )
