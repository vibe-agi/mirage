"""Build-only admission of the single pinned SM120 stage-release header change."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path

HEADER = Path("deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
ORIGINAL_SHA256 = "21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef"
MODIFIED_SHA256 = "e54e82782793b5bb2431616fcc504c445de9e339739c68105120de120168e022"
_REVISION = "8b1392b978f5a03c828dd1711090d7fb50958b8a"
_PATCH_NAME = "sm120-math-stage-release.patch"
_PATCH_SHA256 = "04f56f43b7baa34ef9c0f02343952ca2ef4bb7579ed10635bc83fe38abecd1c5"
_LICENSE_NAME = "LICENSE.deepgemm.txt"
_LICENSE_SHA256 = "6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85"
_HERE = Path(__file__).absolute().parent
_PATCH = _HERE.parent / "patches" / _PATCH_NAME
_LICENSE = _HERE.parents[3] / "third_party/native-kernels" / _LICENSE_NAME
_PUBLISHER = _HERE.parents[1] / "deepgemm_aot/tools/aot_freeze_support.py"
_PUBLISHER_SHA256 = "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
_INSERT_BEFORE = b"                // Release stage\n                if (lane_idx == 0)\n"
_INSERTED = (
    b"                // Release stage\n"
    b"                cutlass::arch::NamedBarrier(kNumMathThreads, 1).arrive_and_wait_unaligned();\n"
    b"                if (lane_idx == 0)\n"
)
_MAX_FILE_BYTES = 1024 * 1024
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def _absolute(path: Path) -> Path:
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("parent traversal is not allowed")
    return path if path.is_absolute() else Path.cwd() / path


@contextmanager
def _directory(path: Path):
    path = _absolute(path)
    descriptor = None
    try:
        descriptor = os.open(path.anchor, _DIRECTORY_FLAGS)
        for component in path.parts[1:]:
            child = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
            if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise ValueError("path component is not a directory")
        yield descriptor
    except OSError as error:
        raise ValueError(f"cannot safely access directory {path}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _read_at(directory: int, name: str, *, readonly: bool = False) -> bytes:
    descriptor = None
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                             dir_fd=directory)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("input must be a regular file: " + name)
        if readonly and before.st_mode & 0o222:
            raise ValueError("override file is not read-only: " + name)
        if before.st_size > _MAX_FILE_BYTES:
            raise ValueError("input exceeds the bounded file size: " + name)
        parts, size = [], 0
        while size <= _MAX_FILE_BYTES:
            block = os.read(descriptor, min(65536, _MAX_FILE_BYTES + 1 - size))
            if not block:
                break
            parts.append(block)
            size += len(block)
        after = os.fstat(descriptor)
        if (size > _MAX_FILE_BYTES or size != before.st_size or
                (before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("input changed during bounded read: " + name)
        return b"".join(parts)
    except OSError as error:
        raise ValueError(f"cannot safely read regular file {name}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _read(path: Path) -> bytes:
    path = _absolute(path)
    with _directory(path.parent) as directory:
        return _read_at(directory, path.name)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _assets() -> tuple[bytes, bytes]:
    patch, license_text = _read(_PATCH), _read(_LICENSE)
    if _digest(patch) != _PATCH_SHA256:
        raise ValueError("stage-release patch differs from the fixed patch")
    if _digest(license_text) != _LICENSE_SHA256:
        raise ValueError("DeepGEMM license differs from the fixed license")
    return patch, license_text


def expected_provenance() -> dict:
    """Return the portable, locally authenticated policy; never read a base/overlay."""
    _assets()
    return {
        "schema_version": 1,
        "kind": "sm120-stage-release-header-override",
        "upstream_revision": _REVISION,
        "original_header": {"path": HEADER.as_posix(), "bytes": 84359, "sha256": ORIGINAL_SHA256},
        "modified_header": {"path": (Path("include") / HEADER).as_posix(),
                            "bytes": 84452, "sha256": MODIFIED_SHA256},
        "patch": {"path": _PATCH_NAME, "bytes": 405, "sha256": _PATCH_SHA256},
        "license": {"path": _LICENSE_NAME, "bytes": 1065, "sha256": _LICENSE_SHA256},
        "admitter_source_sha256": _digest(_read(Path(__file__))),
        "base_inventory_verified": False,
        "compiler_command_observed": False,
        "numerical_acceptance": False,
    }


def _original(include_root: Path) -> bytes:
    original = _read(include_root / HEADER)
    if _digest(original) != ORIGINAL_SHA256:
        raise ValueError("original DeepGEMM header differs from the pinned source")
    return original


def _write_at(directory: int, name: str, data: bytes) -> None:
    descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                         os.O_NONBLOCK | os.O_CLOEXEC, 0o600, dir_fd=directory)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("new artifact is not a regular file: " + name)
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise ValueError("incomplete artifact write: " + name)
            remaining = remaining[written:]
        os.fchmod(descriptor, 0o444)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _populate(staging: Path, files: dict[Path, bytes]) -> None:
    with _directory(staging) as root, ExitStack() as opened:
        with os.scandir(root) as entries:
            if next(entries, None) is not None:
                raise ValueError("private staging directory is not empty")
        directories = {Path(): root}
        for relative, data in files.items():
            for directory in reversed(relative.parents):
                if directory not in directories:
                    owner = directories[directory.parent]
                    os.mkdir(directory.name, 0o700, dir_fd=owner)
                    child = os.open(directory.name, _DIRECTORY_FLAGS, dir_fd=owner)
                    opened.callback(os.close, child)
                    directories[directory] = child
            _write_at(directories[relative.parent], relative.name, data)
        for descriptor in reversed(tuple(directories.values())):
            os.fchmod(descriptor, 0o555)
            os.fsync(descriptor)


def _frozen_publisher():
    source = _read(_PUBLISHER)
    if _digest(source) != _PUBLISHER_SHA256:
        raise ValueError("frozen AOT publisher source differs")
    # Execute only the authenticated FD snapshot, not a second pathname open.
    name = "_mirage_sm120_frozen_publisher"
    module = types.ModuleType(name)
    module.__file__ = str(_PUBLISHER)
    sys.modules[name] = module
    exec(compile(source, str(_PUBLISHER), "exec"), module.__dict__)  # noqa: S102 - fixed SHA-authenticated build helper
    return module


def _inventory(output: Path, expected_files: set[Path]) -> dict[Path, bytes]:
    expected_directories = {parent for path in expected_files for parent in path.parents}
    found_files, found_directories = {}, {Path()}

    def visit(descriptor: int, relative: Path) -> None:
        before = os.fstat(descriptor)
        if before.st_mode & 0o222:
            raise ValueError("override directory is not read-only: " + str(relative))
        with os.scandir(descriptor) as entries:
            for entry in entries:
                path = relative / entry.name
                metadata = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(metadata.st_mode):
                    if path not in expected_directories:
                        raise ValueError("unexpected override directory: " + str(path))
                    child = os.open(entry.name, _DIRECTORY_FLAGS, dir_fd=descriptor)
                    try:
                        found_directories.add(path)
                        visit(child, path)
                    finally:
                        os.close(child)
                elif stat.S_ISREG(metadata.st_mode):
                    if path not in expected_files:
                        raise ValueError("unexpected override file: " + str(path))
                    found_files[path] = _read_at(descriptor, entry.name, readonly=True)
                else:
                    raise ValueError("override contains a non-regular entry: " + str(path))
        after = os.fstat(descriptor)
        if (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("override directory changed during validation")

    with _directory(output) as descriptor:
        visit(descriptor, Path())
    if set(found_files) != expected_files or found_directories != expected_directories:
        raise ValueError("override inventory has missing entries")
    return found_files


def prepare(include_root: Path, output: Path) -> dict:
    """Validate a private staging tree, then publish it with the frozen helper.

    The output parent must exist and remain stable. As with that publisher,
    callers must serialize publication to a given output (no rename-noreplace
    guarantee). Failures retain private staging for diagnosis, not final output.
    """
    original = _original(include_root)
    provenance = expected_provenance()
    patch, license_text = _assets()
    if original.count(_INSERT_BEFORE) != 1:
        raise ValueError("stage-release insertion must match exactly once")
    modified = original.replace(_INSERT_BEFORE, _INSERTED, 1)
    if _digest(modified) != MODIFIED_SHA256:
        raise ValueError("modified header differs from the fixed candidate")
    output = _absolute(output)
    publisher = _frozen_publisher()
    with _directory(output.parent) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError("output already exists; header overrides cannot be overwritten")
        staging = Path(tempfile.mkdtemp(prefix="." + output.name + ".stage-", dir=output.parent))
        _populate(staging, {Path("include") / HEADER: modified, Path(_PATCH_NAME): patch,
                            Path(_LICENSE_NAME): license_text, Path("receipt.json"): _canonical(provenance)})
        verified = validate(include_root, staging)
        try:
            publisher.publish_staging_directory(staging, output)
        except publisher.AotFreezeError as error:
            raise ValueError(f"override publication failed: {error}") from error
    return verified


def validate(include_root: Path, output: Path) -> dict:
    """Authenticate the base target and override against local fixed policy."""
    _original(include_root)
    provenance = expected_provenance()
    artifacts = {role: provenance[role] for role in ("modified_header", "patch", "license")}
    inventory = _inventory(output, {Path(row["path"]) for row in artifacts.values()} | {Path("receipt.json")})
    for role in ("modified_header", "patch", "license"):
        record = provenance[role]
        data = inventory[Path(record["path"])]
        if len(data) != record["bytes"] or _digest(data) != record["sha256"]:
            raise ValueError("override artifact differs: " + role)
    if inventory[Path("receipt.json")] != _canonical(provenance):
        raise ValueError("override receipt differs from expected provenance")
    return provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        provenance = prepare(args.include_root, args.output)
        sys.stdout.buffer.write(_canonical(provenance))
    except (OSError, ValueError) as error:
        parser.exit(1, f"SM120 header override admission failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
