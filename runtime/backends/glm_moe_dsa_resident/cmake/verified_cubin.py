"""Build-only, retained-FD verification of pinned native CUDA artifacts.

This helper is not imported by the online runtime. A generated header contains
only immutable cubin bytes and their source/content identities.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import secrets
import stat
import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _parent_fd(path):
    spelling = os.fspath(path)
    if (
        not isinstance(spelling, str)
        or not spelling
        or "\0" in spelling
        or ".." in spelling.split("/")
        or spelling.endswith("/")
    ):
        raise ValueError("invalid artifact path or path traversal")
    absolute = os.path.abspath(spelling)
    # macOS supplies these root aliases. Never resolve user-controlled child
    # symlinks: each remaining directory is opened relative to a retained FD.
    if sys.platform == "darwin":
        for alias in ("/tmp", "/var"):
            if absolute.startswith(alias + "/"):
                canonical = "/private" + alias
                if os.path.realpath(alias) == canonical:
                    absolute = canonical + absolute[len(alias) :]
                break
    parts = Path(absolute).parts[1:]
    if not parts:
        raise ValueError("an artifact leaf is required")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW
    fd = os.open("/", flags | os.O_DIRECTORY)
    try:
        for component in parts[:-1]:
            child = os.open(component, flags | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, parts[-1]
    finally:
        os.close(fd)


def _identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def read_verified(path, expected_sha256, maximum=2 * 1024 * 1024):
    """Return immutable bytes from one regular, bounded, stable opened file."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", expected_sha256
    ):
        raise ValueError("expected SHA-256 must be 64 lowercase hexadecimal digits")
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("maximum must be a positive integer")
    try:
        with _parent_fd(path) as (parent, name):
            fd = os.open(
                name,
                os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW,
                dir_fd=parent,
            )
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("artifact must be a regular file")
                if not 0 <= before.st_size <= maximum:
                    raise ValueError("artifact exceeds the byte limit")
                chunks = []
                remaining = before.st_size
                while remaining:
                    chunk = os.read(fd, min(65536, remaining))
                    if not chunk:
                        raise ValueError("artifact shortened during read")
                    chunks.append(chunk)
                    remaining -= len(chunk)
                if os.read(fd, 1) or _identity(os.fstat(fd)) != _identity(before):
                    raise ValueError("artifact changed during read")
                payload = b"".join(chunks)
                if hashlib.sha256(payload).hexdigest() != expected_sha256:
                    raise ValueError("artifact SHA-256 mismatch")
                return payload
            finally:
                os.close(fd)
    except OSError as error:
        raise ValueError(f"artifact cannot be admitted: {error}") from error


def _output_identity(parent, name):
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("output must be absent or a regular file, not a symlink")
    return _identity(info)


def _publish_header(path, payload):
    with _parent_fd(path) as (parent, name):
        before = _output_identity(parent, name)
        temporary = f".{name}.tmp-{secrets.token_hex(12)}"
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o644,
            dir_fd=parent,
        )
        pending = True
        try:
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view)
                    if written <= 0:
                        raise OSError("short generated-header write")
                    view = view[written:]
                os.fsync(fd)
            finally:
                os.close(fd)
            if _output_identity(parent, name) != before:
                raise ValueError("generated-header destination changed during write")
            os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
            pending = False
            os.fsync(parent)
        finally:
            if pending:
                os.unlink(temporary, dir_fd=parent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check")
    mode.add_argument("--input")
    parser.add_argument("--sha256")
    parser.add_argument("--source")
    parser.add_argument("--output")
    parser.add_argument("--input-sha256")
    parser.add_argument("--source-sha256")
    parser.add_argument("--symbol")
    args = parser.parse_args(argv)
    try:
        build_args = (
            args.source,
            args.output,
            args.input_sha256,
            args.source_sha256,
            args.symbol,
        )
        if args.check is not None:
            if args.sha256 is None or any(value is not None for value in build_args):
                parser.error("--check requires only --sha256")
            read_verified(args.check, args.sha256)
            return 0
        if args.sha256 is not None or any(value is None for value in build_args):
            parser.error(
                "--input requires source, output, both SHA-256 pins and symbol"
            )
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.symbol):
            raise ValueError("symbol must be a C++ identifier")
        cubin = read_verified(args.input, args.input_sha256)
        source = read_verified(args.source, args.source_sha256)
        if not cubin.startswith(b"\x7fELF"):
            raise ValueError("input is not an ELF cubin")
        cubin_array = "".join(f"0x{byte:02x}," for byte in cubin)
        header = (
            "#pragma once\n"
            "namespace mirage::backends::glm_moe_dsa_resident::embedded {\n"
            f"alignas(16) inline constexpr unsigned char {args.symbol}_cubin[]"
            f"{{{cubin_array}}};\n"
            f"inline constexpr char {args.symbol}_cubin_sha256[] = "
            f'"{hashlib.sha256(cubin).hexdigest()}";\n'
            f"inline constexpr char {args.symbol}_source_sha256[] = "
            f'"{hashlib.sha256(source).hexdigest()}";\n'
            "}\n"
        ).encode("ascii")
        _publish_header(args.output, header)
    except (ValueError, OSError) as error:
        parser.exit(1, f"verified cubin: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
