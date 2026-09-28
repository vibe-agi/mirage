"""Persistent positional-file readers used behind the Block Store seam."""

from __future__ import annotations

import ctypes
import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .errors import MirageError


@dataclass(frozen=True)
class LocalFileIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, value: os.stat_result) -> LocalFileIdentity:
        return cls(
            device=value.st_dev,
            inode=value.st_ino,
            size=value.st_size,
            mtime_ns=value.st_mtime_ns,
            ctime_ns=value.st_ctime_ns,
        )


@dataclass(frozen=True)
class ReadStats:
    mode: str
    open_calls: int
    read_calls: int
    useful_bytes: int
    submitted_bytes: int
    returned_bytes: int

    @property
    def read_amplification(self) -> float:
        if self.useful_bytes == 0:
            return 0.0
        return self.submitted_bytes / self.useful_bytes


@dataclass(frozen=True)
class AlignedRead:
    requested_offset: int
    requested_length: int
    physical_offset: int
    physical_length: int
    prefix: int


def plan_aligned_read(
    offset: int,
    length: int,
    *,
    alignment: int,
    file_size: int,
) -> AlignedRead:
    if alignment <= 0 or alignment & (alignment - 1):
        raise MirageError("direct I/O alignment must be a positive power of two")
    if offset < 0 or length <= 0 or offset + length > file_size:
        raise MirageError("direct I/O range is outside the bound file")
    physical_offset = offset // alignment * alignment
    requested_end = offset + length
    physical_end = (requested_end + alignment - 1) // alignment * alignment
    return AlignedRead(
        requested_offset=offset,
        requested_length=length,
        physical_offset=physical_offset,
        physical_length=physical_end - physical_offset,
        prefix=offset - physical_offset,
    )


@runtime_checkable
class RandomAccessReader(Protocol):
    mode: str
    identity: LocalFileIdentity

    def read_exact(self, offset: int, length: int, name: str) -> bytes: ...

    def snapshot(self) -> ReadStats: ...

    def reset_stats(self) -> None: ...

    def drop_file_cache(self) -> None: ...

    def close(self) -> None: ...


class _ReaderBase:
    mode = "unknown"

    def __init__(self, path: Path, flags: int) -> None:
        self.path = path
        self._fd = -1
        try:
            # A FIFO swapped in after path admission must not wait for a writer.
            # O_NONBLOCK has no effect on ordinary files; fstat validates the
            # object actually opened, not the earlier pathname observation.
            self._fd = os.open(
                path, flags | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
            )
            opened = os.fstat(self._fd)
            if not stat.S_ISREG(opened.st_mode):
                raise MirageError(f"{self.mode} reader requires a regular file: {path}")
            self.identity = LocalFileIdentity.from_stat(opened)
        except BaseException as exc:
            self.close()
            if isinstance(exc, OSError):
                raise MirageError(
                    f"cannot open {self.mode} reader for {path}: {exc}"
                ) from exc
            raise
        self._open_calls = 1
        self._read_calls = 0
        self._useful_bytes = 0
        self._submitted_bytes = 0
        self._returned_bytes = 0

    def _require_open(self) -> int:
        if self._fd < 0:
            raise MirageError(f"{self.mode} file reader is closed")
        return self._fd

    def verify_unchanged(self) -> None:
        """Close an entire-file read against its initial opened-FD identity."""
        if LocalFileIdentity.from_stat(os.fstat(self._require_open())) != self.identity:
            raise MirageError(f"{self.mode} file changed during read: {self.path}")

    def _record(self, useful: int, submitted: int, returned: int) -> None:
        self._read_calls += 1
        self._useful_bytes += useful
        self._submitted_bytes += submitted
        self._returned_bytes += returned

    def snapshot(self) -> ReadStats:
        return ReadStats(
            mode=self.mode,
            open_calls=self._open_calls,
            read_calls=self._read_calls,
            useful_bytes=self._useful_bytes,
            submitted_bytes=self._submitted_bytes,
            returned_bytes=self._returned_bytes,
        )

    def reset_stats(self) -> None:
        self._read_calls = 0
        self._useful_bytes = 0
        self._submitted_bytes = 0
        self._returned_bytes = 0

    def drop_file_cache(self) -> None:
        advice = getattr(os, "POSIX_FADV_DONTNEED", None)
        advise = getattr(os, "posix_fadvise", None)
        if advice is None or advise is None:
            raise MirageError("POSIX_FADV_DONTNEED is unavailable on this platform")
        try:
            advise(self._require_open(), 0, 0, advice)
        except OSError as exc:
            raise MirageError(
                f"cannot evict file cache for {self.path}: {exc}"
            ) from exc

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


class BufferedPreadReader(_ReaderBase):
    mode = "buffered-pread"

    def __init__(self, path: Path) -> None:
        super().__init__(path, os.O_RDONLY)

    def read_exact(self, offset: int, length: int, name: str) -> bytes:
        fd = self._require_open()
        if offset < 0 or length <= 0 or offset + length > self.identity.size:
            raise MirageError(f"invalid file range for {name}")
        chunks: list[bytes] = []
        consumed = 0
        while consumed < length:
            requested = length - consumed
            chunk = os.pread(fd, requested, offset + consumed)
            self._record(len(chunk), requested, len(chunk))
            if not chunk:
                raise MirageError(f"short file read for {name}")
            chunks.append(chunk)
            consumed += len(chunk)
        return b"".join(chunks)


def read_file_bytes(path: Path) -> bytes:
    """Read a metadata file through the same nonblocking, FD-validated entry."""
    reader = BufferedPreadReader(path)
    try:
        payload = (
            reader.read_exact(0, reader.identity.size, str(path))
            if reader.identity.size
            else b""
        )
        reader.verify_unchanged()
        return payload
    finally:
        reader.close()


class DirectPreadReader(_ReaderBase):
    mode = "direct-pread"

    def __init__(self, path: Path, *, alignment: int = 4096) -> None:
        direct = getattr(os, "O_DIRECT", None)
        if direct is None:
            raise MirageError("Linux O_DIRECT is unavailable on this platform")
        if alignment < ctypes.sizeof(ctypes.c_void_p) or alignment & (alignment - 1):
            raise MirageError(
                "direct I/O alignment must be a pointer-sized positive power of two"
            )
        self.alignment = alignment
        super().__init__(path, os.O_RDONLY | direct)
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.posix_memalign.argtypes = (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_size_t,
        )
        self._libc.posix_memalign.restype = ctypes.c_int
        self._libc.pread.argtypes = (
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_longlong,
        )
        self._libc.pread.restype = ctypes.c_ssize_t
        self._libc.free.argtypes = (ctypes.c_void_p,)
        self._libc.free.restype = None

    def read_exact(self, offset: int, length: int, name: str) -> bytes:
        fd = self._require_open()
        span = plan_aligned_read(
            offset,
            length,
            alignment=self.alignment,
            file_size=self.identity.size,
        )
        pointer = ctypes.c_void_p()
        result = self._libc.posix_memalign(
            ctypes.byref(pointer), self.alignment, span.physical_length
        )
        if result != 0:
            raise MirageError(
                f"cannot allocate aligned direct-I/O buffer for {name}: errno={result}"
            )
        try:
            while True:
                ctypes.set_errno(0)
                returned = self._libc.pread(
                    fd,
                    pointer,
                    span.physical_length,
                    span.physical_offset,
                )
                if returned < 0 and ctypes.get_errno() == errno.EINTR:
                    continue
                break
            self._record(length, span.physical_length, max(returned, 0))
            if returned < span.prefix + length:
                code = ctypes.get_errno()
                detail = os.strerror(code) if returned < 0 and code else "short read"
                raise MirageError(f"direct file read failed for {name}: {detail}")
            assert pointer.value is not None
            return ctypes.string_at(pointer.value + span.prefix, length)
        finally:
            self._libc.free(pointer)


def open_reader(
    path: Path,
    *,
    mode: str,
    direct_alignment: int = 4096,
) -> RandomAccessReader:
    if mode == "buffered":
        return BufferedPreadReader(path)
    if mode == "direct":
        return DirectPreadReader(path, alignment=direct_alignment)
    raise MirageError(f"unknown file reader mode: {mode}")
