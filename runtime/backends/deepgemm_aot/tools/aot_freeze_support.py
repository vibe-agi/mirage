"""Shared fail-closed helpers for offline CUDA AOT bundle publishers.

This module is build-time infrastructure only.  It deliberately knows nothing
about a model, projection shape, Expert layout, or Plugin ABI.  Callers supply
those policies and retain ownership of all model semantics.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn


class AotFreezeError(RuntimeError):
    """Raised when an offline artifact cannot be attested exactly."""


def fail(message: str) -> NoReturn:
    raise AotFreezeError(message)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


_GIT_OID = re.compile(r"[0-9a-f]{40,64}")


def require_git_revision(root: Path, expected: str, label: str) -> None:
    """Resolve HEAD from Git metadata without requiring Git in build images."""

    marker = root / ".git"
    if marker.is_symlink():
        fail(f"{label} .git marker must not be a symlink")
    if marker.is_dir():
        git_dir = marker.resolve(strict=True)
    elif marker.is_file():
        text = marker.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir: "):
            fail(f"{label} .git file is invalid")
        git_dir = (root / text.removeprefix("gitdir: ")).resolve(strict=True)
    else:
        fail(f"{label} source root is not an initialized checkout")

    head = (git_dir / "HEAD").read_text(encoding="ascii").strip()
    if head.startswith("ref: "):
        ref_name = head.removeprefix("ref: ")
        ref_path = git_dir / ref_name
        if ref_path.is_file():
            head = ref_path.read_text(encoding="ascii").strip()
        else:
            packed = git_dir / "packed-refs"
            resolved = None
            if packed.is_file():
                for line in packed.read_text(encoding="ascii").splitlines():
                    if line.startswith(("#", "^")):
                        continue
                    fields = line.split(" ", 1)
                    if len(fields) == 2 and fields[1] == ref_name:
                        resolved = fields[0]
                        break
            if resolved is None:
                fail(f"{label} HEAD ref cannot be resolved")
            head = resolved
    if _GIT_OID.fullmatch(head) is None:
        fail(f"{label} HEAD is not a Git object ID")
    if head != expected:
        fail(f"{label} source revision differs from {expected}")


@dataclass(frozen=True)
class DeepGemmNvccPolicy:
    """Exact non-shell policy for one DeepGEMM-generated NVCC invocation."""

    options: tuple[str, ...]
    include_placeholder: str = "-I$DEEPGEMM_INCLUDE"
    include_probe: str = "deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"


@dataclass(frozen=True)
class ValidatedNvccInvocation:
    options: tuple[str, ...]
    include_root: Path
    generator_temporary: Path


def validate_deepgemm_nvcc_command(
    command: str,
    cuda_home: Path,
    cache_source: Path,
    cache_cubin: Path,
    policy: DeepGemmNvccPolicy,
) -> ValidatedNvccInvocation:
    """Parse and attest DeepGEMM's printed command without shell execution."""

    try:
        fields = shlex.split(command)
    except ValueError as error:
        raise AotFreezeError(f"cannot parse generated NVCC command: {error}") from error
    if len(cache_source.parents) < 3:
        fail("generated DeepGEMM cache source has no cache root")
    cache_root = cache_source.parents[2]
    cache_tmp = cache_root / "tmp"
    fixed_prefix = ["cd", str(cache_tmp), "&&", str(cuda_home / "bin" / "nvcc")]
    if len(fields) < 8:
        fail("generated NVCC command is truncated")
    generated_source = Path(fields[4])
    generated_cubin = Path(fields[7])
    generated_key = generated_source.parent.name
    prefix_matches = fields[:4] == fixed_prefix
    operands_match = (
        generated_source.is_absolute()
        and generated_source.name == "kernel.cu"
        and generated_source.parent.parent == cache_tmp
        and re.fullmatch(r"\d+-[0-9a-f]+(?:-[0-9a-f]+)+", generated_key) is not None
        and fields[5:7] == ["-cubin", "-o"]
        and generated_cubin == generated_source.with_name("kernel.cubin")
    )
    if (
        not prefix_matches
        or not operands_match
        or cache_cubin != cache_source.with_name("kernel.cubin")
    ):
        fail(
            "generated NVCC command prefix differs from the pinned invocation: "
            f"observed={fields[:8]!r}, expected cwd={cache_tmp!s}"
        )

    options = tuple(fields[8:])
    include_fields = [item for item in options if item.startswith("-I")]
    if len(include_fields) != 1 or len(include_fields[0]) == 2:
        fail("generated NVCC command must contain exactly one include root")
    include_root = Path(include_fields[0][2:])
    if (
        not include_root.is_absolute()
        or not (include_root / policy.include_probe).is_file()
    ):
        fail("generated NVCC include root lacks the pinned DeepGEMM header")
    normalized = tuple(
        policy.include_placeholder if item == include_fields[0] else item
        for item in options
    )
    if normalized != policy.options:
        fail("generated NVCC options differ from the pinned invocation")
    return ValidatedNvccInvocation(options, include_root, generated_source.parent)


_DIGEST = re.compile(r"[0-9a-f]{64}")
_INTERNAL_SYMBOL = re.compile(
    rb"_INTERNAL_(?P<first>[0-9a-f]{8})_9_kernel_cu_"
    rb"(?P<second>[0-9a-f]{8})(?:_(?P<ordinal>[0-9]+))?"
)
_ANONYMOUS_SYMBOL = re.compile(
    rb"_GLOBAL__N__(?P<first>[0-9a-f]{8})_9_kernel_cu_"
    rb"(?P<second>[0-9a-f]{8})(?:_(?P<ordinal>[0-9]+))?"
)


@dataclass(frozen=True)
class LocalSymbolPolicy:
    internal_symbols: int
    anonymous_symbols: int


def _elf_string_table_ranges(payload: bytes) -> list[tuple[int, int]]:
    if len(payload) < 64 or payload[:6] != b"\x7fELF\x02\x01":
        fail("generated cubin is not a little-endian ELF64 image")
    section_offset = struct.unpack_from("<Q", payload, 40)[0]
    section_size = struct.unpack_from("<H", payload, 58)[0]
    section_count = struct.unpack_from("<H", payload, 60)[0]
    if section_size < 64 or section_count == 0:
        fail("generated cubin has an unsupported ELF section table")
    table_end = section_offset + section_size * section_count
    if table_end > len(payload):
        fail("generated cubin ELF section table exceeds the artifact")
    ranges: list[tuple[int, int]] = []
    for index in range(section_count):
        header = section_offset + index * section_size
        if struct.unpack_from("<I", payload, header + 4)[0] != 3:  # SHT_STRTAB
            continue
        offset = struct.unpack_from("<Q", payload, header + 24)[0]
        size = struct.unpack_from("<Q", payload, header + 32)[0]
        end = offset + size
        if end > len(payload):
            fail("generated cubin ELF string table exceeds the artifact")
        ranges.append((offset, end))
    if not ranges:
        fail("generated cubin has no ELF string table")
    return ranges


def canonicalize_deepgemm_local_symbols(
    payload: bytes,
    source_sha256: str,
    policy: LocalSymbolPolicy,
) -> tuple[bytes, dict[str, object]]:
    """Normalize only attested NVCC local names inside ELF string tables."""

    if _DIGEST.fullmatch(source_sha256) is None:
        fail("generated source SHA-256 is invalid")
    ranges = _elf_string_table_ranges(payload)

    def mangled_matches(
        marker: bytes, expression: re.Pattern[bytes]
    ) -> list[tuple[int, re.Match[bytes]]]:
        result: list[tuple[int, re.Match[bytes]]] = []
        cursor = 0
        while (position := payload.find(marker, cursor)) >= 0:
            candidates: list[tuple[int, re.Match[bytes]]] = []
            for width in range(1, 5):
                prefix = payload[position - width : position]
                if len(prefix) != width or not prefix.isdigit() or prefix[:1] == b"0":
                    continue
                extent = int(prefix)
                match = expression.fullmatch(payload[position : position + extent])
                if match is not None:
                    candidates.append((position, match))
            if len(candidates) != 1:
                fail("cannot close an NVCC local symbol's mangled-name extent")
            result.append(candidates[0])
            cursor = position + len(marker)
        return result

    internal = mangled_matches(b"_INTERNAL_", _INTERNAL_SYMBOL)
    anonymous = mangled_matches(b"_GLOBAL__N__", _ANONYMOUS_SYMBOL)
    all_matches = [*internal, *anonymous]
    pairs = {(match.group("first"), match.group("second")) for _, match in all_matches}
    ordinals = {match.group("ordinal") for _, match in all_matches}
    if (
        len(internal) != policy.internal_symbols
        or len(anonymous) != policy.anonymous_symbols
        or len(pairs) != 1
    ):
        fail(
            "generated cubin local-symbol shape differs: "
            f"internal={len(internal)}, anonymous={len(anonymous)}, pairs={len(pairs)}"
        )
    if len(ordinals) != 1:
        fail("generated cubin local-symbol ordinals are inconsistent")
    for position, match in all_matches:
        if not any(
            start <= position and position + match.end() <= end for start, end in ranges
        ):
            fail("refusing to rewrite a generated symbol outside ELF string tables")

    first = source_sha256[:8].encode()
    second = source_sha256[8:16].encode()
    ordinal = next(iter(ordinals))
    canonical_ordinal = b""
    if ordinal is not None:
        modulus = 10 ** len(ordinal)
        value = int(source_sha256[16:24], 16) % modulus
        canonical_ordinal = b"_" + str(value).zfill(len(ordinal)).encode()
    replacement_suffix = first + b"_9_kernel_cu_" + second + canonical_ordinal
    canonical = bytearray(payload)
    for position, match in all_matches:
        replacement = match.string[: match.start("first")] + replacement_suffix
        if len(replacement) != match.end():
            fail("local-symbol canonicalization would change mangled-name length")
        canonical[position : position + match.end()] = replacement
    result = bytes(canonical)
    if len(result) != len(payload):
        fail("local-symbol canonicalization changed cubin size")
    return result, {
        "internal_symbols": len(internal),
        "anonymous_symbols": len(anonymous),
        "replacement": (
            f"{first.decode()}:{second.decode()}:"
            f"{canonical_ordinal.removeprefix(b'_').decode()}"
        ),
    }


def _cuobjdump(cuda_home: Path, option: str, cubin: Path) -> str:
    return subprocess.run(
        [str(cuda_home / "bin" / "cuobjdump"), option, str(cubin)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout


def verify_canonicalizable_symbols_are_local(
    cuda_home: Path, cubin: Path, policy: LocalSymbolPolicy
) -> None:
    candidates = [
        line
        for line in _cuobjdump(cuda_home, "-symbols", cubin).splitlines()
        if "_INTERNAL_" in line or "_GLOBAL__N__" in line
    ]
    if (
        len(candidates) != policy.internal_symbols
        or sum("_GLOBAL__N__" in line for line in candidates)
        != policy.anonymous_symbols
        or any(
            not line.startswith("STT_OBJECT")
            or "STB_LOCAL" not in line
            or "STO_ENTRY" in line
            for line in candidates
        )
    ):
        fail("only the expected local object symbols may be canonicalized")


_ELF_ENTRY = re.compile(
    r"^\s*ELF file\s+\d+:\s+.+?\.sm_(?P<arch>\d+[af]?)\.cubin\s*$", re.MULTILINE
)
_PTX_ENTRY = re.compile(r"^\s*PTX file\s+\d+:", re.MULTILINE)


def inspect_single_elf_no_ptx(
    cuda_home: Path, cubin: Path, expected_elf_arch: str = "sm_120"
) -> dict[str, object]:
    elf = _cuobjdump(cuda_home, "-lelf", cubin)
    elf_lines = [
        line for line in elf.splitlines() if line.lstrip().startswith("ELF file")
    ]
    matches = list(_ELF_ENTRY.finditer(elf))
    if len(elf_lines) != 1 or len(matches) != 1:
        fail(
            f"cubin must contain exactly one named ELF image; observed {len(elf_lines)}"
        )
    elf_arch = f"sm_{matches[0].group('arch')}"
    if elf_arch != expected_elf_arch:
        fail(f"cubin ELF architecture must be {expected_elf_arch}, observed {elf_arch}")
    ptx = _cuobjdump(cuda_home, "-lptx", cubin)
    if _PTX_ENTRY.search(ptx) is not None or "No PTX file found" not in ptx:
        fail("cubin must not embed PTX or require Driver JIT")
    return {"elf_arch": elf_arch, "embedded_ptx": False}


def kernel_entry_symbols(cuda_home: Path, cubin: Path) -> tuple[str, ...]:
    illegal = ("vprintf", "__instantiate_kernel", "__internal", "__assertfail")
    symbols = []
    for line in _cuobjdump(cuda_home, "-symbols", cubin).splitlines():
        if (
            line.startswith("STT_FUNC")
            and "STO_ENTRY" in line
            and not any(item in line for item in illegal)
        ):
            symbols.append(line.rsplit(" ", 1)[-1])
    return tuple(symbols)


def nvcc_version(cuda_home: Path) -> str:
    result = subprocess.run(
        [str(cuda_home / "bin" / "nvcc"), "--version"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    match = re.search(r"V(\d+\.\d+\.\d+)", result.stdout)
    if match is None:
        fail("cannot parse exact NVCC version")
    return match.group(1)


def sanitize_text(value: str, replacements: dict[str, str]) -> str:
    result = value
    for source, replacement in sorted(
        replacements.items(), key=lambda item: -len(item[0])
    ):
        result = result.replace(source, replacement)
    return result


def normalize_reference_log(value: str) -> str:
    value = re.sub(r"(?m)^(INFO) \d\d-\d\d \d\d:\d\d:\d\d ", r"\1 $TIME ", value)
    value = re.sub(r"(?<=pointer: )\d+", "$DEVICE_POINTER", value)
    value = re.sub(r"(?<=Compile time = )\d+(?:\.\d+)?(?= ms)", "$COMPILE_TIME", value)
    return re.sub(r"(?<=\): )\d+(?:\.\d+)?(?= ms)", "$LOAD_TIME", value)


def copy_regular_file(source: Path, destination: Path) -> None:
    if not source.is_file() or source.is_symlink():
        fail(f"source must be a regular non-symlink file: {source}")
    shutil.copyfile(source, destination)


def artifact_receipt(role: str, name: str, root: Path) -> dict[str, object]:
    path = root / name
    if not path.is_file() or path.is_symlink():
        fail(f"artifact must be a regular non-symlink file: {name}")
    return {
        "role": role,
        "file": name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def publish_staging_directory(staging: Path, output: Path) -> None:
    """Durably publish a complete new directory; output must not exist."""

    if output.exists() or output.is_symlink():
        fail("output already exists; AOT bundles are immutable")
    for path in sorted(staging.rglob("*"), reverse=True):
        if path.is_symlink():
            fail(f"staging tree contains a symlink: {path.relative_to(staging)}")
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        elif path.is_dir():
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        else:
            fail(f"staging tree contains a non-regular entry: {path}")
    descriptor = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    staging.replace(output)
    try:
        descriptor = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException:
        # A reported durability failure must not leave an apparently accepted
        # root. Return this invocation's tree to staging for caller diagnostics.
        # If the filesystem also refuses retraction, do not report success or
        # silently delete anything: name the indeterminate root explicitly.
        try:
            output.replace(staging)
        except OSError as error:
            raise AotFreezeError(
                f"publication durability and retraction failed; untrusted root: {output}"
            ) from error
        raise
