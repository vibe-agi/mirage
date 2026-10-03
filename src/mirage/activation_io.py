"""Offline Expert I/O policy derivation for existing v1 Activations.

Native admission (package_catalog.cpp parse_activation/admit_package_catalog
and model_package_loader.cpp) accepts an I/O policy only when:

* mode is ``direct-pread`` or ``io-uring-direct``;
* ``0 < queue_depth <= 32768`` and ``queue_depth >= min(slots + stream_slots,
  65536)`` for every Arena (LRU cache slots plus the streaming ring): every
  slot may hold one outstanding read, in either mode;
* ``io-uring-direct`` registers its pack files (``register_files: true``);
* ``register_buffers`` is ``required``, ``preferred`` or ``disabled``.

``required`` registers the whole Arena as one fixed buffer; Linux rejects a
fixed buffer above 1 GiB, so real Arenas use ``disabled``. A container must
also permit the io_uring syscalls (for example ``seccomp=unconfined``).

The derived manifest is a new file; the input Activation and its Packages are
never edited. Relative paths keep their original base, so the output belongs
next to the input.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from .activation import parse_activation_manifest, validate_activation_inputs
from .errors import MirageError
from .model_activation import parse_model_activation_manifest, validate_model_activation
from .model_package import _read_json

MODEL_RUNTIME_ABI = "mirage-model-runtime-v1"
PACKAGE_RUNTIME_ABI = "mirage-package-runtime-v1"
IO_MODES = ("direct-pread", "io-uring-direct")
BUFFER_POLICIES = ("required", "preferred", "disabled")
MAX_QUEUE_DEPTH = 1 << 15
MAX_ARENA_SLOTS = 1 << 20
MAX_DEMAND_SLOTS = 1 << 10
DEMAND_WAVE_CAP = 1 << 16
FIXED_BUFFER_LIMIT_BYTES = 1 << 30


def _integer(value: object) -> bool:
    return type(value) is int


def _arenas(value: dict) -> list[tuple[str, object, object, object, object]]:
    """(label, slots, demand_slots, prewarm_blocks, stream_slots) per Arena."""
    abi = value.get("runtime_abi")
    if abi == MODEL_RUNTIME_ABI:
        pools = value.get("expert_pools")
        if not isinstance(pools, list) or not pools:
            raise MirageError("Model Activation expert_pools must be a non-empty list")
        result = []
        for pool in pools:
            if not isinstance(pool, dict):
                raise MirageError("Model Activation expert pool must be an object")
            result.append(
                (
                    f"pool {pool.get('pool_id')}",
                    pool.get("slots"),
                    pool.get("demand_slots"),
                    pool.get("prewarm_blocks"),
                    pool.get("stream_slots", 0),
                )
            )
        return result
    if abi == PACKAGE_RUNTIME_ABI:
        arena, io = value.get("arena"), value.get("io")
        if not isinstance(arena, dict) or not isinstance(io, dict):
            raise MirageError("Package Activation arena and io must be objects")
        return [
            (
                "arena",
                arena.get("slots"),
                arena.get("demand_slots"),
                io.get("prewarm_blocks"),
                arena.get("stream_slots", 0),
            )
        ]
    raise MirageError(f"unsupported Activation Runtime ABI: {abi!r}")


def required_queue_depth(value: dict) -> int:
    """Smallest queue_depth native admission accepts for this Activation's Arenas."""
    depths = [
        min(slots + (stream if _integer(stream) else 0), DEMAND_WAVE_CAP)
        for _, slots, _, _, stream in _arenas(value)
        if _integer(slots)
    ]
    if not depths:
        raise MirageError("Activation has no integer Arena slot count")
    return max(depths)


def io_admission_errors(value: dict) -> list[str]:
    """Every native I/O-policy admission rule this Activation violates."""
    errors: list[str] = []
    io = value.get("io")
    if not isinstance(io, dict):
        return ["io must be an object"]
    mode, depth = io.get("mode"), io.get("queue_depth")
    files, buffers = io.get("register_files"), io.get("register_buffers")
    if mode not in IO_MODES:
        errors.append(f"io.mode {mode!r} is not one of {', '.join(IO_MODES)}")
    depth_valid = _integer(depth) and 0 < depth <= MAX_QUEUE_DEPTH
    if not depth_valid:
        errors.append(f"io.queue_depth must be an integer in [1, {MAX_QUEUE_DEPTH}]")
    if type(files) is not bool:
        errors.append("io.register_files must be boolean")
    elif mode == "io-uring-direct" and not files:
        errors.append(
            "io-uring-direct requires io.register_files=true (fixed-file registration)"
        )
    if buffers not in BUFFER_POLICIES:
        errors.append(
            f"io.register_buffers {buffers!r} is not one of {', '.join(BUFFER_POLICIES)}"
        )
    sessions = None
    if value.get("runtime_abi") == MODEL_RUNTIME_ABI and isinstance(
        value.get("limits"), dict
    ):
        sessions = value["limits"].get("sessions")
    for label, slots, demand, prewarm, stream in _arenas(value):
        if not _integer(slots) or not 0 < slots <= MAX_ARENA_SLOTS:
            errors.append(
                f"{label}: slots must be an integer in [1, {MAX_ARENA_SLOTS}]"
            )
            continue
        if not _integer(stream) or not 0 <= stream <= MAX_ARENA_SLOTS:
            errors.append(
                f"{label}: stream_slots must be an integer in [0, {MAX_ARENA_SLOTS}]"
            )
            continue
        if not _integer(demand) or not 0 < demand <= min(slots, MAX_DEMAND_SLOTS):
            errors.append(
                f"{label}: demand_slots must be an integer in [1, min(slots, {MAX_DEMAND_SLOTS})]"
            )
        elif _integer(sessions) and demand < sessions:
            errors.append(
                f"{label}: demand_slots {demand} is below limits.sessions {sessions}"
            )
        if not _integer(prewarm) or not 0 <= prewarm <= slots:
            errors.append(f"{label}: prewarm_blocks must be an integer in [0, slots]")
        if depth_valid and depth < min(slots + stream, DEMAND_WAVE_CAP):
            errors.append(
                f"{label}: io.queue_depth {depth} cannot cover one Arena demand wave "
                f"(requires >= min(slots={slots} + stream_slots={stream}, "
                f"{DEMAND_WAVE_CAP}))"
            )
    return errors


def check_io_activation(path: Path) -> dict:
    """Manifest-only report of the native I/O admission rules (no Package reads)."""
    original, value = _read_json(path, "I/O check Activation")
    errors = io_admission_errors(value)
    try:
        required = required_queue_depth(value)
    except MirageError:
        required = None
    return {
        "manifest": str(path),
        "activation_sha256": hashlib.sha256(original).hexdigest(),
        "runtime_abi": value.get("runtime_abi"),
        "io": value.get("io"),
        "required_queue_depth": required,
        "admitted": not errors,
        "errors": errors,
    }


def derive_io_activation(
    path: Path,
    *,
    io_mode: str,
    queue_depth: int | None = None,
    register_buffers: str = "disabled",
    validate_inputs: bool = True,
) -> dict:
    """Return a new Activation with the requested I/O policy and its receipt.

    ``queue_depth`` defaults to the smallest admitted value (one full demand
    wave). With ``validate_inputs`` the complete Python validator of the ABI
    also re-checks bindings and Packages against the original base.
    """
    if io_mode not in IO_MODES:
        raise MirageError(f"io_mode must be one of {', '.join(IO_MODES)}")
    if register_buffers not in BUFFER_POLICIES:
        raise MirageError(
            f"register_buffers must be one of {', '.join(BUFFER_POLICIES)}"
        )
    original, value = _read_json(path, "I/O derivation Activation")
    base = path.absolute().parent
    updated = copy.deepcopy(value)
    io = updated.get("io")
    if not isinstance(io, dict):
        raise MirageError("Activation io must be an object")
    depth = required_queue_depth(value) if queue_depth is None else queue_depth
    io.update(
        mode=io_mode,
        queue_depth=depth,
        register_files=io_mode == "io-uring-direct",
        register_buffers=register_buffers,
    )
    errors = io_admission_errors(updated)
    if errors:
        raise MirageError(
            "derived Activation fails native I/O admission: " + "; ".join(errors)
        )
    if validate_inputs:
        if updated["runtime_abi"] == MODEL_RUNTIME_ABI:
            validate_model_activation(
                parse_model_activation_manifest(updated, base=base)
            )
        else:
            validate_activation_inputs(parse_activation_manifest(updated, base=base))
    payload = (json.dumps(updated, indent=2, sort_keys=True) + "\n").encode()
    notes = []
    if register_buffers != "disabled":
        notes.append(
            "register_buffers registers the whole Arena as one fixed buffer; "
            f"Linux rejects fixed buffers above {FIXED_BUFFER_LIMIT_BYTES} bytes"
        )
    if io_mode == "io-uring-direct":
        notes.append(
            "the native process must be allowed io_uring_setup/enter/register (container seccomp)"
        )
    return {
        "kind": "mirage-offline-io-derivation-v1",
        "runtime_abi": updated["runtime_abi"],
        "input_activation": str(path),
        "input_activation_sha256": hashlib.sha256(original).hexdigest(),
        "activation_base": str(base),
        "io_before": value.get("io"),
        "io_after": updated["io"],
        "required_queue_depth": required_queue_depth(updated),
        "inputs_validated": validate_inputs,
        "activation_sha256": hashlib.sha256(payload).hexdigest(),
        "activation": updated,
        "payload": payload,
        "notes": notes,
    }


def write_new_activation(output: Path, payload: bytes, *, base: Path) -> None:
    """Create ``output`` exclusively next to the input Activation and fsync it."""
    if output.absolute().parent.resolve() != Path(base).resolve():
        raise MirageError(
            "derived Activation must be written next to its input so relative paths keep their base"
        )
    descriptor = os.open(
        output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise MirageError(f"short write: {output}")
            view = view[written:]
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        os.unlink(output)
        raise
    os.close(descriptor)
