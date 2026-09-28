"""Expected-only p0 prefix wire comparison; no execution or C4 qualification.

Publish reports only after successful ``prefix3_reference`` context exit.
The private byte seam accepts caller-supplied literals and proves no producer.
Source/binary/AOT/Package and actual execution review remain Main's responsibility.
"""

from __future__ import annotations

import math
import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import prefix_reference as original

frozen = original.frozen
_PROFILE_SHA = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
_CAPTURE_SHA = "4798b78730987dda81a5996d48941d302929e3d3780e4442acf8da5779d3a821"
_EXTRA_ROLES = (
    "ffn_input",
    "route_weights",
    "routed_output",
    "shared_output",
    "final_norm",
    "all_logits",
    "greedy",
)


@dataclass(frozen=True)
class Role:
    layer: int
    role: str
    dtype: str
    shape: tuple[int, ...]
    element_strides: tuple[int, ...]
    size: int


def _roles():
    rows = []
    for layer in range(4):
        for name in (
            ("input_hidden",)
            + (("input_residual",) if layer else ())
            + ("hidden", "residual")
        ):
            rows.append(Role(layer, name, "BF16", (1, 6144), (6144, 1), 12288))
        rows.append(
            Role(
                layer,
                f"model.layers.{layer}.self_attn.attn",
                "U8",
                (2, 64, 656),
                (41984, 656, 1),
                83968,
            )
        )
        if layer < 3:
            rows.append(
                Role(
                    layer,
                    f"model.layers.{layer}.self_attn.indexer.k_cache",
                    "U8",
                    (2, 64, 132),
                    (8448, 132, 1),
                    16896,
                )
            )
        rows.append(Role(layer, "topk", "I32", (1, 2048), (2048, 1), 8192))
    rows.append(Role(3, "route_ids", "I32", (1, 8), (8, 1), 32))
    for layer, name in (
        (0, "reset_residual_diagnostic"),
        (3, "ffn_input"),
        (3, "route_weights"),
        (3, "routed_expert_output"),
        (3, "shared_expert_output"),
        (-1, "model.final_norm"),
        (-1, "logits"),
        (-1, "greedy"),
    ):
        if name == "route_weights":
            rows.append(Role(layer, name, "F32", (1, 8), (8, 1), 32))
        elif name == "logits":
            rows.append(Role(layer, name, "BF16", (1, 154880), (154880, 1), 309760))
        elif name == "greedy":
            rows.append(Role(layer, name, "I64", (1,), (1,), 8))
        else:
            rows.append(Role(layer, name, "BF16", (1, 6144), (6144, 1), 12288))
    return tuple(rows)


ROLES = _roles()
FRAME_BYTES = sum(role.size for role in ROLES)


@dataclass(frozen=True)
class Part:
    descriptor: Role
    wire_offset: int
    raw: bytes
    sha256: str
    source_tensor: str
    source_file_offset: int | None

    def receipt(self):
        return {
            "layer": self.descriptor.layer,
            "role": self.descriptor.role,
            "dtype": self.descriptor.dtype,
            "shape": list(self.descriptor.shape),
            "element_strides": list(self.descriptor.element_strides),
            "bytes": self.descriptor.size,
            "wire_offset": self.wire_offset,
            "sha256": self.sha256,
            "source_tensor": self.source_tensor,
            "source_file_offset": self.source_file_offset,
        }


@dataclass(frozen=True)
class Reference:
    parts: tuple[Part, ...]
    worker_profile_json: bytes
    authentication: str = "private_byte_contract_only"
    extra_receipt_sha256: str | None = None


@dataclass(frozen=True)
class Comparison:
    report_json: bytes

    def receipt(self):
        """Detached JSON; no mutable descriptor escapes internal validation."""
        return frozen._json(self.report_json)


@dataclass(frozen=True)
class Difference:
    position: int
    layer: int
    role: str
    byte_offset: int
    wire_offset: int
    expected: int | None
    actual: int | None

    def receipt(self):
        return dict(self.__dict__)


class ComparisonMismatch(ValueError):
    """First difference in OUTPUT PACKING order, not earliest CUDA operation."""

    def __init__(self, difference: Difference):
        self.first_divergence = difference
        super().__init__(
            f"p0 layer={difference.layer} role={difference.role} "
            f"byte_offset={difference.byte_offset} wire_offset={difference.wire_offset} "
            f"expected={difference.expected} actual={difference.actual}"
        )


def _finite(role, raw):
    invalid = role.dtype == "BF16" and any(
        bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", raw)
    )
    invalid = invalid or (
        role.dtype == "F32"
        and any(not math.isfinite(value) for (value,) in struct.iter_unpack("<f", raw))
    )
    if invalid:
        raise ValueError("nonfinite expected bytes: " + role.role)


def _freeze_reference(source, extras, *, worker_profile_json):
    """PRIVATE UNAUTHENTICATED byte seam, also used by literal CPU tests.

    A caller-created PrefixExpected is not authenticated by this constructor.
    Only the public context opens and authenticates the original full archive.
    """
    if (
        type(source) is not original.PrefixExpected
        or type(extras) is not dict
        or set(extras) != set(_EXTRA_ROLES)
    ):
        raise ValueError("original expected and exact extra roles required")
    if (
        type(worker_profile_json) is not bytes
        or frozen._sha(worker_profile_json) != _PROFILE_SHA
    ):
        raise ValueError("reviewed Worker profile differs")
    position = source.positions[0]
    if (position.position, position.token) != (0, 42) or len(position.layers) != 4:
        raise ValueError("p0 original prefix position differs")
    tensors = []
    for layer_id, layer in enumerate(position.layers):
        if layer.layer_id != layer_id or layer.indexer_source_layer != min(layer_id, 2):
            raise ValueError("original prefix layer metadata differs")
        tensors.extend((*layer.expected_inputs, *layer.expected_states))
    if len(tensors) != 27:
        raise ValueError("exact original 27-role set required")
    parts, offset = [], 0
    for role, tensor in zip(ROLES[:27], tensors):
        expected_shape = (2048,) if role.role == "topk" else role.shape
        key = f"position.0.layer.{role.layer}.{role.role}"
        if (
            (tensor.role, tensor.dtype, tensor.shape, tensor.source_tensor)
            != (role.role, role.dtype, expected_shape, key)
            or type(tensor.source_file_offset) is not int
            or not 0 < tensor.source_file_offset <= frozen.RAW_BYTES - role.size
        ):
            raise ValueError("original tensor metadata differs: " + role.role)
        parts.append(
            Part(
                role, offset, tensor.raw, tensor.sha256, key, tensor.source_file_offset
            )
        )
        offset += role.size
    for role, raw, source_name in zip(
        ROLES[27:],
        (bytes(12288), *(extras[name] for name in _EXTRA_ROLES)),
        ("p0_session_reset_diagnostic", *_EXTRA_ROLES),
    ):
        if type(raw) is not bytes:
            raise ValueError("immutable extra bytes required: " + role.role)
        parts.append(Part(role, offset, raw, frozen._sha(raw), source_name, None))
        offset += role.size
    reference = Reference(tuple(parts), worker_profile_json)
    _validate_reference(reference)
    return reference


def _validate_reference(reference):
    if (
        type(reference) is not Reference
        or type(reference.parts) is not tuple
        or len(reference.parts) != len(ROLES)
    ):
        raise ValueError("immutable complete reference required")
    if reference.authentication == "private_byte_contract_only":
        if reference.extra_receipt_sha256 is not None:
            raise ValueError("private byte reference cannot claim a paired receipt")
    elif reference.authentication == "sha_bound_original_and_paired_extra_bytes":
        _digest(reference.extra_receipt_sha256)
    else:
        raise ValueError("unknown reference authentication scope")
    if (
        type(reference.worker_profile_json) is not bytes
        or frozen._sha(reference.worker_profile_json) != _PROFILE_SHA
    ):
        raise ValueError("reviewed Worker profile differs")
    offset = 0
    for role, part in zip(ROLES, reference.parts):
        if (
            type(part) is not Part
            or part.descriptor != role
            or type(part.wire_offset) is not int
            or part.wire_offset != offset
        ):
            raise ValueError("expected descriptor/wire offset differs: " + role.role)
        if (
            type(part.raw) is not bytes
            or len(part.raw) != role.size
            or frozen._sha(part.raw) != part.sha256
        ):
            raise ValueError(
                "expected immutable byte extent/hash differs: " + role.role
            )
        _finite(role, part.raw)
        if (
            role.role == "topk"
            and struct.unpack("<2048i", part.raw) != (0,) + (-1,) * 2047
        ):
            raise ValueError("p0 expected TopK differs")
        if role.role == "route_ids":
            ids = struct.unpack("<8i", part.raw)
            if len(set(ids)) != 8 or any(not 0 <= value < 256 for value in ids):
                raise ValueError("expected route IDs differ")
        offset += role.size
    if reference.parts[27].raw != bytes(12288):
        raise ValueError("p0 reset diagnostic must be zero")


def compare_p0(actual: bytes, reference: Reference) -> Comparison:
    """Strict full-frame equality or ComparisonMismatch with exact first byte."""
    _validate_reference(reference)
    if type(actual) is not bytes:
        raise ValueError("actual wire must be immutable bytes")
    rows = []
    for part in reference.parts:
        value = actual[part.wire_offset : part.wire_offset + len(part.raw)]
        if value != part.raw:
            index = next(
                (i for i, (a, b) in enumerate(zip(part.raw, value)) if a != b),
                len(value),
            )
            raise ComparisonMismatch(
                Difference(
                    0,
                    part.descriptor.layer,
                    part.descriptor.role,
                    index,
                    part.wire_offset + index,
                    part.raw[index],
                    value[index] if index < len(value) else None,
                )
            )
        rows.append(
            {**part.receipt(), "byte_exact": True, "actual_sha256": frozen._sha(value)}
        )
    if len(actual) > FRAME_BYTES:
        raise ComparisonMismatch(
            Difference(0, -1, "<trailing>", 0, FRAME_BYTES, None, actual[FRAME_BYTES])
        )
    return Comparison(
        frozen.aot.canonical_json(
            {
                "position": 0,
                "supplied_token_id": 42,
                "byte_exact": True,
                "bytes": len(actual),
                "sha256": frozen._sha(actual),
                "roles": rows,
                "first_divergence": None,
                "difference_order": "output packing, not CUDA operation order",
                "reference_authentication": reference.authentication,
                "extra_receipt_sha256": reference.extra_receipt_sha256,
                "original_receipt_sha256": frozen.RECEIPT_SHA256,
                "original_archive_sha256": frozen.RAW_SHA256,
                "worker_profile_sha256": _PROFILE_SHA,
                "expected_only": True,
                "native_input_authorized": False,
                "native_execution_performed": False,
                "producer_execution_proven_by_comparator": False,
                "live_producer_lifetime_proven": False,
                "tail_is_prefix_diagnostic_not_full_model_prediction": True,
                "complete_C4": False,
            }
        )
    )


def _digest(value):
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("expected lowercase SHA-256 is required")
    return value


@contextmanager
def prefix3_reference(
    original_reference_dir, extra_reference_dir, *, extra_receipt_sha256
):
    """Authenticate expected bytes through retained regular FDs, then reverify.

    Only tensor artifacts are read here: all 15 observed and all 9 unhooked
    roles in BOTH captures. The SHA-bound receipt also records other artifacts;
    reviewing those binaries/licenses/execution records is Main's separate gate.
    A hash supplied by the caller is an identity, not proof of CUDA execution.
    """
    import prefix_extra_capture as extra

    root = frozen._path(extra_reference_dir)
    with ExitStack() as stack:
        retained = []

        def read(path, maximum, digest):
            path = frozen._path(path)
            reader = frozen.BufferedPreadReader(path)
            stack.callback(reader.close)
            raw = frozen._read(reader, path, maximum, _digest(digest))
            retained.append((reader, path, maximum, digest))
            return raw

        receipt = frozen._json(
            read(root / "receipt.json", 16 * 1024**2, extra_receipt_sha256)
        )
        read(Path(extra.__file__), 1024**2, _CAPTURE_SHA)
        for name, expected in {
            "schema_version": 1,
            "kind": "glm-moe-dsa-prefix3-extra-p0-pair",
            "pair_verified": True,
            "actual_p0_replays": 4,
            "fresh_worker_count": 2,
            "public_blas_log_review_required": True,
            "native_parity": False,
            "original_65_reference_rerun": False,
        }.items():
            frozen._same(receipt[name], expected, "paired receipt " + name)
        sources = receipt["source_sha256"]
        if type(sources) is not dict:
            raise ValueError("paired producer source map differs")
        matches = [
            digest
            for name, digest in sources.items()
            if name.endswith("/runtime/experiments/glm_moe_dsa/prefix_extra_capture.py")
        ]
        frozen._same(matches, [_CAPTURE_SHA], "frozen paired producer source")
        source = stack.enter_context(original.prefix_reference(original_reference_dir))
        replay = stack.enter_context(extra.replay_p0(original_reference_dir))
        frozen._same(
            receipt["reference"], replay.receipt(), "paired original reference"
        )
        frozen._same(
            receipt["scope"], replay.receipt()["scope"], "paired p0-only scope"
        )
        frozen._same(
            extra.validate_profile(replay, receipt["worker_reference_profile"]),
            _PROFILE_SHA,
            "reviewed Worker profile",
        )
        profile = frozen.aot.canonical_json(receipt["worker_reference_profile"])
        frozen._same(
            receipt["head_weight_reference"],
            extra._HEAD_WEIGHT_REFERENCE,
            "official tail weight reference",
        )
        files = receipt["raw_files"]
        if type(files) is not dict:
            raise ValueError("paired raw file manifest differs")
        expected_names = {
            f"{run}/{directory}/{name}.bin"
            for run in ("first", "second")
            for directory, names in (
                ("observed", extra._SPECS),
                ("unhooked", extra._COMMON_ROLES),
            )
            for name in names
        }
        for name, record in files.items():
            if (
                type(name) is not str
                or Path(name).is_absolute()
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise ValueError("invalid paired artifact path")
            if (
                type(record) is not dict
                or set(record) != {"file", "bytes", "sha256"}
                or record["file"] != name
                or type(record["bytes"]) is not int
                or record["bytes"] < 0
            ):
                raise ValueError("paired artifact record differs: " + name)
            _digest(record["sha256"])
        actual_names = {
            name for name in files if "/observed/" in name or "/unhooked/" in name
        }
        if actual_names != expected_names:
            raise ValueError("complete paired observed/unhooked role set differs")
        captures = []
        for run in ("first", "second"):
            observed = {}
            for directory, names in (
                ("observed", extra._SPECS),
                ("unhooked", extra._COMMON_ROLES),
            ):
                for role in names:
                    name = f"{run}/{directory}/{role}.bin"
                    size = extra._SPECS[role][3]
                    frozen._same(
                        files[name]["bytes"], size, "paired tensor extent " + name
                    )
                    raw = read(root / name, size, files[name]["sha256"])
                    if directory == "observed":
                        observed[role] = raw
                    elif raw != observed[role]:
                        raise ValueError("observed/unhooked tensor differs: " + name)
            captures.append(observed)
        frozen._same(
            extra.compare_capture_pair(*captures, replay),
            receipt["pair"],
            "complete paired tensor metadata/hashes",
        )
        reference = _freeze_reference(
            source,
            {role: captures[0][role] for role in _EXTRA_ROLES},
            worker_profile_json=profile,
        )
        reference = replace(
            reference,
            authentication="sha_bound_original_and_paired_extra_bytes",
            extra_receipt_sha256=extra_receipt_sha256,
        )
        try:
            yield reference
        finally:
            for reader, path, maximum, digest in retained:
                frozen._read(reader, path, maximum, digest)


def compare_p0_file(actual_path, reference: Reference, *, actual_sha256) -> Comparison:
    """Read one SHA-bound native raw file; opened-FD regular-file check is shared."""
    path = frozen._path(actual_path)
    reader = frozen.BufferedPreadReader(path)
    try:
        if reader.identity.size > 16 * 1024**2:
            raise ValueError("native p0 diagnostic file exceeds bounded admission")
        digest = _digest(actual_sha256)
        # The shared frozen reader intentionally rejects empty reference files;
        # an empty actual file is instead a precise missing-first-byte mismatch.
        if reader.identity.size:
            raw = frozen._read(reader, path, 16 * 1024**2, digest)
            frozen._read(reader, path, 16 * 1024**2, digest)
        else:
            raw = b""
            reader.verify_unchanged()
            if (
                type(reader.identity).from_stat(path.stat()) != reader.identity
                or frozen._sha(raw) != digest
            ):
                raise ValueError("empty actual path/hash identity changed")
            frozen._path(path)
        return compare_p0(raw, reference)
    finally:
        reader.close()
