"""Expected-only prefix0..3 comparison for the supplied positions 0..64.

No native inputs, model execution, tolerance or C4 qualification is introduced.
Publish a comparison only AFTER the expected-reader context exits successfully.
The literal byte seam authenticates no producer, even when all bytes agree.
"""

from __future__ import annotations

import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import prefix_extra_capture as extra
import prefix_reference as original
from layer0_runtime import prefix3_compare as p0

frozen = original.frozen
ROLES = p0.ROLES
FRAME_BYTES = p0.FRAME_BYTES
POSITIONS = 65
SEQUENCE_BYTES = POSITIONS * FRAME_BYTES


@dataclass(frozen=True)
class Frame:
    position: int
    token: int
    parts: tuple[p0.Part, ...]


@dataclass(frozen=True)
class Reference:
    frames: tuple[Frame, ...]
    p0_reference: p0.Reference
    worker_profile_json: bytes
    authentication: str = "private_byte_contract_only"
    nonzero_receipt_sha256: str | None = None
    nonzero_producer_sha256: str | None = None


class ComparisonMismatch(p0.ComparisonMismatch):
    """First mismatch in position/packing order, not CUDA execution order."""

    def __init__(self, difference: p0.Difference):
        self.first_divergence = difference
        ValueError.__init__(
            self,
            f"position={difference.position} layer={difference.layer} "
            f"role={difference.role} byte_offset={difference.byte_offset} "
            f"wire_offset={difference.wire_offset} "
            f"expected={difference.expected} actual={difference.actual}",
        )


def _source_parts(position):
    if (
        type(position) is not original.PositionExpected
        or type(position.position) is not int
        or not 0 <= position.position < POSITIONS
        or type(position.token) is not int
        or position.token != 42 + position.position
        or type(position.layers) is not tuple
        or len(position.layers) != 4
    ):
        raise ValueError("original position/token/layers differ")
    tensors = []
    for layer_id, layer in enumerate(position.layers):
        if (
            type(layer) is not original.LayerExpected
            or type(layer.layer_id) is not int
            or layer.layer_id != layer_id
            or type(layer.indexer_source_layer) is not int
            or layer.indexer_source_layer != min(layer_id, 2)
            or type(layer.expected_inputs) is not tuple
            or type(layer.expected_states) is not tuple
        ):
            raise ValueError("original layer metadata differs")
        tensors.extend((*layer.expected_inputs, *layer.expected_states))
    if len(tensors) != 27:
        raise ValueError("exact original 27-role set required")
    parts, offset = [], 0
    for role, tensor in zip(ROLES[:27], tensors):
        key = f"position.{position.position}.layer.{role.layer}.{role.role}"
        shape = (2048,) if role.role == "topk" else role.shape
        if (
            type(tensor) is not original.Tensor
            or (tensor.role, tensor.dtype, tensor.shape, tensor.source_tensor)
            != (role.role, role.dtype, shape, key)
            or type(tensor.source_file_offset) is not int
            or not 0 < tensor.source_file_offset <= frozen.RAW_BYTES - role.size
        ):
            raise ValueError("original tensor metadata differs: " + key)
        parts.append(
            p0.Part(
                role, offset, tensor.raw, tensor.sha256, key, tensor.source_file_offset
            )
        )
        offset += role.size
    return tuple(parts)


def _freeze_sequence_reference(source, first, supplements, *, worker_profile_json):
    """Approved PRIVATE byte seam: caller literals do not prove CUDA execution.

    ``supplements`` is the exact immutable (position, fifteen-role tuple) wire
    returned by the nonzero reader. Its seven new values are expected-only.
    """
    if (
        type(source) is not original.PrefixExpected
        or type(source.positions) is not tuple
        or len(source.positions) != POSITIONS
        or source.source_receipt_sha256 != frozen.RECEIPT_SHA256
        or source.source_archive_sha256 != frozen.RAW_SHA256
        or type(supplements) is not tuple
        or len(supplements) != POSITIONS - 1
    ):
        raise ValueError("complete original and nonzero position sets required")
    if (
        type(source.worker_profile_json) is not bytes
        or frozen._sha(source.worker_profile_json) != original._PROFILE_SHA256
    ):
        raise ValueError("original frozen arithmetic profile differs")
    p0._validate_reference(first)
    if worker_profile_json != first.worker_profile_json:
        raise ValueError("nonzero arithmetic profile differs from p0")
    frames = []
    for position, source_position in enumerate(source.positions):
        if source_position.position != position:
            raise ValueError("original positions must be exactly 0..64 in order")
        parts = list(_source_parts(source_position))
        if position == 0:
            if tuple(parts) != first.parts[:27]:
                raise ValueError("p0 does not belong to this original reference")
            frames.append(Frame(0, 42, first.parts))
            continue
        item = supplements[position - 1]
        if (
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not int
            or item[0] != position
            or type(item[1]) is not tuple
            or len(item[1]) != len(extra._SPECS)
            or any(type(row) is not tuple or len(row) != 2 for row in item[1])
            or tuple(row[0] for row in item[1]) != tuple(extra._SPECS)
        ):
            raise ValueError("nonzero supplement positions/complete roles differ")
        values = dict(item[1])
        for name, (dtype, shape, strides, size) in extra._SPECS.items():
            value = values[name]
            if type(value) is not bytes or len(value) != size:
                raise ValueError("immutable supplement extent differs: " + name)
            p0._finite(p0.Role(3, name, dtype, shape, strides, size), value)
        source_states = {
            part.descriptor.role: part.raw
            for part in parts
            if part.descriptor.layer == 3
        }
        for role, original_role in extra._OLD_ROLES.items():
            if values[role] != source_states[original_role]:
                raise ValueError("nonzero supplement original state differs: " + role)
        if values["combined_output"] != values["layer_hidden"]:
            raise ValueError("nonzero combined output differs from original hidden")
        prior = frames[-1].parts[
            23
        ]  # Original previous layer3 residual, NOT actual output.
        offset = ROLES[27].size + sum(role.size for role in ROLES[:27])
        parts.append(
            p0.Part(
                ROLES[27],
                offset - ROLES[27].size,
                prior.raw,
                prior.sha256,
                prior.source_tensor,
                prior.source_file_offset,
            )
        )
        for role, name in zip(ROLES[28:], p0._EXTRA_ROLES):
            value = values[name]
            parts.append(
                p0.Part(
                    role,
                    offset,
                    value,
                    frozen._sha(value),
                    f"position.{position}.extra.{name}",
                    None,
                )
            )
            offset += role.size
        frames.append(Frame(position, 42 + position, tuple(parts)))
    reference = Reference(tuple(frames), first, worker_profile_json)
    _validate_reference(reference)
    return reference


def _validate_reference(reference):
    if (
        type(reference) is not Reference
        or type(reference.frames) is not tuple
        or len(reference.frames) != POSITIONS
    ):
        raise ValueError("immutable complete sequence reference required")
    p0._validate_reference(reference.p0_reference)
    if (
        type(reference.worker_profile_json) is not bytes
        or reference.worker_profile_json != reference.p0_reference.worker_profile_json
    ):
        raise ValueError("frozen arithmetic profile differs")
    if reference.authentication == "private_byte_contract_only":
        if (
            reference.nonzero_receipt_sha256 is not None
            or reference.nonzero_producer_sha256 is not None
        ):
            raise ValueError(
                "private sequence cannot claim an authenticated supplement"
            )
    elif (
        reference.authentication == "sha_bound_original_and_paired_sequence_extra_bytes"
    ):
        p0._digest(reference.nonzero_receipt_sha256)
        p0._digest(reference.nonzero_producer_sha256)
        if (
            reference.p0_reference.authentication
            != "sha_bound_original_and_paired_extra_bytes"
        ):
            raise ValueError("authenticated sequence requires authenticated p0")
    else:
        raise ValueError("unknown sequence reference authentication")
    for position, frame in enumerate(reference.frames):
        if (
            type(frame) is not Frame
            or type(frame.position) is not int
            or type(frame.token) is not int
            or (frame.position, frame.token) != (position, position + 42)
            or type(frame.parts) is not tuple
            or len(frame.parts) != len(ROLES)
        ):
            raise ValueError("sequence frame position/token/roles differ")
        if position == 0:
            if frame.parts != reference.p0_reference.parts:
                raise ValueError("sequence p0 frame differs from frozen p0 reference")
            continue
        offset = 0
        for index, (role, part) in enumerate(zip(ROLES, frame.parts)):
            if (
                type(part) is not p0.Part
                or part.descriptor != role
                or type(part.wire_offset) is not int
                or part.wire_offset != offset
            ):
                raise ValueError(
                    "sequence descriptor/wire offset differs: " + role.role
                )
            if (
                type(part.raw) is not bytes
                or len(part.raw) != role.size
                or frozen._sha(part.raw) != part.sha256
            ):
                raise ValueError("sequence immutable extent/hash differs: " + role.role)
            p0._finite(role, part.raw)
            if index < 27:
                if (
                    part.source_tensor
                    != f"position.{position}.layer.{role.layer}.{role.role}"
                    or type(part.source_file_offset) is not int
                    or not 0 < part.source_file_offset <= frozen.RAW_BYTES - role.size
                ):
                    raise ValueError("original sequence source metadata differs")
            elif index == 27:
                prior = reference.frames[position - 1].parts[23]
                if (
                    part.raw,
                    part.sha256,
                    part.source_tensor,
                    part.source_file_offset,
                ) != (
                    prior.raw,
                    prior.sha256,
                    prior.source_tensor,
                    prior.source_file_offset,
                ):
                    raise ValueError(
                        "diagnostic is not original previous layer3 residual"
                    )
            elif (
                part.source_tensor
                != f"position.{position}.extra.{p0._EXTRA_ROLES[index - 28]}"
                or part.source_file_offset is not None
            ):
                raise ValueError("supplement source metadata differs")
            if role.role == "topk":
                ids = struct.unpack("<2048i", part.raw)
                if sorted(ids[: position + 1]) != list(range(position + 1)) or any(
                    value != -1 for value in ids[position + 1 :]
                ):
                    raise ValueError("expected causal TopK row differs")
            if role.role == "route_ids":
                ids = struct.unpack("<8i", part.raw)
                if len(set(ids)) != 8 or any(not 0 <= value < 256 for value in ids):
                    raise ValueError("expected routed Expert IDs differ")
            offset += role.size


def compare_sequence(actual: bytes, reference: Reference) -> p0.Comparison:
    """Exact 65-frame wire or a precise first difference, including truncation."""
    _validate_reference(reference)
    if type(actual) is not bytes:
        raise ValueError("actual sequence must be immutable bytes")
    try:
        first = p0.compare_p0(actual[:FRAME_BYTES], reference.p0_reference).receipt()
    except p0.ComparisonMismatch as error:
        raise ComparisonMismatch(error.first_divergence) from error
    frames = [
        {
            name: first[name]
            for name in ("position", "supplied_token_id", "bytes", "sha256", "roles")
        }
    ]
    for frame in reference.frames[1:]:
        base = frame.position * FRAME_BYTES
        rows = []
        for part in frame.parts:
            offset = base + part.wire_offset
            value = actual[offset : offset + len(part.raw)]
            if value != part.raw:
                index = next(
                    (i for i, (a, b) in enumerate(zip(part.raw, value)) if a != b),
                    len(value),
                )
                raise ComparisonMismatch(
                    p0.Difference(
                        frame.position,
                        part.descriptor.layer,
                        part.descriptor.role,
                        index,
                        offset + index,
                        part.raw[index],
                        value[index] if index < len(value) else None,
                    )
                )
            rows.append(
                {
                    **part.receipt(),
                    "wire_offset": offset,
                    "byte_exact": True,
                    "actual_sha256": frozen._sha(value),
                }
            )
        frames.append(
            {
                "position": frame.position,
                "supplied_token_id": frame.token,
                "bytes": FRAME_BYTES,
                "sha256": frozen._sha(actual[base : base + FRAME_BYTES]),
                "roles": rows,
            }
        )
    if len(actual) > SEQUENCE_BYTES:
        raise ComparisonMismatch(
            p0.Difference(
                65, -1, "<trailing>", 0, SEQUENCE_BYTES, None, actual[SEQUENCE_BYTES]
            )
        )
    return p0.Comparison(
        frozen.aot.canonical_json(
            {
                "positions": list(range(POSITIONS)),
                "byte_exact": True,
                "bytes": len(actual),
                "sha256": frozen._sha(actual),
                "frames": frames,
                "first_divergence": None,
                "difference_order": "position/output packing, not CUDA operation order",
                "reference_authentication": reference.authentication,
                "p0_extra_receipt_sha256": reference.p0_reference.extra_receipt_sha256,
                "nonzero_extra_receipt_sha256": reference.nonzero_receipt_sha256,
                "nonzero_producer_sha256": reference.nonzero_producer_sha256,
                "original_receipt_sha256": frozen.RECEIPT_SHA256,
                "original_archive_sha256": frozen.RAW_SHA256,
                "worker_profile_sha256": frozen._sha(reference.worker_profile_json),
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


def compare_sequence_file(actual_path, reference: Reference, *, actual_sha256):
    """Retain an actual regular FD; a partial output still gets a first byte."""
    path = frozen._path(actual_path)
    reader = frozen.BufferedPreadReader(path)
    try:
        maximum = 128 * 1024**2
        if reader.identity.size > maximum:
            raise ValueError("native sequence file exceeds bounded admission")
        digest = p0._digest(actual_sha256)

        def read():
            if reader.identity.size:
                return frozen._read(reader, path, maximum, digest)
            reader.verify_unchanged()
            if (
                type(reader.identity).from_stat(path.stat()) != reader.identity
                or frozen._sha(b"") != digest
            ):
                raise ValueError("empty actual path/hash identity changed")
            frozen._path(path)
            return b""

        raw = read()
        try:
            return compare_sequence(raw, reference)
        finally:
            read()
    finally:
        reader.close()


@contextmanager
def prefix3_sequence_reference(
    original_dir,
    p0_extra_dir,
    nonzero_extra_dir,
    *,
    p0_receipt_sha256,
    nonzero_receipt_sha256,
    nonzero_producer_sha256,
):
    """Join the retained original, historical p0 and new nonzero readers.

    All three readers reverify their FDs on exit, including caller failure.
    The independently reviewed producer pin is REQUIRED from the caller; a
    self-consistent producer digest inside a receipt is insufficient.
    This byte admission does not verify GPU execution/compilation evidence.
    """
    import prefix_sequence_extra_capture as nonzero

    for digest in (p0_receipt_sha256, nonzero_receipt_sha256, nonzero_producer_sha256):
        p0._digest(digest)
    with ExitStack() as stack:
        source = stack.enter_context(original.prefix_reference(original_dir))
        first = stack.enter_context(
            p0.prefix3_reference(
                original_dir,
                p0_extra_dir,
                extra_receipt_sha256=p0_receipt_sha256,
            )
        )
        supplement = stack.enter_context(
            nonzero.nonzero_reference(
                original_dir,
                nonzero_extra_dir,
                receipt_sha256=nonzero_receipt_sha256,
            )
        )
        if (
            type(supplement) is not nonzero.NonzeroSupplement
            or type(supplement.positions) is not tuple
            or any(
                type(position) is not nonzero.PositionSupplement
                for position in supplement.positions
            )
            or supplement.receipt_sha256 != nonzero_receipt_sha256
            or supplement.producer_sha256 != nonzero_producer_sha256
        ):
            raise ValueError("nonzero supplement/reviewed producer identity differs")
        result = _freeze_sequence_reference(
            source,
            first,
            tuple((p.position, p.roles) for p in supplement.positions),
            worker_profile_json=supplement.worker_profile_json,
        )
        result = replace(
            result,
            authentication="sha_bound_original_and_paired_sequence_extra_bytes",
            nonzero_receipt_sha256=nonzero_receipt_sha256,
            nonzero_producer_sha256=nonzero_producer_sha256,
        )
        _validate_reference(result)
        yield result
