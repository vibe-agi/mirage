"""Pure bounded byte comparison; authentication belongs to the offline caller.

No source/file IO, native execution, or numerical reconstruction is performed.
First divergence is in packed output order, not CUDA operation execution order.
"""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from layer0_runtime.run_sequence import Reference as SequenceReference


class Part(NamedTuple):
    role: str
    dtype: str
    shape: tuple
    output_offset: int
    size: int
    valid_bytes: int
    digest: str


class Frame(NamedTuple):
    position: int
    token: int
    output_offset: int
    size: int
    digest: str
    states: tuple
    intermediates: tuple


class Reference(NamedTuple):
    expected: bytes
    frames: tuple


EXTRAS = (
    ("normalized_q", "BF16", (1, 2048), 4096),
    ("query", "BF16", (1, 64, 576), 73728),
    ("index_q", "FP8_E4M3", (1, 32, 128), 4096),
    ("adjusted_weights", "FP32", (1, 32), 128),
    ("valid_logits", "FP32", (), 260),
    ("active_mid_out", "BF16", (1, 64, 512), 65536),
    ("mid_lse", "FP32", (1, 64, 32), 8192),
    ("sparse_output", "BF16", (1, 64, 512), 65536),
    ("out_lse", "FP32", (1, 64), 256),
)
STATES = (
    ("input_hidden", "BF16", (1, 6144), 12288),
    ("hidden", "BF16", (1, 6144), 12288),
    ("residual", "BF16", (1, 6144), 12288),
    ("model.layers.0.self_attn.attn", "U8", (2, 64, 656), 83968),
    ("model.layers.0.self_attn.indexer.k_cache", "U8", (2, 64, 132), 16896),
    ("topk", "I32", (2048,), 8192),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _captures(captures: dict[int, dict[str, bytes]]) -> dict[int, dict[str, bytes]]:
    _require(type(captures) is dict and all(type(p) is int for p in captures)
             and set(captures) == {1, 63, 64}, "capture positions must be exactly 1/63/64")
    sizes = {role: size for role, _, _, size in EXTRAS}
    sizes["topk"] = 8192
    detached = {}
    for position in (1, 63, 64):
        values = captures[position]
        _require(type(values) is dict and all(type(role) is str for role in values)
                 and set(values) == set(sizes), "capture role set differs")
        values = dict(values)
        for role, size in sizes.items():
            if role == "valid_logits":
                size = 4 * (position + 1)
            _require(type(values[role]) is bytes and len(values[role]) == size,
                     f"capture {position}/{role} type or byte extent differs")
        detached[position] = values
    return detached


def _validate_sequence(sequence: SequenceReference) -> None:
    # Do not import the executable runner (and its environment/setup) into this
    # pure seam. Validate its immutable NamedTuple value contract structurally.
    _require(isinstance(sequence, tuple) and type(getattr(sequence, "expected", None)) is bytes
             and len(sequence.expected) == 9484800
             and type(getattr(sequence, "frames", None)) is tuple and len(sequence.frames) == 65,
             "frozen sequence reference geometry differs")
    offset = 0
    try:
        for position, frame in enumerate(sequence.frames):
            _require(isinstance(frame, tuple)
                     and type(frame.digest) is str
                     and all(type(value) is int for value in (frame.position, frame.token, frame.output_offset))
                     and (frame.position, frame.token, frame.output_offset) == (position, position + 42, offset)
                     and type(frame.states) is tuple and len(frame.states) == 6,
                     "frozen sequence frame descriptor differs")
            for part, (role, dtype, shape, size) in zip(frame.states, STATES):
                _require(isinstance(part, tuple) and type(part.shape) is tuple
                         and all(type(value) is str for value in (part.role, part.dtype, part.digest))
                         and all(type(value) is int for value in (*part.shape, part.output_offset, part.size))
                         and (part.role, part.dtype, part.shape, part.output_offset, part.size)
                         == (role, dtype, shape, offset, size), "frozen sequence state descriptor differs")
                raw = sequence.expected[offset:offset + size]
                _require(sha256(raw).hexdigest() == part.digest, "frozen sequence state hash differs")
                offset += size
            _require(sha256(sequence.expected[frame.output_offset:offset]).hexdigest() == frame.digest,
                     "frozen sequence frame hash differs")
    except (AttributeError, TypeError) as error:
        raise ValueError("malformed frozen sequence descriptor") from error
    _require(offset == 9484800, "frozen sequence byte closure differs")


def freeze_reference(sequence: SequenceReference, captures: dict[int, dict[str, bytes]]) -> Reference:
    """Detach the authenticated caller's captures into an immutable wire reference."""
    captures = _captures(captures)
    _validate_sequence(sequence)
    frames, chunks, offset = [], [], 0
    for original in sequence.frames:
        start, frame_chunks, states, intermediates = offset, [], [], []
        for state in original.states:
            raw = sequence.expected[state.output_offset:state.output_offset + state.size]
            states.append(Part(state.role, state.dtype, tuple(state.shape), offset, len(raw),
                               len(raw), sha256(raw).hexdigest()))
            frame_chunks.append(raw)
            offset += len(raw)
        if original.position in (1, 63, 64):
            # The captured selector is an overlap check, not another wire role.
            # Its only authoritative copy remains in the six-state prefix.
            if captures[original.position]["topk"] != frame_chunks[-1]:
                raise ValueError("captured topk differs from the frozen sequence state")
            for role, dtype, shape, size in EXTRAS:
                raw = captures[original.position][role]
                valid = len(raw)
                if role == "valid_logits":
                    shape = (1, original.position + 1)
                    raw += bytes(size - valid)
                intermediates.append(Part(role, dtype, shape, offset, size, valid,
                                          sha256(raw).hexdigest()))
                frame_chunks.append(raw)
                offset += size
            for role, dtype in (("selector_length", "U32"), ("sparse_length", "I32")):
                raw = (original.position + 1).to_bytes(4, "little")
                intermediates.append(Part(role, dtype, (1,), offset, 4, 4, sha256(raw).hexdigest()))
                frame_chunks.append(raw)
                offset += 4
        value = b"".join(frame_chunks)
        frames.append(Frame(original.position, original.token, start, len(value),
                            sha256(value).hexdigest(), tuple(states), tuple(intermediates)))
        chunks.append(value)
    expected = b"".join(chunks)
    _require(offset == len(expected) == 10150308, "intermediate reference byte closure differs")
    return Reference(expected, tuple(frames))


def compare_intermediates(actual: bytes, reference: Reference) -> dict:
    """Return a fresh JSON-safe strict byte comparison in packed output order."""
    _require(type(actual) is bytes, "native output must be immutable bytes")
    _require(type(reference) is Reference and type(reference.expected) is bytes
             and len(reference.expected) == 10150308 and type(reference.frames) is tuple
             and len(reference.frames) == 65, "intermediate reference geometry differs")
    positions, first = [], None
    offset = 0
    for position, frame in enumerate(reference.frames):
        selected = position in (1, 63, 64)
        _require(type(frame) is Frame and type(frame.states) is tuple
                 and type(frame.intermediates) is tuple
                 and type(frame.digest) is str
                 and all(type(value) is int for value in (frame.position, frame.token, frame.output_offset, frame.size))
                 and (frame.position, frame.token, frame.output_offset, frame.size)
                 == (position, position + 42, offset, 367756 if selected else 145920),
                 "intermediate reference frame descriptor differs")
        groups = []
        extra_specs = EXTRAS + (("selector_length", "U32", (1,), 4),
                               ("sparse_length", "I32", (1,), 4)) if selected else ()
        for parts, specs in ((frame.states, STATES), (frame.intermediates, extra_specs)):
            _require(len(parts) == len(specs), "intermediate reference role count differs")
            result = []
            for part, (role, dtype, shape, size) in zip(parts, specs):
                valid = size
                if role == "valid_logits":
                    shape, valid = (1, position + 1), 4 * (position + 1)
                _require(type(part) is Part and type(part.shape) is tuple
                         and all(type(value) is str for value in (part.role, part.dtype, part.digest))
                         and all(type(value) is int for value in (*part.shape, part.output_offset,
                                                                part.size, part.valid_bytes))
                         and (part.role, part.dtype, part.shape, part.output_offset, part.size, part.valid_bytes)
                         == (role, dtype, shape, offset, size, valid),
                         "intermediate reference role descriptor differs")
                value = actual[part.output_offset:part.output_offset + part.size]
                wanted = reference.expected[part.output_offset:part.output_offset + part.size]
                _require(sha256(wanted).hexdigest() == part.digest, "intermediate reference role hash differs")
                if first is None and value != wanted:
                    difference = next((i for i, pair in enumerate(zip(value, wanted))
                                       if pair[0] != pair[1]), len(value))
                    absolute = part.output_offset + difference
                    first = {"kind": "value" if difference < len(value) else "missing",
                             "position": frame.position, "role": part.role,
                             "sequence_byte_offset": absolute,
                             "frame_byte_offset": absolute - frame.output_offset,
                             "state_byte_offset": difference,
                             "expected_byte": wanted[difference],
                             "actual_byte": value[difference] if difference < len(value) else None}
                result.append({"role": part.role, "dtype": part.dtype, "shape": list(part.shape),
                               "output_offset": part.output_offset, "bytes": len(value),
                               "expected_bytes": part.size, "valid_bytes": part.valid_bytes,
                               "sha256": sha256(value).hexdigest(), "expected_sha256": part.digest,
                               "byte_exact": value == wanted})
                offset += size
            groups.append(result)
        value = actual[frame.output_offset:frame.output_offset + frame.size]
        wanted = reference.expected[frame.output_offset:frame.output_offset + frame.size]
        _require(offset == frame.output_offset + frame.size
                 and sha256(wanted).hexdigest() == frame.digest, "intermediate reference frame hash differs")
        positions.append({"position": frame.position, "supplied_token_id": frame.token,
                          "output_offset": frame.output_offset, "bytes": len(value),
                          "expected_bytes": frame.size, "sha256": sha256(value).hexdigest(),
                          "expected_sha256": frame.digest, "byte_exact": value == wanted,
                          "states": groups[0], "intermediates": groups[1]})
    if first is None and len(actual) > len(reference.expected):
        first = {"kind": "extra", "position": None, "role": "trailing_output",
                 "sequence_byte_offset": len(reference.expected), "frame_byte_offset": None,
                 "state_byte_offset": None, "expected_byte": None,
                 "actual_byte": actual[len(reference.expected)]}
    return {"bytes": len(actual), "sha256": sha256(actual).hexdigest(),
            "expected_bytes": len(reference.expected),
            "expected_sha256": sha256(reference.expected).hexdigest(),
            "byte_exact": actual == reference.expected, "positions": positions,
            "divergence_order": "packed_output", "first_divergence": first}
