"""Offline FP8-to-DeepGEMM operand compilation (128x128 block-scaled checkpoints).

Block-FP8 checkpoints store E4M3 weights with arbitrary FP32 128x128
inverse scales.  The GB10 kernel contract instead consumes E4M3 weights
requantized with power-of-two UE8M0 scales and an MN-major scale image with four
scale bytes packed into each little-endian int32.  This module performs that
load-time transformation during Build; the online Runtime only reads the final
bytes.

NumPy is imported lazily so model inspection and package verification remain
dependency-free.  The Build extra is required only when an Adapter compiles an
FP8 package.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import MirageError

_FP8_MAX = 448.0
_MIN_ABSMAX = 1.0e-4
_SCALES_PER_INT32 = 4


@dataclass(frozen=True)
class DeepGemmFp8Operand:
    """One final weight operand and its physically stored scale operand."""

    weight: bytes
    weight_shape: tuple[int, int]
    scale: bytes
    scale_shape: tuple[int, int]
    scale_strides: tuple[int, int]
    scale_grid_exponents: bytes
    scale_grid_shape: tuple[int, int]


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised without Build extra
        raise MirageError(
            "FP8 Build requires NumPy; install mirage-runtime[build]"
        ) from exc
    return np


def _positive_pair(value: tuple[int, int], label: str) -> tuple[int, int]:
    if len(value) != 2 or any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0
        for item in value
    ):
        raise MirageError(f"{label} must contain two positive integers")
    return value


def _decode_table(np):
    raw = np.arange(127, dtype=np.uint8)
    exponent = ((raw >> 3) & 15).astype(np.int32)
    mantissa = (raw & 7).astype(np.float32)
    subnormal = mantissa * np.float32(2.0**-9)
    normal = (np.float32(1.0) + mantissa / np.float32(8.0)) * np.exp2(
        exponent - 7
    ).astype(np.float32)
    return np.where(exponent == 0, subnormal, normal).astype(np.float32)


def _encode_e4m3fn(values, table, np):
    magnitude = np.abs(values)
    if not bool(np.isfinite(magnitude).all()) or bool((magnitude > _FP8_MAX).any()):
        raise MirageError("FP8 requantization produced a non-finite/out-of-range value")
    upper = np.searchsorted(table, magnitude, side="left")
    upper = np.clip(upper, 0, len(table) - 1)
    lower = np.maximum(upper - 1, 0)
    lower_distance = np.abs(magnitude - table[lower])
    upper_distance = np.abs(table[upper] - magnitude)
    # torch.float8_e4m3fn conversion is round-to-nearest, ties-to-even.  Raw
    # code bit zero is the significand LSB for adjacent finite values.
    choose_upper = (upper_distance < lower_distance) | (
        (upper_distance == lower_distance) & ((upper & 1) == 0)
    )
    encoded = np.where(choose_upper, upper, lower).astype(np.uint8)
    return encoded | (np.signbit(values).astype(np.uint8) << 7)


def _ceil_ue8m0_exponents(scale_raw, np):
    bits = scale_raw.astype(np.float32, copy=False).view(np.uint32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)
    return np.clip(exponent, 1, 254).astype(np.uint8)


def _pack_scale_grid(
    exponent_grid,
    *,
    output_features: int,
    block_n: int,
    np,
) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    expanded = np.repeat(exponent_grid, block_n, axis=0)[:output_features]
    scale_columns = int(expanded.shape[1])
    packed_columns = (scale_columns + _SCALES_PER_INT32 - 1) // _SCALES_PER_INT32
    padded = np.zeros(
        (output_features, packed_columns * _SCALES_PER_INT32), dtype=np.uint8
    )
    padded[:, :scale_columns] = expanded
    groups = padded.reshape(output_features, packed_columns, _SCALES_PER_INT32)
    packed = (
        groups[:, :, 0].astype(np.uint32)
        | (groups[:, :, 1].astype(np.uint32) << 8)
        | (groups[:, :, 2].astype(np.uint32) << 16)
        | (groups[:, :, 3].astype(np.uint32) << 24)
    ).astype("<u4", copy=False)

    # DeepGEMM returns logical [MN, K/4] with element strides [1, MN].  All
    # currently accepted Expert output dimensions are int32-TMA aligned, so no
    # hidden row padding is permitted in this v1 compiler contract.
    if output_features % 4:
        raise MirageError("DeepGEMM Expert scale output is not int32-TMA aligned")
    physical = packed.T.copy(order="C").tobytes(order="C")
    return physical, (output_features, packed_columns), (1, output_features)


def requantize_fp8_block_weight(
    weight: bytes,
    weight_shape: tuple[int, int],
    scale: bytes,
    scale_shape: tuple[int, int],
    *,
    block_shape: tuple[int, int] = (128, 128),
) -> DeepGemmFp8Operand:
    """Compile one source E4M3/F32 block-scaled matrix into GB10 operands.

    The returned scale bytes are in physical DeepGEMM MN-major order.  Their
    logical shape and element strides must be preserved by the selected Kernel
    Plugin rather than interpreted as a row-major int32 matrix.
    """

    np = _numpy()
    output_features, input_features = _positive_pair(weight_shape, "weight shape")
    scale_rows, scale_columns = _positive_pair(scale_shape, "scale shape")
    block_n, block_k = _positive_pair(block_shape, "FP8 block shape")
    if block_shape != (128, 128):
        raise MirageError("DeepGEMM v1 requires 128x128 weight blocks")
    if output_features % block_n or input_features % block_k:
        raise MirageError("FP8 weight shape must divide exactly into 128x128 blocks")
    expected_scale_shape = (output_features // block_n, input_features // block_k)
    if (scale_rows, scale_columns) != expected_scale_shape:
        raise MirageError(
            f"FP8 source scale shape differs: {(scale_rows, scale_columns)} "
            f"!= {expected_scale_shape}"
        )
    if len(weight) != output_features * input_features:
        raise MirageError("FP8 source weight byte count differs from its shape")
    if len(scale) != scale_rows * scale_columns * 4:
        raise MirageError("FP8 source scale byte count differs from its shape")

    raw_weight = np.frombuffer(weight, dtype=np.uint8).reshape(
        output_features, input_features
    )
    raw_scale = np.frombuffer(scale, dtype="<f4").reshape(scale_rows, scale_columns)
    if not bool(np.isfinite(raw_scale).all()) or bool((raw_scale <= 0).any()):
        raise MirageError("FP8 source scales must be finite and positive")
    magnitude_codes = raw_weight & 0x7F
    if bool((magnitude_codes == 0x7F).any()):
        raise MirageError("FP8 source weight contains an E4M3FN NaN code")

    table = _decode_table(np)
    output = np.empty_like(raw_weight)
    exponent_grid = np.empty((scale_rows, scale_columns), dtype=np.uint8)
    for block_row in range(scale_rows):
        row_start = block_row * block_n
        row_stop = row_start + block_n
        source = raw_weight[row_start:row_stop]
        codes = source & 0x7F
        decoded = table[codes]
        decoded = np.where((source & 0x80) != 0, -decoded, decoded).astype(np.float32)
        blocks = decoded.reshape(block_n, scale_columns, block_k)
        old_scale = raw_scale[block_row][None, :, None]
        dequantized = (blocks * old_scale).astype(np.float32)
        absolute_maximum = np.max(
            np.abs(dequantized), axis=(0, 2), keepdims=True
        ).astype(np.float32)
        absolute_maximum = np.maximum(absolute_maximum, np.float32(_MIN_ABSMAX))
        scale_raw = (absolute_maximum / np.float32(_FP8_MAX)).astype(np.float32)
        exponents = _ceil_ue8m0_exponents(scale_raw, np)
        exponent_grid[block_row] = exponents.reshape(scale_columns)
        new_scale = (exponents.astype(np.uint32) << 23).view(np.float32)
        normalized = (dequantized * (np.float32(1.0) / new_scale)).astype(np.float32)
        output[row_start:row_stop] = _encode_e4m3fn(normalized, table, np).reshape(
            block_n, input_features
        )

    scale_payload, final_scale_shape, final_scale_strides = _pack_scale_grid(
        exponent_grid,
        output_features=output_features,
        block_n=block_n,
        np=np,
    )
    return DeepGemmFp8Operand(
        weight=output.tobytes(order="C"),
        weight_shape=(output_features, input_features),
        scale=scale_payload,
        scale_shape=final_scale_shape,
        scale_strides=final_scale_strides,
        scale_grid_exponents=exponent_grid.tobytes(order="C"),
        scale_grid_shape=expected_scale_shape,
    )


def combine_deepgemm_scales(
    operands: tuple[DeepGemmFp8Operand, ...],
) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    """Combine output-axis operands before applying DeepGEMM's MN-major layout."""

    if not operands:
        raise MirageError("DeepGEMM scale combination requires at least one operand")
    np = _numpy()
    input_features = operands[0].weight_shape[1]
    scale_columns = operands[0].scale_grid_shape[1]
    if any(
        item.weight_shape[1] != input_features
        or item.scale_grid_shape[1] != scale_columns
        for item in operands
    ):
        raise MirageError("DeepGEMM combined operands have incompatible input axes")
    grids = [
        np.frombuffer(item.scale_grid_exponents, dtype=np.uint8).reshape(
            item.scale_grid_shape
        )
        for item in operands
    ]
    combined = np.concatenate(grids, axis=0)
    output_features = sum(item.weight_shape[0] for item in operands)
    return _pack_scale_grid(
        combined,
        output_features=output_features,
        block_n=128,
        np=np,
    )


def _float32_to_bf16_words(values: object):
    """Convert a finite NumPy float32 array with BF16 round-to-nearest-even."""

    np = _numpy()
    array = np.asarray(values, dtype=np.float32)
    if not bool(np.isfinite(array).all()):
        raise MirageError("BF16 conversion input is non-finite")
    bits = array.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = bits + bias
    return (rounded >> np.uint32(16)).astype("<u2", copy=False)


def _float32_to_bf16_bytes(values: object) -> bytes:
    return _float32_to_bf16_words(values).tobytes(order="C")
