"""D4 (H8): the drafter's FP8 head quarter, derived from the checkpoint's BF16 rows.

The M12 drafter head reads its own BF16 vocab quarter ``head.weight`` rows ``[32,320 r, +32,320)``
(331 MB per rank per draft step). H8 stores the same rows as **E4M3 values with one UE8M0 scale
per 32 x 32 block** (the checkpoint's own FP8 convention, and the layout the decode's FP8 gemvx
twins read: ``mirage_v41_lm_head_fp8_rows``), 166 MB + 0.16 MB per rank. Drafts are not bit-gated
(the verify keeps only drafts equal to the target's tokens); the acceptance cost was measured with
``official_reference/draft_numerics.py`` (``fp8:32x32:ue8m0``) before this derivation was used.

The quantizer is deterministic and equals ``draft_numerics.fake_quantize(w, fp8:32x32:ue8m0)``
bit for bit (``tests/test_deepseek_v41_dspark_head_fp8.py``):

* per block ``amax`` (FP32 of the BF16 values), ``s = amax / 448`` in FP32 (at least 2^-126),
  rounded **up** to a power of two ``2^e`` (so no value saturates); the scale byte is ``e + 127``;
* each value ``v = x / 2^e`` (exact) is rounded to E4M3 round-to-nearest-even (sub-normals
  included, ``|v| <= 448`` by construction), stored as its OCP E4M3FN byte.

Layout: values ``uint8 [rows][cols]`` row-major (the BF16 rows' order), scales
``uint8 [rows / 32][cols / 32]``. Needs numpy (the ``build`` extra).
"""
from __future__ import annotations

from ..errors import MirageError

BLOCK = 32
E4M3_MAX = 448.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MirageError("DeepSeek-V4.1 dspark FP8 head: " + message)


def _np():
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover - the build extra
        raise MirageError("DeepSeek-V4.1 dspark FP8 head: numpy is required (pip install mirage[build])") \
            from error
    return np


def _bf16_to_f32(np, raw, rows: int, cols: int):
    _require(len(raw) == rows * cols * 2, "BF16 payload size differs")
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32).reshape(rows, cols)


def _pow2_at_least(np, s):
    """The smallest power of two >= s (s > 0, FP32), as its exponent."""
    mantissa, exponent = np.frexp(s)              # s = mantissa * 2^exponent, mantissa in [0.5, 1)
    return np.where(mantissa == 0.5, exponent - 1, exponent).astype(np.int32)


def encode_e4m3(np, v):
    """E4M3FN bytes of FP32/FP64 values with |v| <= 448, round-to-nearest-even."""
    a = np.abs(v.astype(np.float64))
    _require(bool(np.all(a <= E4M3_MAX)), "value outside the E4M3 range")
    sign = (np.signbit(v)).astype(np.uint8) << np.uint8(7)
    # Sub-normals: multiples of 2^-9 below 2^-6.
    sub = a < 2.0 ** -6
    q_sub = np.rint(a / 2.0 ** -9)               # 0..8 (8 = the smallest normal, code 0x08)
    # Normals: a = (1 + m/8) * 2^e, e in [-6, 8].
    mant, exp = np.frexp(np.where(sub, 1.0, a))  # a = mant * 2^exp, mant in [0.5, 1)
    e = exp - 1
    m = np.rint((mant * 2.0 - 1.0) * 8.0)        # 0..8; ties to even
    carry = m == 8
    e = np.where(carry, e + 1, e)
    m = np.where(carry, 0, m)
    normal = ((e + 7).astype(np.int64) << 3) | m.astype(np.int64)
    code = np.where(sub, q_sub.astype(np.int64), normal)
    _require(bool(np.all((code >= 0) & (code <= 0x7E))), "E4M3 encoding out of range")
    return code.astype(np.uint8) | sign


def decode_e4m3(np, codes):
    """FP32 values of E4M3FN bytes (no NaN codes expected)."""
    c = codes.astype(np.int64)
    sign = np.where(c & 0x80, -1.0, 1.0)
    e = (c >> 3) & 0xF
    m = c & 0x7
    value = np.where(e == 0, m * 2.0 ** -9, (1.0 + m / 8.0) * np.exp2(e - 7.0))
    return (sign * value).astype(np.float32)


def quantize_head_rows(raw: bytes, rows: int, cols: int, chunk_rows: int = 1024) -> tuple[bytes, bytes]:
    """BF16 rows ``[rows][cols]`` -> (E4M3 values [rows][cols], UE8M0 scales [rows/32][cols/32]),
    ``chunk_rows`` rows at a time (a multiple of 32: blocks never straddle chunks)."""
    _require(rows > 0 and cols > 0 and rows % BLOCK == 0 and cols % BLOCK == 0, "shape differs")
    _require(chunk_rows > 0 and chunk_rows % BLOCK == 0, "chunk differs")
    _require(len(raw) == rows * cols * 2, "BF16 payload size differs")
    values, scales = [], []
    row_bytes = cols * 2
    for start in range(0, rows, chunk_rows):
        count = min(chunk_rows, rows - start)
        v, s = _quantize_chunk(raw[start * row_bytes:(start + count) * row_bytes], count, cols)
        values.append(v)
        scales.append(s)
    return b"".join(values), b"".join(scales)


def _quantize_chunk(raw: bytes, rows: int, cols: int) -> tuple[bytes, bytes]:
    np = _np()
    x = _bf16_to_f32(np, raw, rows, cols)
    _require(bool(np.all(np.isfinite(x))), "non-finite head weight")
    blocks = x.reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    amax = np.abs(blocks).max(axis=(1, 3)).astype(np.float32)
    s = np.maximum(amax / np.float32(E4M3_MAX), np.float32(2.0 ** -126)).astype(np.float32)
    e = _pow2_at_least(np, s)
    _require(bool(np.all((e >= -126) & (e <= 127))), "scale exponent out of range")
    scale = np.ldexp(np.float32(1.0), e).astype(np.float32)
    v = (blocks / scale[:, None, :, None]).astype(np.float32)   # exact: power-of-two divisor
    codes = encode_e4m3(np, v.reshape(rows, cols))
    # The kernel widens each element as BF16_RN(float(E4M3) * scale) (the FP8 gemvx twins'
    # fold): every dequantized value must be exact in BF16 for it to read these values.
    w = (decode_e4m3(np, codes).reshape(blocks.shape) * scale[:, None, :, None]).astype(np.float32)
    _require(bool(np.all((w.view(np.uint32) & np.uint32(0xFFFF)) == 0)),
             "a dequantized value is not exact in BF16 (scale below the BF16 range)")
    return codes.tobytes(), (e + 127).astype(np.uint8).tobytes()


def dequantize_head_rows(values: bytes, scales: bytes, rows: int, cols: int):
    """The FP32 weights a kernel reading (values, scales) uses (tests, audits)."""
    np = _np()
    _require(len(values) == rows * cols and len(scales) == (rows // BLOCK) * (cols // BLOCK),
             "FP8 head payload sizes differ")
    w = decode_e4m3(np, np.frombuffer(values, dtype=np.uint8)).reshape(rows, cols)
    e = np.frombuffer(scales, dtype=np.uint8).astype(np.int32).reshape(rows // BLOCK, cols // BLOCK) - 127
    scale = np.ldexp(np.float32(1.0), e).astype(np.float32)
    return (w.reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK) * scale[:, None, :, None]) \
        .reshape(rows, cols).astype(np.float32)
