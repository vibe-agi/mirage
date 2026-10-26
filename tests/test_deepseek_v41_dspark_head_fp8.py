"""D4 (H8): the drafter's FP8 head quantizer (mirage.adapters.deepseek_v41_dspark_head_fp8).

E4M3 encoding is exact on every code and rounds to nearest even; the block scales are powers of
two that never saturate; the derivation is deterministic and, where torch is available, equals
the emulation that measured its acceptance (official_reference/draft_numerics.py,
``fp8:32x32:ue8m0``) bit for bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from mirage.adapters import deepseek_v41_dspark_head_fp8 as h  # noqa: E402
from mirage.errors import MirageError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "runtime/experiments/deepseek_v41/official_reference"


def bf16_bytes(x):
    """Round-to-nearest-even FP32 -> BF16 bytes."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype("<u2").tobytes()


def random_head(rows=64, cols=128, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols)).astype(np.float32) * np.linspace(1e-3, 4.0, cols, dtype=np.float32)
    x[3, 5] = 0.0
    x[:32, :32] = 0.0            # an all-zero block
    x[40, 70] = 3.0e4            # one large value in its block
    return bf16_bytes(x)


def test_every_code_round_trips():
    codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)  # no NaN codes
    values = h.decode_e4m3(np, codes)
    assert values[codes == 0x7E][0] == 448.0 and values[codes == 0x01][0] == 2.0 ** -9
    again = h.encode_e4m3(np, values)
    zero = (codes & 0x7F) == 0
    assert np.array_equal(again[~zero], codes[~zero])


def test_round_to_nearest_even():
    v = np.array([2.0 ** -10, 3 * 2.0 ** -10, 1.0625, 1.1875, 17.0, 19.0, 440.0, -1.0625], dtype=np.float64)
    want = np.array([0.0, 2.0 ** -8, 1.0, 1.25, 16.0, 20.0, 448.0, -1.0], dtype=np.float32)
    assert np.array_equal(h.decode_e4m3(np, h.encode_e4m3(np, v)), want)
    with pytest.raises(MirageError):
        h.encode_e4m3(np, np.array([449.0]))


def test_scales_and_bounds():
    raw = random_head()
    values, scales = h.quantize_head_rows(raw, 64, 128)
    assert len(values) == 64 * 128 and len(scales) == 2 * 4
    x = h._bf16_to_f32(np, raw, 64, 128)
    w = h.dequantize_head_rows(values, scales, 64, 128)
    e = np.frombuffer(scales, dtype=np.uint8).astype(int).reshape(2, 4) - 127
    amax = np.abs(x.reshape(2, 32, 4, 32)).max(axis=(1, 3))
    nonzero = amax > 0
    assert np.all(2.0 ** e[nonzero] >= amax[nonzero] / 448) and np.all(2.0 ** (e[nonzero] - 1) < amax[nonzero] / 448)
    assert e[0, 0] == -126                                   # the all-zero block: 2^-126
    assert np.all(w[:32, :32] == 0)
    err = np.abs(w - x)
    assert np.all(err <= np.abs(x) * 2.0 ** -4 + np.repeat(np.repeat(2.0 ** (e - 10), 32, 0), 32, 1))
    assert h.quantize_head_rows(raw, 64, 128) == (values, scales)   # deterministic
    assert h.quantize_head_rows(raw, 64, 128, chunk_rows=32) == (values, scales)  # chunking is exact
    with pytest.raises(MirageError):
        h.quantize_head_rows(raw, 48, 128 + 128 // 3)


def test_equals_the_emulation():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(REFERENCE))
    import draft_numerics as dn

    raw = random_head(rows=128, cols=256, seed=3)
    values, scales = h.quantize_head_rows(raw, 128, 256)
    w = h.dequantize_head_rows(values, scales, 128, 256)
    x = torch.from_numpy(h._bf16_to_f32(np, raw, 128, 256).copy())
    emulated = dn.fake_quantize(x, dn.parse("fp8:32x32:ue8m0")).numpy()
    assert np.array_equal(w, emulated)
