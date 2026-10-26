"""CPU checks of the D4 drafter numerics emulation (draft_numerics.py) and the paired metrics.

Run: PYTHONPATH=<torch deps> python3 -m pytest -q <this file>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
torch = pytest.importorskip("torch")

import draft_numerics as dn  # noqa: E402
import dspark_reference as dr  # noqa: E402


def weight(rows=64, cols=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=g) * torch.linspace(0.01, 3.0, cols)


def test_parse_specs():
    for spec in ("bf16", "fp8:1x128:ue8m0", "fp8:128x128:fp32", "fp8:32x32:ue8m0", "mxfp4", "nvfp4"):
        assert dn.parse(spec).spec() == spec
    for bad in ("fp8", "fp8:1x0:fp32", "fp8:1x128:e5m2", "int4", "fp8:axb:fp32"):
        with pytest.raises(ValueError):
            dn.parse(bad)


def test_bytes():
    rows, cols = 32320, 5120  # one rank's head quarter
    assert dn.parse("bf16").bytes_for(rows, cols) == 330_956_800
    assert dn.parse("fp8:1x128:ue8m0").bytes_for(rows, cols) == rows * cols + rows * 40
    assert dn.parse("nvfp4").bytes_for(rows, cols) == rows * cols // 2 + rows * 320 + 4


def test_e2m1_round_to_nearest_even():
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.75, 0.3, 2.9, 0.0])
    want = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -1.0, 0.5, 3.0, 0.0])
    assert torch.equal(dn._round_e2m1(x), want)


def test_pow2_at_least_is_exact():
    x = torch.tensor([1.0, 0.5, 3.0, 4.0, 1e-30, 1000.0])
    assert torch.equal(dn._pow2_at_least(x), torch.tensor([1.0, 0.5, 4.0, 4.0, 2.0 ** -99, 1024.0]))


@pytest.mark.parametrize("spec", ["fp8:1x128:ue8m0", "fp8:1x128:fp32", "fp8:128x128:fp32", "fp8:32x32:ue8m0"])
def test_fp8_error_bound_and_idempotence(spec):
    w = weight()
    n = dn.parse(spec)
    q = dn.fake_quantize(w, n)
    assert q.shape == w.shape and torch.isfinite(q).all()
    # E4M3: 3 mantissa bits, so a normal value moves by at most 2^-4 of itself; values in the
    # subnormal range by at most half the smallest step (scale * 2^-10).
    b, _ = dn._blocks(w, n.block)
    scale = (b.abs().amax(dim=(1, 3), keepdim=True) / dn.E4M3_MAX)
    if n.scale == "ue8m0":
        scale = dn._pow2_at_least(scale)
    tolerance = dn._unblock(scale.expand_as(b), w.shape) * 2.0 ** -10
    assert ((q - w).abs() <= w.abs() * 2.0 ** -4 + tolerance).all()
    if n.scale == "ue8m0":  # power-of-two scales: quantized values are fixed points
        assert torch.equal(dn.fake_quantize(q, n), q)
    assert dn.parse("fp8:1x128:ue8m0").bytes_for(64, 256) < dn.parse("bf16").bytes_for(64, 256)


@pytest.mark.parametrize("spec", ["mxfp4", "nvfp4"])
def test_fp4_values_on_grid(spec):
    w = weight()
    q = dn.fake_quantize(w, dn.parse(spec))
    assert torch.isfinite(q).all()
    rel = ((q - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
    assert 0.0 < rel < 0.25
    assert torch.equal(dn.fake_quantize(w, dn.parse(spec)), q)  # deterministic


def test_apply_bf16_exactness_and_shards():
    w = weight(rows=256).to(torch.bfloat16)
    p = torch.nn.Parameter(w.clone(), requires_grad=False)
    report = dn.apply(p, dn.parse("fp8:1x128:ue8m0"))
    assert p.dtype == torch.bfloat16 and report["rel_rms_error"] < 0.05
    with pytest.raises(ValueError):  # FP32 scales give values BF16 cannot hold
        dn.apply(torch.nn.Parameter(w.clone(), requires_grad=False), dn.parse("fp8:128x128:fp32"))
    # Shards: a huge row in shard 0 must not coarsen the 128-row blocks of shard 1.
    big = weight(rows=256).clone()
    big[0] *= 1e4
    sharded = torch.nn.Parameter(big.clone(), requires_grad=False)
    dn.apply(sharded, dn.parse("fp8:128x128:fp32"), row_shards=4)
    assert torch.equal(sharded[64:128], dn.fake_quantize(big[64:128], dn.parse("fp8:128x128:fp32")))
    with pytest.raises(ValueError):
        dn.apply(torch.nn.Parameter(torch.zeros(6, 4)), dn.parse("mxfp4"), row_shards=4)
    # An FP32 parameter (the reference's widened head): the report measures the real error.
    head = torch.nn.Parameter(weight(rows=256), requires_grad=False)
    before = head.detach().clone()
    report = dn.apply(head, dn.parse("nvfp4"))
    assert report["rel_rms_error"] > 0 and not torch.equal(head, before)
    assert report["max_abs_error"] == (head - before).abs().max().item()


def test_paired_stats():
    r = dn.paired([1, 2, 3, 0], [1, 1, 3, 0])
    assert r["anchors"] == 4 and r["differing"] == 1 and r["mean_delta"] == -0.25
    assert r["se_delta"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        dn.paired([1], [1, 2])


def test_paired_summary():
    tokens = list(range(100))
    anchors = torch.tensor([10, 20])
    good = torch.tensor([[12, 13, 14, 15, 16], [22, 23, 0, 0, 0]])
    worse = torch.tensor([[12, 13, 0, 0, 0], [22, 23, 0, 0, 0]])
    conf = torch.full((2, 5), 10.0)  # sigmoid ~ 1: the cap allows all five
    a = {"anchors": anchors, "drafts": good, "confidence": conf}
    b = {"anchors": anchors, "drafts": worse, "confidence": conf}
    s = dr.paired_summary(a, b, tokens)
    assert s["tokens_per_verify_k5"] == [1 + 7 / 2, 1 + 4 / 2]
    assert s["k5"]["differing"] == 1 and s["k5"]["mean_delta"] == -1.5
    assert s["row_agreement"] == [1.0, 1.0, 0.5, 0.5, 0.5]
    with pytest.raises(ValueError):
        dr.paired_summary(a, {**b, "anchors": torch.tensor([10, 21])}, tokens)


def test_break_even():
    tokens = list(range(100))
    anchors = torch.tensor([10, 20])
    drafts = torch.tensor([[12, 13, 14, 15, 16], [22, 23, 0, 0, 0]])
    conf = torch.full((2, 5), 10.0)
    a = {"anchors": anchors, "drafts": drafts, "confidence": conf}
    t_ms = [35.2, 39.2, 43.1, 49.3, 52.3, 55.7]
    # Identical drafts and a saving: the candidate pays everywhere.
    r = dr.break_even(a, a, tokens, t_ms, 5.2, 0.8, [("replays", 3.7, 60.9)])
    base, cand = r["trace"]["tokens_per_ms"]
    assert base == pytest.approx((6 + 3) / (2 * (55.7 + 5.2)))
    assert cand == pytest.approx((6 + 3) / (2 * (55.7 + 5.2 - 0.8)))
    assert r["replays"]["pays"] and r["replays"]["allowed_loss"] == pytest.approx(3.7 * 0.8 / 60.9)
    # Losing 1.5 tokens per verify on average is far beyond any 0.8 ms saving.
    worse = {**a, "drafts": torch.tensor([[12, 13, 0, 0, 0], [22, 23, 0, 0, 0]])}
    r = dr.break_even(a, worse, tokens, t_ms, 5.2, 0.8, [("harness", 2.55, 54.5)])
    assert not r["trace"]["pays"] and not r["harness"]["pays"]
    assert r["paired_loss_tokens_per_verify"] == pytest.approx(1.5)
