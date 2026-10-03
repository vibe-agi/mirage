"""Row/query invariance probe for the official DeepSeek-V4-Flash-0731 operators.

The official ``start_pos == 0`` prefill runs every operator on M = N rows in one
call; the ``start_pos > 0`` decode path runs it on M = 1.  For each operator
family in ``inference/model.py`` this probe evaluates fixed probe rows inside
batches of different M and reports, per M, how many rows are bit-identical to
the decode (M = 1) result and to the largest-M (prefill) result, plus a
regime id for row 0 so that M ranges sharing one numerical instance group
together.  It also records ``torch.topk`` tie order and compares the official
Compressor/sparse-Attention prefill formulations with their decode twins.

Random data only (no checkpoint).  Run inside the pinned vLLM image on one
GB10; see docs/plans/deepseek-v4-0731-prefill-contract.md for the command.
Groups: torch (cuBLAS/Torch reductions, topk; seconds), tilelang (JIT, a few
minutes on a cold cache), modules (official Compressor/Indexer), providers
(B12X / DeepGEMM serving providers used by Mirage's decode contract).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from official_source import (
    environment,
    load_official,
    official_args,
    set_globals,
)

M_SMALL = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129,
           256, 1000, 4096)
PROBE_ROWS = 8
DEVICE = "cuda"  # --device cpu only smoke-tests the code paths
ONLY: tuple[str, ...] = ()  # --only: run just the tests whose name starts with one of these


def digest(value: torch.Tensor) -> str:
    flat = value.detach().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


class Recorder:
    def __init__(self, sink=None):
        self.results: dict[str, dict] = {}
        self.sink = sink  # called after every test so a timeout keeps partial results

    def run(self, name: str, fn):
        if ONLY and not name.startswith(ONLY):
            return
        begin = time.time()
        try:
            value = fn()
            value = value if isinstance(value, dict) else {"result": value}
            value["seconds"] = round(time.time() - begin, 3)
            self.results[name] = value
        except Exception as error:  # noqa: BLE001 - keep probing other operators
            self.results[name] = {"error": f"{type(error).__name__}: {error}",
                                  "trace": traceback.format_exc(limit=6)}
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        print(json.dumps({name: summarize(self.results[name])}, sort_keys=True), flush=True)
        if self.sink is not None:
            self.sink(self.results)


def summarize(result: dict) -> dict:
    if "error" in result:
        return {"error": result["error"]}
    keep = {}
    for key, value in result.items():
        if key in ("per_m", "trace"):
            continue
        keep[key] = value
    return keep


def row_regimes(op, make_rows, m_values=M_SMALL, rows=PROBE_ROWS) -> dict:
    """op(batch[M, ...]) -> out[M, ...]; compares probe rows across M."""
    probe = make_rows(rows)
    decode = [op(probe[r:r + 1].clone()) for r in range(rows)]
    largest = max(m_values)
    per_m, classes = {}, []

    def batch(m: int) -> torch.Tensor:
        repeat = (m + rows - 1) // rows
        return probe.repeat((repeat,) + (1,) * (probe.dim() - 1))[:m].clone()

    outputs = {}
    for m in m_values:
        out = op(batch(m))
        covered = min(m, rows)
        outputs[m] = [out[r:r + 1].clone() for r in range(covered)]
    for m in m_values:
        covered = len(outputs[m])
        eq_decode = sum(bits_equal(outputs[m][r], decode[r]) for r in range(covered))
        eq_large = sum(bits_equal(outputs[m][r], outputs[largest][r]) for r in range(covered))
        key = digest(outputs[m][0])
        if key not in classes:
            classes.append(key)
        per_m[m] = {"rows": covered, "eq_decode": eq_decode, "eq_large": eq_large,
                    "row0_regime": classes.index(key)}
    regimes: dict[int, list[int]] = {}
    for m, row in per_m.items():
        regimes.setdefault(row["row0_regime"], []).append(m)
    decode_equal = [m for m, row in per_m.items() if row["eq_decode"] == row["rows"]]
    return {"per_m": per_m, "regimes": list(regimes.values()),
            "decode_equal_m": decode_equal,
            "prefill_equal_m": [m for m, row in per_m.items() if row["eq_large"] == row["rows"]],
            "row_invariant": len(decode_equal) == len(per_m)}


def bf16_rows(generator, shape, scale=1.0):
    return (torch.randn(shape, generator=generator, device=DEVICE, dtype=torch.float32) * scale).bfloat16()


CANCEL_A, CANCEL_B = 3, -5  # positions along the reduction (last) dimension


def cancel_rows(generator, shape, big=2.0 ** 24):
    """Normal rows with x[a] = +big and x[b] = -big along the last dim."""
    x = bf16_rows(generator, shape)
    x[..., CANCEL_A] = big
    x[..., CANCEL_B] = -big
    return x


def cancel_weight(generator, shape, scale):
    """Weights whose reduction-dim columns a and b are equal (they cancel)."""
    w = bf16_rows(generator, shape, scale)
    w[..., CANCEL_B] = w[..., CANCEL_A]
    return w


# ---------------------------------------------------------------- torch group
def torch_tests(rec: Recorder, official, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    eps = 1e-6
    for dim in (16384, 4096, 1024, 512, 128):
        rec.run(f"mean_square_fp32_d{dim}", lambda dim=dim: row_regimes(
            lambda x: x.square().mean(-1, keepdim=True),
            lambda r: bf16_rows(gen, (r, dim)).float()))
    for dim in (4096, 1024, 512, 128):
        weight = (1 + 0.1 * torch.randn(dim, generator=gen, device=DEVICE, dtype=torch.float32)).bfloat16().float()

        def norm(x, dim=dim, weight=weight):
            module = official.RMSNorm(dim, eps).to(DEVICE)
            module.weight.data.copy_(weight)
            return module(x.unsqueeze(0)).squeeze(0)
        rec.run(f"rmsnorm_bf16_d{dim}", lambda norm=norm, dim=dim: row_regimes(
            norm, lambda r: bf16_rows(gen, (r, dim), 3.0)))
    rec.run("hc_rsqrt_d16384", lambda: row_regimes(
        lambda x: torch.rsqrt(x.square().mean(-1, keepdim=True) + eps),
        lambda r: bf16_rows(gen, (r, 16384)).float()))
    for heads in (64, 32):
        def head_norm(q):
            q = q.clone()
            q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
            return q
        rec.run(f"q_head_norm_bf16_h{heads}", lambda heads=heads, head_norm=head_norm: row_regimes(
            lambda q: head_norm(q.unsqueeze(0)).squeeze(0),
            lambda r: bf16_rows(gen, (r, heads, 512), 2.0)))
    # GEMM probes use "cancellation" operands: x[a] = +B, x[b] = -B and equal
    # weight columns a and b, so the two large partial products cancel and the
    # small terms absorbed on the way depend on the K order.  This makes a
    # different accumulation order visible even through a BF16 output.
    for name, out, k in (("hc_mix", 24, 16384), ("hc_head", 4, 16384),
                         ("compressor_r4", 1024, 4096), ("compressor_r128", 512, 4096),
                         ("indexer_compressor", 256, 4096), ("gate", 256, 4096)):
        weight = cancel_weight(gen, (out, k), 0.02).float()
        rec.run(f"linear_fp32_{name}_n{out}_k{k}", lambda weight=weight, k=k: row_regimes(
            lambda x: F.linear(x, weight), lambda r: cancel_rows(gen, (r, k)).float()))
    for heads in (64, 32):
        weight = cancel_weight(gen, (heads, 4096), 0.02)
        rec.run(f"linear_bf16_weights_proj_n{heads}", lambda weight=weight: row_regimes(
            lambda x: F.linear(x, weight), lambda r: cancel_rows(gen, (r, 4096))))
    for groups in (8, 4):
        wo_a = cancel_weight(gen, (groups, 1024, 4096), 0.01)
        rec.run(f"wo_a_einsum_bf16_g{groups}", lambda wo_a=wo_a, groups=groups: row_regimes(
            lambda o: torch.einsum("bsgd,grd->bsgr", o.unsqueeze(0), wo_a).squeeze(0),
            lambda r: cancel_rows(gen, (r, groups, 4096))))
    for heads in (64, 32):
        kv = cancel_weight(gen, (1, 1024, 128), 1.0)
        rec.run(f"index_einsum_query_rows_h{heads}", lambda kv=kv, heads=heads: row_regimes(
            lambda q: torch.einsum("bshd,btd->bsht", q.unsqueeze(0), kv).squeeze(0),
            lambda r: cancel_rows(gen, (r, heads, 128), big=2.0 ** 14),
            m_values=(1, 2, 4, 16, 64, 256, 1024)))
        rec.run(f"index_einsum_columns_h{heads}", lambda heads=heads: index_columns(gen, heads))
        rec.run(f"index_head_sum_h{heads}", lambda heads=heads: index_head_sum(gen, heads))
    rec.run("rotary_rows", lambda: rotary_rows(official, gen))

    def weighted_sum(packed):
        # Official hc_pre tail: torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        m = packed.size(0)
        pre = packed[:, :4].contiguous().view(1, m, 4)
        x = packed[:, 4:].contiguous().view(1, m, 4, 4096)
        return torch.sum(pre.unsqueeze(-1) * x, dim=2).view(m, -1)
    rec.run("hc_weighted_sum_rows", lambda: row_regimes(
        weighted_sum,
        lambda r: torch.cat([torch.rand(r, 4, generator=gen, device=DEVICE, dtype=torch.float32),
                             bf16_rows(gen, (r, 16384)).float()], dim=1)))
    rec.run("hc_post_rows", lambda: hc_post_rows(official, gen))
    rec.run("gate_route_rows", lambda: gate_rows(official, gen))
    rec.run("compressor_pool_formula", lambda: compressor_pool(gen))
    rec.run("topk_ties", lambda: topk_ties(gen))
    rec.run("topk_prefill_mask_vs_decode", lambda: topk_prefill_vs_decode(gen))
    rec.run("topk_order_model", lambda: topk_model_check(gen))
    for heads in (64, 32):
        rec.run(f"index_head_sum_rule_h{heads}", lambda heads=heads: head_sum_rule(gen, heads))
        rec.run(f"index_einsum_column_sweep_h{heads}",
                lambda heads=heads: einsum_column_sweep(gen, heads))
        rec.run(f"index_einsum_kernels_h{heads}", lambda heads=heads: einsum_kernels(gen, heads))
    # Wide-dynamic-range rows (squares span ~2^-24..2^8) make FP32 sums order
    # sensitive, so reduction-tree changes show on (almost) every row.
    for dim in (16384, 4096, 1024, 512, 128):
        rec.run(f"mean_square_wide_d{dim}", lambda dim=dim: row_regimes(
            lambda x: x.square().mean(-1, keepdim=True),
            lambda r: wide_rows(gen, (r, dim)).float(), rows=32))
    for dim in (4096, 1024, 512):
        weight = (1 + 0.1 * torch.randn(dim, generator=gen, device=DEVICE,
                                        dtype=torch.float32)).bfloat16().float()

        def wide_norm(x, dim=dim, weight=weight):
            module = official.RMSNorm(dim, eps).to(DEVICE)
            module.weight.data.copy_(weight)
            return module(x.unsqueeze(0)).squeeze(0)
        rec.run(f"rmsnorm_wide_d{dim}", lambda wide_norm=wide_norm, dim=dim: row_regimes(
            wide_norm, lambda r: wide_rows(gen, (r, dim)), rows=32))


def wide_rows(generator, shape):
    """BF16 values with random signs and magnitudes 2^[-12, 4)."""
    exponent = torch.randint(-12, 4, shape, generator=generator, device=DEVICE).float()
    mantissa = 1 + torch.rand(shape, generator=generator, device=DEVICE, dtype=torch.float32)
    sign = torch.randint(0, 2, shape, generator=generator, device=DEVICE).float() * 2 - 1
    return (sign * mantissa * torch.exp2(exponent)).bfloat16()


def head_sum_rule(gen, heads) -> dict:
    """GPU head sum of decode-shaped Indexer scores vs indexer_order.index_head_sum."""
    from indexer_order import index_head_sum, index_head_sum_order
    q = bf16_rows(gen, (1, 1, heads, 128))
    q[:, :, heads - 1] = q[:, :, 0]
    weights = bf16_rows(gen, (1, 1, heads)) * 2.0 ** -6
    weights[..., 0] = 2.0 ** 16
    weights[..., heads - 1] = -(2.0 ** 16)
    kv = bf16_rows(gen, (1, 262144, 128), 2.0)
    mismatched, orders = [], {}
    ts = list(range(1, 300)) + [511, 512, 513, 1023, 1024, 1025, 2047, 2048, 4095, 4096,
                                8191, 8192, 65535, 65536, 262143, 262144]
    for t in ts:
        product = torch.einsum("bshd,btd->bsht", q, kv[:, :t]).relu_() * weights.unsqueeze(-1)
        official = product.sum(dim=2)[0, 0].float().cpu().numpy()
        model = index_head_sum(product[0, 0].float().cpu().numpy())
        if official.tobytes() != model.tobytes():
            mismatched.append(t)
        orders.setdefault(index_head_sum_order(t, heads), []).append(t)
    return {"checked_t": len(ts), "mismatching_t": mismatched[:50],
            "model_matches_all": not mismatched,
            "order_counts": {k: len(v) for k, v in orders.items()}}


def einsum_column_sweep(gen, heads) -> dict:
    """Where does the per-element BF16 Indexer score change with the row count t?"""
    q = cancel_rows(gen, (1, 1, heads, 128), big=2.0 ** 14)
    kv = cancel_weight(gen, (1, 262144, 128), 1.0)
    classes, changes, previous = [], [], None
    for t in list(range(1, 1100)) + [2047, 2048, 4096, 8192, 16384, 65536, 131072, 262144]:
        key = digest(torch.einsum("bshd,btd->bsht", q, kv[:, :t])[..., :1])
        if key not in classes:
            classes.append(key)
        cls = classes.index(key)
        if cls != previous:
            changes.append([t, cls])
            previous = cls
    return {"distinct_results_for_column_0": len(classes),
            "change_points_t_class": changes[:4000]}


KERNEL_T = (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 88, 95, 96, 97, 128, 129, 130, 131, 136, 256,
            1000, 1099, 2047, 2048, 4096, 8192, 16384, 65536, 131072, 262144)


def cuda_kernel_names(fn) -> list[str]:
    """Names of the CUDA kernels one call of fn launches (torch profiler / CUPTI)."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA]


def einsum_kernels(gen, heads) -> dict:
    """cuBLAS kernel(s) behind the decode Indexer score einsum for row counts t,
    with the column-0 value class (same construction as the column sweep)."""
    q = cancel_rows(gen, (1, 1, heads, 128), big=2.0 ** 14)
    kv = cancel_weight(gen, (1, 262144, 128), 1.0)
    classes, per_t = [], {}
    for t in KERNEL_T:
        def call(t=t):
            return torch.einsum("bshd,btd->bsht", q, kv[:, :t])
        key = digest(call()[..., :1])
        if key not in classes:
            classes.append(key)
        per_t[t] = {"class": classes.index(key), "kernels": cuda_kernel_names(call)}
    return {"by_t": per_t}


def index_columns(gen, heads) -> dict:
    """Are score columns independent of how many compressed rows exist (t)?"""
    q = cancel_rows(gen, (1, 1, heads, 128), big=2.0 ** 14)
    kv = cancel_weight(gen, (1, 65536, 128), 1.0)
    base = None
    regimes, per_t = [], {}
    for t in (1, 3, 16, 17, 64, 100, 128, 512, 1000, 2048, 8192, 65536):
        score = torch.einsum("bshd,btd->bsht", q, kv[:, :t])[..., :1].clone()
        key = digest(score)
        if key not in regimes:
            regimes.append(key)
        base = score if base is None else base
        per_t[t] = regimes.index(key)
    return {"column0_regime_by_t": per_t, "column_invariant": len(regimes) == 1}


def head_sum_candidates(wide: torch.Tensor, heads: int) -> dict:
    """Candidate FP32 orders of Torch's reduce over the head dim (dim 2).

    'ilp4': one thread per output, 4 interleaved accumulators (h mod 4),
    combined ((a0+a1)+a2)+a3.  'ysplitK': the heads are split across K
    y-threads (thread y takes h = y, y+K, ...; ILP4 inside), then a block-y
    tree (offsets K/2 .. 1).  'sequential': Mirage's current scorer.
    """
    def ilp4(indices):
        acc = [torch.zeros_like(wide[..., 0, :]) for _ in range(4)]
        for n, h in enumerate(indices):
            acc[n % 4] = acc[n % 4] + wide[..., h, :]
        return ((acc[0] + acc[1]) + acc[2]) + acc[3]
    out = {}
    sequential = torch.zeros_like(wide[..., 0, :])
    for h in range(heads):
        sequential = sequential + wide[..., h, :]
    out["sequential"] = sequential
    for k in (1, 2, 4, 8, 16):
        partial = [ilp4(list(range(y, heads, k))) for y in range(k)]
        offset = k // 2
        while offset > 0:
            for y in range(offset):
                partial[y] = partial[y] + partial[y + offset]
            offset //= 2
        out["ilp4" if k == 1 else f"ysplit{k}"] = partial[0]
    return {name: value.bfloat16() for name, value in out.items()}


def index_head_sum(gen, heads) -> dict:
    """Official (relu(score) * w).sum(dim=2): query and column-count invariance
    and which reduction order it uses, as a function of the Indexer row count t."""
    q = bf16_rows(gen, (1, 64, heads, 128))
    kv = bf16_rows(gen, (1, 65536, 128), 2.0)
    # Heads 0 and heads-1 get the same query and weights +2^16 / -2^16: their
    # products cancel exactly, and which small head products survive being
    # added next to them depends on the reduction order (visible in BF16).
    q[:, :, heads - 1] = q[:, :, 0]
    weights = (bf16_rows(gen, (1, 64, heads)) * 2.0 ** -6)
    weights[..., 0] = 2.0 ** 16
    weights[..., heads - 1] = -(2.0 ** 16)

    def official(qs, ws, t):
        score = torch.einsum("bshd,btd->bsht", qs, kv[:, :t])
        product = score.relu_() * ws.unsqueeze(-1)
        return product, product.sum(dim=2)
    product, batched = official(q, weights, 2048)
    per_query = torch.cat([official(q[:, i:i + 1], weights[:, i:i + 1], 2048)[1]
                           for i in range(q.size(1))], dim=1)
    by_t = {}
    column0 = None
    for t in (1, 3, 4, 16, 17, 64, 100, 128, 256, 513, 1000, 2048, 8192, 65536):
        prod, value = official(q[:, :1], weights[:, :1], t)
        cols = min(t, 16)
        candidates = head_sum_candidates(prod[..., :cols].float(), heads)
        first = value[..., :cols]
        if column0 is None:
            column0 = first[..., :1].clone()
        by_t[t] = {"matches": sorted(name for name, cand in candidates.items()
                                     if bits_equal(cand, first)),
                   "column0_equal_to_t1": bits_equal(first[..., :1], column0)}
    candidates = head_sum_candidates(product.float(), heads)
    return {"query_invariant": bits_equal(batched, per_query),
            "product_layout_strides": list(product.stride()),
            "batched_s64_t2048_candidate_equal_fraction": {
                name: float((value.view(torch.int16) == batched.view(torch.int16))
                            .float().mean()) for name, value in candidates.items()},
            "decode_by_rows_t": by_t}


def rotary_rows(official, gen) -> dict:
    freqs = official.precompute_freqs_cis(64, 4096, 65536, 160000, 16, 32, 1)

    # Same position for every probe row (row r at position r would change
    # the frequency), so every row uses one fixed table row.
    def op_fixed(x):
        y = x.clone().unsqueeze(0)
        table = freqs[7:8].expand(y.size(1), -1).contiguous()
        official.apply_rotary_emb(y[..., -64:], table)
        return y.squeeze(0)
    return row_regimes(op_fixed, lambda r: bf16_rows(gen, (r, 64, 512)))


def hc_post_rows(official, gen) -> dict:
    def op(packed):
        m = packed.size(0)
        x = packed[:, :4096].bfloat16().contiguous().view(1, m, 4096)
        residual = packed[:, 4096:4096 + 16384].bfloat16().contiguous().view(1, m, 4, 4096)
        post = packed[:, 20480:20484].contiguous().view(1, m, 4)
        comb = packed[:, 20484:20500].contiguous().view(1, m, 4, 4)
        return official.Block.hc_post(None, x, residual, post, comb).view(m, -1)

    def rows(r):
        return torch.cat([bf16_rows(gen, (r, 4096)).float(), bf16_rows(gen, (r, 16384)).float(),
                          torch.rand(r, 4, generator=gen, device=DEVICE, dtype=torch.float32) * 2,
                          torch.rand(r, 16, generator=gen, device=DEVICE, dtype=torch.float32)], dim=1)
    return row_regimes(op, rows)


def gate_rows(official, gen) -> dict:
    """Official Gate (learned): FP32 linear, sqrt-softplus, bias, top-6, norm."""
    args = official.ModelArgs(n_routed_experts=256, n_activated_experts=6, dim=4096,
                              score_func="sqrtsoftplus", route_scale=1.5, n_hash_layers=0)
    gate = official.Gate(5, args).to(DEVICE)
    gate.weight.data.copy_((torch.randn(256, 4096, generator=gen, device=DEVICE, dtype=torch.float32) * 0.02).bfloat16())
    gate.bias.data.copy_(torch.randn(256, generator=gen, device=DEVICE, dtype=torch.float32) * 0.01)

    def op(x):
        weights, indices = gate(x, None)
        return torch.cat([weights.view(torch.int32), indices.to(torch.int32)], dim=1)
    return row_regimes(op, lambda r: bf16_rows(gen, (r, 4096), 2.0))


def compressor_pool(gen) -> dict:
    """Prefill softmax(dim=2)/sum over [b,s,2r,d] vs decode cat/softmax(dim=1)."""
    out = {}
    for ratio, d, overlap in ((4, 512, True), (128, 512, False), (4, 128, True)):
        groups = 64
        coff = 2 if overlap else 1
        kv = torch.randn(1, groups * ratio, coff * d, generator=gen, device=DEVICE, dtype=torch.float32)
        score = torch.randn(1, groups * ratio, coff * d, generator=gen, device=DEVICE, dtype=torch.float32)
        ape = torch.randn(ratio, coff * d, generator=gen, device=DEVICE, dtype=torch.float32) * 0.1
        k = kv.unflatten(1, (-1, ratio))
        s = score.unflatten(1, (-1, ratio)) + ape
        if overlap:
            def transform(t, value, groups=groups, ratio=ratio, d=d):
                new = t.new_full((1, groups, 2 * ratio, d), value)
                new[:, :, ratio:] = t[:, :, :, d:]
                new[:, 1:, :ratio] = t[:, :-1, :, :d]
                return new
            k, s = transform(k, 0), transform(s, float("-inf"))
        prefill = (k * s.softmax(dim=2)).sum(dim=2)
        decode = []
        state_kv = torch.zeros(1, coff * ratio, coff * d, device=DEVICE)
        state_score = torch.full((1, coff * ratio, coff * d), float("-inf"), device=DEVICE)
        for p in range(groups * ratio):
            row_score = score[:, p] + ape[p % ratio]
            if overlap:
                state_kv[:, ratio + p % ratio] = kv[:, p]
                state_score[:, ratio + p % ratio] = row_score
                if (p + 1) % ratio == 0:
                    ck = torch.cat([state_kv[:, :ratio, :d], state_kv[:, ratio:, d:]], dim=1)
                    cs = torch.cat([state_score[:, :ratio, :d], state_score[:, ratio:, d:]], dim=1)
                    decode.append((ck * cs.softmax(dim=1)).sum(dim=1, keepdim=True))
                    state_kv[:, :ratio] = state_kv[:, ratio:]
                    state_score[:, :ratio] = state_score[:, ratio:]
            else:
                state_kv[:, p % ratio] = kv[:, p]
                state_score[:, p % ratio] = row_score
                if (p + 1) % ratio == 0:
                    decode.append((state_kv * state_score.softmax(dim=1)).sum(dim=1, keepdim=True))
        decode = torch.cat(decode, dim=1)
        equal = sum(bits_equal(prefill[:, g], decode[:, g]) for g in range(groups))
        out[f"ratio{ratio}_d{d}"] = {"groups": groups, "bit_equal_groups": equal}
    return out


def topk_ties(gen) -> dict:
    """Order of torch.topk output for bf16 scores with heavy ties."""
    out = {}
    for length in (4, 8, 16, 31, 32, 33, 64, 128, 129, 512, 513, 2048, 8192, 16384,
                   20000, 32768, 65536, 100000, 131072, 262144):
        k = min(512, length)
        for slices in (1, 4, 16, 64, 256):
            if slices * length > (1 << 26):
                continue
            levels = torch.randint(0, 24, (slices, length), generator=gen, device=DEVICE)
            scores = (levels.float() * 0.125).bfloat16()
            values, indices = scores.topk(k, dim=-1)
            desc = bool((values[:, 1:].float() <= values[:, :-1].float()).all())
            same = values[:, 1:] == values[:, :-1]
            asc = bool(((indices[:, 1:] > indices[:, :-1]) | ~same).all())
            dsc = bool(((indices[:, 1:] < indices[:, :-1]) | ~same).all())
            single = bits_equal(scores[:1].topk(k, dim=-1)[1], indices[:1])
            # Rule check: which rows sort ties ascending/descending by index.
            out[f"L{length}_S{slices}"] = {
                "k": k, "values_descending": desc,
                "tie_order": "index_ascending" if asc else "index_descending" if dsc else "mixed",
                "slice0_equals_single_slice_call": single}
    return out


def topk_model_check(gen) -> dict:
    """torch.topk on this device vs the executable model in indexer_order.py."""
    from indexer_order import topk_order
    out = {}
    for length in (2, 3, 5, 8, 17, 31, 32, 33, 64, 100, 128, 129, 300, 512, 513, 2048,
                   20000, 65536):
        k = min(512, length)
        rows = 8 if length <= 2048 else 2
        levels = torch.randint(0, 6 if length <= 64 else 40, (rows, length), generator=gen,
                               device=DEVICE)
        scores = (levels.float() * 0.25 - 2.0).bfloat16()
        got = scores.topk(k, dim=-1)[1].cpu().tolist()
        values = scores.float().cpu().tolist()
        mismatches = sum(topk_order(values[r], k) != got[r] for r in range(rows))
        out[f"L{length}"] = {"k": k, "rows": rows, "mismatching_rows": mismatches}
    out["all_match"] = all(v["mismatching_rows"] == 0 for v in out.values() if isinstance(v, dict))
    return out


def topk_prefill_vs_decode(gen) -> dict:
    """Official prefill: masked [N, N/4] rows with k=min(512, N/4) vs decode rows."""
    out = {}
    for n in (64, 256, 2052, 8192):
        rows = n // 4
        levels = torch.randint(0, 16, (n, rows), generator=gen, device=DEVICE)
        score = (levels.float() * 0.25).bfloat16()
        mask = torch.arange(rows, device=DEVICE).repeat(n, 1) >= \
            torch.arange(1, n + 1, device=DEVICE).unsqueeze(1) // 4
        masked = score + torch.where(mask, float("-inf"), 0)
        k = min(512, rows)
        prefill = masked.topk(k, dim=-1)[1]
        prefill = torch.where(prefill >= torch.arange(1, n + 1, device=DEVICE).unsqueeze(1) // 4,
                              -1, prefill)
        mismatches = 0
        checked = 0
        for i in range(3, n, max(1, n // 64)):
            valid = (i + 1) // 4
            if valid == 0:
                continue
            decode = score[i:i + 1, :valid].topk(min(512, valid), dim=-1)[1][0]
            row = prefill[i]
            row = row[row >= 0]
            checked += 1
            mismatches += int(not torch.equal(row, decode))
        out[f"N{n}"] = {"checked_rows": checked, "order_mismatches": mismatches}
    return out


# ------------------------------------------------------------- tilelang group
def tilelang_tests(rec: Recorder, official, kernel, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    e8m0 = torch.float8_e8m0fnu

    def quant(x):
        y, s = kernel.act_quant(x, 128, "ue8m0", e8m0)
        return torch.cat([y.view(torch.uint8), s.view(torch.uint8)], dim=-1)
    rec.run("tl_act_quant_4096", lambda: row_regimes(quant, lambda r: bf16_rows(gen, (r, 4096), 3.0)))

    def quant_kv(x):
        y = x.clone().unsqueeze(0)
        kernel.act_quant(y[..., :-64], 64, "ue8m0", e8m0, True)
        return y.squeeze(0)
    rec.run("tl_act_quant_inplace_448_b64", lambda: row_regimes(
        quant_kv, lambda r: bf16_rows(gen, (r, 512), 2.0)))

    def fp4q(x):
        y = x.clone().unsqueeze(0)
        kernel.fp4_act_quant(y, 32, True)
        return y.squeeze(0)
    rec.run("tl_fp4_quant_inplace_128_b32", lambda: row_regimes(
        fp4q, lambda r: bf16_rows(gen, (r, 64, 128), 2.0)))
    weight = (torch.randn(1024, 4096, generator=gen, device=DEVICE, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    wscale = torch.full((8, 32), 2.0 ** -8, device=DEVICE).to(e8m0)

    def gemm(x):
        y, s = kernel.act_quant(x, 128, "ue8m0", e8m0)
        return kernel.fp8_gemm(y, s, weight, wscale, e8m0)
    rec.run("tl_fp8_gemm_n1024_k4096", lambda: row_regimes(gemm, lambda r: bf16_rows(gen, (r, 4096))))
    fp4_weight = torch.randint(0, 256, (2048, 2048), generator=gen, device=DEVICE,
                               dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fp4_scale = torch.full((2048, 128), 2.0 ** -6, device=DEVICE).to(e8m0)

    def gemm4(x):
        y, s = kernel.act_quant(x, 128, "ue8m0", e8m0)
        return kernel.fp4_gemm(y, s, fp4_weight, fp4_scale, e8m0)
    rec.run("tl_fp4_gemm_n2048_k4096", lambda: row_regimes(gemm4, lambda r: bf16_rows(gen, (r, 4096))))
    hc_scale = torch.rand(3, generator=gen, device=DEVICE, dtype=torch.float32)
    hc_base = torch.randn(24, generator=gen, device=DEVICE, dtype=torch.float32) * 0.1

    def sinkhorn(mixes):
        pre, post, comb = kernel.hc_split_sinkhorn(mixes.unsqueeze(0), hc_scale, hc_base, 4, 20, 1e-6)
        return torch.cat([pre.squeeze(0), post.squeeze(0), comb.squeeze(0).flatten(1)], dim=1)
    rec.run("tl_hc_split_sinkhorn", lambda: row_regimes(
        sinkhorn, lambda r: torch.randn(r, 24, generator=gen, device=DEVICE, dtype=torch.float32)))
    rec.run("hadamard_128", lambda: row_regimes(
        lambda x: official.rotate_activation(x.unsqueeze(0)).squeeze(0),
        lambda r: bf16_rows(gen, (r, 64, 128))))
    rec.run("tl_sparse_attn_query_rows", lambda: sparse_query_rows(kernel, gen))
    rec.run("tl_sparse_attn_index_layout", lambda: sparse_layout(kernel, gen))


def sparse_query_rows(kernel, gen) -> dict:
    heads, n = 64, 1152
    kv = bf16_rows(gen, (1, n, 512))
    sink = torch.randn(heads, generator=gen, device=DEVICE, dtype=torch.float32)
    idx_rows = torch.stack([torch.randperm(n, generator=gen, device=DEVICE)[:640]
                            for _ in range(PROBE_ROWS)]).int()
    idx_rows[:, 600:] = -1

    def op(q_and_idx):
        m = q_and_idx.size(0)
        q = q_and_idx[:, :heads * 512].bfloat16().view(1, m, heads, 512)
        idx = q_and_idx[:, heads * 512:].int().view(1, m, 640)
        return kernel.sparse_attn(q, kv, sink, idx, 512 ** -0.5).view(m, -1)

    def rows(r):
        q = bf16_rows(gen, (r, heads * 512)).float()
        return torch.cat([q, idx_rows[torch.arange(r, device=DEVICE) % PROBE_ROWS].float()], dim=1)
    return row_regimes(op, rows, m_values=(1, 2, 8, 16, 64, 256))


def sparse_layout(kernel, gen) -> dict:
    """Same keys, different index-list layout (prefill N<128 vs decode, tails)."""
    heads = 64
    kv = bf16_rows(gen, (1, 800, 512))
    q = bf16_rows(gen, (1, 1, heads, 512))
    sink = torch.randn(heads, generator=gen, device=DEVICE, dtype=torch.float32)
    window = list(range(100))
    compressed = [700 + i for i in range(25)]
    layouts = {
        "decode_window128_padded": window + [-1] * 28 + compressed,
        "prefill_window100_misaligned": window + compressed,
        "decode_trailing_masked_blocks": window + [-1] * 28 + compressed + [-1] * 64,
        "decode_permuted_compressed": window + [-1] * 28 + compressed[::-1],
    }
    outs = {}
    for name, idx in layouts.items():
        tensor = torch.tensor(idx, dtype=torch.int32, device=DEVICE).view(1, 1, -1)
        outs[name] = kernel.sparse_attn(q, kv, sink, tensor, 512 ** -0.5)
    base = outs["decode_window128_padded"]
    return {name: {"bit_equal_to_decode": bits_equal(value, base),
                   "max_abs": float((value.float() - base.float()).abs().max())}
            for name, value in outs.items()}


# -------------------------------------------------------------- module group
def module_tests(rec: Recorder, official, root: Path, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    for ratio, head_dim, rotate, tokens in ((4, 512, False, (16, 64, 256)),
                                           (128, 512, False, (256, 1024, 4096)),
                                           (4, 128, True, (16, 64, 256))):
        rec.run(f"official_compressor_r{ratio}_d{head_dim}",
                lambda ratio=ratio, head_dim=head_dim, rotate=rotate, tokens=tokens:
                compressor_prefill_vs_decode(official, root, gen, ratio, head_dim, rotate, tokens))


def compressor_prefill_vs_decode(official, root, gen, ratio, head_dim, rotate, tokens) -> dict:
    out = {}
    max_seq = max(tokens)
    args = official_args(official, root, max_batch_size=1, max_seq_len=max_seq)
    freqs = official.precompute_freqs_cis(args.rope_head_dim, max_seq, args.original_seq_len,
                                          args.compress_rope_theta, args.rope_factor,
                                          args.beta_fast, args.beta_slow)
    module = official.Compressor(args, ratio, head_dim, rotate).to(DEVICE)
    coff = 2 if ratio == 4 else 1
    with torch.no_grad():
        module.wkv.weight.copy_((torch.randn(coff * head_dim, 4096, generator=gen, device=DEVICE, dtype=torch.float32)
                                 * 0.02).bfloat16().float())
        module.wgate.weight.copy_((torch.randn(coff * head_dim, 4096, generator=gen, device=DEVICE, dtype=torch.float32)
                                   * 0.02).bfloat16().float())
        module.ape.copy_(torch.randn(ratio, coff * head_dim, generator=gen, device=DEVICE, dtype=torch.float32) * 0.1)
        module.norm.weight.copy_((1 + 0.1 * torch.randn(head_dim, generator=gen, device=DEVICE, dtype=torch.float32))
                                 .bfloat16().float())
    module.freqs_cis = freqs
    x_all = bf16_rows(gen, (1, max_seq, 4096), 2.0)

    def reset():
        module.kv_cache = torch.zeros(1, max_seq // ratio, head_dim, dtype=torch.bfloat16, device=DEVICE)
        module.kv_state.zero_()
        module.score_state.fill_(float("-inf"))

    def live(state: torch.Tensor, n: int) -> torch.Tensor:
        # Slots the next compression reads: overlap keeps the previous group in
        # [:ratio] and the open group in [ratio:ratio+rem]; others only [:rem].
        rem = n % ratio
        if ratio == 4:
            return torch.cat([state[:, :ratio], state[:, ratio:ratio + rem]], dim=1)
        return state[:, :rem]

    results = {}
    with torch.inference_mode():
        for n in tokens:
            reset()
            module(x_all[:, :n], 0)
            prefill = module.kv_cache[:, :n // ratio].clone()
            prefill_state = (live(module.kv_state, n).clone(), live(module.score_state, n).clone())
            reset()
            for p in range(n):
                module(x_all[:, p:p + 1], p)
            decode = module.kv_cache[:, :n // ratio].clone()
            equal_rows = sum(bits_equal(prefill[:, g], decode[:, g]) for g in range(n // ratio))
            results[n] = {"compressed_rows": n // ratio, "bit_equal_rows": equal_rows,
                          "live_state_equal": bits_equal(prefill_state[0], live(module.kv_state, n))
                          and bits_equal(prefill_state[1], live(module.score_state, n)),
                          "max_abs": float((prefill.float() - decode.float()).abs().max())
                          if n // ratio else 0.0}
            out.setdefault("prefill_rows_by_n", {})[n] = prefill
    # N-dependence of the prefill numerics for the common leading rows.
    rows = min(value.size(1) for value in out["prefill_rows_by_n"].values())
    ns = sorted(out["prefill_rows_by_n"])
    cross = {f"{a}_vs_{b}": bits_equal(out["prefill_rows_by_n"][a][:, :rows],
                                        out["prefill_rows_by_n"][b][:, :rows])
             for a, b in zip(ns, ns[1:])}
    return {"prefill_vs_decode": results, "prefill_prefix_rows_equal_across_n": cross}


# ------------------------------------------------------------ provider group
def provider_tests(rec: Recorder, official, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    rec.run("b12x_w4a16_rows", lambda: b12x_rows(gen))
    rec.run("deepgemm_wob_rows", lambda: deepgemm_rows(gen))
    rec.run("vllm_woa_rows", lambda: vllm_woa_rows(official, gen))


def b12x_rows(gen) -> dict:
    from b12x.moe.fused.w4a16.kernel import run_w4a16_moe
    from b12x.moe.fused.w4a16.prepare import (
        make_w4a16_packed_buffers,
        prepare_w4a16_packed_weights,
    )
    experts, hidden, inter = 256, 4096, 1024
    w13 = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), generator=gen,
                        device=DEVICE, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (experts, hidden, inter // 2), generator=gen,
                       device=DEVICE, dtype=torch.uint8)
    w13_scale = torch.randint(118, 122, (experts, 2 * inter, hidden // 32), generator=gen,
                              device=DEVICE, dtype=torch.uint8)
    w2_scale = torch.randint(118, 122, (experts, hidden, inter // 32), generator=gen,
                             device=DEVICE, dtype=torch.uint8)
    unit = torch.ones(experts, dtype=torch.float32, device=DEVICE)
    prepared = prepare_w4a16_packed_weights(
        w13, w13_scale, unit, w2, w2_scale, unit, activation="silu",
        params_dtype=torch.bfloat16, source_format="fp4_e8m0_k32", w13_layout="w31",
        reuse_input_storage=True)
    ids = torch.stack([torch.randperm(experts, generator=gen, device=DEVICE)[:6]
                       for _ in range(PROBE_ROWS)]).int()
    weights = torch.rand(PROBE_ROWS, 6, generator=gen, device=DEVICE, dtype=torch.float32)
    weights = weights / weights.sum(-1, keepdim=True) * 1.5

    def op(x):
        m = x.size(0)
        index = torch.arange(m, device=DEVICE) % PROBE_ROWS
        buffers = make_w4a16_packed_buffers(prepared, m=m, topk=6, dtype=torch.bfloat16,
                                            device=x.device)
        run_w4a16_moe(x.contiguous(), prepared, weights[index].contiguous(), ids[index].contiguous(),
                      activation="silu", intermediate_cache13=buffers.intermediate_cache13,
                      intermediate_cache2=buffers.intermediate_cache2, output=buffers.output,
                      fc1_c_tmp=buffers.fc1_c_tmp, fc2_c_tmp=buffers.fc2_c_tmp,
                      packed_route_indices=buffers.packed_route_indices,
                      block_expert_ids=buffers.block_expert_ids,
                      packed_route_count=buffers.packed_route_count,
                      expert_offsets=buffers.expert_offsets, swiglu_limit=10.0)
        return buffers.output.clone()
    return row_regimes(op, lambda r: bf16_rows(gen, (r, hidden)), m_values=(1, 2, 8, 16, 64, 256))


def deepgemm_rows(gen) -> dict:
    """Serving WO-B provider: packed UE8M0 group quant + DeepGEMM, per-row."""
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as mm
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    weight = (torch.randn(4096, 4096, generator=gen, device=DEVICE, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.full((32, 32), 2.0 ** -8, device=DEVICE).to(torch.float8_e8m0fnu)
    w, s = fp8_utils.deepgemm_post_process_fp8_weight_block(weight, scale, (128, 128), use_e8m0=True)

    def op(x):
        m = x.size(0)
        aligned = (m + 3) // 4 * 4
        aq = torch.empty((m, 4096), dtype=torch.float8_e4m3fn, device=DEVICE)
        backing = torch.zeros(aligned * 8, dtype=torch.int32, device=DEVICE)
        asc = backing.as_strided((m, 8), (1, aligned))
        torch.ops._C.per_token_group_fp8_quant_packed(x.contiguous(), aq, asc, 128, 1e-10,
                                                      -448.0, 448.0)
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=DEVICE)
        mm._fp8_gemm_nt_op(aq, asc, w, s, out, True)
        return out
    return row_regimes(op, lambda r: bf16_rows(gen, (r, 4096)), m_values=(1, 2, 4, 16, 64, 256))


def vllm_woa_rows(official, gen) -> dict:
    """Serving WO-A provider (fused inverse RoPE + packed UE8M0 quant + DeepGEMM
    grouped einsum, one TP rank: 32 heads in 4 groups of 8), per row.  Each probe
    row carries its own position in the last column."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.models.deepseek_v4.nvidia.ops import o_proj
    weight = (torch.randn(4096, 4096, generator=gen, device=DEVICE, dtype=torch.float32)
              * 0.5).to(torch.float8_e4m3fn)
    scale = torch.full((32, 32), 2.0 ** -8, device=DEVICE).to(torch.float8_e8m0fnu)
    w, s = fp8_utils.deepgemm_post_process_fp8_weight_block(
        weight, scale, (128, 128), use_e8m0=True, is_bmm=True, bmm_batch_size=4)
    layer = SimpleNamespace(weight=w, weight_scale_inv=s)
    freqs = official.precompute_freqs_cis(64, 4096, 65536, 160000.0, 16.0, 32, 1).to(DEVICE)
    rotary = torch.cat((freqs.real, freqs.imag), -1).contiguous()
    positions = torch.randint(0, 4096, (PROBE_ROWS,), generator=gen, device=DEVICE)

    def rows(r):
        q = bf16_rows(gen, (r, 32 * 512)).float()
        return torch.cat([q, positions[torch.arange(r, device=DEVICE) % PROBE_ROWS]
                          .float().unsqueeze(1)], dim=1)

    def op(x):
        q = x[:, :-1].bfloat16().reshape(-1, 32, 512).contiguous()
        pos = x[:, -1].to(torch.int64).contiguous()
        outs = [o_proj.deep_gemm_fp8_o_proj(
            q, pos, rotary, layer, torch.nn.Identity(), n_groups=4, heads_per_group=8,
            nope_dim=448, rope_dim=64, o_lora_rank=1024, einsum_recipe=(1, 1, 128),
            tma_aligned_scales=True).reshape(-1, 4096) for _ in range(2)]
        return outs[-1]
    return row_regimes(op, rows, m_values=(1, 2, 4, 16, 64, 256))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="checkpoint root with inference/")
    parser.add_argument("output", type=Path, help="new JSON result file")
    parser.add_argument("--groups", default="torch",
                        help="comma list of torch,tilelang,modules,providers")
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--device", default="cuda", help="cpu only smoke-tests code paths")
    parser.add_argument("--kernel-override", type=Path, help="CPU smoke tests only")
    parser.add_argument("--only", default="", help="comma list of test-name prefixes")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output must be new")
    groups = set(args.groups.split(","))
    if not groups <= {"torch", "tilelang", "modules", "providers"}:
        raise ValueError("unknown probe group")
    global DEVICE, ONLY
    DEVICE = args.device
    ONLY = tuple(p for p in args.only.split(",") if p)
    torch.set_default_dtype(torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory(prefix="v4-probe-kernel-") as staging:
        official, kernel, provenance = load_official(args.model, Path(staging),
                                                     kernel_override=args.kernel_override)
        set_globals(official, torch, world=1, rank=0)
        torch.set_default_device(DEVICE)
        header = {"schema_version": 1, "kind": "deepseek-v4-official-row-invariance-probe",
                  "groups": sorted(groups), "seed": args.seed, "provenance": provenance,
                  "environment": environment(torch)}

        def sink(results, complete=False):
            args.output.write_text(json.dumps({**header, "complete": complete,
                                               "results": results},
                                              indent=1, sort_keys=True, default=str) + "\n")
        rec = Recorder(sink)
        if "torch" in groups:
            torch_tests(rec, official, args.seed)
        if "tilelang" in groups:
            tilelang_tests(rec, official, kernel, args.seed)
        if "modules" in groups:
            module_tests(rec, official, args.model, args.seed)
        if "providers" in groups:
            provider_tests(rec, official, args.seed)
        sink(rec.results, complete=True)


if __name__ == "__main__":
    main()
