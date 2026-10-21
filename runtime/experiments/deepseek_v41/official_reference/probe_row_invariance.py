"""GB10 probes of the official V4.1 operators: selection rules and row invariance.

Groups (random data only, no checkpoint; run in the reference image on one GB10):

  rules     the executable models of indexer_order.py against torch 2.13 on the GPU:
            Indexer head-sum tree over 16 (TP2) and 8 (TP4) local heads for every c, the
            BF16 all-reduce and its four-rank fold R4,
            topk(k = min(512, c), sorted=False) selection sets under heavy ties,
            select_candidate_blocks (top-2048 of 8-position block maxima), the router's
            topk(6) order under ties, and where the official BF16 score einsum changes
            its bits with c (why R-idx exists).
  torch     cuBLAS/Torch reductions of the V4.1 decode path at M = 1 vs batched M
            (what a prefill twin must reproduce): RMSNorm widths, mHC mean-square over
            20480, FP32 hc/router/compressor linears, BF16 compressor/indexer/wo_a/head.
  tilelang  the official TileLang kernels (act_quant 1x32, FP4 quant, FP8/FP4 GEMM with
            32-blocks, sparse_attn with 16 heads, hc sinkhorn) at M = 1 vs batched M.

For each row-invariance test the probe evaluates fixed probe rows inside batches of
different M and reports, per M, how many rows are bit-identical to the M = 1 result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indexer_order  # noqa: E402
from official_source import (  # noqa: E402
    REVISION,
    SOURCE_REVISIONS,
    environment,
    load_official,
    set_globals,
)

DEVICE = "cuda"
ONLY: tuple[str, ...] = ()
M_VALUES = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    32,
    33,
    64,
    127,
    128,
    129,
    256,
    1000,
    4096,
)
PROBE_ROWS = 8


def digest(value: torch.Tensor) -> str:
    flat = value.detach().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[
        :16
    ]


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


class Recorder:
    def __init__(self, sink=None):
        self.results: dict[str, dict] = {}
        self.sink = sink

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
            self.results[name] = {
                "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc(limit=6),
            }
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        summary = {
            k: v for k, v in self.results[name].items() if k not in ("per_m", "trace")
        }
        print(
            json.dumps({name: summary}, sort_keys=True, default=str)[:2000], flush=True
        )
        if self.sink is not None:
            self.sink(self.results)


def bf16_rows(gen, shape, scale=1.0):
    return (
        torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32) * scale
    ).bfloat16()


# ---------------------------------------------------------------- rules group
T_SWEEP = list(range(1, 300)) + [
    383,
    384,
    385,
    511,
    512,
    513,
    1023,
    1024,
    1025,
    2047,
    2048,
    2049,
    4095,
    4096,
    8191,
    8192,
    16383,
    16384,
    16385,
    65535,
    65536,
    131072,
    262144,
    524288,
    1048576,
]


TREES = ("lanes", "ilp4", "ysplit2", "ysplit4", "ysplit8", "ysplit16")


def trees(heads: int) -> tuple:
    """Candidate trees defined for ``heads`` (a y-split needs at least one head per warp)."""
    return tuple(o for o in TREES if not o.startswith("ysplit") or int(o[6:]) <= heads)


def head_sum_rule(gen, heads: int = 16, trap: float = 2.0**16) -> dict:
    """GPU (relu(einsum) * w).sum(dim=2) of decode-shaped [1, 1, heads, t] scores vs the
    tree model, over many independent draws per t.

    Heads 0 and heads-1 get the same query and weights +trap / -trap: their products
    cancel exactly, so which small products survive next to them shows the tree (8 heads
    use trap 2^8: at 2^16 the few small products are absorbed whole and c = 1 stays
    unresolved).  A t is *resolved* when every candidate tree other than the model's gave
    a different result on at least one draw."""
    kv = bf16_rows(gen, (1, max(T_SWEEP), 128), 2.0)
    mismatched, unresolved, orders = [], [], {}
    for t in T_SWEEP:
        trials = 256 if t == 1 else 64 if t <= 4096 else 4 if t <= 131072 else 1
        order = indexer_order.index_head_sum_order(t, heads)
        survivors = set(trees(heads))
        for _ in range(trials):
            q = bf16_rows(gen, (1, 1, heads, 128))
            q[:, :, heads - 1] = q[:, :, 0]
            weights = bf16_rows(gen, (1, 1, heads)) * 2.0**-6
            weights[..., 0] = trap
            weights[..., heads - 1] = -trap
            product = torch.einsum(
                "bshd,btd->bsht", q, kv[:, :t]
            ).relu_() * weights.unsqueeze(-1)
            official = product.sum(dim=2)[0, 0].float().cpu().numpy().tobytes()
            values = product[0, 0].float().cpu().numpy()
            model = indexer_order.index_head_sum(values, order).tobytes()
            if official != model:
                mismatched.append(t)
                break
            survivors = {
                o
                for o in survivors
                if indexer_order.index_head_sum(values, o).tobytes() == official
            }
        if survivors != {order}:
            unresolved.append([t, sorted(survivors)])
        orders.setdefault(order, []).append(t)
    return {
        "heads": heads,
        "checked_t": len(T_SWEEP),
        "mismatching_t": mismatched[:60],
        "model_matches_all": not mismatched,
        "unresolved_t": unresolved[:60],
        "order_counts": {k: len(v) for k, v in orders.items()},
    }


def weight_scale_rule(gen) -> dict:
    """weights_proj(x) * (128**-0.5 * 32**-0.5) is an exact BF16 scaling by 2**-6."""
    w = bf16_rows(gen, (1, 1, 16), 3.0)
    official = w * ((128**-0.5) * (32**-0.5))
    exact = (w.float() * 2.0**-6).bfloat16()
    return {"exact_power_of_two_scaling": bits_equal(official, exact)}


def head_sum_trees_distinct(gen, heads: int = 16, trap: float = 2.0**16) -> dict:
    """Which candidate trees the GPU result equals for a few t (sanity of the probe)."""
    q = bf16_rows(gen, (1, 1, heads, 128))
    q[:, :, heads - 1] = q[:, :, 0]
    weights = bf16_rows(gen, (1, 1, heads)) * 2.0**-6
    weights[..., 0] = trap
    weights[..., heads - 1] = -trap
    kv = bf16_rows(gen, (1, 70000, 128), 2.0)
    out = {}
    for t in (1, 2, 3, 4, 16, 17, 128, 513, 1000, 2048, 65536):
        product = torch.einsum(
            "bshd,btd->bsht", q, kv[:, :t]
        ).relu_() * weights.unsqueeze(-1)
        official = product.sum(dim=2)[0, 0].float().cpu().numpy()
        values = product[0, 0].float().cpu().numpy()
        matches = [
            o
            for o in trees(heads)
            if indexer_order.index_head_sum(values, o).tobytes() == official.tobytes()
        ]
        out[str(t)] = matches
    return {"matching_trees_by_t": out}


def all_reduce_rule(gen) -> dict:
    a = bf16_rows(gen, (1 << 20,), 4.0)
    b = bf16_rows(gen, (1 << 20,), 4.0)
    b[:1000] = -a[:1000]  # exact cancellations -> +0
    a[1000:1010] = -0.0
    b[1000:1010] = -0.0
    torch_sum = (a + b).float().cpu().numpy()  # torch BF16 add: fp32 add, one RN
    model = indexer_order.bf16_all_reduce(
        a.float().cpu().numpy(), b.float().cpu().numpy()
    )
    return {
        "matches_torch_bf16_add": torch_sum.tobytes() == model.tobytes(),
        "neg_zero_pairs_give": float(torch_sum[1000]),
    }


def r4_rule(gen) -> dict:
    """R4 (four ranks): torch's sequential adds on the GPU == indexer_order.bf16_r4 (BF16)
    and == the numpy float32 left fold (FP32)."""
    parts = [bf16_rows(gen, (1 << 20,), 4.0) for _ in range(4)]
    parts[1][:1000] = -parts[0][:1000]
    for part in parts:
        part[1000:1010] = -0.0
    acc = parts[0]
    for part in parts[1:]:
        acc = (acc.float() + part.float()).bfloat16()
    host = [part.float().cpu().numpy() for part in parts]
    bf16_ok = acc.float().cpu().numpy().tobytes() == indexer_order.bf16_r4(host).tobytes()
    wide = [part.float() * 1.001 for part in parts]
    fold = ((wide[0] + wide[1]) + wide[2]) + wide[3]
    w = [x.cpu().numpy() for x in wide]
    fp32_ok = fold.cpu().numpy().tobytes() == (((w[0] + w[1]) + w[2]) + w[3]).tobytes()
    return {
        "bf16_matches_model": bf16_ok,
        "fp32_matches_numpy_fold": fp32_ok,
        "neg_zero_columns_give": float(acc[1000]),
    }


TOPK_LENGTHS = (
    2,
    3,
    5,
    31,
    32,
    33,
    100,
    511,
    512,
    513,
    1000,
    1025,
    2048,
    4096,
    8192,
    16385,
    65536,
    131072,
    262144,
    1048576,
)


def topk_selection_rule(gen) -> dict:
    """index_score.topk(min(512, c), sorted=False).indices.sort() under heavy ties."""
    out, all_ok = {}, True
    for length in TOPK_LENGTHS:
        k = min(512, length)
        rows = 4 if length <= 65536 else 1
        levels = torch.randint(
            0, 6 if length <= 64 else 40, (rows, length), generator=gen, device=DEVICE
        )
        scores = (levels.float() * 0.25 - 2.0).bfloat16()
        scores[:, ::7] = 0.0
        scores[:, 3::11] = -0.0
        scores[:, 5::13] = float("-inf")
        got = (
            scores.topk(k, dim=-1, sorted=False)
            .indices.sort(dim=-1)
            .values.cpu()
            .tolist()
        )
        values = scores.float().cpu().tolist()
        mismatches = sum(
            indexer_order.topk_selection(values[r], k) != got[r] for r in range(rows)
        )
        out[f"L{length}"] = {"k": k, "rows": rows, "mismatching_rows": mismatches}
        all_ok = all_ok and mismatches == 0
    out["all_match"] = all_ok
    return out


def topk_sorted_order_rule(gen) -> dict:
    """torch.topk(sorted=True) output order (router k=6; other k for reference)."""
    out, all_ok = {}, True
    for length, k in (
        (384, 6),
        (384, 1),
        (384, 2),
        (384, 32),
        (384, 33),
        (384, 128),
        (384, 129),
        (4096, 512),
        (131072, 2048),
    ):
        rows = 32 if length <= 4096 else 2
        levels = torch.randint(0, 5, (rows, length), generator=gen, device=DEVICE)
        scores = levels.float() * 0.5 + 1.0
        got = scores.topk(k, dim=-1).indices.cpu().tolist()
        values = scores.cpu().tolist()
        mismatches = sum(
            indexer_order.topk_order(values[r], k) != got[r] for r in range(rows)
        )
        out[f"L{length}_k{k}"] = {"rows": rows, "mismatching_rows": mismatches}
        all_ok = all_ok and mismatches == 0
    out["all_match"] = all_ok
    return out


def router_rule(official, gen) -> dict:
    """Official Gate: sqrt-softplus FP32 scores + bias, topk(6) order, weight bits."""
    args = official.ModelArgs(
        n_routed_experts=384,
        n_activated_experts=6,
        dim=5120,
        score_func="sqrtsoftplus",
        route_scale=1.5,
        vision_n_layers=0,
    )
    gate = official.Gate(5, args).to(DEVICE)
    weight = bf16_rows(gen, (384, 5120), 0.02)
    weight[1::2] = weight[0::2]  # every Expert has a twin with a bit-identical score
    gate.weight.data.copy_(weight)
    bias = torch.randint(0, 4, (192,), generator=gen, device=DEVICE).float() * 0.01
    gate.bias.data.copy_(bias.repeat_interleave(2))
    ties, mismatches, rows = 0, 0, 256
    for _ in range(rows):
        x = bf16_rows(gen, (1, 5120), 1e-3)
        weights, indices = gate(x, None)
        scores = F.softplus(official.linear(x.float(), gate.weight.float())).sqrt()
        biased = (scores + gate.bias)[0].cpu().tolist()
        model = indexer_order.router_order(biased, 6)
        ties += len(set(biased[i] for i in model)) < 6
        mismatches += model != indices[0].tolist()
    return {
        "rows": rows,
        "rows_with_ties_among_selected": ties,
        "mismatching_rows": mismatches,
        "model_matches_all": mismatches == 0,
    }


def candidate_rule(official, gen) -> dict:
    """model.select_candidate_blocks for one decode query vs indexer_order.candidate_mask."""
    out, all_ok = {}, True
    for width in (17, 1000, 16384, 16385, 20000, 65536, 131072, 1048576):
        compress_len = width
        levels = torch.randint(0, 30, (1, 1, width), generator=gen, device=DEVICE)
        logits = (levels.float() * 0.125).bfloat16()
        got = (
            official.select_candidate_blocks(logits, compress_len, 2048, 8)[0, 0]
            .cpu()
            .tolist()
        )
        model = indexer_order.candidate_mask(
            logits[0, 0].float().cpu().tolist(),
            compress_len,
            topk_blocks=2048,
            block_size=8,
        )
        ok = got == model
        out[f"W{width}"] = {"blocks_kept": sum(got[::8]), "matches": ok}
        all_ok = all_ok and ok
    out["all_match"] = all_ok
    return out


def einsum_column_sweep(gen, heads: int = 16) -> dict:
    """Where the official BF16 einsum's column-0 value changes with the row count t."""
    q = bf16_rows(gen, (1, 1, heads, 128))
    q[..., 3] = 2.0**14
    q[..., 123] = -(2.0**14)
    kv = bf16_rows(gen, (1, 1 << 20, 128))
    kv[..., 123] = kv[..., 3]
    classes, by_t = [], {}
    sweep = list(range(1, 4200)) + [2**e + d for e in range(12, 21) for d in (-1, 0, 1)]
    for t in sorted(set(sweep)):
        key = digest(torch.einsum("bshd,btd->bsht", q, kv[:, :t])[..., :1])
        if key not in classes:
            classes.append(key)
        by_t[t] = classes.index(key)
    even = {c for t, c in by_t.items() if t % 2 == 0}
    odd = {c for t, c in by_t.items() if t % 2 == 1 and t > 1}
    exceptions = [
        t for t, c in by_t.items() if t > 1 and c != by_t[2 if t % 2 == 0 else 3]
    ]
    return {
        "distinct_results_for_column_0": len(classes),
        "t1_class": by_t[1],
        "even_t_classes": sorted(even),
        "odd_t_classes": sorted(odd),
        "t_not_following_parity": exceptions[:100],
        "checked_t": len(by_t),
    }


def rules_tests(rec: Recorder, official, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    rec.run("head_sum_rule_h16", lambda: head_sum_rule(gen, 16))
    rec.run("head_sum_trees_h16", lambda: head_sum_trees_distinct(gen, 16))
    rec.run("head_sum_rule_h8", lambda: head_sum_rule(gen, 8, 2.0**8))
    rec.run("head_sum_trees_h8", lambda: head_sum_trees_distinct(gen, 8, 2.0**8))
    rec.run("index_weight_scale_rule", lambda: weight_scale_rule(gen))
    rec.run("bf16_all_reduce_rule", lambda: all_reduce_rule(gen))
    rec.run("r4_rule", lambda: r4_rule(gen))
    rec.run("topk_selection_rule", lambda: topk_selection_rule(gen))
    rec.run("topk_sorted_order_rule", lambda: topk_sorted_order_rule(gen))
    rec.run("router_rule", lambda: router_rule(official, gen))
    rec.run("candidate_rule", lambda: candidate_rule(official, gen))
    rec.run("index_einsum_column_sweep_h16", lambda: einsum_column_sweep(gen, 16))
    rec.run("index_einsum_column_sweep_h8", lambda: einsum_column_sweep(gen, 8))


# ------------------------------------------------------------ row invariance
def row_regimes(op, make_rows, m_values=M_VALUES, rows=PROBE_ROWS) -> dict:
    """op(batch[M, ...]) -> out[M, ...]; compares probe rows across M with M = 1."""
    probe = make_rows(rows)
    decode = [op(probe[r : r + 1].clone()) for r in range(rows)]
    per_m, classes = {}, []
    for m in m_values:
        repeat = (m + rows - 1) // rows
        batch = probe.repeat((repeat,) + (1,) * (probe.dim() - 1))[:m].clone()
        out = op(batch)
        covered = min(m, rows)
        eq = sum(bits_equal(out[r : r + 1], decode[r]) for r in range(covered))
        key = digest(out[:1])
        if key not in classes:
            classes.append(key)
        per_m[m] = {"rows": covered, "eq_decode": eq, "row0_regime": classes.index(key)}
    decode_equal = [m for m, row in per_m.items() if row["eq_decode"] == row["rows"]]
    return {
        "per_m": per_m,
        "decode_equal_m": decode_equal,
        "row_invariant": len(decode_equal) == len(per_m),
    }


def torch_tests(rec: Recorder, official, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    eps = 1e-20
    for dim in (5120, 1280, 512, 128):
        weight = (1 + 0.1 * torch.randn(dim, generator=gen, device=DEVICE)).bfloat16()

        def norm(x, dim=dim, weight=weight):
            module = official.RMSNorm(dim, eps).to(DEVICE)
            module.weight.data.copy_(weight)
            return module(x.unsqueeze(0)).squeeze(0)

        rec.run(
            f"rmsnorm_bf16_d{dim}",
            lambda norm=norm, dim=dim: row_regimes(
                norm, lambda r: bf16_rows(gen, (r, dim), 3.0)
            ),
        )
    rec.run(
        "hc_mean_square_d20480",
        lambda: row_regimes(
            lambda x: torch.rsqrt(x.square().mean(-1, keepdim=True) + eps),
            lambda r: bf16_rows(gen, (r, 20480)).float(),
        ),
    )
    for name, out, k in (
        ("hc_mix", 24, 20480),
        ("router", 384, 5120),
        ("compressor_r2_wkv", 512, 5120),
    ):
        weight = bf16_rows(gen, (out, k), 0.02).float()
        rec.run(
            f"linear_fp32_{name}_n{out}_k{k}",
            lambda weight=weight, k=k: row_regimes(
                lambda x: F.linear(x, weight), lambda r: bf16_rows(gen, (r, k)).float()
            ),
        )
    for name, out, k in (
        ("compressor_r1_wkv", 512, 5120),
        ("indexer_wk", 128, 512),
        ("weights_proj_rank", 16, 5120),
    ):
        weight = bf16_rows(gen, (out, k), 0.02)
        rec.run(
            f"linear_bf16_{name}_n{out}_k{k}",
            lambda weight=weight, k=k: row_regimes(
                lambda x: F.linear(x, weight), lambda r: bf16_rows(gen, (r, k))
            ),
        )
    wo_a = bf16_rows(gen, (4, 1024, 4096), 0.01)
    rec.run(
        "wo_a_einsum_bf16_rank_g4",
        lambda: row_regimes(
            lambda o: torch.einsum("bsgd,grd->bsgr", o.unsqueeze(0), wo_a).squeeze(0),
            lambda r: bf16_rows(gen, (r, 4, 4096)),
        ),
    )
    head = bf16_rows(gen, (64640, 5120), 0.02).float()
    rec.run(
        "head_fp32_rank_n64640",
        lambda: row_regimes(
            lambda x: F.linear(x.float(), head),
            lambda r: bf16_rows(gen, (r, 5120)),
            m_values=(1, 2, 4, 8, 16, 17, 32, 64),
        ),
    )


def tilelang_tests(rec: Recorder, official, kernel, seed: int) -> None:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    e8m0 = torch.float8_e8m0fnu

    def quant(x):
        y, s = kernel.act_quant(x, 32, "ue8m0", e8m0)
        return torch.cat([y.view(torch.uint8), s.view(torch.uint8)], dim=-1)

    rec.run(
        "tl_act_quant_5120_b32",
        lambda: row_regimes(quant, lambda r: bf16_rows(gen, (r, 5120), 3.0)),
    )

    def gemm8(x):
        y, s = kernel.act_quant(x, 32, "ue8m0", e8m0)
        return kernel.fp8_gemm(y, s, w8, s8, e8m0, block_size=32)

    w8 = bf16_rows(gen, (2304, 5120), 0.5).to(torch.float8_e4m3fn)
    s8 = torch.full((72, 160), 2.0**-8, device=DEVICE).to(e8m0)
    rec.run(
        "tl_fp8_gemm_n2304_k5120",
        lambda: row_regimes(gemm8, lambda r: bf16_rows(gen, (r, 5120))),
    )
    w4 = torch.randint(
        0, 256, (2304, 2560), generator=gen, device=DEVICE, dtype=torch.uint8
    ).view(torch.float4_e2m1fn_x2)
    s4 = torch.full((2304, 160), 2.0**-6, device=DEVICE).to(e8m0)

    def gemm4(x):
        y, s = kernel.act_quant(x, 32, "ue8m0", e8m0)
        return kernel.fp4_gemm(y, s, w4, s4, e8m0, act_block_size=32)

    rec.run(
        "tl_fp4_gemm_n2304_k5120",
        lambda: row_regimes(gemm4, lambda r: bf16_rows(gen, (r, 5120))),
    )
    heads, n = 16, 700
    kv = bf16_rows(gen, (1, n, 512))
    sink = torch.randn(heads, generator=gen, device=DEVICE, dtype=torch.float32)
    idx_rows = torch.stack(
        [
            torch.randperm(n, generator=gen, device=DEVICE)[:640]
            for _ in range(PROBE_ROWS)
        ]
    ).int()
    idx_rows[:, 600:] = -1

    def sparse(packed):
        m = packed.size(0)
        q = packed[:, : heads * 512].bfloat16().view(1, m, heads, 512)
        idx = packed[:, heads * 512 :].int().view(1, m, 640)
        return kernel.sparse_attn(q, kv, sink, idx, 512**-0.5).view(m, -1)

    def rows(r):
        q = bf16_rows(gen, (r, heads * 512)).float()
        return torch.cat(
            [q, idx_rows[torch.arange(r, device=DEVICE) % PROBE_ROWS].float()], dim=1
        )

    rec.run(
        "tl_sparse_attn_h16_query_rows",
        lambda: row_regimes(sparse, rows, m_values=(1, 2, 8, 16, 64)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="official root with inference/")
    parser.add_argument("output", type=Path, help="new JSON result file")
    parser.add_argument(
        "--groups", default="rules", help="comma list of rules,torch,tilelang"
    )
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument(
        "--device", default="cuda", help="cpu only smoke-tests the code paths"
    )
    parser.add_argument("--kernel-override", type=Path, help="CPU smoke tests only")
    parser.add_argument("--source-revision", choices=SOURCE_REVISIONS, default=REVISION)
    parser.add_argument("--only", default="", help="comma list of test-name prefixes")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output must be new")
    groups = set(args.groups.split(","))
    if not groups <= {"rules", "torch", "tilelang"}:
        raise ValueError("unknown probe group")
    global DEVICE, ONLY
    DEVICE = args.device
    ONLY = tuple(p for p in args.only.split(",") if p)
    torch.set_default_dtype(torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    official, kernel, provenance = load_official(
        args.model,
        kernel_override=args.kernel_override,
        source_revision=getattr(args, "source_revision", REVISION),
    )
    set_globals(official, torch, world=1, rank=0)
    torch.set_default_device(DEVICE)
    header = {
        "schema_version": 1,
        "kind": "deepseek-v41-official-rule-and-row-probe",
        "groups": sorted(groups),
        "seed": args.seed,
        "provenance": provenance,
        "environment": environment(torch),
    }

    def sink(results, complete=False):
        args.output.write_text(
            json.dumps(
                {**header, "complete": complete, "results": results},
                indent=1,
                sort_keys=True,
                default=str,
            )
            + "\n"
        )

    rec = Recorder(sink)
    if "rules" in groups:
        rules_tests(rec, official, args.seed)
    if "torch" in groups:
        torch_tests(rec, official, args.seed)
    if "tilelang" in groups:
        tilelang_tests(rec, official, kernel, args.seed)
    sink(rec.results, complete=True)
    np.seterr(all="ignore")


if __name__ == "__main__":
    main()
