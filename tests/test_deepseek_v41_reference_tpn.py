"""CPU checks of the world-N official reference (tpn.py, R4, the TP4 index head sum).

No official source and no model payloads: the rank world, the R4 reduction, the executable
order models of indexer_order.py and the MoE group-sum statement are exercised on random data.
The official-module checks (emulated TP4 == four real gloo ranks) are in
official_reference/test_reference.py and need DEEPSEEK_V41_OFFICIAL.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "runtime/experiments/deepseek_v41/official_reference"
)
sys.path.insert(0, str(REFERENCE))

import indexer_order  # noqa: E402
import tpn  # noqa: E402
from engine import rank_shard  # noqa: E402


def bf16(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32).bfloat16()


def bits(value: torch.Tensor) -> bytes:
    return value.contiguous().view(torch.uint8).numpy().tobytes()


class ReductionTests(unittest.TestCase):
    def special_rows(self, dtype):
        gen = torch.Generator().manual_seed(4)
        rows = [torch.randn(4096, generator=gen) * 8 for _ in range(4)]
        rows[0][:8] = torch.tensor([-0.0, -0.0, 0.0, float("inf"), 1.0, -1.0, 3.0, -0.0])
        rows[1][:8] = torch.tensor([-0.0, 0.0, -0.0, 1.0, -1.0, 1.0, -3.0, -0.0])
        rows[2][:8] = torch.tensor([-0.0, -0.0, -0.0, 2.0, 0.0, 0.0, 0.0, -0.0])
        rows[3][:8] = torch.tensor([-0.0, -0.0, -0.0, -1.0, 0.0, 0.0, 0.0, -0.0])
        return [r.to(dtype) for r in rows]

    def test_world2_is_reduce_pair(self):
        for dtype in (torch.float32, torch.bfloat16):
            a, b = self.special_rows(dtype)[:2]
            self.assertEqual(
                bits(tpn.reduce_ordered(torch, [a, b])), bits(tpn.reduce_pair(torch, a, b))
            )

    def test_fp32_is_the_rank_ordered_left_fold(self):
        parts = self.special_rows(torch.float32)
        got = tpn.reduce_ordered(torch, parts)
        x = [p.numpy() for p in parts]
        expected = ((x[0] + x[1]) + x[2]) + x[3]  # numpy float32: IEEE RN per add
        self.assertEqual(bits(got), expected.astype(np.float32).tobytes())
        other = ((x[3] + x[2]) + x[1]) + x[0]
        self.assertNotEqual(expected.tobytes(), other.tobytes())  # the order matters
        # column 0 is -0 on every rank (IEEE: stays -0); column 1 has one +0 (gives +0)
        self.assertTrue(torch.signbit(got[0]))
        self.assertFalse(torch.signbit(got[1]))

    def test_bf16_rounds_after_every_add(self):
        parts = self.special_rows(torch.bfloat16)
        got = tpn.reduce_ordered(torch, parts)
        acc = parts[0]
        for x in parts[1:]:
            acc = (acc.float() + x.float()).bfloat16()
        self.assertEqual(bits(got), bits(acc))
        model = indexer_order.bf16_r4([p.float().numpy() for p in parts])
        self.assertEqual(got.float().numpy().tobytes(), model.tobytes())
        once = (sum(p.float() for p in parts[1:]) + parts[0].float()).bfloat16()
        self.assertNotEqual(bits(got), bits(once))  # not one rounding of an FP32 sum
        two = indexer_order.bf16_r4([p.float().numpy() for p in parts[:2]])
        self.assertEqual(
            two.tobytes(),
            indexer_order.bf16_all_reduce(
                parts[0].float().numpy(), parts[1].float().numpy()
            ).tobytes(),
        )

    def test_embedding_value_plus_zeros_normalises_negative_zero(self):
        value = bf16([-0.0, 1.5, -2.0])
        zero = torch.zeros(3, dtype=torch.bfloat16)
        for owner in range(4):
            parts = [value if r == owner else zero for r in range(4)]
            got = tpn.reduce_ordered(torch, parts)
            self.assertEqual(bits(got), bits(bf16([0.0, 1.5, -2.0])), owner)

    def test_operand_checks(self):
        with self.assertRaises(tpn.RankFailure):
            tpn.reduce_ordered(torch, [torch.zeros(2), torch.zeros(3)])
        with self.assertRaises(tpn.RankFailure):
            tpn.reduce_ordered(torch, [torch.zeros(2, dtype=torch.float16)] * 4)


class RankWorldTests(unittest.TestCase):
    def world(self, size):
        world = tpn.RankWorld(torch, torch.device("cpu"), size=size, timeout=20)
        self.addCleanup(world.close)
        return world

    def test_default_world_is_two(self):
        world = self.world(2)
        self.assertEqual(tpn.RankWorld.__init__.__kwdefaults__["size"], 2)
        self.assertEqual(tpn.EmulatedDist(world).get_world_size(), 2)

    def test_four_ranks_run_cooperatively_in_rank_order(self):
        world = self.world(4)
        dist = tpn.EmulatedDist(world)
        log, active, overlap = [], [0], []
        lock = threading.Lock()
        seen = []
        world.observer = lambda kind, parts, result: seen.append(
            (kind, [p.clone() for p in parts], result.clone())
        )

        def task(rank):
            def note(event):
                with lock:
                    active[0] += 1
                    if active[0] != 1:
                        overlap.append(event)
                    log.append((rank, event))
                    active[0] -= 1

            note("start")
            x = torch.full((3,), float(rank + 1) / 3, dtype=torch.float32)
            dist.all_reduce(x)
            note("reduced")
            y = torch.full((2,), float(rank), dtype=torch.bfloat16)
            out = [torch.empty_like(y) for _ in range(4)]
            dist.all_gather(out, y)
            note("gathered")
            self.assertEqual(dist.get_rank(), rank)
            return x, torch.stack(out)

        results = world.run(*[lambda r=r: task(r) for r in range(4)])
        self.assertFalse(overlap)
        order = [rank for rank, _ in log]
        self.assertEqual(order, [0, 1, 2, 3] * 3)
        parts = [torch.full((3,), float(r + 1) / 3) for r in range(4)]
        expected = ((parts[0] + parts[1]) + parts[2]) + parts[3]
        for x, gathered in results:
            self.assertEqual(bits(x), bits(expected))
            self.assertEqual(gathered[:, 0].tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(world.collectives, 2)
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0][1]), 4)

    def test_mismatch_and_missing_collectives_fail_and_world_recovers(self):
        world = self.world(4)
        dist = tpn.EmulatedDist(world)

        def task(rank, kind_of):
            x = torch.zeros(2)
            kind = kind_of(rank)
            if kind == "reduce":
                dist.all_reduce(x)
            elif kind == "gather":
                dist.all_gather([torch.empty(2) for _ in range(4)], x)
            return rank

        cases = (
            (lambda r: "gather" if r == 2 else "reduce", "collective mismatch"),
            (lambda r: None if r == 3 else "reduce", "never ran"),
            (lambda r: "reduce" if r == 1 else None, "collective mismatch"),
        )
        for kind_of, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(tpn.RankFailure) as caught:
                    world.run(*[lambda r=r: task(r, kind_of) for r in range(4)])
                self.assertIn(message, str(caught.exception))
        self.assertEqual(world.run(*[lambda r=r: r for r in range(4)]), (0, 1, 2, 3))

    def test_task_error_is_reported_with_its_trace(self):
        world = self.world(4)
        dist = tpn.EmulatedDist(world)

        def task(rank):
            if rank == 2:
                raise ZeroDivisionError("rank 2 broke")
            dist.all_reduce(torch.zeros(1))

        with self.assertRaises(tpn.RankFailure) as caught:
            world.run(*[lambda r=r: task(r) for r in range(4)])
        self.assertIn("rank 2 broke", str(caught.exception))
        self.assertIsInstance(caught.exception.__cause__, ZeroDivisionError)
        with self.assertRaises(tpn.RankFailure):
            world.run(lambda: 0)  # one task for four ranks

    def test_unsupported_op_and_world(self):
        with self.assertRaises(tpn.RankFailure):
            tpn.RankWorld(torch, torch.device("cpu"), size=3)
        world = self.world(2)
        with self.assertRaises(tpn.RankFailure):
            tpn.EmulatedDist(world).all_reduce(torch.zeros(1), op="MAX")


class ShardTests(unittest.TestCase):
    def test_rank_shard_quarters(self):
        value = torch.arange(32, dtype=torch.float32).view(8, 4)
        for rank in range(4):
            self.assertTrue(
                torch.equal(rank_shard(value, (2, 4), rank, 4), value[2 * rank : 2 * rank + 2])
            )
        with self.assertRaises(ValueError):
            rank_shard(value, (3, 4), 0, 4)


# --------------------------------------------------------------------------------------
# An executable port of ATen/native/cuda/Reduce.cuh (setReduceConfig, thread_reduce_impl
# with vt0 = 4, block_x_reduce, block_y_reduce) for the decode-shaped Indexer head sum
# ``products.sum(dim=2)`` of a contiguous BF16 [1, 1, H, t] tensor (sum_functor<BFloat16,
# float>: FP32 accumulation, one RN to BF16 in project()).  Read from the torch 2.14.1
# header shipped in the wheel; the GPU-validated 16-head rules (long-context doc section 2)
# are reproduced by it, which is what makes its 8-head output a derivation.
def _last_pow2(n: int) -> int:
    return max(1, 1 << (int(n).bit_length() - 1))


def cuda_head_sum(products: np.ndarray, *, rewiden: bool = True) -> tuple[np.ndarray, dict]:
    heads, t = products.shape
    x = [products[h].astype(np.float32) for h in range(heads)]  # one column vector per head
    if t == 1:
        # [1,1,H,1] coalesces to one reduced dim: reduction on the fastest-striding dim.
        fastest, vec, dim0, dim1 = True, 1, heads, 1
        if dim0 >= 128:
            raise NotImplementedError("vectorize_input is not taken for H < 128")
    else:
        # reduced dim H (stride t) first, output dim t (stride 1): vectorize along output.
        fastest = False
        vec = 4 if t % 4 == 0 else 2 if t % 2 == 0 else 1  # get_output_vec_size
        dim0, dim1 = t // vec, heads
    max_threads = 512 // vec
    p0 = max_threads if dim0 >= max_threads else _last_pow2(dim0)
    p1 = max_threads if dim1 >= max_threads else _last_pow2(dim1)
    width = min(p0, 32)
    height = min(p1, max_threads // width)
    if rewiden:  # torch 2.14.1 set_block_dimension widens block.x again
        width = min(p0, max_threads // height)
    step_input, mult_x, mult_y = 1, 0, 0
    if fastest:
        mult_x, step_input = step_input, step_input * width
    values_per_thread = -(-heads // step_input)
    split = values_per_thread >= min(height * 16, 256)
    if split:
        mult_y, step_input = step_input, step_input * height
        if -(-heads // step_input) >= 256:
            raise NotImplementedError("global (multi-CTA) reduce")
    lanes = width if fastest else 1
    warps = height if split else 1
    zero = np.zeros_like(x[0])

    def thread(lane: int, warp: int) -> np.ndarray:
        idx, stride, acc = lane * mult_x + warp * mult_y, step_input, [zero] * 4
        while idx + 3 * stride < heads:
            acc = [(acc[i] + x[idx + i * stride]).astype(np.float32) for i in range(4)]
            idx += 4 * stride
        for i in range(4):
            if idx >= heads:
                break
            acc[i] = (acc[i] + x[idx]).astype(np.float32)
            idx += stride
        value = acc[0]
        for i in range(1, 4):
            value = (value + acc[i]).astype(np.float32)
        return value

    grid = [[thread(lane, warp) for lane in range(lanes)] for warp in range(warps)]
    if fastest:  # block_x_reduce: shared-memory halving above 32 lanes, then shuffles
        for row in grid:
            dim_x = lanes
            offset = dim_x // 2
            while dim_x > 32 and offset >= 32:
                for lane in range(offset):
                    row[lane] = (row[lane] + row[lane + offset]).astype(np.float32)
                offset //= 2
            dim_x = min(dim_x, 32)
            offset = dim_x >> 1
            while offset > 0:
                for lane in range(dim_x - offset):
                    row[lane] = (row[lane] + row[lane + offset]).astype(np.float32)
                offset >>= 1
    if split:  # block_y_reduce
        offset = warps // 2
        while offset > 0:
            for warp in range(offset):
                grid[warp][0] = (grid[warp][0] + grid[warp + offset][0]).astype(np.float32)
            offset //= 2
    config = {"fastest": fastest, "vec": vec, "block": (width, height), "split": split}
    return indexer_order.bf16_round(grid[0][0]), config


T_SWEEP = sorted(
    set(range(1, 80))
    | {127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513, 1023, 1024, 1025}
    | {2047, 2048, 2049, 4095, 4096, 8193, 16384, 16385, 65536, 65537}
)


def tie_products(rng, heads: int, t: int) -> np.ndarray:
    """bf16(relu(s) * w) with heads 0 and H-1 cancelling exactly (the GPU probe's trap;
    +-2^8 instead of +-2^16 so the small products are only partly absorbed)."""
    scores = indexer_order.bf16_round(rng.standard_normal((heads, t)).astype(np.float32) * 4)
    weights = indexer_order.bf16_round(rng.standard_normal(heads).astype(np.float32) * 2.0**-6)
    scores[heads - 1] = scores[0]
    weights[0], weights[heads - 1] = 2.0**8, -(2.0**8)
    return indexer_order.relu_weight_products(scores, weights)


class IndexHeadSumTests(unittest.TestCase):
    def check(self, heads: int, expected_orders: set):
        rng = np.random.default_rng(heads)
        orders, discriminated = set(), set()
        for t in T_SWEEP:
            order = indexer_order.index_head_sum_order(t, heads)
            orders.add(order)
            for _ in range(200 if t == 1 else 3 if t < 4096 else 1):
                products = tie_products(rng, heads, t)
                model = indexer_order.index_head_sum(products, order)
                for rewiden in (True, False):  # torch 2.14.1 and the 2.13 block shape
                    port, _ = cuda_head_sum(products, rewiden=rewiden)
                    self.assertEqual(port.tobytes(), model.tobytes(), (heads, t, order))
                for other in ("lanes", "ilp4"):
                    if other != order and (
                        indexer_order.index_head_sum(products, other).tobytes()
                        != model.tobytes()
                    ):
                        discriminated.add((order, other))
        self.assertEqual(orders, expected_orders)
        # the trap data tells the two trees apart (the check above is not vacuous)
        self.assertEqual(discriminated, {("lanes", "ilp4"), ("ilp4", "lanes")})

    def test_sixteen_heads_reproduce_the_gpu_validated_rules(self):
        self.check(16, {"lanes", "ilp4"})

    def test_eight_heads(self):
        self.check(8, {"lanes", "ilp4"})
        self.assertEqual(indexer_order.index_head_sum_order(1, 8), "lanes")
        for t in (2, 3, 513, 1 << 20):
            self.assertEqual(indexer_order.index_head_sum_order(t, 8), "ilp4")

    def test_eight_head_trees_written_out(self):
        rng = np.random.default_rng(1)
        p = indexer_order.bf16_round(rng.standard_normal((8, 5)).astype(np.float32))
        f = np.float32
        lanes = [f(0) + f(v) for v in p[:, 0]]
        for h in range(4):
            lanes[h] = f(lanes[h] + lanes[h + 4])
        for h in range(2):
            lanes[h] = f(lanes[h] + lanes[h + 2])
        self.assertEqual(
            indexer_order.index_head_sum(p[:, :1], "lanes").tobytes(),
            indexer_order.bf16_round(np.array([f(lanes[0] + lanes[1])])).tobytes(),
        )
        acc = [(f(0) + p[i]).astype(f) + p[i + 4] for i in range(4)]
        tree = ((acc[0] + acc[1]).astype(f) + acc[2]).astype(f) + acc[3]
        self.assertEqual(
            indexer_order.index_head_sum(p, "ilp4").tobytes(),
            indexer_order.bf16_round(tree.astype(f)).tobytes(),
        )

    def test_index_score_reduction_at_world_four(self):
        """per-rank 8-head sums, then R4 in BF16 (the reference's arithmetic, as numbers)."""
        rng = np.random.default_rng(9)
        heads = [tie_products(rng, 8, 700) for _ in range(4)]
        partial = [indexer_order.index_head_sum(h) for h in heads]
        score = indexer_order.index_score(heads)
        self.assertEqual(score.tobytes(), indexer_order.bf16_r4(partial).tobytes())
        torch_r4 = tpn.reduce_ordered(torch, [torch.from_numpy(p).bfloat16() for p in partial])
        self.assertEqual(torch_r4.float().numpy().tobytes(), score.tobytes())


class MoeGroupSumTests(unittest.TestCase):
    def test_group_ranges_are_ep_ownership(self):
        self.assertEqual(tpn.expert_owner(0, 384, 4), 0)
        self.assertEqual(tpn.expert_owner(95, 384, 4), 0)
        self.assertEqual(tpn.expert_owner(96, 384, 4), 1)
        self.assertEqual(tpn.expert_owner(383, 384, 4), 3)
        self.assertEqual(tpn.expert_owner(191, 384, 2), 0)
        self.assertEqual(tpn.expert_owner(192, 384, 2), 1)

    def test_routed_sum_is_r4_of_group_sums(self):
        gen = torch.Generator().manual_seed(3)
        ids = [383, 7, 96, 95, 200, 191]
        outputs = [(torch.randn(64, generator=gen) * 10).bfloat16() for _ in ids]
        outputs[1][:4] = -0.0
        groups = tpn.expert_group_sums(torch, ids, outputs, n_experts=384, world=4)
        self.assertEqual([g.dtype for g in groups], [torch.float32] * 4)
        # group g: ascending expert id over [96 g, 96 g + 96), FP32 adds from +0
        expect = [torch.zeros(64) for _ in range(4)]
        for expert, value in sorted(zip(ids, outputs), key=lambda p: p[0]):
            g = expert // 96
            expect[g] = expect[g] + value.float()
        for a, b in zip(groups, expect):
            self.assertEqual(bits(a), bits(b))
        self.assertFalse(torch.signbit(groups[0][:4]).any())  # +0 start: -0 -> +0
        routed = tpn.reduce_ordered(torch, groups)
        self.assertEqual(
            bits(routed), bits(((expect[0] + expect[1]) + expect[2]) + expect[3])
        )
        # world 2: the same statement with groups [0, 192), [192, 384)
        two = tpn.expert_group_sums(torch, ids, outputs, n_experts=384, world=2)
        self.assertEqual(len(two), 2)


class CompareTracesWorldTests(unittest.TestCase):
    def fake(self, root: Path, world: int, extra: bool = False) -> Path:
        (root / "layers" / "L00").mkdir(parents=True)
        (root / "final").mkdir()
        (root / "layers" / "L00" / "hidden_out.sha256").write_bytes(b"\x01" * 32)
        roles = {"L00/hidden_out.sha256": {"kind": "row_sha256", "rows": 1}}
        if extra:
            (root / "layers" / "L00" / "rank3_moe_partial.sha256").write_bytes(b"\x02" * 32)
            roles["L00/rank3_moe_partial.sha256"] = {"kind": "row_sha256", "rows": 1}
        receipt = {
            "world": world,
            "ranks": list(range(world)),
            "tokens_sha256": "x",
            "generated": [1],
            "row_positions": [0, 1],
            "roles": roles,
        }
        (root / "receipt.json").write_text(json.dumps(receipt))
        return root

    def run_compare(self, a: Path, b: Path) -> tuple[int, dict]:
        out = a.parent / f"report-{a.name}-{b.name}.json"
        result = subprocess.run(
            [sys.executable, str(REFERENCE / "compare_traces.py"), str(a), str(b), "--json", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode, json.loads(out.read_text())

    def test_world_is_reported_and_gates_equality(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            w4 = self.fake(root / "w4", 4, extra=True)
            w4b = self.fake(root / "w4b", 4)
            w2 = self.fake(root / "w2", 2)
            code, report = self.run_compare(w4, w4b)
            self.assertEqual(code, 0)
            self.assertEqual(report["world"], [4, 4])
            self.assertEqual(report["roles_only_in_a"], ["L00/rank3_moe_partial.sha256"])
            code, report = self.run_compare(w4, w2)
            self.assertEqual(code, 1)
            self.assertFalse(report["same_world"])


if __name__ == "__main__":
    unittest.main()
