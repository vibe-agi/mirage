"""CPU checks of the reference generator's orchestration (no TileLang, no GPU).

A pure-Torch stand-in for the official kernel.py and a tiny random checkpoint
with the official tensor names let the *official* model.py run on CPU.  The
tests prove that the layer-major engine, its state hand-off, lazy Experts,
greedy loop and trace canonicalization reproduce the official token-major
``Transformer.forward`` loop bit for bit (stepwise and literal prefill), and
that receipts are deterministic.  Numerical acceptance of the real model is
separate (GPU runs against frozen references).

Needs the pinned official source: set DEEPSEEK_V4_OFFICIAL to a directory with
inference/model.py (e.g. the checkpoint root); those tests skip otherwise.
Run: PYTHONPATH=<torch> python3 test_reference.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reference
from official_source import load_official, set_globals

STUB_KERNEL = r'''
"""Pure-Torch CPU stand-in for the official TileLang kernel.py (tests only)."""
import torch

FE8M0 = "float8_e8m0fnu"
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _to_float(scale):
    if scale.dtype == torch.float8_e8m0fnu:
        return torch.exp2(scale.view(torch.uint8).float() - 127)
    return scale.float()


def _to_scale(value, dtype):
    if dtype == torch.float8_e8m0fnu:
        exponent = torch.round(torch.log2(value)).clamp(-127, 127) + 127
        return exponent.to(torch.uint8).view(torch.float8_e8m0fnu)
    return value.to(dtype)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    n = x.size(-1)
    z = x.contiguous()
    blocks = z.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    if scale_fmt is not None:
        s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    else:
        s = amax / 448.0
    q = (blocks / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s).to(x.dtype).reshape(z.shape))
        return x
    return q.reshape(z.shape), _to_scale(s.squeeze(-1), scale_dtype).reshape(
        *z.shape[:-1], n // block_size)


def fp4_act_quant(x, block_size=32, inplace=False):
    assert inplace
    n = x.size(-1)
    z = x.contiguous()
    blocks = z.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0 ** -126)
    s = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    v = (blocks / s).clamp(-6.0, 6.0)
    q = FP4_GRID[(v.abs().unsqueeze(-1) - FP4_GRID).abs().argmin(-1)] * torch.sign(v)
    x.copy_((q * s).to(x.dtype).reshape(z.shape))
    return x


def _dequant_rows(a, a_s, group=128):
    k = a.size(-1)
    m = a.numel() // k
    return (a.float().reshape(m, k // group, group) *
            _to_float(a_s).reshape(m, k // group, 1)).reshape(m, k)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
    k, n = a.size(-1), b.size(0)
    scale = _to_float(b_s).repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    c = _dequant_rows(a, a_s) @ (b.float() * scale).t()
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
    k, n = a.size(-1), b.size(0)
    raw = b.view(torch.uint8)
    w = torch.stack([FP4_TABLE[(raw & 0x0F).long()], FP4_TABLE[(raw >> 4).long()]],
                    dim=-1).reshape(n, k) * _to_float(b_s).repeat_interleave(32, 1)
    c = _dequant_rows(a, a_s) @ w.t()
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    b = q.size(0)
    idx = topk_idxs.long()
    valid = idx >= 0
    gathered = kv[torch.arange(b)[:, None, None], idx.clamp(min=0)]
    gathered = torch.where(valid[..., None], gathered, torch.zeros_like(gathered)).float()
    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), gathered) * softmax_scale
    scores = scores.masked_fill(~valid[:, :, None, :], float("-inf"))
    top = scores.amax(-1, keepdim=True)
    e = torch.exp(scores - top)
    denom = e.sum(-1, keepdim=True) + torch.exp(attn_sink.float()[None, None, :, None] - top)
    return torch.einsum("bmhk,bmkd->bmhd", e / denom, gathered).to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = mixes[..., 2 * hc:].unflatten(-1, (hc, hc)) * hc_scale[2] + hc_base[2 * hc:].view(hc, hc)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
'''

STUB_HADAMARD = r'''
import torch


def hadamard_transform(x, scale=1.0):
    n = x.size(-1)
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.size(0) < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return ((x.float() @ h) * scale).to(x.dtype)
'''

TINY_CONFIG = {
    "vocab_size": 512, "dim": 256, "moe_inter_dim": 128, "n_layers": 4, "n_hash_layers": 1,
    "n_mtp_layers": 1, "dspark_block_size": 0, "dspark_noise_token_id": 0,
    "dspark_target_layer_ids": [], "dspark_markov_rank": 16, "n_heads": 16,
    "n_routed_experts": 8, "n_shared_experts": 1, "n_activated_experts": 2,
    "score_func": "sqrtsoftplus", "route_scale": 1.5, "swiglu_limit": 10.0, "q_lora_rank": 128,
    "head_dim": 128, "rope_head_dim": 64, "o_groups": 4, "o_lora_rank": 128, "window_size": 8,
    "original_seq_len": 16, "rope_theta": 10000, "rope_factor": 4, "beta_fast": 32,
    "beta_slow": 1, "index_n_heads": 4, "index_head_dim": 64, "index_topk": 4, "hc_mult": 4,
    "hc_sinkhorn_iters": 20, "dtype": "fp8", "scale_fmt": "ue8m0", "expert_dtype": "fp4",
    "compress_rope_theta": 160000, "compress_ratios": [0, 4, 8, 4, 0],
}


OFFICIAL_TP2_LOOP = r'''
"""Unmodified official Transformer under torchrun (gloo), convert.py sharding."""
import json, sys
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0, sys.argv[1])
import reference
from official_source import load_official
from test_reference import TINY_CONFIG

root, output, stub = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
tokens, decode = json.loads(sys.argv[5]), int(sys.argv[6])
dist.init_process_group("gloo")
rank = dist.get_rank()
official, _, _ = load_official(root, output.parent / f"stage-tp2-{rank}", kernel_override=stub)
torch.set_default_dtype(torch.bfloat16)
args = official.ModelArgs(**{**TINY_CONFIG, "max_batch_size": 1, "max_seq_len": 64,
                             "temperature": 0.0})
with torch.device("cpu"):
    model = official.Transformer(args)
ckpt = reference.Checkpoint(root)
with torch.no_grad():
    for name, param in model.named_parameters():
        if name.endswith("attn.wo_a.weight"):
            value = reference.fold_wo_a(ckpt.sharded(name, 2, rank),
                                        ckpt.sharded(name.replace("weight", "scale"), 2, rank))
        else:
            value = ckpt.sharded(name, 2, rank)
            if param.dtype == torch.float4_e2m1fn_x2:
                value = value.view(torch.float4_e2m1fn_x2)
        param.data.copy_(value)
ids = torch.tensor([tokens])
logits_by_step, generated = [], []
for p in range(len(tokens)):
    out, logits, _ = model.forward(ids[:, p:p + 1], p)
logits_by_step.append(logits.float().flatten())
generated.append(int(out.item()))
for step in range(decode):
    out, logits, _ = model.forward(torch.tensor([[generated[-1]]]), len(tokens) + step)
    logits_by_step.append(logits.float().flatten())
    generated.append(int(out.item()))
if rank == 0:
    torch.save({"generated": generated, "logits": logits_by_step}, output)
dist.destroy_process_group()
'''


def official_root() -> Path | None:
    value = os.environ.get("DEEPSEEK_V4_OFFICIAL")
    if value and (Path(value) / "inference" / "model.py").exists():
        return Path(value)
    return None


def checkpoint_tensor(name: str, param: torch.nn.Parameter, generator) -> dict[str, torch.Tensor]:
    """HF-checkpoint image of one official parameter (random, well scaled)."""
    shape = tuple(param.shape)

    def randn(*size, scale=1.0):
        return torch.randn(size, generator=generator, dtype=torch.float32) * scale
    if name.endswith("attn.wo_a.weight"):
        # Checkpoint keeps FP8 + UE8M0 128x128 blocks; the model folds to BF16.
        weight = randn(*shape, scale=0.5).to(torch.float8_e4m3fn)
        exponent = torch.randint(118, 122, (shape[0] // 128, shape[1] // 128), generator=generator)
        return {name: weight, name.replace("weight", "scale"):
                exponent.to(torch.uint8).view(torch.float8_e8m0fnu)}
    if param.dtype == torch.float4_e2m1fn_x2:
        return {name: torch.randint(0, 256, shape, generator=generator,
                                    dtype=torch.uint8).view(torch.int8)}
    if param.dtype == torch.float8_e4m3fn:
        return {name: randn(*shape, scale=0.5).to(torch.float8_e4m3fn)}
    if param.dtype == torch.float8_e8m0fnu:
        exponent = torch.randint(118, 122, shape, generator=generator)
        if ".experts." in name and "shared" not in name:
            exponent = torch.randint(121, 124, shape, generator=generator)
        return {name: exponent.to(torch.uint8).view(torch.float8_e8m0fnu)}
    if name.endswith("tid2eid"):
        rows = [torch.randperm(TINY_CONFIG["n_routed_experts"], generator=generator)
                [:shape[1]] for _ in range(shape[0])]
        return {name: torch.stack(rows).to(torch.int64)}
    if "norm" in name:
        return {name: (1 + 0.1 * randn(*shape)).bfloat16()}
    if name.endswith(("hc_attn_scale", "hc_ffn_scale", "hc_head_scale")):
        return {name: 0.3 + 0.2 * torch.rand(shape, generator=generator, dtype=torch.float32)}
    if "hc_" in name:
        return {name: randn(*shape, scale=0.02)}
    if name.endswith(("attn_sink", "ape", "gate.bias")):
        return {name: randn(*shape, scale=0.1)}
    if param.dtype == torch.float32 or param.dtype == torch.bfloat16:
        scale = 1.0 if name == "embed.weight" else 0.05
        return {name: randn(*shape, scale=scale).bfloat16()}
    raise AssertionError(f"unhandled parameter {name} {param.dtype}")


def make_tiny_root(directory: Path, source: Path, stub_kernel: Path) -> Path:
    root = directory / "tiny-v4"
    (root / "inference").mkdir(parents=True)
    shutil.copy(source / "inference" / "model.py", root / "inference" / "model.py")
    (root / "inference" / "kernel.py").write_text("raise ImportError('use --kernel-override')\n")
    (root / "inference" / "config.json").write_text(json.dumps(TINY_CONFIG))
    (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v4_tiny_test"}))
    official, _, _ = load_official(root, directory / "stage-make", kernel_override=stub_kernel)
    set_globals(official, torch, world=1, rank=0)
    torch.set_default_dtype(torch.bfloat16)
    args = official.ModelArgs(**{**TINY_CONFIG, "max_batch_size": 1, "max_seq_len": 64})
    with torch.device("cpu"):
        model = official.Transformer(args)
    generator = torch.Generator().manual_seed(20260929)
    tensors: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        tensors.update(checkpoint_tensor(name, param, generator))
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(root / "model-00001.safetensors"))
    (root / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {name: "model-00001.safetensors" for name in tensors}}))
    return root


class OfficialLoop:
    """The unmodified official Transformer, loaded like convert.py + load_model."""

    def __init__(self, root: Path, stage: Path, stub_kernel: Path, max_seq: int):
        self.official, _, _ = load_official(root, stage, kernel_override=stub_kernel)
        official = self.official
        torch.set_default_dtype(torch.bfloat16)
        args = official.ModelArgs(**{**TINY_CONFIG, "max_batch_size": 1, "max_seq_len": max_seq,
                                     "temperature": 0.0})
        with torch.device("cpu"):
            self.model = official.Transformer(args)
        ckpt = reference.Checkpoint(root)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name.endswith("attn.wo_a.weight"):
                    value = reference.fold_wo_a(ckpt.tensor(name),
                                                ckpt.tensor(name.replace("weight", "scale")))
                else:
                    value = ckpt.tensor(name)
                    if param.dtype == torch.float4_e2m1fn_x2:
                        value = value.view(torch.float4_e2m1fn_x2)
                param.data.copy_(value)

    def run(self, tokens: list[int], decode: int, prefill: bool):
        ids = torch.tensor([tokens])
        logits_by_step, generated = [], []
        self.prompt_argmax = []
        if prefill:
            out, logits, _ = self.model.forward(ids, 0)
        else:
            for p in range(len(tokens)):
                out, logits, _ = self.model.forward(ids[:, p:p + 1], p)
                self.prompt_argmax.append(int(out.item()))
        logits_by_step.append(logits.float())
        generated.append(int(out.item()))
        for step in range(decode):
            position = len(tokens) + step
            out, logits, _ = self.model.forward(torch.tensor([[generated[-1]]]), position)
            logits_by_step.append(logits.float())
            generated.append(int(out.item()))
        return generated, logits_by_step


class PureLogicTests(unittest.TestCase):
    def test_convert_sharding_rules(self):
        self.assertEqual(reference.tp_key("layers.2.attn.wq_b.weight"), "wq_b")
        self.assertEqual(reference.tp_key("layers.2.attn.indexer.wq_b.scale"), "wq_b")
        self.assertEqual(reference.tp_key("layers.2.attn.attn_sink"), "attn_sink")
        self.assertEqual(reference.tp_key("layers.2.hc_attn_fn"), "hc_attn_fn")
        self.assertEqual(reference.tp_key("layers.2.attn.compressor.ape"), "ape")
        self.assertEqual(reference.tp_key("layers.0.ffn.gate.tid2eid"), "gate")
        self.assertEqual(reference.TP_DIM.get(reference.tp_key("layers.3.attn.wo_b.weight")), 1)
        self.assertIsNone(reference.TP_DIM.get(reference.tp_key(
            "layers.3.ffn.shared_experts.w1.weight")))
        self.assertEqual(reference.TP_DIM.get(reference.tp_key(
            "layers.2.attn.indexer.weights_proj.weight")), 0)

    def test_fold_wo_a_matches_convert(self):
        weight = (torch.randn(256, 384) * 0.5).to(torch.float8_e4m3fn)
        scale = torch.randint(118, 122, (2, 3)).to(torch.uint8).view(torch.float8_e8m0fnu)
        folded = reference.fold_wo_a(weight, scale)
        expected = torch.empty(256, 384)
        for i in range(256):
            for j in range(384):
                expected[i, j] = weight[i, j].float() * scale[i // 128, j // 128].float()
        self.assertTrue(torch.equal(folded, expected.bfloat16()))

    def test_topk_order_model_properties(self):
        import random

        from indexer_order import indexer_topk, topk_order
        rng = random.Random(7)
        for length in (1, 2, 5, 31, 32, 33, 128, 129, 700):
            for _ in range(20):
                scores = [rng.choice((-1.0, 0.0, 0.25, 0.5, 2.0)) for _ in range(length)]
                k = min(512, length)
                order = topk_order(scores, k)
                values = [scores[i] for i in order]
                self.assertEqual(values, sorted(values, reverse=True))
                threshold = values[-1]
                strict = [i for i in range(length) if scores[i] > threshold]
                ties = [i for i in range(length) if scores[i] == threshold]
                self.assertEqual(sorted(order), sorted(strict + ties[:k - len(strict)]))
                if k > 32:  # stable sorts: ties keep ascending index
                    for a, b in zip(order, order[1:]):
                        if scores[a] == scores[b]:
                            self.assertLess(a, b)
        # k <= 32 ties follow the bitonic network, not index order.
        self.assertEqual(topk_order([1.0] * 5, 5), [1, 0, 2, 4, 3])
        self.assertEqual(indexer_topk([0.5] * 10, position=10), [1, 0])
        self.assertEqual(indexer_topk([0.5] * 10, position=2), [])

    def test_index_head_sum_order_matches_gb10(self):
        import numpy as np
        from indexer_order import bf16_round, index_head_sum, index_head_sum_order
        # Reduction trees identified on GB10 (probe v1 `index_head_sum_h64/h32`).
        for t in (3, 4, 16, 17, 64, 100, 513):
            self.assertEqual(index_head_sum_order(t, 64), "ilp4", t)
        for t in (128, 256, 1000, 2048, 8192, 65536):
            self.assertEqual(index_head_sum_order(t, 64), "ysplit4", t)
        for t in (3, 16, 128, 256, 1000, 65536):
            self.assertEqual(index_head_sum_order(t, 32), "ilp4", t)
        self.assertEqual(index_head_sum_order(1, 64), "lanes")
        # The trees really differ: +-2^16 cancelling heads expose the association.
        rng = np.random.default_rng(3)
        products = rng.standard_normal((64, 128)).astype(np.float32)
        products[0], products[1] = 65536.0, -65536.0
        acc = [np.zeros(128, dtype=np.float32) for _ in range(4)]
        for h in range(64):
            acc[h % 4] = (acc[h % 4] + products[h]).astype(np.float32)
        ilp4 = (((acc[0] + acc[1]) + acc[2]) + acc[3]).astype(np.float32)
        self.assertFalse(np.array_equal(index_head_sum(products), bf16_round(ilp4)))
        self.assertTrue(np.array_equal(index_head_sum(products[:, :127]),
                                       bf16_round(ilp4[:127])))

    def test_canonical_indices(self):
        canonical = reference.TraceWriter.canonical_indices
        # decode at position 10 (ring window 8): slots hold positions 3..10
        topk = torch.tensor([[[3, 4, 5, 6, 7, 0, 1, 2, 8 + 0, 8 + 1, -1]]], dtype=torch.int32)
        (row,) = canonical(topk, 10, 1, 8)
        self.assertEqual(row.tolist(), [8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1])
        # prefill from zero with 2 rows: window indices are positions, compressed start at 2
        topk = torch.tensor([[[0, -1, 2], [0, 1, 3]]], dtype=torch.int32)
        rows = canonical(topk, 0, 2, 8)
        self.assertEqual([r.tolist() for r in rows], [[1, 1, 0, 0], [2, 1, 0, 1, 1]])


@unittest.skipIf(official_root() is None, "DEEPSEEK_V4_OFFICIAL not set")
class OfficialOrchestrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = Path(tempfile.mkdtemp(prefix="v4-reference-test-"))
        cls.stub = cls.directory / "stub_kernel.py"
        cls.stub.write_text(STUB_KERNEL)
        hadamard = cls.directory / "stub_modules" / "fast_hadamard_transform"
        hadamard.mkdir(parents=True)
        (hadamard / "__init__.py").write_text(STUB_HADAMARD)
        sys.path.insert(0, str(cls.directory / "stub_modules"))
        cls.root = make_tiny_root(cls.directory, official_root(), cls.stub)
        cls.tokens = [5, 17, 3, 99, 250, 7, 7, 7, 64, 511, 2, 3, 400, 12, 13, 14, 15, 16, 301, 44,
                      1, 9, 8, 7]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def run_tool(self, name: str, *extra: str) -> Path:
        output = self.directory / name
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.directory / "stub_modules")] + sys.path[1:])
        env["OMP_NUM_THREADS"] = "1"
        command = [sys.executable, str(HERE / "reference.py"), str(self.root), str(output),
                   "--device", "cpu", "--kernel-override", str(self.stub),
                   "--config-override", json.dumps({"temperature": 0.0}), *extra]
        result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        return output

    def logits(self, output: Path, step: int) -> torch.Tensor:
        data = (output / "final" / f"step-{step:05d}.logits.bin").read_bytes()
        return torch.frombuffer(bytearray(data), dtype=torch.float32)

    def test_stepwise_layer_major_equals_official_token_loop(self):
        tokens = ",".join(map(str, self.tokens))
        output = self.run_tool("stepwise", "--tokens", tokens, "--decode", "3",
                               "--max-seq-len", "64", "--dump-layers", "1,2", "--all-logits")
        loop = OfficialLoop(self.root, self.directory / "stage-loop", self.stub, 64)
        generated, logits = loop.run(self.tokens, 3, prefill=False)
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual(receipt["generated"], generated)
        forced = receipt["steps"][0]["teacher_forced"]
        self.assertEqual([row["argmax"] for row in forced], loop.prompt_argmax[:-1])
        for step, value in enumerate(logits):
            self.assertTrue(torch.equal(self.logits(output, step), value.flatten()), step)
        # Per-layer state after the whole schedule equals the official buffers.
        for layer, block in enumerate(loop.model.layers):
            for name, value in block.named_buffers():
                if name.endswith(reference.STATE_SUFFIXES):
                    data = (output / "state" / f"L{layer:02d}" / f"{name}.bin").read_bytes()
                    self.assertEqual(data, reference.raw(value), f"L{layer} {name}")
        # Canonical index rows: window order and causal compressed counts.
        blob = torch.frombuffer(bytearray((output / "layers" / "L02" / "indices_canonical.bin")
                                          .read_bytes()), dtype=torch.int32).tolist()
        at, position = 0, 0
        while at < len(blob):
            nwin, ncomp = blob[at], blob[at + 1]
            win = blob[at + 2:at + 2 + nwin]
            comp = blob[at + 2 + nwin:at + 2 + nwin + ncomp]
            self.assertEqual(win, list(range(max(0, position - 7), position + 1)))
            self.assertEqual(comp, list(range((position + 1) // 8)))
            at += 2 + nwin + ncomp
            position += 1
        self.assertEqual(position, len(self.tokens) + 3)

    def test_prefill_mode_equals_official_prefill(self):
        tokens = ",".join(map(str, self.tokens))
        output = self.run_tool("prefill", "--tokens", tokens, "--decode", "2",
                               "--prompt-mode", "prefill", "--max-seq-len", "64")
        loop = OfficialLoop(self.root, self.directory / "stage-prefill", self.stub, 64)
        generated, logits = loop.run(self.tokens, 2, prefill=True)
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual(receipt["generated"], generated)
        for step, value in enumerate(logits):
            self.assertTrue(torch.equal(self.logits(output, step), value.flatten()), step)

    def test_tp2_resident_equals_official_tp2_loop(self):
        """--tp2 (gloo on CPU) vs the official Transformer under torchrun."""
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.directory / "stub_modules"), str(HERE)] + sys.path[1:])
        env["OMP_NUM_THREADS"] = "1"
        tokens = self.tokens[:12]
        output = self.directory / "tp2-tool"
        run = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
        tool = subprocess.run(run + ["--master-port", "29631", str(HERE / "reference.py"),
                                     str(self.root), str(output), "--tp2", "--dist-backend",
                                     "gloo", "--device", "cpu", "--kernel-override",
                                     str(self.stub), "--tokens", ",".join(map(str, tokens)),
                                     "--decode", "2", "--max-seq-len", "64"],
                              env=env, capture_output=True, text=True, check=False)
        self.assertEqual(tool.returncode, 0, tool.stderr[-4000:])
        loop_script = self.directory / "official_tp2_loop.py"
        loop_script.write_text(OFFICIAL_TP2_LOOP)
        expected = self.directory / "tp2-official.pt"
        loop = subprocess.run(run + ["--master-port", "29632", str(loop_script), str(HERE),
                                     str(self.root), str(expected), str(self.stub),
                                     json.dumps(tokens), "2"],
                              env=env, capture_output=True, text=True, check=False)
        self.assertEqual(loop.returncode, 0, loop.stderr[-4000:])
        reference_run = torch.load(expected)
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual(receipt["generated"], reference_run["generated"])
        self.assertEqual(receipt["world"], 2)
        for step, value in enumerate(reference_run["logits"]):
            self.assertTrue(torch.equal(self.logits(output, step), value), step)

    def test_segmented_full_model_equals_single_run(self):
        # A full-model reference split into bounded jobs: layers 0-1, then 2-3 fed
        # with the first segment's L01 hidden_out rows, must equal one run.
        tokens = ",".join(map(str, self.tokens[:12]))
        whole = self.run_tool("seg-whole", "--tokens", tokens, "--max-seq-len", "64",
                              "--all-logits")
        first = self.run_tool("seg-first", "--tokens", tokens, "--layers", "0-1",
                              "--max-seq-len", "64", "--dump-layers", "1")
        second = self.run_tool("seg-second", "--tokens", tokens, "--layers", "2-3",
                               "--max-seq-len", "64", "--all-logits", "--input-hidden",
                               str(first / "layers" / "L01" / "hidden_out.bin"))
        a = json.loads((whole / "receipt.json").read_text())
        b = json.loads((second / "receipt.json").read_text())
        self.assertTrue(b["has_head"])
        self.assertEqual(a["generated"], b["generated"])
        self.assertEqual(a["steps"][0]["teacher_forced"], b["steps"][0]["teacher_forced"])
        self.assertTrue(torch.equal(self.logits(whole, 0), self.logits(second, 0)))
        for layer in ("L02", "L03"):
            for path in (whole / "state" / layer).iterdir():
                self.assertEqual(path.read_bytes(),
                                 (second / "state" / layer / path.name).read_bytes(), path.name)

    def test_pinned_indexer_score_hook(self):
        # Contract R-idx plumbing: the hook replaces exactly the Indexer einsum.
        same = self.directory / "score_same.py"
        same.write_text("import torch\n\ndef score(q, kv):\n"
                        "    return torch.einsum('bshd,btd->bsht', q, kv)\n")
        zero = self.directory / "score_zero.py"
        zero.write_text("import torch\n\ndef score(q, kv):\n"
                        "    return torch.einsum('bshd,btd->bsht', q, kv) * 0\n")
        tokens = ",".join(map(str, self.tokens))
        base = self.run_tool("score-base", "--tokens", tokens, "--max-seq-len", "64")
        hooked = self.run_tool("score-same", "--tokens", tokens, "--max-seq-len", "64",
                               "--indexer-score-lib", str(same))
        zeroed = self.run_tool("score-zero", "--tokens", tokens, "--max-seq-len", "64",
                               "--indexer-score-lib", str(zero))
        receipt = json.loads((hooked / "receipt.json").read_text())
        self.assertEqual(receipt["indexer_score"]["kind"], "pinned (R-idx)")
        self.assertGreater(receipt["indexer_score"]["calls"], 0)
        compare = [sys.executable, str(HERE / "compare_traces.py")]
        equal = subprocess.run(compare + [str(base), str(hooked)], capture_output=True,
                               text=True, check=False)
        self.assertEqual(equal.returncode, 0, equal.stdout + equal.stderr)
        differ = subprocess.run(compare + [str(base), str(zeroed)], capture_output=True,
                                text=True, check=False)
        self.assertEqual(differ.returncode, 1, differ.stdout + differ.stderr)
        self.assertIn("indices.sha256",
                      json.loads(differ.stdout)["mismatching_roles_by_layer"].get("L01", []))

    def test_layer_subset_injection_harness_and_determinism(self):
        args = ("--tokens", "5,6,7,8", "--layers", "1-2", "--start-position", "41",
                "--max-seq-len", "64", "--tie-fraction", "0.5",
                "--harness-dump", "1:41-42", "--dump-layers", "1")
        first = self.run_tool("subset-a", *args)
        second = self.run_tool("subset-b", *args)
        a = json.loads((first / "receipt.json").read_text())
        b = json.loads((second / "receipt.json").read_text())
        self.assertEqual(a["files"], b["files"])
        self.assertTrue((first / "injected_state" / "L01" / "attn.kv_cache.bin").exists())
        harness = first / "harness" / "layer-1"
        self.assertTrue((harness / "position-41" / "layer_output_bf16.bin").exists())
        self.assertTrue((harness / "position-42" / "indexer_kv_bf16.bin").exists())
        receipt = json.loads((harness / "position-42" / "receipt.json").read_text())
        self.assertEqual(receipt["position"], 42)
        # Continuing from a loaded state equals continuing in one run.
        whole = self.run_tool("subset-whole", "--tokens", "5,6,7,8", "--layers", "1-2",
                              "--start-position", "41", "--max-seq-len", "64",
                              "--tie-fraction", "0.5")
        head = self.run_tool("subset-head", "--tokens", "5,6", "--layers", "1-2",
                             "--start-position", "41", "--max-seq-len", "64",
                             "--tie-fraction", "0.5")
        tail = self.run_tool("subset-tail", "--tokens", "7,8", "--layers", "1-2",
                             "--start-position", "43", "--max-seq-len", "64",
                             "--inject-state", str(head / "state"))
        for layer in ("L01", "L02"):
            for name in ("hidden_out.sha256", "window_kv.sha256", "indices.sha256"):
                full = (whole / "layers" / layer / name).read_bytes()
                split = ((head / "layers" / layer / name).read_bytes() +
                         (tail / "layers" / layer / name).read_bytes())
                self.assertEqual(full, split, f"{layer} {name}")
        compare = [sys.executable, str(HERE / "compare_traces.py")]
        same = subprocess.run(compare + [str(first), str(second)], capture_output=True, text=True,
                              check=False)
        self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
        self.assertTrue(json.loads(same.stdout)["all_equal"])
        other = self.run_tool("subset-seed2", *args[:-4], "--state-seed", "2")
        differ = subprocess.run(compare + [str(first), str(other)], capture_output=True, text=True,
                                check=False)
        self.assertEqual(differ.returncode, 1, differ.stdout + differ.stderr)
        self.assertIn("L01", json.loads(differ.stdout)["mismatching_roles_by_layer"])


if __name__ == "__main__":
    unittest.main()
