"""CPU checks of the V4.1 reference (no TileLang, no GPU).

A pure-Torch stand-in for the official kernel.py and a tiny random checkpoint with the
official tensor names let the *official* model.py run on CPU.  The central test runs the
unmodified official ``Transformer`` token-major under ``torchrun`` with two gloo ranks
(real collectives, convert.py-style shards) and requires the single-process TP2
emulation (threads, layer-major passes, replayed ``shared_attn``) to produce the same
logits, greedy tokens and per-layer state bit for bit -- with ``index_topk`` small enough
that the September source's stale ``index_k`` read at even positions changes the selection
(the 1017 source has no stale read: ``stale_index_k_source``).

World 4 (TP4): the same official ``Transformer`` under ``torchrun`` with four gloo ranks,
every SUM all-reduce realized as a real all-gather plus the rank-ordered fold (R4, the
TP4 plan's defined reduction), against the emulation's ``--world 4``; and the official MoE
at world 4 against colsplit4's group sums.  The TP4 fixture has 32 index heads (8 per rank).

Needs the pinned official source: set DEEPSEEK_V41_OFFICIAL to a directory with
inference/{model,engram}.py (tests that need it skip otherwise).  Run inside the
mirage-build-env image: python3 test_reference.py.  Without ``transformers`` (the CPU
dependency set) a fixture stand-in for ``AutoTokenizer`` over ``tokenizers`` is used.
These are CPU-override runs (STUB_KERNEL): no official TileLang kernel executes.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import indexer_order  # noqa: E402
from engine import Layout, Step, fold_wo_a, plan_passes, rank_shard, stale_publisher  # noqa: E402

try:
    import torch  # noqa: E402
except ImportError:  # pragma: no cover - the tests run in the reference image
    torch = None

STUB_KERNEL = r'''
"""Pure-Torch CPU stand-in for the official V4.1 TileLang kernel.py (tests only)."""
import torch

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
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0))) if scale_fmt is not None else amax / 448.0
    q = (blocks / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s).to(x.dtype).reshape(z.shape))
        return x
    return q.reshape(z.shape), _to_scale(s.squeeze(-1), scale_dtype).reshape(
        *z.shape[:-1], n // block_size)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace
    n = x.size(-1)
    z = x.contiguous()
    blocks = z.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp(min=6 * 2.0 ** -9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = torch.exp2(torch.ceil(torch.log2(amax.clamp(min=6 * 2.0 ** -126) / 6.0)))
    v = (blocks / s).clamp(-6.0, 6.0)
    grid = FP4_GRID.to(v.device)
    q = grid[(v.abs().unsqueeze(-1) - grid).abs().argmin(-1)] * torch.sign(v)
    x.copy_((q * s).to(x.dtype).reshape(z.shape))
    return x


def _dequant_rows(a, a_s, group):
    k = a.size(-1)
    m = a.numel() // k
    return (a.float().reshape(m, k // group, group) *
            _to_float(a_s).reshape(m, k // group, 1)).reshape(m, k)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    k, n = a.size(-1), b.size(0)
    scale = _to_float(b_s).repeat_interleave(block_size, 0)[:n].repeat_interleave(block_size, 1)[:, :k]
    c = _dequant_rows(a, a_s, block_size) @ (b.float() * scale).t()
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    k, n = a.size(-1), b.size(0)
    raw = b.view(torch.uint8)
    table = FP4_TABLE.to(raw.device)
    w = torch.stack([table[(raw & 0x0F).long()], table[(raw >> 4).long()]],
                    dim=-1).reshape(n, k) * _to_float(b_s).repeat_interleave(32, 1)
    c = _dequant_rows(a, a_s, act_block_size) @ w.t()
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    b = q.size(0)
    idx = topk_idxs.long()
    valid = idx >= 0
    gathered = kv[torch.arange(b, device=kv.device)[:, None, None], idx.clamp(min=0)]
    gathered = torch.where(valid[..., None], gathered, torch.zeros_like(gathered)).float()
    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), gathered) * softmax_scale
    scores = scores.masked_fill(~valid[:, :, None, :], float("-inf"))
    top = scores.amax(-1, keepdim=True).clamp(min=-1e30)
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

TINY_CONFIG = {
    "vocab_size": 512,
    "dim": 256,
    "moe_inter_dim": 128,
    "n_layers": 8,
    "n_mtp_layers": 1,
    "dspark_block_size": 0,
    "dspark_noise_token_id": 0,
    "dspark_target_layer_ids": [],
    "dspark_markov_rank": 16,
    "dspark_n_routed_experts": 0,
    "dspark_n_activated_experts": 0,
    "n_heads": 8,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "n_activated_experts": 2,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 128,
    "head_dim": 128,
    "rope_head_dim": 64,
    "norm_eps": 1e-20,
    "o_groups": 4,
    "o_lora_rank": 64,
    "window_size": 8,
    "kv_source_layers": [2, 5],
    "index_source_layers": [2, 5, 7],
    "original_seq_len": 16,
    "rope_theta": 10000,
    "rope_factor": 4,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 4,
    "index_head_dim": 64,
    "index_topk": 2,
    "candidate_source_layer": 5,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 2,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1],
    "engram_vocab_size": 50,
    "engram_num_embeddings": [400],
    "engram_max_ngram_size": 3,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 0,  # filled from the test tokenizer
    "engram_n_heads": 2,
    "engram_head_dim": 64,
    "dtype": "fp8",
    "expert_dtype": "fp4",
    "compress_rope_theta": 160000,
    "compress_ratios": [0, 0, 2, 2, 2, 1, 1, 1, 0],
    "vision_n_layers": 0,
    "image_token_id": 500,
}

TP4_CONFIG = dict(TINY_CONFIG, index_n_heads=32)

TRANSFORMERS_STANDIN = r'''
"""Fixture stand-in for transformers.AutoTokenizer (CPU tests without transformers): the
WordLevel test tokenizer through ``tokenizers``, exposing what engram.py reads."""
from pathlib import Path


class _FastTokenizer:
    def __init__(self, root):
        from tokenizers import Tokenizer

        self.backend_tokenizer = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


class AutoTokenizer:
    @staticmethod
    def from_pretrained(root, local_files_only=True, **_kwargs):
        return _FastTokenizer(root)
'''


def fixture_modules(directory: Path) -> list[str]:
    """Import paths for test-only stand-ins of packages the CPU environment lacks."""
    import importlib.util

    if importlib.util.find_spec("transformers") is not None:
        return []
    package = directory / "fixture_modules" / "transformers"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(TRANSFORMERS_STANDIN)
    return [str(package.parent)]


SYNTHETIC_REFERENCE_BOOTSTRAP = r'''
"""Run the real CLI with an explicitly unverified September CPU fixture loader."""
import runpy, sys
from pathlib import Path

reference_dir = Path(sys.argv.pop(1))
fixture_kernel = Path(sys.argv.pop(1)).resolve()
fixture_root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(reference_dir))
import official_source

real_load_official = official_source.load_official

def load_fixture(root, *, kernel_override=None, verify=True,
                 source_revision=official_source.REVISION):
    if (source_revision != official_source.REVISION
            or Path(root).resolve() != fixture_root
            or kernel_override is None
            or Path(kernel_override).resolve() != fixture_kernel):
        raise ValueError("synthetic reference fixture requires its September CPU override")
    return real_load_official(
        root, kernel_override=kernel_override, verify=False,
        source_revision=source_revision,
    )

official_source.load_official = load_fixture
script = reference_dir / "reference.py"
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name="__main__")
'''


OFFICIAL_TP_LOOP = r'''
"""Unmodified official Transformer under torchrun (gloo), convert.py-style shards.

World 2: gloo's own SUM all-reduce (a + b).  World 4: every SUM all-reduce is a real gloo
all-gather followed by the rank-ordered fold (R4), the TP4 plan's defined reduction."""
import json, sys
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0, sys.argv[1])
import engine
from official_source import Checkpoint, load_official
from transformers import AutoTokenizer

root, output, stub = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
tokens, decode, prefill = json.loads(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
official, _, _ = load_official(root, kernel_override=stub, verify=False)


class GatherFoldDist:
    """torch.distributed with SUM all-reduce = all_gather + rank-ordered fold."""

    def __getattr__(self, name):
        return getattr(dist, name)

    def all_reduce(self, tensor, op=None, group=None, async_op=False):
        parts = [torch.empty_like(tensor) for _ in range(world)]
        dist.all_gather(parts, tensor.contiguous())
        result = parts[0].float()
        for part in parts[1:]:  # written out here, independent of tpn.reduce_ordered
            result = result + part.float()
            if tensor.dtype == torch.bfloat16:
                result = result.bfloat16().float()
        tensor.copy_(result.to(tensor.dtype))


if world > 2:
    official.dist = GatherFoldDist()
torch.set_default_dtype(torch.bfloat16)
config = json.loads((root / "inference" / "config.json").read_text())
args = official.ModelArgs(**{**config, "max_batch_size": 1, "max_seq_len": 64, "temperature": 0.0})
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
with torch.device("cpu"):
    model = official.Transformer(args, tokenizer)
ckpt = Checkpoint(root)
with torch.no_grad():
    for name, param in model.named_parameters():
        if name.endswith("attn.wo_a.weight"):
            value = engine.fold_wo_a(ckpt.tensor(name), ckpt.tensor(name.replace("weight", "scale")))
        else:
            value = ckpt.tensor(name)
        value = engine.rank_shard(value, tuple(param.shape), rank, world)
        if param.dtype == torch.float4_e2m1fn_x2:
            value = value.view(torch.float4_e2m1fn_x2)
        param.data.copy_(value.to(param.dtype))
ids = torch.tensor([tokens])
logits_by_step, generated, argmax = [], [], []
if prefill:
    out, logits, _ = model.forward(ids[:, :prefill], 0)  # official start_pos == 0 prefill
    logits_by_step.append(logits.float().flatten())
    argmax.append(int(out.item()))
for p in range(prefill, len(tokens)):
    out, logits, _ = model.forward(ids[:, p:p + 1], p)
    logits_by_step.append(logits.float().flatten())
    argmax.append(int(out.item()))
generated.append(argmax[-1])
for step in range(decode):
    out, logits, _ = model.forward(torch.tensor([[generated[-1]]]), len(tokens) + step)
    logits_by_step.append(logits.float().flatten())
    generated.append(int(out.item()))
states = {}
for index, block in enumerate(model.layers):
    for name, value in block.named_buffers():
        if name in engine.STATE_NAMES:
            states[f"L{index:02d}/{name}"] = value.clone()
if rank == 0:
    torch.save({"generated": generated, "argmax": argmax, "logits": logits_by_step,
                "states": states}, output)
dist.destroy_process_group()
'''


def official_root() -> Path | None:
    value = os.environ.get("DEEPSEEK_V41_OFFICIAL")
    if value and (Path(value) / "inference" / "model.py").exists():
        return Path(value)
    return None


def stale_index_k_source() -> bool | None:
    """Whether the supplied pinned model.py has the stale ``index_k`` decode read.

    September (dba1be0a): an owner publishes ``shared_attn.index_k`` only when its
    compressor emitted a latent, so ratio-2 owners at even decode positions read the last
    published cache.  1017 (1bae0e10): every owner publishes its own cache on every call,
    so the official decode reads its own keys (Mirage's R-own) and ``--index-k-policy
    official`` cannot differ from ``owner``.  None: an unpinned model.py."""
    import hashlib

    from official_source import _SOURCE_SPECS, SOURCE_REVISIONS

    digest = hashlib.sha256(
        (official_root() / "inference" / "model.py").read_bytes()
    ).hexdigest()
    return {
        _SOURCE_SPECS[SOURCE_REVISIONS[0]].model_sha256: True,
        _SOURCE_SPECS[SOURCE_REVISIONS[1]].model_sha256: False,
    }.get(digest)


def make_tokenizer(directory: Path) -> None:
    """A 512-id WordLevel tokenizer whose case variants collapse in the Engram map."""
    from tokenizers import Tokenizer, models

    vocab = {}
    for i in range(TINY_CONFIG["vocab_size"]):
        word = f"ab{i // 3}"
        vocab[(word, word.upper(), word.title())[i % 3]] = i
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="ab0"))
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"})
    )


def checkpoint_tensor(name: str, param, generator) -> dict:
    """HF-checkpoint image of one official parameter (random, well scaled)."""
    shape = tuple(param.shape)

    def randn(*size, scale=1.0):
        return torch.randn(size, generator=generator, dtype=torch.float32) * scale

    if name.endswith("attn.wo_a.weight"):
        weight = randn(*shape, scale=0.5).to(torch.float8_e4m3fn)
        exponent = torch.randint(
            118, 122, (shape[0] // 32, shape[1] // 32), generator=generator
        )
        return {
            name: weight,
            name.replace("weight", "scale"): exponent.to(torch.uint8).view(
                torch.float8_e8m0fnu
            ),
        }
    if param.dtype == torch.float4_e2m1fn_x2:
        return {
            name: torch.randint(
                0, 256, shape, generator=generator, dtype=torch.uint8
            ).view(torch.int8)
        }
    if param.dtype == torch.float8_e4m3fn:
        return {name: randn(*shape, scale=0.5).to(torch.float8_e4m3fn)}
    if param.dtype == torch.float8_e8m0fnu:
        low, high = (
            (121, 124) if ".experts." in name and "shared" not in name else (118, 122)
        )
        exponent = torch.randint(low, high, shape, generator=generator)
        return {name: exponent.to(torch.uint8).view(torch.float8_e8m0fnu)}
    if "norm" in name or name.endswith(("q_weight", "k_weight")):
        return {name: (1 + 0.1 * randn(*shape)).bfloat16()}
    if name.endswith(("hc_attn_scale", "hc_ffn_scale")):
        return {
            name: 0.3
            + 0.2 * torch.rand(shape, generator=generator, dtype=torch.float32)
        }
    if "hc_" in name:
        return {name: randn(*shape, scale=0.02)}
    if name.endswith(("attn_sink", "gate.bias", "gate.bias_vl")):
        return {name: randn(*shape, scale=0.1)}
    scale = 1.0 if name == "embed.weight" else 0.05
    return {name: randn(*shape, scale=scale).bfloat16()}


def make_tiny_root(
    directory: Path,
    source: Path,
    stub_kernel: Path,
    config: dict = TINY_CONFIG,
    name: str = "tiny-v41",
) -> Path:
    from official_source import load_official, set_globals

    root = directory / name
    (root / "inference").mkdir(parents=True)
    for file in ("model.py", "engram.py"):
        shutil.copy(source / "inference" / file, root / "inference" / file)
    (root / "inference" / "kernel.py").write_text(
        "raise ImportError('use --kernel-override')\n"
    )
    (root / "inference" / "config.json").write_text(json.dumps(config))
    make_tokenizer(root)
    official, _, _ = load_official(root, kernel_override=stub_kernel, verify=False)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    engram = sys.modules["engram"]
    _, compressed = engram.build_compressed_token_map(tokenizer)
    config = dict(config, engram_compressed_vocab_size=compressed)
    (root / "inference" / "config.json").write_text(json.dumps(config))
    set_globals(official, torch, world=1, rank=0)
    torch.set_default_dtype(torch.bfloat16)
    args = official.ModelArgs(**{**config, "max_batch_size": 1, "max_seq_len": 64})
    with torch.device("cpu"):
        model = official.Transformer(args, tokenizer)
    generator = torch.Generator().manual_seed(20260930)
    tensors = {}
    for name, param in model.named_parameters():
        tensors.update(checkpoint_tensor(name, param, generator))
    from safetensors.torch import save_file

    save_file(
        {k: v.contiguous() for k, v in tensors.items()},
        str(root / "model-00001.safetensors"),
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {name: "model-00001.safetensors" for name in tensors}}
        )
    )
    return root


class PureLogicTests(unittest.TestCase):
    """Schedule/replay logic and the executable order models (no official source)."""

    def layout(self, **overrides):
        from types import SimpleNamespace

        config = dict(TINY_CONFIG, **overrides)
        return Layout(SimpleNamespace(**config))

    def test_emission_and_stale_publisher(self):
        lay = self.layout()
        steps = [Step(i, i, 1) for i in range(12)]
        self.assertEqual(lay.owners, [2, 5])
        self.assertTrue(lay.emits_latent(2, steps[1]))
        self.assertFalse(lay.emits_latent(2, steps[6]))
        self.assertTrue(lay.emits_latent(5, steps[6]))
        # even position: layer 2 reads what layer 5 published at the previous step
        self.assertEqual(stale_publisher(lay, 2, steps[6], steps), ("step", 5, 5))
        # layer 7 (non-owner index source) reads layer 5's keys of the same step
        self.assertEqual(stale_publisher(lay, 7, steps[6], steps), ("step", 5, 6))
        self.assertEqual(stale_publisher(lay, 2, steps[0], steps), ("before", 5))

    def test_pass_plan_serves_stale_reads(self):
        lay = self.layout()
        steps = [Step(i, i, 1) for i in range(24)]
        passes = plan_passes(
            lay,
            steps,
            list(range(8)),
            policy="official",
            exact_scores=False,
            injected_rows=0,
        )
        starts = [p[0].start for p in passes]
        self.assertEqual(starts, [0, 6, 14])
        # every stale read with compress_len > index_topk finds layer-5 rows of earlier passes
        for schedule in passes:
            begin = schedule[0].start
            for step in schedule:
                rows = lay.compress_len(2, step)
                if step.start % 2 == 0 and rows > lay.index_topk:
                    self.assertLessEqual(rows, begin)
        exact = plan_passes(
            lay,
            steps,
            list(range(8)),
            policy="official",
            exact_scores=True,
            injected_rows=0,
        )
        # position 2p needs layer-5 rows [0, p]: passes double
        self.assertEqual([p[0].start for p in exact], [0, 2, 6, 14])
        self.assertEqual(
            len(
                plan_passes(
                    lay,
                    steps,
                    list(range(8)),
                    policy="owner",
                    exact_scores=True,
                    injected_rows=0,
                )
            ),
            1,
        )
        # the real model: first split where layer 2 selects among > 512 rows
        real = self.layout(
            n_layers=40,
            kv_source_layers=[2, 8, 14, 20],
            index_source_layers=[2, 8, 14, 20, 24, 28, 32, 36],
            index_topk=512,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            candidate_source_layer=20,
        )
        steps = [Step(i, i, 1) for i in range(3000)]
        passes = plan_passes(
            real,
            steps,
            list(range(40)),
            policy="official",
            exact_scores=False,
            injected_rows=0,
        )
        self.assertEqual([p[0].start for p in passes], [0, 1026, 2054])

    def test_shard_and_fold(self):
        value = torch.arange(24, dtype=torch.float32).view(4, 6)
        self.assertTrue(torch.equal(rank_shard(value, (2, 6), 1), value[2:]))
        self.assertTrue(torch.equal(rank_shard(value, (4, 3), 0), value[:, :3]))
        weight = (torch.randn(64, 96) * 0.5).to(torch.float8_e4m3fn)
        scale = (
            torch.randint(118, 122, (2, 3)).to(torch.uint8).view(torch.float8_e8m0fnu)
        )
        folded = fold_wo_a(weight, scale)
        expected = torch.empty(64, 96)
        for i in range(64):
            for j in range(96):
                expected[i, j] = weight[i, j].float() * scale[i // 32, j // 32].float()
        self.assertTrue(torch.equal(folded, expected.bfloat16()))

    def test_canonical_indices(self):
        from reference import canonical_indices

        # decode at position 10 (ring 8): slots hold positions 3..10; 2 compressed rows
        topk = torch.tensor([[[3, 4, 5, 6, 7, 0, 1, 2, 8, 9, -1]]], dtype=torch.int32)
        (row,) = canonical_indices(topk, 10, 1, 8, 10, 8)
        self.assertEqual(row.tolist(), [8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1])
        # prefill from zero with 2 rows: window indices are positions, compressed start at 2
        topk = torch.tensor([[[0, -1, 2], [0, 1, 3]]], dtype=torch.int32)
        rows = canonical_indices(topk, 0, 2, 8, 4, 2)
        self.assertEqual([r.tolist() for r in rows], [[1, 1, 0, 0], [2, 1, 0, 1, 1]])

    def test_topk_models(self):
        rng = random.Random(7)
        for length in (1, 2, 5, 31, 32, 33, 128, 129, 700):
            for _ in range(20):
                scores = [
                    rng.choice((-1.0, 0.0, 0.25, 0.5, 2.0)) for _ in range(length)
                ]
                k = min(512, length)
                selected = indexer_order.topk_selection(scores, k)
                self.assertEqual(len(selected), k)
                values = sorted((scores[i] for i in selected), reverse=True)
                self.assertEqual(values, sorted(scores, reverse=True)[:k])
                threshold = values[-1]
                strict = [i for i in range(length) if scores[i] > threshold]
                ties = [i for i in range(length) if scores[i] == threshold]
                self.assertEqual(
                    sorted(selected), sorted(strict + ties[: k - len(strict)])
                )
        self.assertEqual(indexer_order.topk_order([1.0] * 5, 5), [1, 0, 2, 4, 3])
        self.assertEqual(
            indexer_order.indexer_list([0.5] * 10, 10, ratio=1, topk=4), [0, 1, 2, 3]
        )

    def test_candidate_model(self):
        # 7 reachable positions, blocks of 2 -> 4 blocks; newest partial block pinned
        logits = [0.1, 0.9, 0.2, 0.3, 0.8, 0.0, 0.05, float("-inf")]
        mask = indexer_order.candidate_mask(logits, 7, topk_blocks=2, block_size=2)
        self.assertEqual(mask, [True, True, False, False, False, False, True, True])
        wide = (
            logits + [float("-inf")] * 2
        )  # block 4 is unreachable: picked, then dropped
        mask = indexer_order.candidate_mask(wide, 7, topk_blocks=8, block_size=2)
        self.assertEqual(mask, [True] * 8 + [False] * 2)

    def test_head_sum_orders(self):
        self.assertEqual(indexer_order.index_head_sum_order(1, 16), "lanes")
        for t in (2, 3, 16, 128, 513, 65536):
            self.assertEqual(indexer_order.index_head_sum_order(t, 16), "ilp4")
        products = np.random.default_rng(3).standard_normal((16, 64)).astype(np.float32)
        products[0], products[1] = 65536.0, -65536.0
        a = indexer_order.index_head_sum(products)
        self.assertEqual(a.dtype, np.float32)


@unittest.skipIf(
    torch is None or official_root() is None, "DEEPSEEK_V41_OFFICIAL not set"
)
class OfficialOrchestrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = Path(tempfile.mkdtemp(prefix="v41-reference-test-"))
        cls.stub = cls.directory / "stub_kernel.py"
        cls.stub.write_text(STUB_KERNEL)
        cls.extra_paths = fixture_modules(cls.directory)
        sys.path[1:1] = cls.extra_paths
        cls.root = make_tiny_root(cls.directory, official_root(), cls.stub)
        cls.root4 = make_tiny_root(
            cls.directory, official_root(), cls.stub, TP4_CONFIG, "tiny-v41-tp4"
        )
        cls.tokens = [
            5,
            17,
            3,
            99,
            250,
            7,
            7,
            7,
            64,
            511,
            2,
            3,
            400,
            12,
            13,
            14,
            15,
            16,
            301,
            44,
            1,
            9,
            8,
            7,
        ]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def env(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(HERE)] + self.extra_paths + sys.path[1:])
        env["OMP_NUM_THREADS"] = "1"
        return env

    def run_tool(self, name: str, *extra: str, root: Path | None = None) -> Path:
        root = root or self.root
        output = self.directory / name
        command = [
            sys.executable,
            "-c",
            SYNTHETIC_REFERENCE_BOOTSTRAP,
            str(HERE),
            str(self.stub),
            str(root),
            str(output),
            "--device",
            "cpu",
            "--kernel-override",
            str(self.stub),
            "--cache-dir",
            str(self.directory / "cache"),
            *extra,
        ]
        result = subprocess.run(
            command, env=self.env(), capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr[-6000:])
        return output

    def official_tp(
        self,
        name: str,
        tokens: list,
        decode: int,
        prefill: int = 0,
        *,
        world: int = 2,
        root: Path | None = None,
    ) -> dict:
        script = self.directory / "official_tp_loop.py"
        script.write_text(OFFICIAL_TP_LOOP)
        output = self.directory / f"{name}.pt"
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            str(world),
            "--master-port",
            str(29600 + 7 * world + len(name)),
            str(script),
            str(HERE),
            str(root or self.root),
            str(output),
            str(self.stub),
            json.dumps(tokens),
            str(decode),
            str(prefill),
        ]
        result = subprocess.run(
            command, env=self.env(), capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr[-6000:])
        return torch.load(output)

    def logits(self, output: Path, key: str) -> torch.Tensor:
        data = (output / "final" / f"{key}.logits.bin").read_bytes()
        return torch.frombuffer(bytearray(data), dtype=torch.float32)

    def test_emulated_tp2_equals_official_gloo_tp2(self):
        """Threads + layer-major passes + replay == unmodified official TP2 (gloo)."""
        tokens = ",".join(map(str, self.tokens))
        output = self.run_tool(
            "tp2",
            "--tokens",
            tokens,
            "--decode",
            "3",
            "--max-seq-len",
            "64",
            "--all-logits",
            "--dump-state",
            "--dump-layers",
            "2,7",
            "--index-k-policy",
            "official",
        )
        official = self.official_tp("official", self.tokens, 3)
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertGreater(len(receipt["passes"]), 1)
        self.assertEqual(receipt["generated"], official["generated"])
        forced = receipt["steps"][0]["teacher_forced"]
        self.assertEqual([row["argmax"] for row in forced], official["argmax"][:-1])
        count = len(self.tokens)
        for p in range(count - 1):
            self.assertTrue(
                torch.equal(
                    self.logits(output, f"prompt-{p:07d}"), official["logits"][p]
                ),
                p,
            )
        for step in range(4):
            self.assertTrue(
                torch.equal(
                    self.logits(output, f"step-{step:05d}"),
                    official["logits"][count - 1 + step],
                ),
                step,
            )
        for key, value in official["states"].items():
            layer, name = key.split("/")
            data = (output / "state" / layer / f"{name}.bin").read_bytes()
            self.assertEqual(
                data, value.contiguous().view(torch.uint8).numpy().tobytes(), key
            )

    def test_multi_row_start_zero_call_equals_official_prefill(self):
        """aligned-c16 schedule of 17 tokens = official prefill(16) + one decode (gloo)."""
        tokens = self.tokens[:17]
        output = self.run_tool(
            "c16",
            "--tokens",
            ",".join(map(str, tokens)),
            "--prompt-mode",
            "aligned-c16",
            "--decode",
            "2",
            "--max-seq-len",
            "64",
            "--dump-state",
            "--index-k-policy",
            "official",
        )
        official = self.official_tp("official-c16", tokens, 2, prefill=16)
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual(receipt["generated"], official["generated"])
        for step in range(3):
            self.assertTrue(
                torch.equal(
                    self.logits(output, f"step-{step:05d}"),
                    official["logits"][1 + step],
                ),
                step,
            )
        for key, value in official["states"].items():
            layer, name = key.split("/")
            data = (output / "state" / layer / f"{name}.bin").read_bytes()
            self.assertEqual(
                data, value.contiguous().view(torch.uint8).numpy().tobytes(), key
            )

    def test_emulated_tp4_equals_official_gloo_tp4(self):
        """--world 4 (threads, layer-major, R4) == the official Transformer on four gloo
        ranks whose SUM all-reduces are all-gather + rank-ordered fold."""
        tokens = ",".join(map(str, self.tokens))
        output = self.run_tool(
            "tp4",
            "--world",
            "4",
            "--tokens",
            tokens,
            "--decode",
            "3",
            "--max-seq-len",
            "64",
            "--all-logits",
            "--dump-state",
            root=self.root4,
        )
        official = self.official_tp("official4", self.tokens, 3, world=4, root=self.root4)
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual((receipt["world"], receipt["ranks"]), (4, [0, 1, 2, 3]))
        self.assertEqual(receipt["engine"], "tp4-emulated-single-gpu-layer-major")
        self.assertEqual(receipt["generated"], official["generated"])
        forced = receipt["steps"][0]["teacher_forced"]
        self.assertEqual([row["argmax"] for row in forced], official["argmax"][:-1])
        count = len(self.tokens)
        for p in range(count - 1):
            self.assertTrue(
                torch.equal(self.logits(output, f"prompt-{p:07d}"), official["logits"][p]),
                p,
            )
        for step in range(4):
            self.assertTrue(
                torch.equal(
                    self.logits(output, f"step-{step:05d}"),
                    official["logits"][count - 1 + step],
                ),
                step,
            )
        for key, value in official["states"].items():
            layer, name = key.split("/")
            data = (output / "state" / layer / f"{name}.bin").read_bytes()
            self.assertEqual(
                data, value.contiguous().view(torch.uint8).numpy().tobytes(), key
            )
        # the world is not cosmetic: the same checkpoint at world 2 rounds differently
        two = self.run_tool(
            "tp4-root-world2",
            "--tokens",
            tokens,
            "--max-seq-len",
            "64",
            "--all-logits",
            root=self.root4,
        )
        differing = [
            p
            for p in range(count - 1)
            if not torch.equal(
                self.logits(output, f"prompt-{p:07d}"), self.logits(two, f"prompt-{p:07d}")
            )
        ]
        self.assertTrue(differing)
        compare = subprocess.run(
            [sys.executable, str(HERE / "compare_traces.py"), str(output), str(two)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(compare.returncode, 1, compare.stdout + compare.stderr)
        self.assertIn('"world": [4, 2]', compare.stdout)

    def test_tp4_detail_roles_per_rank(self):
        """--detail at world 4: four ranks' partials, 8 index heads per rank."""
        output = self.run_tool(
            "tp4-detail",
            "--world",
            "4",
            "--tokens",
            ",".join(map(str, self.tokens[:8])),
            "--max-seq-len",
            "64",
            "--detail",
            "--record-scores",
            root=self.root4,
        )
        roles = json.loads((output / "receipt.json").read_text())["roles"]
        for rank in range(4):
            for role in ("moe_partial", "wo_b_partial", "index_score_partial", "sparse_out"):
                self.assertIn(f"L02/rank{rank}_{role}.bin", roles)
        self.assertNotIn("L02/rank4_moe_partial.bin", roles)
        self.assertEqual(roles["L02/rank3_index_weights.bin"]["shape"][1:], [8])
        # the recorded score is R4 (BF16) of the four per-rank partial head sums
        directory = output / "layers" / "L02"
        partial = [
            np.frombuffer((directory / f"rank{r}_index_score_partial.bin").read_bytes(), np.uint16)
            for r in range(4)
        ]
        scores = np.frombuffer((directory / "index_score.bin").read_bytes(), np.uint16)
        widths = [len(x) for x in partial]
        self.assertEqual(len(set(widths)), 1)
        as_f32 = [(x.astype(np.uint32) << 16).view(np.float32) for x in partial]
        folded = indexer_order.bf16_r4(as_f32)
        self.assertEqual(
            (folded.view(np.uint32) >> 16).astype(np.uint16).tobytes(), scores.tobytes()
        )

    def test_tp4_moe_is_r4_of_colsplit4_group_sums(self):
        """Official MoE at world 4: each rank's FP32 partial is its group sum G_g (ascending
        expert id from +0), the routed output is ((G0 + G1) + G2) + G3, then + shared."""
        import tpn
        from official_source import Checkpoint, load_official, set_globals

        official, _, _ = load_official(self.root4, kernel_override=self.stub, verify=False)
        set_globals(official, torch, world=4, rank=0)
        torch.set_default_dtype(torch.bfloat16)
        config = json.loads((self.root4 / "inference" / "config.json").read_text())
        margs = official.ModelArgs(**{**config, "max_batch_size": 1, "max_seq_len": 64})
        world = tpn.RankWorld(torch, torch.device("cpu"), size=4)
        self.addCleanup(world.close)
        tpn.install(official, world)
        captured = []
        world.observer = lambda kind, parts, result: captured.append(
            [part.clone() for part in parts]
        )
        ckpt = Checkpoint(self.root4)
        layer, experts = 3, margs.n_routed_experts
        moes = []
        with torch.no_grad():
            for rank in range(4):
                official.world_size, official.rank = 4, rank
                moe = official.MoE(layer, margs)
                for name, param in moe.named_parameters():
                    value = rank_shard(
                        ckpt.tensor(f"layers.{layer}.ffn.{name}"), tuple(param.shape), rank, 4
                    )
                    if param.dtype == torch.float4_e2m1fn_x2:
                        value = value.view(torch.float4_e2m1fn_x2)
                    param.data.copy_(value.to(param.dtype))
                moes.append(moe)
        self.assertEqual(
            [[i for i, e in enumerate(m.experts) if e is not None] for m in moes],
            [[0, 1], [2, 3], [4, 5], [6, 7]],
        )
        gen = torch.Generator().manual_seed(11)
        spread = 0
        for trial in range(12):
            x = torch.randn((1, 1, margs.dim), generator=gen).bfloat16()
            captured.clear()
            outs = world.run(*[lambda r=r: moes[r](x.clone()) for r in range(4)])
            self.assertEqual(len(captured), 1)
            with torch.no_grad():
                rows = x.view(-1, margs.dim)
                weights, indices = moes[0].gate(rows, None)
                ids = indices[0].tolist()
                values = []
                for k, expert in enumerate(ids):
                    owner = moes[tpn.expert_owner(expert, experts, 4)]
                    idx, top = torch.tensor([0]), torch.tensor([k])
                    values.append(owner.experts[expert](rows[idx], weights[idx, top, None]))
                groups = tpn.expert_group_sums(torch, ids, values, n_experts=experts, world=4)
                expected = (tpn.reduce_ordered(torch, groups) + moes[0].shared_experts(rows))
                expected = expected.type_as(x).view(x.shape)
            spread += len({tpn.expert_owner(e, experts, 4) for e in ids}) > 1
            for rank in range(4):
                self.assertTrue(
                    torch.equal(
                        captured[0][rank].view(torch.uint8), groups[rank].view(torch.uint8)
                    ),
                    (trial, rank),
                )
            for out in outs:
                self.assertTrue(torch.equal(out.view(torch.uint8), expected.view(torch.uint8)))
        self.assertGreater(spread, 0)

    def test_cone_run_equals_full_run(self):
        """Decoder layers restricted to their cones (layer 5 = the last KV source here)."""
        import cone

        tokens = [(7 * i + 3) % 500 + 5 for i in range(48)]
        text = ",".join(map(str, tokens))
        full = self.run_tool(
            "cone-full",
            "--tokens",
            text,
            "--max-seq-len",
            "64",
            "--all-logits",
            "--dump-state",
        )
        reduced = self.run_tool(
            "cone-run",
            "--tokens",
            text,
            "--max-seq-len",
            "64",
            "--all-logits",
            "--dump-state",
            "--cone",
            "31,47",
        )
        report = cone.compare(full, reduced)
        self.assertTrue(report["equivalent"], json.dumps(report)[:4000])
        a = json.loads((full / "receipt.json").read_text())
        b = json.loads((reduced / "receipt.json").read_text())
        self.assertLess(b["row_layers"], a["row_layers"])
        # layer 6 needs layer-5 outputs at rows 17..31 and 33..47; the other 18 rows only
        # write layer 5's window slot, index key and compressed row
        self.assertEqual(b["cone"]["plan"]["5"]["projection_calls"], 18)

    def test_official_prefill_reads_own_index_keys(self):
        """Which cache each owner's Indexer reads, in the unmodified official Transformer.

        start_pos == 0 prefill: every owner publishes its own keys before reading them.
        Stepwise decode at an even position: a ratio-2 owner emits no latent and reads the
        last published cache (layer 5's, the ratio-1 owner, standing in for layer 20) in
        the September source, its own keys in 1017 (stale_index_k_source)."""
        stale = stale_index_k_source()
        if stale is None:
            self.skipTest("model.py is not one of the pinned official sources")
        from transformers import AutoTokenizer

        from official_source import Checkpoint, load_official, set_globals

        official, _, _ = load_official(
            self.root, kernel_override=self.stub, verify=False
        )
        set_globals(official, torch, world=1, rank=0)
        torch.set_default_dtype(torch.bfloat16)
        config = json.loads((self.root / "inference" / "config.json").read_text())
        args = official.ModelArgs(
            **{**config, "max_batch_size": 1, "max_seq_len": 64, "temperature": 0.0}
        )
        tokenizer = AutoTokenizer.from_pretrained(self.root, local_files_only=True)
        with torch.device("cpu"):
            model = official.Transformer(args, tokenizer)
        ckpt = Checkpoint(self.root)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("attn.wo_a.weight"):
                    value = fold_wo_a(
                        ckpt.tensor(name), ckpt.tensor(name.replace("weight", "scale"))
                    )
                else:
                    value = ckpt.tensor(name)
                if param.dtype == torch.float4_e2m1fn_x2:
                    value = value.view(torch.float4_e2m1fn_x2)
                param.data.copy_(value.to(param.dtype))
        caches = {
            id(block.attn.indexer.k_cache): index
            for index, block in enumerate(model.layers)
            if block.attn.indexer is not None and block.attn.indexer.owns_k
        }
        owners = {
            id(block.attn.indexer): index
            for index, block in enumerate(model.layers)
            if block.attn.indexer is not None and block.attn.indexer.owns_k
        }
        reads = []
        original = official.Indexer.forward

        def traced(indexer, x, qr, latent, start_pos, offset):
            result = original(indexer, x, qr, latent, start_pos, offset)
            if id(indexer) in owners:  # the only publication happens before the read
                reads.append(
                    (
                        owners[id(indexer)],
                        start_pos,
                        x.size(1),
                        caches.get(id(official.shared_attn.index_k)),
                    )
                )
            return result

        official.Indexer.forward = traced
        try:
            ids = torch.tensor([self.tokens])
            model.forward(ids[:, :16], 0)  # official prefill of 16 tokens
            for position in range(16, 24):
                model.forward(ids[:, position : position + 1], position)
        finally:
            official.Indexer.forward = original
        prefill = [r for r in reads if r[1] == 0]
        self.assertEqual({r[0] for r in prefill}, {2, 5})
        self.assertTrue(all(r[3] == r[0] for r in prefill), prefill)
        decode = [r for r in reads if r[1] > 0 and r[0] == 2]
        self.assertEqual(
            [r[3] for r in decode if r[1] % 2 == 1], [2] * 4
        )  # latent: own keys
        self.assertEqual(
            [r[3] for r in decode if r[1] % 2 == 0], [5 if stale else 2] * 4
        )  # no latent: stale (September) or own keys (1017)

    def test_owner_policy_differs(self):
        """The stale index_k read changes the selection once compress_len > index_topk
        (September source); with 1017 the two policies agree on every row."""
        stale = stale_index_k_source()
        if stale is None:
            self.skipTest("model.py is not one of the pinned official sources")
        tokens = ",".join(map(str, self.tokens))
        official = self.run_tool(
            "policy-official",
            "--tokens",
            tokens,
            "--max-seq-len",
            "64",
            "--index-k-policy",
            "official",
        )
        owner = self.run_tool(
            "policy-owner",
            "--tokens",
            tokens,
            "--max-seq-len",
            "64",
            "--index-k-policy",
            "owner",
            "--detail",
        )
        for role in (
            "rank0_index_q",
            "rank1_index_weights",
            "index_rows",
            "rank1_q",
            "rank0_sparse_out",
            "rank1_wo_b_partial",
            "rank0_moe_partial",
        ):
            self.assertTrue((owner / "layers" / "L02" / f"{role}.bin").exists(), role)
        # R-own: the default policy is the owner policy
        default = self.run_tool(
            "policy-default", "--tokens", tokens, "--max-seq-len", "64"
        )
        self.assertEqual(
            (default / "layers" / "L02" / "indices.sha256").read_bytes(),
            (owner / "layers" / "L02" / "indices.sha256").read_bytes(),
        )
        a = (official / "layers" / "L02" / "indices.sha256").read_bytes()
        b = (owner / "layers" / "L02" / "indices.sha256").read_bytes()
        rows = [
            a[32 * i : 32 * i + 32] == b[32 * i : 32 * i + 32]
            for i in range(len(a) // 32)
        ]
        self.assertTrue(
            all(rows[:6])
        )  # compress_len <= index_topk: selection-independent
        self.assertEqual(all(rows), not stale)

    def test_segmented_run_equals_single_run(self):
        tokens = ",".join(map(str, self.tokens[:12]))
        whole = self.run_tool(
            "seg-whole", "--tokens", tokens, "--max-seq-len", "64", "--all-logits"
        )
        first = self.run_tool(
            "seg-first", "--tokens", tokens, "--layers", "0-1", "--max-seq-len", "64"
        )
        second = self.run_tool(
            "seg-second",
            "--tokens",
            tokens,
            "--layers",
            "2-7",
            "--max-seq-len",
            "64",
            "--all-logits",
            "--input-hidden",
            str(first / "layers" / "L01" / "final_hidden.bin"),
            "--input-pre-mix",
            str(first / "layers" / "L01" / "final_pre_mix.bin"),
        )
        a = json.loads((whole / "receipt.json").read_text())
        b = json.loads((second / "receipt.json").read_text())
        self.assertTrue(b["has_head"])
        self.assertEqual(a["generated"], b["generated"])
        self.assertEqual(
            a["steps"][0]["teacher_forced"], b["steps"][0]["teacher_forced"]
        )
        # a segment without the stale publisher fails closed once the selection needs it
        failing = subprocess.run(
            [
                sys.executable,
                "-c",
                SYNTHETIC_REFERENCE_BOOTSTRAP,
                str(HERE),
                str(self.stub),
                str(self.root),
                str(self.directory / "seg-fail"),
                "--device",
                "cpu",
                "--kernel-override",
                str(self.stub),
                "--cache-dir",
                str(self.directory / "cache"),
                "--tokens",
                tokens,
                "--layers",
                "0-4",
                "--max-seq-len",
                "64",
                "--index-k-policy",
                "official",
            ],
            env=self.env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(failing.returncode, 0)
        self.assertIn("published_index_k", failing.stderr)
        for layer in ("L02", "L05", "L06", "L07"):
            for role in ("hidden_out.sha256", "indices.sha256", "route_ids.bin"):
                self.assertEqual(
                    (whole / "layers" / layer / role).read_bytes(),
                    (second / "layers" / layer / role).read_bytes(),
                    layer + role,
                )

    def test_injection_is_deterministic_and_chains(self):
        args = (
            "--tokens",
            "5,6,7,8",
            "--layers",
            "2-7",
            "--start-position",
            "41",
            "--max-seq-len",
            "64",
            "--tie-fraction",
            "0.5",
            "--dump-state",
        )
        first = self.run_tool("inject-a", *args)
        second = self.run_tool("inject-b", *args)
        a = json.loads((first / "receipt.json").read_text())
        b = json.loads((second / "receipt.json").read_text())
        self.assertEqual(a["files"], b["files"])
        self.assertTrue(
            (first / "injected_state" / "L02" / "attn.indexer.k_cache.bin").exists()
        )
        whole = self.run_tool(
            "inject-whole",
            "--tokens",
            "5,6,7,8",
            "--layers",
            "2-7",
            "--start-position",
            "41",
            "--max-seq-len",
            "64",
            "--tie-fraction",
            "0.5",
        )
        head = self.run_tool(
            "inject-head",
            "--tokens",
            "5,6",
            "--layers",
            "2-7",
            "--start-position",
            "41",
            "--max-seq-len",
            "64",
            "--tie-fraction",
            "0.5",
            "--dump-state",
        )
        tail = self.run_tool(
            "inject-tail",
            "--tokens",
            "7,8",
            "--layers",
            "2-7",
            "--start-position",
            "43",
            "--max-seq-len",
            "64",
            "--inject-state",
            str(head / "state"),
        )
        for layer in ("L02", "L05", "L07"):
            for name in ("hidden_out.sha256", "window_kv.sha256", "indices.sha256"):
                full = (whole / "layers" / layer / name).read_bytes()
                split = (head / "layers" / layer / name).read_bytes() + (
                    tail / "layers" / layer / name
                ).read_bytes()
                self.assertEqual(full, split, f"{layer} {name}")
        # injected_state/ holds the history as it was BEFORE the first step: replaying it
        # reproduces the synthetic run exactly
        replay = self.run_tool(
            "inject-replay",
            "--tokens",
            "5,6,7,8",
            "--layers",
            "2-7",
            "--start-position",
            "41",
            "--max-seq-len",
            "64",
            "--inject-state",
            str(first / "injected_state"),
        )
        for layer in ("L02", "L05", "L07"):
            for name in ("hidden_out.sha256", "window_kv.sha256", "indices.sha256"):
                self.assertEqual(
                    (first / "layers" / layer / name).read_bytes(),
                    (replay / "layers" / layer / name).read_bytes(),
                    f"{layer} {name}",
                )
        other = self.run_tool("inject-seed2", *args[:-1], "--state-seed", "2")
        c = json.loads((other / "receipt.json").read_text())
        self.assertNotEqual(
            a["files"]["layers/L02/hidden_out.sha256"],
            c["files"]["layers/L02/hidden_out.sha256"],
        )

    def test_pinned_indexer_score_hook(self):
        same = self.directory / "score_same.py"
        same.write_text(
            "import torch\n\ndef score(q, kv):\n"
            "    return torch.einsum('bshd,btd->bsht', q, kv)\n"
        )
        zero = self.directory / "score_zero.py"
        zero.write_text(
            "import torch\n\ndef score(q, kv):\n"
            "    return torch.einsum('bshd,btd->bsht', q, kv) * 0\n"
        )
        tokens = ",".join(map(str, self.tokens))
        base = self.run_tool("score-base", "--tokens", tokens, "--max-seq-len", "64")
        hooked = self.run_tool(
            "score-same",
            "--tokens",
            tokens,
            "--max-seq-len",
            "64",
            "--indexer-score-lib",
            str(same),
        )
        zeroed = self.run_tool(
            "score-zero",
            "--tokens",
            tokens,
            "--max-seq-len",
            "64",
            "--indexer-score-lib",
            str(zero),
        )
        receipt = json.loads((hooked / "receipt.json").read_text())
        self.assertEqual(receipt["indexer_score"]["kind"], "pinned (R-idx)")
        self.assertGreater(receipt["indexer_score"]["calls"], 0)
        compare = [sys.executable, str(HERE / "compare_traces.py")]
        equal = subprocess.run(
            compare + [str(base), str(hooked)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(equal.returncode, 0, equal.stdout + equal.stderr)
        differ = subprocess.run(
            compare + [str(base), str(zeroed)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(differ.returncode, 1, differ.stdout + differ.stderr)


if __name__ == "__main__":
    unittest.main()
