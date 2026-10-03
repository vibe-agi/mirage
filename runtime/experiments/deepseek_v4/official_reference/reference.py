"""Official DeepSeek-V4-Flash-0731 reference generator for Mirage prefill/decode gates.

Runs the pinned official ``inference/model.py`` (GB10-patched ``kernel.py``,
see official_source.py) for a token schedule -- a prompt of N tokens from
position 0, then D greedy decode steps -- and writes per-layer traces:
layer/branch hidden rows, Router ids/weights, window KV rows, compressed and
Indexer-K rows, sparse-Attention index lists (canonical, ordered), final
hidden/logits/greedy token and the complete per-layer state after the prompt.

Prompt modes (docs/plans/deepseek-v4-0731-prefill-contract.md):
  stepwise  prompt token p runs the official decode path (start_pos=p, one
            token).  This is the Mirage prefill contract ("R"): chunking and
            continuation are exact by construction.  Default.
  prefill   literal official ``forward(tokens[0:N], start_pos=0)``.  Diagnostic
            only: its numerics depend on N (cuBLAS/Torch reductions over M=N).

Contracts:
  official   official math only (TP1 on one GPU, or real TP2 with --tp2).
  mirage-v1  TP1 official + Mirage's frozen serving providers, exactly as the
             frozen per-layer references (woa_layer_reference.py,
             b12x_control/tp_ffn_oracle.py): vLLM FP8 WO-A (inverse RoPE +
             UE8M0 quant + DeepGEMM einsum) and DeepGEMM WO-B per TP rank,
             bf16(r0+r1); B12X W4A16 packed TP2 routed + TP-split official FP8
             shared, local bf16 combine per rank, bf16(local0+local1).
             Stepwise only (these providers are admitted at M=1).

Engines:
  single GPU (default): layer-major.  Each layer is built once, runs the whole
      prompt (one call in prefill mode, N one-token calls in stepwise mode) and
      keeps only its state; decode steps then stream the layers per token with
      cached dense weights and lazily loaded Experts.  Equivalent to the
      token-major loop because every layer is causal and has private state.
  --tp2 (torchrun, two hosts, contract official): all layers resident per rank,
      token-major, official collectives.  NCCL_PROTO=^LL128 is required.

Layer-subset runs (--layers A-B) feed the embedding of each token (as the
frozen per-layer Oracles do) or --input-hidden rows to layer A; with
--start-position P and --inject-state they start from a deterministic synthetic
or loaded history, so long-position (up to 1M) layer references cost seconds.
A segment that ends the model (A..42 with --input-hidden) also computes the head,
so full-model teacher-forced references split into bounded jobs.

Contract R-idx (--indexer-score-lib): the Indexer score einsum
"bshd,btd->bsht" -- the only decode-path cuBLAS call whose shape grows with the
context -- is replaced by the pinned row/column-invariant kernel that Mirage runs
(C ABI below; a .py file with score(q, kv) is accepted for CPU tests).  Head
sum, top-k and everything else stay official.

    extern "C" int mirage_v4_indexer_score(
        const void* q,    // [queries, heads, 128] BF16, contiguous
        const void* kv,   // [rows, 128] BF16, contiguous
        void* out,        // [queries, heads, rows] BF16
        int queries, int heads, int rows, void* cuda_stream);  // 0 = success
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from official_source import (
    environment,
    file_sha256,
    load_official,
    official_args,
    require,
    set_globals,
    sha256,
)

TP_DIM = {"embed": 0, "wq_b": 0, "wo_a": 0, "wo_b": 1, "head": 0, "attn_sink": 0,
          "weights_proj": 0}
STATE_SUFFIXES = ("kv_cache", "kv_state", "score_state")


# ------------------------------------------------------------------ helpers
def raw(value: torch.Tensor) -> bytes:
    flat = value.detach().contiguous().reshape(-1)
    return flat.view(torch.uint8).cpu().numpy().tobytes()


def row_digests(value: torch.Tensor) -> bytes:
    """SHA-256 of every row (dim 0) concatenated; 32 bytes per row."""
    rows = value.detach().contiguous().reshape(value.size(0), -1).view(torch.uint8).cpu()
    data = rows.numpy()
    return b"".join(hashlib.sha256(data[i].tobytes()).digest() for i in range(data.shape[0]))


def parse_range(text: str, limit: int) -> list[int]:
    if text in ("all", ""):
        return list(range(limit))
    if text == "none":
        return []
    values: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            values.extend(range(int(a), int(b) + 1))
        else:
            values.append(int(part))
    require(all(0 <= v < limit for v in values), f"range {text} outside [0, {limit})")
    return sorted(set(values))


def tp_key(name: str) -> str:
    """convert.py's key rule (including its 'tie2eid' spelling)."""
    if any(x in name for x in ["hc", "attn_sink", "tie2eid", "ape"]):
        return name.split(".")[-1]
    return name.split(".")[-2]


class IndexerScore:
    """Contract R-idx: the pinned Indexer score kernel in place of the einsum."""

    EQUATION = "bshd,btd->bsht"

    def __init__(self, path: Path):
        self.path, self.sha256, self.calls = path, file_sha256(path), 0
        if path.suffix == ".py":
            spec = importlib.util.spec_from_file_location("indexer_score_impl", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.fn = module.score
        else:
            function = ctypes.CDLL(str(path)).mirage_v4_indexer_score
            function.restype = ctypes.c_int
            function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            self.fn = lambda q, kv: self._library(function, q, kv)

    @staticmethod
    def _library(function, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        batch, queries, heads, dim = q.shape
        require(batch == 1 and kv.size(0) == 1 and dim == 128 and kv.size(-1) == 128,
                "pinned Indexer score takes one sequence with 128-wide rows")
        require(q.dtype == kv.dtype == torch.bfloat16 and q.is_cuda, "BF16 CUDA operands")
        qc, kvc = q.contiguous(), kv[0].contiguous()
        rows = kvc.size(0)
        out = torch.empty((1, queries, heads, rows), dtype=torch.bfloat16, device=q.device)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        status = function(qc.data_ptr(), kvc.data_ptr(), out.data_ptr(), queries, heads, rows,
                          stream)
        require(status == 0, f"mirage_v4_indexer_score failed with status {status}")
        return out

    def einsum(self, equation: str, *operands):
        if equation != self.EQUATION:
            return torch.einsum(equation, *operands)
        self.calls += 1
        return self.fn(*operands)


class OfficialTorch:
    """model.py's module-global ``torch`` with only the Indexer einsum swapped."""

    def __init__(self, score: IndexerScore):
        self._score = score

    def __getattr__(self, name: str):
        return getattr(torch, name)

    def einsum(self, equation: str, *operands):
        return self._score.einsum(equation, *operands)


class Checkpoint:
    """Read-only HF safetensors access with convert.py TP sharding in memory."""

    def __init__(self, root: Path):
        from safetensors import safe_open
        self.root = root
        self.index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self._open = safe_open
        self._handles: dict[str, object] = {}

    def has(self, name: str) -> bool:
        return name in self.index

    def tensor(self, name: str) -> torch.Tensor:
        shard = self.index[name]
        handle = self._handles.get(shard)
        if handle is None:
            handle = self._open(str(self.root / shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        return handle.get_tensor(name)

    def sharded(self, name: str, world: int, rank: int) -> torch.Tensor:
        value = self.tensor(name)
        if world == 1 or ("experts" in name and "shared_experts" not in name):
            return value
        dim = TP_DIM.get(tp_key(name))
        if dim is None:
            return value
        require(value.size(dim) % world == 0, f"TP dimension of {name} not divisible")
        size = value.size(dim) // world
        return value.narrow(dim, rank * size, size).contiguous()


def fold_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """convert.py: FP8 wo_a with 128x128 UE8M0 blocks -> BF16 (per TP shard)."""
    value = weight.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() * \
        scale[:, None, :, None].float()
    return value.flatten(2, 3).flatten(0, 1).bfloat16()


# ------------------------------------------------------------------ capture
@dataclass
class LayerCapture:
    """Per-call capture for one Block (rows = tokens of the call)."""
    layer: int
    start: int
    rows: int
    values: dict = field(default_factory=dict)
    sparse: list = field(default_factory=list)   # (q, kv, topk, o_raw)
    hc_pre: list = field(default_factory=list)   # (x, post, comb)
    extra: dict = field(default_factory=dict)


class CaptureContext:
    """Routes module hooks/wrappers to the capture of the Block being run."""

    def __init__(self):
        self.current: LayerCapture | None = None
        self.detail = False

    @contextlib.contextmanager
    def active(self, capture: LayerCapture, detail: bool):
        self.current, self.detail = capture, detail
        try:
            yield capture
        finally:
            self.current, self.detail = None, False


# ------------------------------------------------------------ Mirage v1 providers
class MirageV1Providers:
    """Frozen serving providers of Mirage's V4-0731 decode contract (TP2 on one GPU).

    Replicates woa_layer_reference.py (WO-A/WO-B) and b12x_control/tp_ffn_oracle.py
    (B12X packed TP2 routed + TP-split official FP8 shared) call by call,
    including their repeat-until-stable launches.
    """

    def __init__(self, ckpt: Checkpoint, kernel, device):
        from b12x.moe.fused.w4a16.kernel import run_w4a16_moe
        from b12x.moe.fused.w4a16.prepare import (
            make_w4a16_packed_buffers,
            prepare_w4a16_packed_weights,
        )
        from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as mm
        from vllm.model_executor.layers.quantization.utils import fp8_utils
        from vllm.models.deepseek_v4.nvidia.ops import o_proj
        from vllm.utils import deep_gemm
        require(o_proj.compute_fp8_einsum_recipe() == ((1, 1, 128), True) and
                deep_gemm.is_deep_gemm_e8m0_used(), "serving packed UE8M0 policy differs")
        self.ckpt, self.kernel, self.device = ckpt, kernel, device
        self.fp8_utils, self.o_proj, self.mm = fp8_utils, o_proj, mm
        self.run_w4a16_moe = run_w4a16_moe
        self.make_buffers = make_w4a16_packed_buffers
        self.prepare = prepare_w4a16_packed_weights
        self.layer_cache: dict[int, dict] = {}
        self.templates: list | None = None
        self.template_layer = [None, None]
        self.template_experts: list[set] = [set(), set()]
        self.buffers = {}
        modules = [fp8_utils, o_proj, mm, deep_gemm]
        import b12x.moe.fused.w4a16.kernel as w4a16_kernel
        import b12x.moe.fused.w4a16.prepare as w4a16_prepare
        modules += [w4a16_kernel, w4a16_prepare]
        self.provenance = {m.__name__: file_sha256(Path(m.__file__)) for m in modules}
        from vllm import _C_stable_libtorch as ops
        self.provenance["vllm._C_stable_libtorch"] = file_sha256(Path(ops.__file__))

    # -- WO-A / WO-B (woa_layer_reference.py)
    def layer_wo(self, layer: int) -> dict:
        cached = self.layer_cache.get(layer)
        if cached is not None:
            return cached
        prefix = f"layers.{layer}.attn."
        wa, sa = (self.ckpt.tensor(prefix + n).to(self.device) for n in ("wo_a.weight", "wo_a.scale"))
        wb, sb = (self.ckpt.tensor(prefix + n).to(self.device) for n in ("wo_b.weight", "wo_b.scale"))
        value = {"a": [], "b": []}
        for rank in (0, 1):
            w, s = self.fp8_utils.deepgemm_post_process_fp8_weight_block(
                wa[rank * 4096:(rank + 1) * 4096].contiguous(),
                sa[rank * 32:(rank + 1) * 32].contiguous(), (128, 128),
                use_e8m0=True, is_bmm=True, bmm_batch_size=4)
            value["a"].append(SimpleNamespace(weight=w, weight_scale_inv=s))
            w, s = self.fp8_utils.deepgemm_post_process_fp8_weight_block(
                wb[:, rank * 4096:(rank + 1) * 4096].contiguous(),
                sb[:, rank * 32:(rank + 1) * 32].contiguous(), (128, 128), use_e8m0=True)
            value["b"].append((w, s))
        self.layer_cache[layer] = value  # 64 MiB per layer; kept for decode steps
        return value

    def attention_output(self, layer: int, raw_sparse: torch.Tensor, position: int,
                         rotary: torch.Tensor, capture: LayerCapture | None) -> torch.Tensor:
        require(raw_sparse.shape == (1, 1, 64, 512), "mirage-v1 WO is admitted for one token")
        weights = self.layer_wo(layer)
        positions = torch.tensor([position], dtype=torch.int64, device=self.device)
        partials = []
        for rank in (0, 1):
            q = raw_sparse.reshape(1, 64, 512)[:, rank * 32:(rank + 1) * 32].contiguous()
            repeated = [self.o_proj.deep_gemm_fp8_o_proj(
                q, positions, rotary, weights["a"][rank], torch.nn.Identity(), n_groups=4,
                heads_per_group=8, nope_dim=448, rope_dim=64, o_lora_rank=1024,
                einsum_recipe=(1, 1, 128), tma_aligned_scales=True).reshape(1, 4096)
                for _ in range(3)]
            require(torch.equal(repeated[1], repeated[2]), "WO-A boundary is not repeatable")
            woa = repeated[-1]
            aq = torch.empty((1, 4096), dtype=torch.float8_e4m3fn, device=self.device)
            backing = torch.zeros(32, dtype=torch.int32, device=self.device)
            asc = backing.as_strided((1, 8), (1, 4))  # full 128-byte TMA footprint
            torch.ops._C.per_token_group_fp8_quant_packed(woa, aq, asc, 128, 1e-10, -448.0, 448.0)
            out = torch.empty((1, 4096), dtype=torch.bfloat16, device=self.device)
            w, s = weights["b"][rank]
            outs = []
            for _ in range(3):
                self.mm._fp8_gemm_nt_op(aq, asc, w, s, out, True)
                outs.append(out.clone())
            require(torch.equal(outs[1], outs[2]), "WO-B boundary is not repeatable")
            partials.append(outs[-1])
            if capture is not None:
                capture.extra[f"rank{rank}_woa_bf16"] = woa.clone()
                capture.extra[f"rank{rank}_wob_partial_bf16"] = outs[-1]
        return (partials[0].float() + partials[1].float()).bfloat16().view(1, 1, 4096)

    # -- routed B12X + shared (tp_ffn_oracle.py)
    def _template(self, rank: int):
        if self.templates is None:
            self.templates = []
            for _ in (0, 1):
                w13 = torch.zeros((256, 2048, 2048), dtype=torch.uint8, device=self.device)
                w13s = torch.zeros((256, 2048, 128), dtype=torch.uint8, device=self.device)
                w2 = torch.zeros((256, 4096, 512), dtype=torch.uint8, device=self.device)
                w2s = torch.zeros((256, 4096, 32), dtype=torch.uint8, device=self.device)
                unit = torch.ones(256, dtype=torch.float32, device=self.device)
                self.templates.append(self.prepare(
                    w13, w13s, unit, w2, w2s, unit, activation="silu",
                    params_dtype=torch.bfloat16, source_format="fp4_e8m0_k32",
                    w13_layout="w31", reuse_input_storage=True))
        return self.templates[rank]

    def _fill_experts(self, layer: int, experts: list[int]) -> None:
        """Prepare only the selected Experts into the persistent 256-slot tables.

        b12x's fp4_e8m0_k32 preparation is per Expert (no cross-Expert state),
        so a 1-Expert preparation copied into slot e equals slot e of a full
        256-Expert preparation; unselected slots are never read by the kernel.
        """
        for rank in (0, 1):
            template = self._template(rank)
            if self.template_layer[rank] != layer:
                self.template_layer[rank] = layer
                self.template_experts[rank] = set()
            missing = [e for e in experts if e not in self.template_experts[rank]]
            for expert in missing:
                prefix = f"layers.{layer}.ffn.experts.{expert}."
                w1 = self.ckpt.tensor(prefix + "w1.weight").view(torch.uint8)
                w3 = self.ckpt.tensor(prefix + "w3.weight").view(torch.uint8)
                s1 = self.ckpt.tensor(prefix + "w1.scale").view(torch.uint8)
                s3 = self.ckpt.tensor(prefix + "w3.scale").view(torch.uint8)
                w2 = self.ckpt.tensor(prefix + "w2.weight").view(torch.uint8)
                s2 = self.ckpt.tensor(prefix + "w2.scale").view(torch.uint8)
                row = rank * 1024
                w13 = torch.cat([w1[row:row + 1024], w3[row:row + 1024]]).unsqueeze(0)
                w13s = torch.cat([s1[row:row + 1024], s3[row:row + 1024]]).unsqueeze(0)
                down = w2[:, rank * 512:(rank + 1) * 512].unsqueeze(0)
                downs = s2[:, rank * 32:(rank + 1) * 32].unsqueeze(0)
                unit = torch.ones(1, dtype=torch.float32, device=self.device)
                one = self.prepare(
                    w13.contiguous().to(self.device), w13s.contiguous().to(self.device), unit,
                    down.contiguous().to(self.device), downs.contiguous().to(self.device), unit,
                    activation="silu", params_dtype=torch.bfloat16,
                    source_format="fp4_e8m0_k32", w13_layout="w31", reuse_input_storage=True)
                for name in ("w13", "w13_scale", "w2", "w2_scale"):
                    getattr(template, name)[expert].copy_(getattr(one, name)[0])
                self.template_experts[rank].add(expert)

    def _launch(self, rank, hidden, ids, weights):
        prepared = self._template(rank)
        buffers = self.buffers.get(rank)
        if buffers is None:
            buffers = self.make_buffers(prepared, m=1, topk=6, dtype=torch.bfloat16,
                                        device=self.device)
            self.buffers[rank] = buffers
        outs = []
        for _ in range(2):
            self.run_w4a16_moe(
                hidden, prepared, weights, ids, activation="silu",
                intermediate_cache13=buffers.intermediate_cache13,
                intermediate_cache2=buffers.intermediate_cache2, output=buffers.output,
                fc1_c_tmp=buffers.fc1_c_tmp, fc2_c_tmp=buffers.fc2_c_tmp,
                packed_route_indices=buffers.packed_route_indices,
                block_expert_ids=buffers.block_expert_ids,
                packed_route_count=buffers.packed_route_count,
                expert_offsets=buffers.expert_offsets, swiglu_limit=10.0)
            outs.append(buffers.output.clone())
        require(torch.equal(outs[0], outs[1]), "packed routed reference is not repeatable")
        return outs[-1]

    def _shared(self, layer, rank, q, scale, capture):
        kernel = self.kernel
        cache = self.layer_cache.setdefault(("shared", layer), {})
        if rank not in cache:
            names = {f"{p}.{k}": self.ckpt.tensor(f"layers.{layer}.ffn.shared_experts.{p}.{k}")
                     for p in ("w1", "w2", "w3") for k in ("weight", "scale")}
            parts = {}
            for projection in ("w1", "w3", "w2"):
                w, s = names[f"{projection}.weight"], names[f"{projection}.scale"]
                if projection == "w2":
                    w = w[:, rank * 1024:(rank + 1) * 1024]
                    s = s[:, rank * 8:(rank + 1) * 8]
                else:
                    w = w[rank * 1024:(rank + 1) * 1024]
                    s = s[rank * 8:(rank + 1) * 8]
                parts[projection] = (w.contiguous().to(self.device), s.contiguous().to(self.device))
            cache[rank] = parts
        parts = cache[rank]

        def project(projection, x, xscale):
            w, s = parts[projection]
            output = torch.empty((1, w.shape[0]), dtype=torch.bfloat16, device=self.device)
            launch = kernel.fp8_gemm_kernel(w.shape[0], w.shape[1], scale_dtype=kernel.FE8M0)
            for _ in range(2):
                launch(x, w, output, xscale, s)
            first = output.clone()
            launch(x, w, output, xscale, s)
            require(torch.equal(first, output), f"shared {projection} is not repeatable")
            return output
        gate, up = project("w1", q, scale), project("w3", q, scale)
        gate = gate.float().clamp(max=10)
        activation = (gate / (1 + torch.exp(-gate)) * up.float().clamp(-10, 10)).bfloat16()
        aq, asc = kernel.act_quant(activation, 128, "ue8m0", torch.float8_e8m0fnu)
        return project("w2", aq, asc)

    def ffn(self, layer: int, gate, x: torch.Tensor, input_ids: torch.Tensor,
            capture: LayerCapture | None) -> torch.Tensor:
        shape = x.size()
        hidden = x.view(-1, 4096)
        require(hidden.size(0) == 1, "mirage-v1 FFN is admitted for one token")
        weights, indices = gate(hidden, input_ids.flatten())
        ids = indices.to(torch.int32)
        self._fill_experts(layer, sorted(set(ids.flatten().tolist())))
        q, scale = self.kernel.act_quant(hidden, 128, "ue8m0", torch.float8_e8m0fnu)
        local = []
        for rank in (0, 1):
            routed = self._launch(rank, hidden, ids, weights)
            shared = self._shared(layer, rank, q, scale, capture)
            local.append((routed.float() + shared.float()).bfloat16())
            if capture is not None:
                capture.extra[f"rank{rank}_routed_bf16"] = routed
                capture.extra[f"rank{rank}_routed_fp32"] = routed.float()
                capture.extra[f"rank{rank}_shared_bf16"] = shared
        ffn = (local[0].float() + local[1].float()).bfloat16()
        if capture is not None:
            capture.extra["local_reduce_ffn_bf16"] = ffn
            capture.extra["routed_fp32"] = capture.extra["rank0_routed_fp32"] + \
                capture.extra["rank1_routed_fp32"]
            capture.extra["shared_bf16"] = (capture.extra["rank0_shared_bf16"].float() +
                                            capture.extra["rank1_shared_bf16"].float()).bfloat16()
        return ffn.view(shape)


# ------------------------------------------------------------------ runner
class Runner:
    def __init__(self, official, kernel, ckpt: Checkpoint, args, *, world: int, rank: int,
                 contract: str, device: torch.device, resident: bool, detail_layers: set,
                 providers: MirageV1Providers | None = None):
        self.official, self.kernel, self.ckpt, self.args = official, kernel, ckpt, args
        self.world, self.rank, self.contract, self.device = world, rank, contract, device
        self.resident = resident
        self.detail_layers = detail_layers
        self.providers = providers
        self.dense: dict[int, dict[str, torch.Tensor]] = {}
        self.states: dict[int, dict[str, torch.Tensor]] = {}
        self.blocks: dict[int, object] = {}
        self.capture = CaptureContext()
        self._install_sparse_wrapper()
        self.expert_loads = 0

    # -- construction
    def _install_sparse_wrapper(self) -> None:
        official = self.official
        original = official.sparse_attn
        capture = self.capture

        def traced(q, kv, sink, topk, scale):
            o = original(q, kv, sink, topk, scale)
            current = capture.current
            if current is not None:
                current.sparse.append((q.detach().clone() if capture.detail else None,
                                       kv.detach() if capture.detail else None,
                                       topk.detach().clone(), o.detach().clone(), kv))
            return o
        official.sparse_attn = traced

    def build_block(self, layer: int):
        official, args = self.official, self.args
        if layer in self.blocks:
            return self.blocks[layer]
        with torch.device(self.device):
            block = official.Block(layer, args)
        dense = self.dense.get(layer)
        prefix = f"layers.{layer}."
        experts = []
        for name, param in block.named_parameters():
            if ".experts." in name and "shared_experts" not in name:
                experts.append((name, param))
                continue
            if dense is not None and name in dense:
                param.data = dense[name]
                continue
            if name == "attn.wo_a.weight":
                if self.contract == "mirage-v1":
                    value = torch.zeros(param.shape, dtype=param.dtype)
                else:
                    value = fold_wo_a(self.ckpt.sharded(prefix + name, self.world, self.rank),
                                      self.ckpt.sharded(prefix + "attn.wo_a.scale",
                                                        self.world, self.rank))
            else:
                value = self.ckpt.sharded(prefix + name, self.world, self.rank)
            if param.dtype == torch.float4_e2m1fn_x2 and value.dtype == torch.int8:
                value = value.view(torch.float4_e2m1fn_x2)
            require(tuple(value.shape) == tuple(param.shape),
                    f"parameter shape differs: {prefix}{name} {tuple(value.shape)} vs "
                    f"{tuple(param.shape)}")
            param.data.copy_(value)
        self.dense[layer] = {name: param.data for name, param in block.named_parameters()
                             if not (".experts." in name and "shared_experts" not in name)}
        if self.contract == "official":
            self._lazy_experts(block, layer, experts)
        state = self.states.get(layer)
        if state is not None:
            for name, value in state.items():
                owner, attr = self._buffer_owner(block, name)
                owner._buffers[attr] = value
        if self.contract == "mirage-v1":
            self._install_mirage_v1(block, layer)
        self._install_hooks(block, layer)
        if self.resident:
            self.blocks[layer] = block
        return block

    @staticmethod
    def _buffer_owner(block, name: str):
        parts = name.split(".")
        owner = block
        for part in parts[:-1]:
            owner = getattr(owner, part)
        return owner, parts[-1]

    def _lazy_experts(self, block, layer: int, experts) -> None:
        """Load a routed Expert's FP4 weights the first time the MoE calls it."""
        loaded: set[int] = set()
        by_expert: dict[int, list] = {}
        for name, param in experts:
            by_expert.setdefault(int(name.split(".")[2]), []).append((name, param))
        prefix = f"layers.{layer}."

        def hook_for(index):
            def hook(_module, _inputs):
                if index in loaded:
                    return
                for name, param in by_expert[index]:
                    value = self.ckpt.tensor(prefix + name)
                    if param.dtype == torch.float4_e2m1fn_x2 and value.dtype == torch.int8:
                        value = value.view(torch.float4_e2m1fn_x2)
                    require(tuple(value.shape) == tuple(param.shape), f"Expert shape {name}")
                    param.data.copy_(value)
                loaded.add(index)
                self.expert_loads += 1
            return hook
        for index in by_expert:
            block.ffn.experts[index].register_forward_pre_hook(hook_for(index))

    def _install_mirage_v1(self, block, layer: int) -> None:
        providers, capture = self.providers, self.capture
        attention = block.attn
        rotary = torch.cat((attention.freqs_cis.real, attention.freqs_cis.imag), -1).contiguous()

        def serving_wo(_module, _argument):
            current = capture.current
            require(current is not None and current.sparse, "WO without captured sparse output")
            raw_sparse = current.sparse[-1][3]
            return providers.attention_output(layer, raw_sparse, current.extra["position"],
                                              rotary, current)
        attention.wo_b.forward = MethodType(serving_wo, attention.wo_b)

        def serving_ffn(module, x, input_ids):
            return providers.ffn(layer, module.gate, x, input_ids, capture.current)
        block.ffn.forward = MethodType(serving_ffn, block.ffn)

    def _install_hooks(self, block, layer: int) -> None:
        capture = self.capture

        def store(role):
            def hook(_module, _inputs, output):
                current = capture.current
                if current is not None:
                    if role == "route":
                        current.values["route_weights"] = output[0].detach().clone()
                        current.values["route_ids"] = output[1].detach().to(torch.int32)
                    else:
                        current.values[role] = output.detach().clone()
            return hook
        for role, module in (("attn_input", block.attn_norm), ("attn_output", block.attn),
                             ("ffn_input", block.ffn_norm), ("route", block.ffn.gate),
                             ("ffn_output", block.ffn)):
            module.register_forward_hook(store(role))
        detail = layer in self.detail_layers
        if detail:
            attn = block.attn
            for role, module in (("wq_a", attn.wq_a), ("q_norm", attn.q_norm),
                                 ("wq_b", attn.wq_b), ("wkv", attn.wkv), ("kv_norm", attn.kv_norm)):
                module.register_forward_hook(store(role))
            original = block.hc_pre

            def traced_hc_pre(x, *rest):
                result = original(x, *rest)
                current = capture.current
                if current is not None:
                    current.hc_pre.append((x.detach().clone(), result[1].detach().clone(),
                                           result[2].detach().clone()))
                return result
            block.hc_pre = traced_hc_pre

    def save_state(self, layer: int, block) -> None:
        self.states[layer] = {name: value for name, value in block.named_buffers()
                              if name.endswith(STATE_SUFFIXES)}

    def release(self, layer: int, block) -> None:
        self.save_state(layer, block)
        if not self.resident:
            del block

    # -- one call of one layer
    def run_layer(self, block, layer: int, x: torch.Tensor, start: int,
                  input_ids: torch.Tensor) -> tuple[torch.Tensor, LayerCapture]:
        capture = LayerCapture(layer=layer, start=start, rows=x.size(1))
        capture.extra["position"] = start
        attn = block.attn
        ratio = attn.compress_ratio
        before = start // ratio if ratio else 0
        with self.capture.active(capture, layer in self.detail_layers), torch.inference_mode():
            out = block(x, start, input_ids)
        capture.values["hidden_out"] = out.detach().clone()
        end = start + x.size(1)
        if ratio:
            rows = end // ratio
            win = attn.window_size
            capture.values["compressed_kv"] = attn.kv_cache[0, win + before: win + rows].clone()
            if attn.indexer is not None:
                capture.values["indexer_kv"] = attn.indexer.kv_cache[0, before:rows].clone()
        return out, capture


# ------------------------------------------------------------------ traces
class TraceWriter:
    """Per-row roles per layer, position-ordered.

    Row digests stay in memory (32 B/row); full rows are appended to
    layers/Lxx/<role>.bin as they arrive, so host memory stays bounded for
    32K+ prompts.  Full rows are always written for route ids/weights and the
    compressed/Indexer-K rows; the large roles only for --dump-layers
    (sparse_out additionally needs --detail).
    """

    def __init__(self, root: Path, layers: list[int], dump_layers: set, window: int,
                 ratios: dict, harness: dict, detail: bool = False, hc_post=None):
        self.root, self.layers, self.dump_layers = root, layers, dump_layers
        self.window, self.ratios, self.harness = window, ratios, harness
        self.detail = detail
        self.hc_post = hc_post  # official Block.hc_post (unbound; self unused)
        self.digests: dict[tuple[int, str], list[bytes]] = {}
        self.streams: dict[tuple[int, str], object] = {}
        self.meta: dict[tuple[int, str], dict] = {}
        self.harness_positions: dict[int, list[dict]] = {}

    def _append(self, layer: int, role: str, value: torch.Tensor, kind: str = "rows") -> None:
        key = (layer, role)
        stream = self.streams.get(key)
        if stream is None:
            path = self.root / "layers" / f"L{layer:02d}" / f"{role}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("wb")
            self.streams[key] = stream
            self.meta[key] = {"kind": kind, "dtype": str(value.dtype).removeprefix("torch."),
                              "row_shape": list(value.shape[1:]), "rows": 0}
        stream.write(raw(value))
        self.meta[key]["rows"] += value.size(0) if kind == "rows" else value.numel()

    @staticmethod
    def canonical_indices(topk: torch.Tensor, start: int, rows: int,
                          window: int) -> list:
        """Raw sparse index rows -> int32 [n_window, n_compressed, positions..., rows...].

        The official list is [window part | compressed part] with -1 padding
        only; window indices address the call's kv (prefill: absolute
        position) or the 128-slot ring (decode: slot = position % 128);
        compressed indices are offset by N (prefill) or by the window size.
        """
        idx = topk.reshape(rows, -1).cpu().numpy().astype(np.int64)
        offset = rows if start == 0 else window
        positions = start + np.arange(rows, dtype=np.int64)[:, None]
        window_value = idx if start == 0 else positions - ((positions - idx) % window)
        valid = idx >= 0
        is_window = valid & (idx < offset)
        mapped = np.where(is_window, window_value, idx - offset)
        n_window = is_window.sum(1)
        n_compressed = (valid & ~is_window).sum(1)
        return [np.concatenate(([n_window[r], n_compressed[r]], mapped[r][valid[r]]))
                .astype(np.int32) for r in range(rows)]

    def add(self, capture: LayerCapture, x_in: torch.Tensor, token_ids: torch.Tensor) -> None:
        layer, rows = capture.layer, capture.rows
        v = capture.values
        require(len(capture.sparse) == 1, "one sparse Attention call per layer call")
        _q, _kv_detail, topk, o_raw, kv = capture.sparse[0]
        if capture.start == 0:
            window_rows = kv[0, :rows]
        else:
            window_rows = kv[0, capture.start % self.window].unsqueeze(0)
        canonical = self.canonical_indices(topk, capture.start, rows, self.window)
        index_blob = torch.from_numpy(np.concatenate(canonical))
        per_row = {
            "hidden_in": x_in[0], "hidden_out": v["hidden_out"][0], "attn_input": v["attn_input"][0],
            "attn_output": v["attn_output"][0], "ffn_input": v["ffn_input"][0],
            "ffn_output": v["ffn_output"][0], "window_kv": window_rows, "sparse_out": o_raw[0],
        }
        for role, value in per_row.items():
            self.digests.setdefault((layer, role), []).append(row_digests(value))
            if layer in self.dump_layers and (role != "sparse_out" or self.detail):
                self._append(layer, role, value.detach().cpu())
        self.digests.setdefault((layer, "indices"), []).append(b"".join(
            hashlib.sha256(row.tobytes()).digest() for row in canonical))
        self._append(layer, "route_ids", v["route_ids"].reshape(rows, -1).cpu())
        self._append(layer, "route_weights", v["route_weights"].reshape(rows, -1).cpu())
        for role in ("compressed_kv", "indexer_kv"):
            if role in v and v[role].numel():
                self._append(layer, role, v[role].cpu())
        if layer in self.dump_layers:
            self._append(layer, "indices_canonical", index_blob, kind="canonical_index_rows")
        if layer in self.harness:
            self._harness(capture, x_in, token_ids, canonical)

    def _harness(self, capture: LayerCapture, x_in, token_ids, canonical) -> None:
        """layer0_full_oracle-compatible per-position artifacts (one-token calls)."""
        wanted = self.harness[capture.layer]
        if capture.rows != 1 or capture.start not in wanted:
            return
        v, extra = capture.values, capture.extra
        q, kv_detail, topk, o_raw, _kv = capture.sparse[0]
        roles = {
            "expanded_input_bf16": x_in, "token_i64": token_ids.reshape(1).to(torch.int64),
            "attention_input_bf16": v["attn_input"], "attention_output_bf16": v["attn_output"],
            "ffn_input_bf16": v["ffn_input"], "input_bf16": v["ffn_input"].reshape(1, -1),
            "route_ids_i32": v["route_ids"].reshape(1, -1),
            "route_weights_fp32": v["route_weights"].reshape(1, -1),
            "ffn_output_bf16": v["ffn_output"], "ffn_bf16": v["ffn_output"].reshape(1, -1),
            "layer_output_bf16": v["hidden_out"], "sparse_indices_i32": topk.to(torch.int32),
            "sparse_output_bf16": o_raw,
        }
        for role in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm"):
            if role in v:
                roles[f"{role}_bf16"] = v[role]
        if q is not None:
            roles["sparse_q_bf16"] = q
            roles["sparse_kv_bf16"] = kv_detail
        if len(capture.hc_pre) == 2:
            roles["ffn_residual_bf16"] = capture.hc_pre[1][0]
            roles["ffn_post_fp32"] = capture.hc_pre[1][1]
            roles["ffn_comb_fp32"] = capture.hc_pre[1][2]
        for key, value in extra.items():
            if isinstance(value, torch.Tensor):
                roles[key] = value
        if "local_reduce_ffn_bf16" in extra:
            # mirage-v1: the layer output IS the per-rank local combine + bf16
            # all-reduce (layer0_ffn_model_runtime's deferred-FFN SPMD gate).
            # tp_ffn_oracle's ffn_bf16 / layer_output_bf16 are the NON-local
            # bf16(routed_fp32 + shared) and its official hc_post.
            non_local = (extra["routed_fp32"] + extra["shared_bf16"].float()).bfloat16()
            roles["local_reduce_layer_output_bf16"] = v["hidden_out"]
            roles["ffn_bf16"] = non_local.reshape(1, -1)
            roles["local_reduce_ffn_bf16"] = extra["local_reduce_ffn_bf16"].reshape(1, -1)
            require(self.hc_post is not None and len(capture.hc_pre) == 2,
                    "mirage-v1 harness needs the FFN hc_pre values")
            residual, post, comb = capture.hc_pre[1][:3]
            roles["layer_output_bf16"] = self.hc_post(
                None, non_local.reshape(1, 1, -1), residual, post, comb)
        state = extra.get("state_snapshot", {})
        roles.update(state)
        self.harness_positions.setdefault(capture.layer, []).append(
            {"position": capture.start, "roles": {k: t.detach().cpu() for k, t in roles.items()}})

    def write(self, extra_receipt: dict) -> tuple[dict, dict]:
        """Write traces; returns (file sha256 map, per-role layout metadata)."""
        layers_dir = self.root / "layers"
        layers_dir.mkdir(exist_ok=True)
        meta = {}
        for (layer, role), chunks in sorted(self.digests.items()):
            path = layers_dir / f"L{layer:02d}" / f"{role}.sha256"
            path.parent.mkdir(exist_ok=True)
            payload = b"".join(chunks)
            path.write_bytes(payload)
            meta[f"L{layer:02d}/{role}.sha256"] = {"kind": "row_sha256", "rows": len(payload) // 32}
        for (layer, role), stream in sorted(self.streams.items()):
            stream.close()
            info = self.meta[(layer, role)]
            meta[f"L{layer:02d}/{role}.bin"] = {
                "kind": info["kind"], "dtype": info["dtype"],
                "shape": [info["rows"], *info["row_shape"]] if info["kind"] == "rows"
                else [info["rows"]]}
        for layer, positions in self.harness_positions.items():
            root = self.root / "harness" / f"layer-{layer}"
            root.mkdir(parents=True, exist_ok=True)
            summary = []
            routes = []
            for item in sorted(positions, key=lambda p: p["position"]):
                directory = root / f"position-{item['position']}"
                directory.mkdir()
                artifacts = []
                for role, value in sorted(item["roles"].items()):
                    payload = raw(value)
                    (directory / f"{role}.bin").write_bytes(payload)
                    artifacts.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                                      "shape": list(value.shape), "bytes": len(payload),
                                      "sha256": sha256(payload)})
                routes.append(item["roles"]["route_ids_i32"].flatten().tolist())
                receipt = {**extra_receipt, "layer_id": layer, "layer_ids": [layer],
                           "position": item["position"], "artifacts": artifacts,
                           "compress_ratio": self.ratios.get(layer, 0)}
                (directory / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=1))
                summary.append({"position": item["position"],
                                "receipt_sha256": file_sha256(directory / "receipt.json")})
            (root / "receipt.json").write_text(json.dumps(
                {**extra_receipt, "layer_id": layer, "layer_ids": [layer], "route_ids": routes,
                 "compress_ratio": self.ratios.get(layer, 0), "positions": summary},
                sort_keys=True, indent=1))
        files = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != "receipt.json":
                files[str(path.relative_to(self.root))] = file_sha256(path)
        return files, meta


# ------------------------------------------------------------------ schedule
def load_tokens(args) -> list[int]:
    if args.tokens:
        return [int(t) for t in args.tokens.split(",")]
    if args.tokens_file:
        value = json.loads(Path(args.tokens_file).read_text())
        return [int(t) for t in (value["tokens"] if isinstance(value, dict) else value)]
    require(args.synthetic > 0, "provide --tokens, --tokens-file or --synthetic N")
    generator = torch.Generator().manual_seed(args.seed)
    # Ordinary vocabulary ids only (0/1 are BOS/EOS; the top ids are special).
    return torch.randint(1000, 128000, (args.synthetic,), generator=generator,
                         device="cpu").tolist()


def synthetic_history(runner: Runner, block, layer: int, start: int, seed: int,
                      tie_fraction: float) -> dict:
    """Deterministic plausible state for positions [0, start) of one layer.

    Window slots, compressed rows and Indexer-K rows pass through the official
    fake quantizers so they are in the image of the official computation;
    compressor tails hold raw kv / score+ape rows.  ``tie_fraction`` duplicates
    Indexer-K rows so equal Indexer scores (top-k ties) are guaranteed.
    """
    official, kernel = runner.official, runner.kernel
    gen = torch.Generator(device=runner.device).manual_seed(seed * 1000003 + layer)
    attn = block.attn
    win, ratio = attn.window_size, attn.compress_ratio
    rd = attn.rope_head_dim
    injected = {}

    def f32(shape):
        return torch.randn(shape, generator=gen, device=runner.device, dtype=torch.float32)

    def bf16(shape, scale=1.0):
        return (f32(shape) * scale).bfloat16()
    with torch.inference_mode():
        window = bf16((1, win, attn.head_dim), 0.5)
        kernel.act_quant(window[..., :-rd], 64, official.scale_fmt, official.scale_dtype, True)
        attn.kv_cache[:, :win] = window
        if ratio:
            rows = start // ratio
            compressed = bf16((1, rows, attn.head_dim), 0.5)
            if rows:
                kernel.act_quant(compressed[..., :-rd], 64, official.scale_fmt,
                                 official.scale_dtype, True)
            attn.kv_cache[:, win:win + rows] = compressed
            for name, comp in (("compressor", attn.compressor),
                               ("indexer_compressor",
                                attn.indexer.compressor if attn.indexer is not None else None)):
                if comp is None:
                    continue
                comp.kv_state.copy_(f32(comp.kv_state.shape))
                comp.score_state.copy_(f32(comp.score_state.shape))
            if attn.indexer is not None:
                index_rows = start // attn.indexer.compress_ratio
                keys = bf16((1, index_rows, attn.indexer.head_dim))
                if index_rows:
                    keys = official.rotate_activation(keys)
                    kernel.fp4_act_quant(keys, official.fp4_block_size, True)
                    duplicates = int(index_rows * tie_fraction)
                    if duplicates:
                        source = torch.randint(0, index_rows, (duplicates,), generator=gen,
                                               device=runner.device)
                        target = torch.randint(0, index_rows, (duplicates,), generator=gen,
                                               device=runner.device)
                        keys[0, target] = keys[0, source]
                attn.indexer.kv_cache[:, :index_rows] = keys
    for name, value in block.named_buffers():
        if name.endswith(STATE_SUFFIXES):
            injected[name] = value.detach().clone()
    return injected


# ------------------------------------------------------------------ main flow
def run(args) -> None:
    started = time.time()
    world, rank = 1, 0
    if args.device.startswith("cuda"):
        torch.cuda.set_device(0)  # one GB10 per host; before any communicator exists
    if args.tp2:
        import torch.distributed as dist
        dist.init_process_group(args.dist_backend)
        world, rank = dist.get_world_size(), dist.get_rank()
        require(world == 2, "--tp2 requires exactly two ranks")
        require(args.contract == "official", "--tp2 runs the official contract only")
        require(args.dist_backend != "nccl" or os.environ.get("NCCL_PROTO") == "^LL128",
                "set NCCL_PROTO=^LL128 (LL128 made official TP2 references diverge)")
    # Only rank 0 writes the output directory (rank 1 may share a filesystem).
    require(rank != 0 or not args.output.exists(), "output must be new")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.bfloat16)
    tokens = load_tokens(args)
    prompt = len(tokens)
    require(prompt >= 1 and args.decode >= 0, "empty schedule")
    start_position = args.start_position
    end_position = start_position + prompt + args.decode
    max_seq = args.max_seq_len or int(math.ceil(max(end_position, 128) / 128) * 128)
    require(max_seq >= end_position, "--max-seq-len below the schedule")
    staging = Path(tempfile.mkdtemp(prefix="v4-reference-kernel-"))
    official, kernel, provenance = load_official(
        args.model, staging, kernel_override=args.kernel_override)
    set_globals(official, torch, world=world, rank=rank)
    indexer_score = None
    if args.indexer_score_lib:
        indexer_score = IndexerScore(Path(args.indexer_score_lib))
        official.torch = OfficialTorch(indexer_score)  # contract R-idx
    # generate.py: modules are built under torch.device("cuda") and inference runs
    # after torch.set_default_device("cuda") (the Indexer's prefill mask and the
    # window/compressed index matrices are created on the default device).
    torch.set_default_device(device)
    overrides = {"max_batch_size": 1, "max_seq_len": max_seq, "dspark_block_size": 0,
                 "dspark_target_layer_ids": ()}
    if args.config_override:
        overrides.update(json.loads(args.config_override))
    margs = official_args(official, args.model, **overrides)
    n_layers = margs.n_layers
    layers = parse_range(args.layers, n_layers)
    require(layers == list(range(layers[0], layers[-1] + 1)), "--layers must be contiguous")
    full_model = layers[0] == 0 and layers[-1] == n_layers - 1
    # A segment that ends the model (layers A..42 fed by --input-hidden = the
    # previous segment's L(A-1) hidden_out rows) also computes the head, so a
    # full-model teacher-forced reference can be produced in bounded jobs.
    has_head = layers[-1] == n_layers - 1 and (full_model or args.input_hidden is not None)
    require(start_position == 0 or not full_model,
            "--start-position needs a layer subset with injected state")
    require(args.prompt_mode == "stepwise" or args.contract == "official",
            "mirage-v1 providers are admitted at one token per call (stepwise)")
    require(args.prompt_mode == "stepwise" or start_position == 0,
            "the official prefill branch exists only at start_pos == 0")
    require(args.decode == 0 or full_model, "greedy decode needs the full model")
    ckpt = Checkpoint(args.model)
    providers = None
    if args.contract == "mirage-v1":
        require(world == 1, "mirage-v1 emulates TP2 on one GPU")
        providers = MirageV1Providers(ckpt, kernel, device)
    dump_layers = set(parse_range(args.dump_layers, n_layers))
    harness = {}
    for item in (args.harness_dump or []):
        layer_text, positions = item.split(":")
        a, b = (positions.split("-") + [positions])[:2]
        harness[int(layer_text)] = set(range(int(a), int(b) + 1))
    detail_layers = set(harness) | (dump_layers if args.detail else set())
    runner = Runner(official, kernel, ckpt, margs, world=world, rank=rank,
                    contract=args.contract, device=device, resident=args.tp2,
                    detail_layers=detail_layers, providers=providers)
    ratios = {layer: margs.compress_ratios[layer] for layer in range(n_layers)}
    output = args.output
    writer_root = output if rank == 0 else Path(tempfile.mkdtemp(prefix="v4-reference-rank1-"))
    writer_root.mkdir(parents=True, exist_ok=rank != 0)
    require(not (args.tp2 and harness), "--harness-dump is a single-GPU (layer-major) feature")
    writer = TraceWriter(writer_root, layers, dump_layers, margs.window_size, ratios, harness,
                         detail=args.detail, hc_post=official.Block.hc_post)
    token_tensor = torch.tensor([tokens], dtype=torch.int64, device=device)

    # -- embedding / injected input
    embed = None
    if layers[0] == 0 or args.input_hidden is None:
        with torch.device(device):
            embed = official.ParallelEmbedding(margs.vocab_size, margs.dim)
        embed.weight.data.copy_(ckpt.sharded("embed.weight", world, rank))

    def embed_tokens(ids: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            h = embed(ids)
        return h.unsqueeze(2).repeat(1, 1, margs.hc_mult, 1)

    if args.input_hidden:
        hidden = torch.frombuffer(bytearray(Path(args.input_hidden).read_bytes()),
                                  dtype=torch.bfloat16).view(1, -1, margs.hc_mult, margs.dim)
        require(hidden.size(1) == prompt, "--input-hidden rows differ from the prompt")
        hidden = hidden.to(device)
    else:
        hidden = embed_tokens(token_tensor)

    injected_states = {}
    step_log = []
    layer_seconds = {}

    # -- prompt: layer-major (single GPU) or token-major (resident TP2)
    def run_prompt_layer(layer: int, h: torch.Tensor) -> torch.Tensor:
        block = runner.build_block(layer)
        if start_position and layer not in runner.states:
            if args.inject_state == "synthetic":
                injected_states[layer] = synthetic_history(
                    runner, block, layer, start_position, args.state_seed, args.tie_fraction)
            else:
                source = Path(args.inject_state) / f"L{layer:02d}"
                for name, value in block.named_buffers():
                    if name.endswith(STATE_SUFFIXES):
                        data = (source / f"{name}.bin").read_bytes()
                        value.copy_(torch.frombuffer(bytearray(data), dtype=value.dtype)
                                    .view(value.shape).to(device))
                injected_states[layer] = {n: v.detach().clone() for n, v in block.named_buffers()
                                          if n.endswith(STATE_SUFFIXES)}
        outs = []
        began = time.time()
        if args.prompt_mode == "prefill":
            out, capture = runner.run_layer(block, layer, h, 0, token_tensor)
            writer.add(capture, h, token_tensor)
            outs.append(out)
        else:
            for p in range(prompt):
                x = h[:, p:p + 1].contiguous()
                position = start_position + p
                ids = token_tensor[:, p:p + 1]
                if layer in harness and position in harness[layer]:
                    snapshot_before = True
                else:
                    snapshot_before = False
                out, capture = runner.run_layer(block, layer, x, position, ids)
                if snapshot_before:
                    capture.extra["state_snapshot"] = harness_state(block, position, margs)
                writer.add(capture, x, ids)
                outs.append(out)
        if device.type == "cuda":
            torch.cuda.synchronize()
        layer_seconds[layer] = round(time.time() - began, 3)
        runner.release(layer, block)
        return torch.cat(outs, dim=1)

    if args.tp2:
        # Token-major: build every layer resident first (official TP2 loop).
        for layer in layers:
            runner.build_block(layer)
        if args.prompt_mode == "prefill":
            h = hidden
            for layer in layers:
                x_in = h
                h, capture = runner.run_layer(runner.blocks[layer], layer, h, 0, token_tensor)
                writer.add(capture, x_in, token_tensor)
            hidden = h
        else:
            rows = []
            for p in range(prompt):
                x = hidden[:, p:p + 1].contiguous()
                ids = token_tensor[:, p:p + 1]
                for layer in layers:
                    x_in = x
                    x, capture = runner.run_layer(runner.blocks[layer], layer, x, p, ids)
                    writer.add(capture, x_in, ids)
                rows.append(x)
            hidden = torch.cat(rows, dim=1)
        for layer in layers:
            runner.save_state(layer, runner.blocks[layer])
    else:
        for layer in layers:
            hidden = run_prompt_layer(layer, hidden)

    # -- final projection, greedy decode (full model only)
    final = {}
    generated = []
    if has_head:
        with torch.device(device):
            norm = official.RMSNorm(margs.dim, margs.norm_eps)
            head = official.ParallelHead(margs.vocab_size, margs.dim, margs.norm_eps, margs.hc_eps)
        norm.weight.data.copy_(ckpt.tensor("norm.weight"))
        head.weight.data.copy_(ckpt.sharded("head.weight", world, rank))
        # Transformer creates these under set_dtype(float32); load_model converts.
        hc_head = [ckpt.tensor(n).to(device=device, dtype=torch.float32)
                   for n in ("hc_head_fn", "hc_head_scale", "hc_head_base")]
        hc_self = SimpleNamespace(norm_eps=margs.norm_eps, hc_eps=margs.hc_eps)

        def project(h: torch.Tensor, step: int) -> int:
            with torch.inference_mode():
                x = official.Block.hc_head(hc_self, h, *hc_head)
                normed = norm(x)
                logits = head(normed)
            token = int(logits.argmax(dim=-1).item())
            final[step] = {"hc_head": x[:, -1].detach().cpu(), "norm": normed[:, -1].detach().cpu(),
                           "logits": logits.detach().float().cpu()}
            return token

        prompt_greedy = []
        if args.all_logits:
            # What the decode path predicts after every prompt token (teacher
            # forcing): M = 1 hc_head/norm/head per row, exactly as at that step.
            require(args.prompt_mode == "stepwise", "--all-logits needs --prompt-mode stepwise")
            for p in range(prompt - 1):
                with torch.inference_mode():
                    x = official.Block.hc_head(hc_self, hidden[:, p:p + 1], *hc_head)
                    logits = head(norm(x)).float()
                top = logits.topk(2, dim=-1)
                prompt_greedy.append({
                    "position": start_position + p, "argmax": int(top.indices[0, 0]),
                    "top2": [int(top.indices[0, 1])],
                    "margin": float(top.values[0, 0] - top.values[0, 1]),
                    "next_prompt_token": tokens[p + 1],
                    "logits_sha256": sha256(raw(logits))})
        if args.prompt_mode == "prefill":
            generated.append(project(hidden, 0))
        else:
            generated.append(project(hidden[:, -1:], 0))
        step_log.append({"kind": "prompt", "start": start_position, "tokens": prompt,
                         "mode": args.prompt_mode, "greedy": generated[-1]})
        if prompt_greedy:
            step_log[-1]["teacher_forced"] = prompt_greedy
        for step in range(1, args.decode + 1):
            position = start_position + prompt + step - 1
            ids = torch.tensor([[generated[-1]]], dtype=torch.int64, device=device)
            x = embed_tokens(ids)
            for layer in layers:
                block = runner.build_block(layer)
                x_in = x
                x, capture = runner.run_layer(block, layer, x, position, ids)
                writer.add(capture, x_in, ids)
                runner.release(layer, block)
            generated.append(project(x, step))
            step_log.append({"kind": "decode", "start": position, "tokens": 1,
                             "input": int(ids.item()), "greedy": generated[-1]})

    # -- outputs
    if rank != 0:
        digest = sha256(b"".join(raw(value["logits"]) for _, value in sorted(final.items())))
        print(json.dumps({"rank": rank, "logits_sha256": digest, "generated": generated}), flush=True)
        return
    output.mkdir(exist_ok=True)
    (output / "tokens.json").write_text(json.dumps({"prompt": tokens, "generated": generated}))
    final_dir = output / "final"
    final_dir.mkdir(exist_ok=True)
    for step, value in final.items():
        for role, tensor in value.items():
            (final_dir / f"step-{step:05d}.{role}.bin").write_bytes(raw(tensor))
    state_dir = output / "state"
    for layer, state in sorted(runner.states.items()):
        directory = state_dir / f"L{layer:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in state.items():
            (directory / f"{name}.bin").write_bytes(raw(value))
    for layer, state in sorted(injected_states.items()):
        directory = output / "injected_state" / f"L{layer:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in state.items():
            (directory / f"{name}.bin").write_bytes(raw(value))
    common = {
        "schema_version": 1, "kind": "deepseek-v4-0731-official-reference",
        "contract": args.contract, "prompt_mode": args.prompt_mode,
        "engine": "tp2-resident-token-major" if args.tp2 else "single-gpu-layer-major",
        "world": world, "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "index_sha256": file_sha256(args.model / "model.safetensors.index.json"),
        **provenance, "script_sha256": file_sha256(Path(__file__)),
        "source_helper_sha256": file_sha256(Path(__file__).with_name("official_source.py")),
    }
    files, roles = writer.write(common)
    receipt = {
        **common,
        "environment": environment(torch),
        "providers": providers.provenance if providers is not None else None,
        "layers": layers, "full_model": full_model, "has_head": has_head,
        "indexer_score": ({"kind": "pinned (R-idx)", "library": str(indexer_score.path),
                           "sha256": indexer_score.sha256, "calls": indexer_score.calls}
                          if indexer_score is not None else {"kind": "official einsum"}),
        "input_hidden_sha256": file_sha256(Path(args.input_hidden)) if args.input_hidden else None,
        "start_position": start_position,
        "prompt_tokens": prompt, "decode_steps": args.decode, "max_seq_len": max_seq,
        "tokens_sha256": sha256(json.dumps(tokens).encode()), "generated": generated,
        "steps": step_log, "dump_layers": sorted(dump_layers),
        "harness_dump": {str(k): sorted(v) for k, v in harness.items()},
        "inject_state": args.inject_state if start_position else None,
        "state_seed": args.state_seed if start_position else None,
        "tie_fraction": args.tie_fraction if start_position else None,
        "synthetic_seed": args.seed if args.synthetic else None,
        "compress_ratios": [margs.compress_ratios[layer] for layer in layers],
        "row_positions": [start_position, end_position],
        "roles": roles, "files": files,
        "timing_noncanonical": {"wall_seconds": round(time.time() - started, 1),
                                "layer_seconds": layer_seconds,
                                "expert_loads": runner.expert_loads,
                                "peak_memory_bytes": torch.cuda.max_memory_allocated()
                                if device.type == "cuda" else None},
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"generated": generated, "receipt_sha256": file_sha256(output / "receipt.json"),
                      "wall_seconds": receipt["timing_noncanonical"]["wall_seconds"]}), flush=True)


def harness_state(block, position: int, margs) -> dict:
    """State roles of layer0_full_oracle after the call at ``position``."""
    attn = block.attn
    roles = {"window_kv_bf16": attn.kv_cache[:1, :attn.window_size].clone(),
             "sparse_sink_fp32": attn.attn_sink.detach().clone()}
    if attn.compress_ratio:
        rows = max(1, (position + 1) // attn.compress_ratio)
        roles["compressed_kv_bf16"] = attn.kv_cache[:1, attn.window_size:attn.window_size + rows].clone()
        roles["compressor_kv_state_fp32"] = attn.compressor.kv_state[:1].clone()
        roles["compressor_score_state_fp32"] = attn.compressor.score_state[:1].clone()
        if attn.indexer is not None:
            roles["indexer_kv_bf16"] = attn.indexer.kv_cache[:1, :rows].clone()
            roles["indexer_compressor_kv_state_fp32"] = attn.indexer.compressor.kv_state[:1].clone()
            roles["indexer_compressor_score_state_fp32"] = \
                attn.indexer.compressor.score_state[:1].clone()
    return roles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="checkpoint root (config, index, inference/)")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--tokens", help="comma-separated prompt token ids")
    parser.add_argument("--tokens-file", help="JSON list (or {'tokens': [...]}) of prompt ids")
    parser.add_argument("--synthetic", type=int, default=0, help="seeded synthetic prompt length")
    parser.add_argument("--seed", type=int, default=671)
    parser.add_argument("--decode", type=int, default=0, help="greedy steps after the prompt")
    parser.add_argument("--prompt-mode", choices=("stepwise", "prefill"), default="stepwise")
    parser.add_argument("--contract", choices=("official", "mirage-v1"), default="official")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--input-hidden", help="bf16 [N,4,4096] rows fed to the first layer")
    parser.add_argument("--start-position", type=int, default=0)
    parser.add_argument("--inject-state", default="synthetic",
                        help="'synthetic' or a previous output's state/ directory")
    parser.add_argument("--state-seed", type=int, default=1)
    parser.add_argument("--tie-fraction", type=float, default=0.0)
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--dump-layers", default="none",
                        help="layers whose full per-row tensors are written")
    parser.add_argument("--detail", action="store_true",
                        help="also capture q/kv/HC internals for --dump-layers")
    parser.add_argument("--all-logits", action="store_true",
                        help="record the decode-path greedy prediction after every prompt "
                             "token (teacher forcing); stepwise, full model")
    parser.add_argument("--harness-dump", action="append",
                        help="LAYER:P0-P1 layer0_full_oracle-format position directories")
    parser.add_argument("--tp2", action="store_true", help="torchrun two-rank official TP2")
    parser.add_argument("--dist-backend", default="nccl", help="nccl; gloo for CPU tests")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kernel-override", type=Path, help="CPU unit tests only")
    parser.add_argument("--indexer-score-lib", help="contract R-idx: pinned Indexer score "
                        "kernel (.so with mirage_v4_indexer_score, or .py with score(q, kv))")
    parser.add_argument("--config-override", help="JSON ModelArgs overrides (unit tests only)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
