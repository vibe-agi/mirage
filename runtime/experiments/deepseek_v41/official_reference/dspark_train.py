"""D4: fine-tune the DSpark drafter on the target's own traffic (offline tooling; never online Mirage).

The drafter is the official ``DSparkBlock`` stack (dspark_reference.DraftModules over the official
``inference/model.py``). Training keeps the serve's numerics where it can and changes only what
the plan allows (docs/plans/deepseek-v41-d4-drafter-numerics-and-finetune.md §2.3):

* **Frozen:** the routed FP4 experts (dequantized once to frozen BF16, exact; their bytes are
  never re-exported), the shared target embedding and the drafter's head quarter (H8: the FP8
  head, ``--head-numerics``).
* **Trainable:** attention (wq_a, wq_b, wkv, wo_a, wo_b, norms, attn_sink), mHC, the Gate (weight,
  bias), the shared expert, main_proj / main_norm, the final norm and the Markov head; the
  confidence head in its own refit phase. FP8 weights train as BF16 masters through a
  straight-through fake quantization to E4M3 with UE8M0 ``fp8_block_size`` blocks (the
  checkpoint's format, re-quantized at export); activations take the official act_quant the same
  way.
* **Objective** per block row i (weight gamma^i, gamma 0.8):
  - greedy rows: cross-entropy on the target's token;
  - sampled rows (the trace's top-32 sidecar): the LK hybrid of Samarin et al. (arXiv 2602.23881),
    lambda KL(p||q) + (1 - lambda) TV(p, q) with lambda = exp(-eta sg[alpha]) per row position
    (eta 3), alpha = sum min(p, q), p the target's top-32 distribution under the request's
    temperature / top-p / top-k, q the drafter's;
  - the Markov chain is teacher-forced with scheduled sampling (``--self-feed``: the probability
    a row's Markov input is the drafter's own argmax instead of the target's token).
* **Confidence refit** (``refit``): only the confidence head, BCE on "row i's draft equals the
  target's token, given rows < i did".
* **Hold-out:** ``holdout`` writes a manifest of the evaluation traces (the 44 replays): paths,
  prompt digests, sessions, and a digest of every ``--ngram``-token (64) window of their generated
  tokens. ``train`` / ``refit`` refuse (fail closed) a training input that is one of them, and
  drop and report (in the overrides' .json, ``holdout.dropped``) any training sequence that has
  one's prompt or session or contains any of those windows anywhere in its known tokens (a later
  turn of a held-out conversation carries the held-out answer in its prompt); more than
  ``--max-drop`` (0.5) of the sequences dropped fails the run. The
  converter's meta carries no session id today, so the session check only acts on traces that
  add ``meta["session"]``; the n-gram windows are the active guard against conversation leaks.

The batched forward (``DraftTrainer.forward``) is the reference's per-anchor draft step for many
anchors at once: per-anchor RoPE positions, each anchor's window in ring-slot order, the same op
order (test_dspark_train.py checks it against dspark_reference.DSparkReference.draft). It calls
no TileLang kernel: GEMMs, act_quant, sparse attention and the mHC Sinkhorn split are the
differentiable torch forms of the CPU stand-in (test_reference.STUB_KERNEL). ``check`` measures
the trainer's forward against the reference with the official kernels on a trace (GPU), so the
gap between the training and the serving arithmetic is a recorded number, not an assumption.

CLI (GPU or CPU)::

    python3 dspark_train.py holdout --traces eval/*.pt --output holdout.json
    python3 dspark_train.py train --official DIR --checkpoint DIR --traces train/*.pt \
        --holdout holdout.json --output overrides.pt [--steps N --batch 32 --lr 2e-5 ...]
    python3 dspark_train.py refit --official DIR --checkpoint DIR --traces train/*.pt \
        --holdout holdout.json --weights overrides.pt --output overrides-refit.pt
    python3 dspark_train.py check --official DIR --checkpoint DIR --trace eval/x.pt [--weights ...]

``overrides.pt`` maps checkpoint tensor names to tensors in the checkpoint's own dtypes (FP8
weights with their UE8M0 scales); ``dspark_reference.py record --weights overrides.pt`` evaluates
it and the package builder takes it as the trained source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import dspark_reference as dr  # noqa: E402

E4M3_MAX = 448.0
FP4_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
GAMMA = 0.8
ETA = 3.0


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


# ---- fake quantization (straight-through) -----------------------------------------------------

class _StraightThrough(torch.autograd.Function):
    """Forward: the quantized value; backward: the identity."""

    @staticmethod
    def forward(ctx, x, quantized):  # noqa: D401
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def straight_through(x: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
    return _StraightThrough.apply(x, quantized.detach())


def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.ceil(torch.log2(x)))


def act_quant_values(x: torch.Tensor, block: int, scale_fmt) -> torch.Tensor:
    """The official act_quant round trip (dequantized, x's dtype): per ``block`` along the last dim,
    amax (at least 1e-4) / 448, rounded up to a power of two with a UE8M0 scale format."""
    n = x.size(-1)
    require(n % block == 0, "act_quant block does not tile the row")
    z = x.float().reshape(-1, n // block, block)
    amax = z.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    s = _pow2_ceil(amax / E4M3_MAX) if scale_fmt is not None else amax / E4M3_MAX
    q = (z / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * s
    return q.reshape(x.shape).to(x.dtype)


def fake_act_quant(x: torch.Tensor, block: int, scale_fmt) -> torch.Tensor:
    return straight_through(x, act_quant_values(x, block, scale_fmt))


def fp8_quantize(w: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """W [out, in] -> (E4M3 [out, in], UE8M0 scales [ceil(out/b), ceil(in/b)]) with power-of-two
    scales rounded up (no value saturates), the checkpoint's format."""
    out, inn = w.shape
    rows, cols = -(-out // block), -(-inn // block)
    padded = F.pad(w.float(), (0, cols * block - inn, 0, rows * block - out))
    tiles = padded.view(rows, block, cols, block)
    amax = tiles.abs().amax(dim=(1, 3), keepdim=True)
    s = _pow2_ceil((amax / E4M3_MAX).clamp(min=2.0 ** -126))
    q = (tiles / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    values = q.view(rows * block, cols * block)[:out, :inn].contiguous()
    exponent = (torch.log2(s.view(rows, cols)).round() + 127).to(torch.uint8)
    return values, exponent.view(torch.float8_e8m0fnu)


def fp8_dequantize(values: torch.Tensor, scale: torch.Tensor, block: int) -> torch.Tensor:
    out, inn = values.shape
    s = torch.exp2(scale.view(torch.uint8).float() - 127)
    s = s.repeat_interleave(block, 0)[:out].repeat_interleave(block, 1)[:, :inn]
    return values.float() * s


def fake_weight_fp8(w: torch.Tensor, block: int) -> torch.Tensor:
    values, scale = fp8_quantize(w.detach(), block)
    return straight_through(w, fp8_dequantize(values, scale, block).to(w.dtype))


def fp4_dequantize(packed: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    """float4_e2m1fn_x2 [out, in/2] with UE8M0 [out, in/block] -> float32 [out, in]."""
    table = torch.tensor(FP4_TABLE, dtype=torch.float32, device=packed.device)
    raw = packed.view(torch.uint8)
    out = raw.size(0)
    w = torch.stack([table[(raw & 0x0F).long()], table[(raw >> 4).long()]], dim=-1).reshape(out, -1)
    s = scale.float() if scale.dtype != torch.float8_e8m0fnu else torch.exp2(scale.view(torch.uint8).float() - 127)
    return w * s.repeat_interleave(block, 1)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """The mHC pre / post / comb split, differentiable (test_reference.STUB_KERNEL's form)."""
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


# ---- the trainable drafter --------------------------------------------------------------------

FROZEN_PREFIXES = ("embed.", "head.")


def is_routed_expert(name: str) -> bool:
    return ".ffn.experts." in name


class DraftTrainer:
    """The official drafter modules prepared for training (see the module docstring)."""

    def __init__(self, modules: dr.DraftModules, *, train_confidence: bool = False):
        self.m = modules
        self.official = modules.official
        self.block = self.official.fp8_block_size
        self.scale_fmt = self.official.scale_fmt
        self.args = modules.args
        self.train_confidence = train_confidence
        self.checkpoint_dtypes: dict[str, torch.dtype] = {}
        self._prepare()
        self._install_linear()

    # preparation ---------------------------------------------------------------------------
    def _prepare(self) -> None:
        o = self.official
        for stage, block in enumerate(self.m.mtp):
            for module_name, module in block.named_modules():
                if not isinstance(module, o.Linear):
                    continue
                name = f"mtp.{stage}.{module_name}.weight"
                weight = module.weight
                if weight.dtype == torch.float4_e2m1fn_x2:
                    dense = fp4_dequantize(weight.data, module.scale.data, o.fp4_block_size).to(torch.bfloat16)
                    module.weight = torch.nn.Parameter(dense, requires_grad=False)
                    module.weight._d4 = "fp4"
                    module.register_parameter("scale", None)
                elif weight.dtype == torch.float8_e4m3fn:
                    dense = fp8_dequantize(weight.data, module.scale.data, self.block).to(torch.bfloat16)
                    module.weight = torch.nn.Parameter(dense)
                    module.weight._d4 = "fp8"
                    module.register_parameter("scale", None)
                    self.checkpoint_dtypes[name] = torch.float8_e4m3fn
            # wo_a is folded to BF16 at load (convert.py); it ships FP8: fake-quantize it too.
            block.attn.wo_a.weight._d4_einsum = True
            self.checkpoint_dtypes[f"mtp.{stage}.attn.wo_a.weight"] = torch.float8_e4m3fn
        for name, param in self.parameters_by_name().items():
            trainable = not (name.startswith(FROZEN_PREFIXES) or is_routed_expert(name))
            if ".confidence_head." in name:
                trainable = self.train_confidence
            elif self.train_confidence:
                trainable = False
            param.requires_grad_(trainable and param.dtype.is_floating_point and param.dtype.itemsize >= 2)

    def parameters_by_name(self) -> dict[str, torch.nn.Parameter]:
        out = {}
        for stage, block in enumerate(self.m.mtp):
            for name, param in block.named_parameters(remove_duplicate=False):
                if name.split(".", 1)[0] in ("embed", "head"):
                    continue
                out[f"mtp.{stage}.{name}"] = param
        out["embed.weight"] = self.m.embed.weight
        out["head.weight"] = self.m.head.weight
        return out

    def trainable(self) -> list[torch.nn.Parameter]:
        return [p for p in self.parameters_by_name().values() if p.requires_grad]

    def _install_linear(self) -> None:
        """Patch the official module's ``linear`` and ``hc_split_sinkhorn`` (globals its modules
        call) with the training forms. The modules are this trainer's from here on."""
        o = self.official
        block, scale_fmt = self.block, self.scale_fmt

        def train_linear(x, weight, bias=None):
            assert bias is None
            kind = getattr(weight, "_d4", None)
            # Quantized weights: the GEMM of the exact fake-quantized BF16 values (FP32 accumulate,
            # BF16 out, as fp8_gemm / fp4_gemm); autograd keeps BF16 operands, not FP32 copies.
            if kind == "fp8":
                xq = fake_act_quant(x, block, scale_fmt).to(torch.bfloat16)
                return F.linear(xq, fake_weight_fp8(weight, block)).to(torch.get_default_dtype())
            if kind == "fp4":
                xq = fake_act_quant(x, block, scale_fmt).to(torch.bfloat16)
                return F.linear(xq, weight).to(torch.get_default_dtype())
            return F.linear(x, weight)

        self._originals = {"linear": o.linear, "hc_split_sinkhorn": o.hc_split_sinkhorn}
        o.linear = train_linear
        o.hc_split_sinkhorn = hc_split_sinkhorn

    def release(self) -> None:
        """Restore the official module's ``linear`` / ``hc_split_sinkhorn`` (the modules stay
        prepared: FP8 weights are BF16 masters from here on)."""
        for name, value in self._originals.items():
            setattr(self.official, name, value)

    # forward -------------------------------------------------------------------------------
    @staticmethod
    def _rope(x: torch.Tensor, freqs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """apply_rotary_emb out of place with per-row frequencies: x [B, S, (H,) d], freqs [B, S, d/2]."""
        z = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
        f = freqs.conj() if inverse else freqs
        if z.ndim == 4:
            f = f.unsqueeze(2)
        return torch.view_as_real(z * f).flatten(-2).to(x.dtype)

    def window_kv(self, main_hidden: torch.Tensor, first: int) -> list[torch.Tensor]:
        """Per stage, the window KV rows [n, head_dim] of positions first .. first + n - 1
        (DSparkReference.append_main's arithmetic)."""
        stage0 = self.m.mtp[0]
        main_x = stage0.main_norm(stage0.main_proj(main_hidden.unsqueeze(0)))
        out = []
        n = main_hidden.size(0)
        for block in self.m.mtp:
            attn = block.attn
            rd = attn.rope_head_dim
            kv = attn.kv_norm(attn.wkv(main_x))
            freqs = attn.freqs_cis[first:first + n].unsqueeze(0)
            kv = torch.cat([kv[..., :-rd], self._rope(kv[..., -rd:], freqs)], dim=-1)
            out.append(fake_act_quant(kv, self.block, self.scale_fmt)[0])
        return out

    def _attention(self, stage: int, x, anchors: torch.Tensor, window: torch.Tensor, valid: torch.Tensor):
        """DSparkAttention's block part for B anchors at once: x [B, R, d], window [B, W, D] in
        ring-slot order, valid [B, W]."""
        attn = self.m.mtp[stage].attn
        rows = x.size(1)
        rd = attn.rope_head_dim
        positions = anchors[:, None] + 1 + torch.arange(rows, device=x.device)[None, :]
        freqs = attn.freqs_cis[positions]
        qr = attn.q_norm(attn.wq_a(x))
        q = attn.wq_b(qr).unflatten(-1, (attn.n_local_heads, attn.head_dim))
        q = torch.cat([q[..., :-rd], self._rope(q[..., -rd:], freqs)], dim=-1)
        kv = attn.kv_norm(attn.wkv(x))
        kv = torch.cat([kv[..., :-rd], self._rope(kv[..., -rd:], freqs)], dim=-1)
        kv = fake_act_quant(kv, self.block, self.scale_fmt)
        keys = torch.cat([window, kv], dim=1).float()
        mask = torch.cat([valid, torch.ones(valid.size(0), rows, dtype=torch.bool, device=x.device)], dim=1)
        scores = torch.einsum("bmhd,bkd->bmhk", q.float(), keys) * attn.softmax_scale
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        top = scores.amax(-1, keepdim=True).clamp(min=-1e30)
        e = torch.exp(scores - top)
        denom = e.sum(-1, keepdim=True) + torch.exp(attn.attn_sink.float()[None, None, :, None] - top)
        out = torch.einsum("bmhk,bkd->bmhd", e / denom, keys).to(q.dtype)
        out = torch.cat([out[..., :-rd], self._rope(out[..., -rd:], freqs, inverse=True)], dim=-1)
        out = out.view(x.size(0), rows, attn.n_local_groups, -1)
        out = fake_act_quant(out, self.block, self.scale_fmt)
        wo_a = attn.wo_a.weight
        if getattr(wo_a, "_d4_einsum", False):
            wo_a = fake_weight_fp8(wo_a, self.block)
        wo_a = wo_a.view(attn.n_local_groups, attn.o_lora_rank, -1)
        out = torch.einsum("bsgd,grd->bsgr", out, wo_a)
        return attn.wo_b(out.flatten(2))

    def _block(self, stage, x, anchors, pre_mix, window, valid):
        block = self.m.mtp[stage]
        residual = x
        attn_pre, attn_post, attn_comb = block.hc_mixes(x, block.hc_attn_fn, block.hc_attn_scale, block.hc_attn_base)
        h = block.attn_norm(block.hc_pre(x, pre_mix))
        h = self._attention(stage, h, anchors, window, valid)
        x = block.hc_post(h, residual, attn_post, attn_comb)
        residual = x
        ffn_pre, ffn_post, ffn_comb = block.hc_mixes(x, block.hc_ffn_fn, block.hc_ffn_scale, block.hc_ffn_base)
        h = block.ffn_norm(block.hc_pre(x, attn_pre))
        h = block.ffn(h, None)
        return block.hc_post(h, residual, ffn_post, ffn_comb), ffn_pre

    def forward(self, windows: list[torch.Tensor], window_first: int, anchors: torch.Tensor,
                inputs: torch.Tensor, markov_inputs: torch.Tensor | None):
        """One draft step for B anchors of one sequence.

        windows: per stage the window KV rows of positions window_first .. (window_kv);
        anchors [B]: P; inputs [B]: tokens[P + 1] (block row 0); markov_inputs [B, R]: the Markov
        step i's input token (teacher-forced: tok_0 = inputs, tok_i = the label of row i - 1),
        None = the drafter's own argmax (inference). Returns (logits [B, R, V] FP32 with the Markov
        bias, confidence [B, R], drafts [B, R])."""
        args = self.args
        rows, win = args.dspark_block_size, args.window_size
        device = self.m.head.weight.device
        b = anchors.size(0)
        ids = torch.full((b, rows), args.dspark_noise_token_id, dtype=torch.long, device=device)
        ids[:, 0] = inputs
        x = self.m.embed(ids).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = self.official.make_identity_pre_mix(x, args.hc_mult)
        # Each anchor's ring: slot s holds the position q in (P - W, P] with q = s (mod W).
        slots = torch.arange(win, device=device)
        position = anchors[:, None] - torch.remainder(anchors[:, None] - slots[None, :], win)
        valid = position >= max(window_first, 0)
        index = (position - window_first).clamp(min=0)
        for stage in range(len(self.m.mtp)):
            window = windows[stage][index]
            window = torch.where(valid[..., None], window, torch.zeros_like(window))
            x, pre_mix = self._block(stage, x, anchors, pre_mix, window, valid)
        last = self.m.mtp[-1]
        x = last.hc_pre(x, pre_mix)
        logits = last.head(last.norm(x), full_logits=True)
        tokens = [inputs]
        embeds, out = [], []
        for i in range(rows):
            bias, markov_embed = last.markov_head(tokens[i])
            row = logits[:, i] + bias
            out.append(row)
            embeds.append(markov_embed)
            drawn = row.argmax(-1)
            tokens.append(drawn if markov_inputs is None or i + 1 >= rows else markov_inputs[:, i + 1])
        confidence = last.confidence_head(x, torch.stack(embeds, dim=1))
        drafts = torch.stack([row.argmax(-1) for row in out], dim=1)
        return torch.stack(out, dim=1), confidence, drafts

    # export --------------------------------------------------------------------------------
    @torch.no_grad()
    def export(self, dtypes: dict[str, torch.dtype] | None = None) -> dict[str, torch.Tensor]:
        """Checkpoint-format tensors of every trained parameter (FP8 weights + UE8M0 scales).

        ``dtypes`` (checkpoint name -> the checkpoint's dtype, e.g. from Checkpoint.info): the
        non-FP8 tensors are rounded to it (round-to-nearest-even), so a BF16 norm the official
        model widens to FP32 ships, and is evaluated, as the BF16 the package will hold. Without
        it the parameter's own dtype is kept (the Markov / confidence heads: BF16)."""
        out: dict[str, torch.Tensor] = {}
        for name, param in self.parameters_by_name().items():
            if name.startswith(FROZEN_PREFIXES) or is_routed_expert(name):
                continue
            kind = self.checkpoint_dtypes.get(name)
            if kind == torch.float8_e4m3fn:
                values, scale = fp8_quantize(param.data, self.block)
                out[name] = values.cpu()
                out[name.replace(".weight", ".scale")] = scale.cpu()
            elif kind is None:
                dtype = torch.bfloat16 if param.dtype == torch.bfloat16 else param.dtype
                if name.endswith(("markov_head.head.weight", "confidence_head.proj.weight")):
                    dtype = torch.bfloat16  # BF16 in the checkpoint, widened by the official model
                if dtypes is not None and name in dtypes:
                    dtype = dtypes[name]
                    require(dtype in (torch.bfloat16, torch.float32), f"{name}: checkpoint dtype {dtype}")
                out[name] = param.data.to(dtype).cpu().clone()
        return out


# ---- data -------------------------------------------------------------------------------------

@dataclass
class Sequence:
    """A training / evaluation trace. ``main_hidden`` holds rows ``row_base .. N-1`` (a full
    trace.pt: row_base 0; a w2_convert compact trace: the first exported row)."""
    tokens: list[int]
    main_hidden: torch.Tensor
    prefill: int
    meta: dict
    topk: dict[int, tuple[torch.Tensor, torch.Tensor, float, float, float, int]] = field(default_factory=dict)
    row_base: int = 0

    @property
    def positions(self) -> int:
        """N: positions 0 .. N-1 have a row (tokens holds N + 1 ids)."""
        return len(self.tokens) - 1

    @property
    def anchors(self) -> list[int]:
        """Anchors P with at least one label (tokens[P + 2] exists)."""
        n = self.positions
        return [q for q in range(self.prefill - 1, n) if q + 2 <= n]

    def rows(self, first: int, last: int) -> torch.Tensor:
        """main_hidden rows of positions first .. last (inclusive)."""
        require(self.row_base <= first <= last < self.positions,
                f"rows {first}..{last} outside the stored {self.row_base}..{self.positions - 1}")
        return self.main_hidden[first - self.row_base:last + 1 - self.row_base]

    def full_main_hidden(self) -> torch.Tensor:
        """[N, 3*dim] with zeros below row_base: what dspark_reference.record reads."""
        if self.row_base == 0:
            return self.main_hidden
        full = torch.zeros(self.positions, self.main_hidden.size(1), dtype=self.main_hidden.dtype)
        full[self.row_base:] = self.main_hidden
        return full


def prompt_digest(tokens: list[int], prefill: int) -> str:
    return hashlib.sha256(torch.tensor(tokens[:prefill], dtype=torch.int64).numpy().tobytes()).hexdigest()


def load_sequence(path: Path) -> Sequence:
    """A trace.pt (main_hidden_trace.write_pt) or a compact training trace (w2_convert)."""
    value = torch.load(path, map_location="cpu", weights_only=True)
    tokens = [int(t) for t in value["tokens"].tolist()]
    row_base = int(value.get("row_base", 0))
    require(value["main_hidden"].size(0) == len(tokens) - 1 - row_base, f"{path}: main_hidden rows differ")
    topk = {}
    if "topk" in value:
        t = value["topk"]
        for j, position in enumerate(t["positions"].tolist()):
            temperature, top_p, top_k = t["sampling"][j].tolist()
            topk[int(position)] = (t["ids"][j], t["logits"][j], float(t["logsumexp"][j]), temperature, top_p,
                                   int(top_k))
    return Sequence(tokens, value["main_hidden"], int(value["prefill"]), dict(value.get("meta", {})), topk,
                    row_base)


HOLDOUT_NGRAM = 64


def ngram_digests(tokens: list[int], n: int) -> set[str]:
    """16-hex digests of every n-token window (none for a shorter run)."""
    data = torch.tensor(tokens, dtype=torch.int64).numpy().tobytes()
    width = 8 * n
    return {hashlib.blake2b(data[8 * i:8 * i + width], digest_size=8).hexdigest()
            for i in range(len(tokens) - n + 1)}


def known_tokens(sequence: Sequence) -> list[int]:
    """The sequence's tokens from the first known one (unknown ones are stored as 0)."""
    return sequence.tokens[int(sequence.meta.get("tokens_known_from", 0)):]


def holdout_manifest(paths: list[Path], ngram: int = HOLDOUT_NGRAM) -> dict:
    """The evaluation traces' identities: paths, prompt digests, sessions, generated n-grams."""
    require(ngram >= 8, "the hold-out n-gram is at least 8 tokens")
    entries, grams = [], set()
    for path in paths:
        sequence = load_sequence(path)
        generated = sequence.tokens[sequence.prefill:]
        grams |= ngram_digests(generated, ngram)
        entries.append({"path": str(path.resolve()),
                        "prompt_sha256": prompt_digest(sequence.tokens, sequence.prefill),
                        "session": sequence.meta.get("session"), "source": sequence.meta.get("source"),
                        "generated_tokens": len(generated)})
    require(entries, "a hold-out manifest needs at least one trace")
    require(grams, f"the hold-out generations are all shorter than {ngram} tokens")
    return {"kind": "mirage.d4.dspark-holdout", "schema": 1, "ngram": ngram, "traces": entries,
            "generated_ngrams": sorted(grams)}


def check_holdout(sequences: list[tuple[Path, Sequence]], manifest: dict, drop: bool = False,
                  max_drop: float = 0.5) -> dict:
    """Guard training against the hold-out set. A training input that IS a hold-out trace (same
    path) always raises. A sequence that shares a hold-out prompt or session, or contains a
    hold-out generated n-gram anywhere in its known tokens, is a leak: it raises (ValueError) by
    default, or with ``drop`` is removed and reported (``dropped``: path, reason), and the check
    raises only when more than ``max_drop`` of the sequences would go. ``kept`` lists the
    sequences that pass."""
    require(manifest.get("kind") == "mirage.d4.dspark-holdout" and manifest.get("schema") == 1 and
            bool(manifest.get("traces")) and bool(manifest.get("generated_ngrams")),
            "the hold-out manifest is missing or empty")
    ngram = int(manifest["ngram"])
    prompts = {e["prompt_sha256"] for e in manifest["traces"]}
    sessions = {e["session"] for e in manifest["traces"] if e.get("session")}
    paths = {str(Path(e["path"]).resolve()) for e in manifest["traces"]}
    grams = set(manifest["generated_ngrams"])
    kept, dropped = [], []
    for path, sequence in sequences:
        require(str(path.resolve()) not in paths, f"{path} is a hold-out trace")
        reason = None
        session = sequence.meta.get("session")
        if prompt_digest(sequence.tokens, sequence.prefill) in prompts:
            reason = "has a hold-out prompt"
        elif session and session in sessions:
            reason = "belongs to a hold-out session"
        else:
            overlap = len(ngram_digests(known_tokens(sequence), ngram) & grams)
            if overlap:
                reason = f"contains {overlap} {ngram}-token windows of the hold-out generations"
        if reason is None:
            kept.append((path, sequence))
            continue
        require(drop, f"{path} {reason}")
        dropped.append({"path": str(path), "reason": reason})
    require(len(dropped) <= max_drop * max(len(sequences), 1),
            f"{len(dropped)} of {len(sequences)} training sequences leak into the hold-out set "
            f"(more than {max_drop:.0%}): {dropped[:3]}")
    return {"holdout_traces": len(manifest["traces"]), "checked": len(sequences), "ngram": ngram,
            "kept": kept, "dropped": dropped}


def target_distribution(entry, device) -> tuple[torch.Tensor, torch.Tensor, float]:
    """(ids [K], p [K]) of the target's draw distribution from a top-32 record: the request's
    temperature, then top-k, then the nucleus over the top-k mass (the first n tokens whose mass
    reaches top_p of it), renormalized: the serve sampler's definition
    (backends/deepseek_v4_ffn/.../sampler.hpp steps 2-6, minus its 2^40 integer quantization).
    Mass beyond the top 32 is dropped (exact when top_k <= 32 or the nucleus ends inside it)."""
    ids, logits, _lse, temperature, top_p, top_k = entry
    z = logits.float().to(device) / max(temperature, 1e-5)
    if top_k > 0:
        z = z[:top_k]
        ids = ids[:top_k]
    p = torch.softmax(z, dim=-1)
    if top_p < 1.0:
        cumulative = torch.cumsum(p, dim=-1)
        keep = (cumulative - p) < top_p
        keep[0] = True
        p = torch.where(keep, p, torch.zeros_like(p))
        p = p / p.sum()
    return ids.to(device), p, temperature


def batch_labels(sequence: Sequence, anchors: list[int], rows: int, device):
    """labels [B, R] (-1 beyond the sequence) and the per-row top-k entries (row position P+1+i)."""
    n = len(sequence.tokens) - 1
    labels = torch.full((len(anchors), rows), -1, dtype=torch.long)
    sampled = {}
    for b, p in enumerate(anchors):
        for i in range(rows):
            if p + 2 + i <= n:
                labels[b, i] = sequence.tokens[p + 2 + i]
                entry = sequence.topk.get(p + 1 + i)
                if entry is not None:
                    sampled[(b, i)] = entry
    return labels.to(device), sampled


def lk_loss(logits_row: torch.Tensor, entries: list, device) -> tuple[torch.Tensor, float]:
    """The LK hybrid over a row position's sampled rows: mean of lambda KL + (1 - lambda) TV with
    lambda = exp(-eta * mean alpha) (alpha detached). Returns (loss, mean alpha).

    q is the drafter's tempered distribution, not truncated: the serve's drafter draws with the
    request's top-k / top-p too (coupled, shared Philox draw), but a truncated q would make
    KL(p||q) infinite wherever the nucleus differs; the untruncated q is the smooth surrogate."""
    kls, tvs, alphas = [], [], []
    for row, entry in zip(logits_row, entries):
        ids, p, temperature = target_distribution(entry, device)
        logq = torch.log_softmax(row.float() / max(temperature, 1e-5), dim=-1)
        q = logq.gather(0, ids).exp()
        support = p > 0
        kls.append(torch.sum(p[support] * (torch.log(p[support]) - logq.gather(0, ids)[support])))
        tvs.append(0.5 * (torch.sum(torch.abs(p - q)) + (1.0 - q.sum())))
        alphas.append(torch.minimum(p, q).sum().detach())
    alpha = torch.stack(alphas).mean()
    lam = torch.exp(-ETA * alpha)
    return (lam * torch.stack(kls) + (1 - lam) * torch.stack(tvs)).mean(), float(alpha)


def step_loss(trainer: DraftTrainer, sequence: Sequence, anchors: list[int], self_feed: float,
              rng: random.Random) -> tuple[torch.Tensor, dict]:
    device = trainer.m.head.weight.device
    rows, win = trainer.args.dspark_block_size, trainer.args.window_size
    first = max(0, min(anchors) - win + 1)
    last = max(anchors)
    windows = trainer.window_kv(sequence.rows(first, last).to(device), first)
    anchor_t = torch.tensor(anchors, dtype=torch.long, device=device)
    inputs = torch.tensor([sequence.tokens[p + 1] for p in anchors], dtype=torch.long, device=device)
    labels, sampled = batch_labels(sequence, anchors, rows, device)
    markov = torch.cat([inputs[:, None], labels[:, :-1].clamp(min=0)], dim=1)
    if self_feed > 0:
        with torch.no_grad():
            _, _, drafts = trainer.forward(windows, first, anchor_t, inputs, None)
        flip = torch.rand(markov.shape, generator=None, device=device) < self_feed
        flip[:, 0] = False
        markov = torch.where(flip, torch.cat([inputs[:, None], drafts[:, :-1]], dim=1), markov)
    logits, _, _ = trainer.forward(windows, first, anchor_t, inputs, markov)
    total = torch.zeros((), device=device)
    stats = {"ce": [], "lk": [], "alpha": []}
    for i in range(rows):
        weight = GAMMA ** i
        greedy = [b for b in range(len(anchors)) if labels[b, i] >= 0 and (b, i) not in sampled]
        if greedy:
            index = torch.tensor(greedy, device=device)
            ce = F.cross_entropy(logits[index, i].float(), labels[index, i])
            total = total + weight * ce
            stats["ce"].append(float(ce.detach()))
        chosen = [b for b in range(len(anchors)) if (b, i) in sampled]
        if chosen:
            lk, alpha = lk_loss(logits[torch.tensor(chosen, device=device), i], [sampled[(b, i)] for b in chosen],
                                device)
            total = total + weight * lk
            stats["lk"].append(float(lk.detach()))
            stats["alpha"].append(alpha)
    return total, stats


def refit_loss(trainer: DraftTrainer, sequence: Sequence, anchors: list[int]) -> torch.Tensor:
    """BCE of the confidence head: row i's draft equals the label, given rows < i did."""
    device = trainer.m.head.weight.device
    rows, win = trainer.args.dspark_block_size, trainer.args.window_size
    first = max(0, min(anchors) - win + 1)
    with torch.no_grad():
        windows = trainer.window_kv(sequence.rows(first, max(anchors)).to(device), first)
    anchor_t = torch.tensor(anchors, dtype=torch.long, device=device)
    inputs = torch.tensor([sequence.tokens[p + 1] for p in anchors], dtype=torch.long, device=device)
    labels, _ = batch_labels(sequence, anchors, rows, device)
    _, confidence, drafts = trainer.forward(windows, first, anchor_t, inputs, None)
    hit = (drafts == labels) & (labels >= 0)
    prefix = torch.cumprod(torch.cat([torch.ones_like(hit[:, :1]), hit[:, :-1]], dim=1).int(), dim=1).bool()
    mask = prefix & (labels >= 0)
    require(bool(mask.any()), "no confidence targets in the batch")
    return F.binary_cross_entropy_with_logits(confidence.float()[mask], hit.float()[mask])


# ---- CLI --------------------------------------------------------------------------------------

def _load_modules(ns):
    from official_source import (SOURCE_REVISIONS, Checkpoint, load_official, official_args, set_globals)

    official, _, _ = load_official(
        ns.official, kernel_override=ns.kernel_override, verify=ns.kernel_override is None,
        source_revision=SOURCE_REVISIONS[1] if ns.kernel_override is None else
        "dba1be0a40aa45a94ad051997016db3960a90277")
    set_globals(official, torch, world=1, rank=0)
    torch.set_default_dtype(torch.bfloat16)
    args = official_args(official, ns.official, max_batch_size=1, max_seq_len=ns.max_seq_len, temperature=0.0)
    modules = dr.DraftModules(official, args, ns.device)
    modules.load(Checkpoint(ns.checkpoint))
    if getattr(ns, "weights", None):
        modules.load_overrides(torch.load(ns.weights, map_location="cpu", weights_only=True))
    modules.apply_numerics(ns.head_numerics, "bf16")
    return modules


def _training_set(ns) -> tuple[list[tuple[Path, Sequence]], dict]:
    sequences = [(Path(p), load_sequence(Path(p))) for p in ns.traces]
    manifest = json.loads(Path(ns.holdout).read_text())
    report = check_holdout(sequences, manifest, drop=True, max_drop=ns.max_drop)
    kept = report.pop("kept")
    report["holdout_sha256"] = hashlib.sha256(Path(ns.holdout).read_bytes()).hexdigest()
    report["dropped_count"] = len(report["dropped"])
    return [(p, s) for p, s in kept if s.anchors], report


class MasterAdamW:
    """AdamW over FP32 master copies of the trainable parameters: a BF16 parameter cannot hold an
    update below its ulp (2^-8 relative; lr 2e-5 updates would vanish), and an FP8 weight's
    fake-quantized value only moves once its master crosses a rounding boundary. After each
    step the module parameters are the masters rounded to their dtype. With torch.distributed
    initialized (torchrun, 4-way data parallel) the gradients are averaged over the ranks first."""

    def __init__(self, params, lr: float, betas=(0.9, 0.95), weight_decay: float = 0.0, clip: float = 0.5):
        self.params = list(params)
        require(self.params, "nothing to train")
        self.masters = [p if p.dtype == torch.float32 else p.detach().float().clone().requires_grad_(True)
                        for p in self.params]
        self.optimizer = torch.optim.AdamW(self.masters, lr=lr, betas=betas, weight_decay=weight_decay)
        self.clip = clip

    def zero_grad(self) -> None:
        for p, m in zip(self.params, self.masters):
            p.grad = None
            m.grad = None

    def step(self) -> float:
        """Returns the gradient norm before clipping."""
        import torch.distributed as dist

        distributed = dist.is_available() and dist.is_initialized()
        for p, m in zip(self.params, self.masters):
            grad = p.grad if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
            grad = grad.float()
            if distributed:
                dist.all_reduce(grad)
                grad /= dist.get_world_size()
            m.grad = grad
        norm = torch.nn.utils.clip_grad_norm_(self.masters, self.clip if self.clip > 0 else float("inf"))
        self.optimizer.step()
        with torch.no_grad():
            for p, m in zip(self.params, self.masters):
                if m is not p:
                    p.copy_(m.to(p.dtype))
        return float(norm)


def _cli_train(ns, refit: bool) -> int:
    import os

    import torch.distributed as dist

    rank, world = 0, 1
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:  # torchrun: 4-way data parallel
        dist.init_process_group("nccl" if str(ns.device).startswith("cuda") else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
    rng = random.Random(ns.seed + rank)
    torch.manual_seed(ns.seed + rank)
    data, holdout = _training_set(ns)
    require(data, "no training anchors")
    if rank == 0:
        print(json.dumps({"holdout": holdout, "world": world}), flush=True)
    trainer = DraftTrainer(_load_modules(ns), train_confidence=refit)
    optimizer = MasterAdamW(trainer.trainable(), lr=ns.lr)
    # Sequences are drawn in proportion to their anchors (a long generation is not under-sampled).
    weights = [len(s.anchors) for _, s in data]
    log = []
    started = time.monotonic()
    stopped_by = "steps"
    for step in range(ns.steps):
        if ns.max_seconds and _stop(time.monotonic() - started > ns.max_seconds):
            stopped_by = "max_seconds"
            break
        path, sequence = rng.choices(data, weights=weights)[0]
        anchors = sorted(rng.sample(sequence.anchors, min(ns.batch, len(sequence.anchors))))
        optimizer.zero_grad()
        if refit:
            loss, stats = refit_loss(trainer, sequence, anchors), {}
        else:
            loss, stats = step_loss(trainer, sequence, anchors, ns.self_feed, rng)
        loss.backward()
        grad_norm = optimizer.step()
        entry = {"step": step, "loss": float(loss.detach()), "grad_norm": grad_norm, "trace": str(path),
                 "seconds": round(time.monotonic() - started, 1),
                 **{k: sum(v) / len(v) for k, v in stats.items() if v}}
        log.append(entry)
        if rank == 0 and step % ns.log_every == 0:
            print(json.dumps(entry), flush=True)
    if rank != 0:
        return 0
    from official_source import Checkpoint

    checkpoint = Checkpoint(ns.checkpoint)
    names = [n for n in trainer.parameters_by_name() if checkpoint.has(n)]
    dtypes = {n: getattr(torch, checkpoint.info(n)[0]) for n in names}
    torch.save(trainer.export(dtypes), ns.output)
    tail = log[-50:]
    Path(str(ns.output) + ".json").write_text(json.dumps({
        "kind": "mirage.d4.dspark-overrides", "phase": "refit" if refit else "train", "steps": ns.steps,
        "steps_done": len(log), "stopped_by": stopped_by, "seconds": round(time.monotonic() - started, 1),
        "max_seconds": ns.max_seconds,
        "world": world, "batch": ns.batch, "lr": ns.lr, "self_feed": getattr(ns, "self_feed", 0.0), "seed": ns.seed,
        "traces": [str(p) for p, _ in data], "holdout": {"path": str(ns.holdout), **holdout},
        "base_weights": str(ns.weights) if getattr(ns, "weights", None) else None,
        "anchors": sum(len(s.anchors) for _, s in data), "topk_rows": sum(len(s.topk) for _, s in data),
        "head_numerics": ns.head_numerics, "loss_last": log[-1]["loss"] if log else None,
        "loss_tail_mean": sum(e["loss"] for e in tail) / len(tail) if tail else None,
        "loss_head_mean": sum(e["loss"] for e in log[:50]) / len(log[:50]) if log else None}, indent=1))
    if ns.log_jsonl:
        Path(ns.log_jsonl).write_text("".join(json.dumps(e) + "\n" for e in log))
    return 0


def _stop(local: bool) -> bool:
    """One stop decision for every data-parallel rank (rank 0's clock decides)."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return local
    flag = torch.tensor([1 if local else 0], device="cuda" if torch.cuda.is_available() else "cpu")
    dist.broadcast(flag, 0)
    return bool(flag.item())


def compare_forward(trainer: DraftTrainer, sequence: Sequence, steps: list, batch: int = 32) -> dict:
    """The trainer's batched forward (own Markov draws) against reference DraftSteps of the same
    anchors (recorded before the trainer took the modules): draft agreement and logit gaps."""
    device = trainer.m.head.weight.device
    win = trainer.args.window_size
    agree = total = 0
    max_logit = max_conf = 0.0
    with torch.no_grad():
        for i in range(0, len(steps), batch):
            chunk = steps[i:i + batch]
            anchors = [s.anchor for s in chunk]
            first = max(0, min(anchors) - win + 1)
            windows = trainer.window_kv(sequence.rows(first, max(anchors)).to(device), first)
            inputs = torch.tensor([s.input_token for s in chunk], device=device)
            logits, confidence, drafts = trainer.forward(
                windows, first, torch.tensor(anchors, device=device), inputs, None)
            ref_drafts = torch.tensor([s.tokens for s in chunk], device=device)
            agree += int((drafts == ref_drafts).sum())
            total += ref_drafts.numel()
            ref_logits = torch.stack([s.logits for s in chunk]).to(device)
            ref_conf = torch.stack([s.confidence for s in chunk]).to(device)
            max_logit = max(max_logit, float((logits.float() - ref_logits).abs().max()))
            max_conf = max(max_conf, float((confidence.float() - ref_conf).abs().max()))
    return {"anchors": len(steps), "draft_token_agreement": agree / max(total, 1),
            "max_abs_logit_diff": max_logit, "max_abs_confidence_diff": max_conf}


def _cli_check(ns) -> int:
    """The training forward against the reference recorder (official kernels on GPU)."""
    modules = _load_modules(ns)
    if ns.device.startswith("cuda") and ns.kernel_override is None:
        from official_source import install_gb10_sparse_attention

        install_gb10_sparse_attention(modules.official, torch)
    sequence = load_sequence(ns.trace)
    reference = dr.DSparkReference(modules)
    steps = dr.record(reference, sequence.full_main_hidden(), sequence.tokens, sequence.prefill, ns.limit)
    trainer = DraftTrainer(modules)
    result = compare_forward(trainer, sequence, steps, ns.batch)
    result.update({"trace": str(ns.trace), "weights": str(ns.weights) if ns.weights else None,
                   "label": "CPU-override" if ns.kernel_override else "official-kernels", "device": ns.device})
    print(json.dumps(result, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    hold = sub.add_parser("holdout", help="the evaluation traces' identities")
    hold.add_argument("--traces", type=Path, nargs="+", required=True)
    hold.add_argument("--output", type=Path, required=True)
    hold.add_argument("--ngram", type=int, default=HOLDOUT_NGRAM)
    for name in ("train", "refit"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--official", type=Path, required=True)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--traces", type=Path, nargs="+", required=True)
        cmd.add_argument("--holdout", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--weights", type=Path, help="overrides to start from (refit: the trained ones)")
        cmd.add_argument("--device", default="cuda")
        cmd.add_argument("--kernel-override", type=Path, help="the pure-torch kernel stand-in")
        cmd.add_argument("--head-numerics", default="fp8:32x32:ue8m0", help="the serving head (H8)")
        cmd.add_argument("--max-seq-len", type=int, default=1 << 17)
        cmd.add_argument("--steps", type=int, default=1000)
        cmd.add_argument("--batch", type=int, default=32)
        cmd.add_argument("--lr", type=float, default=2e-5)
        cmd.add_argument("--seed", type=int, default=20261027)
        cmd.add_argument("--log-every", type=int, default=10)
        cmd.add_argument("--max-drop", type=float, default=0.5,
                         help="fail when more than this share of the training sequences leak into the hold-out")
        cmd.add_argument("--max-seconds", type=float, default=0.0,
                         help="wall-clock budget: stop after the step that crosses it (0 = steps only)")
        cmd.add_argument("--log-jsonl", type=Path, help="every step's log entry")
        if name == "train":
            cmd.add_argument("--self-feed", type=float, default=0.25)
    chk = sub.add_parser("check", help="the training forward against the reference recorder")
    chk.add_argument("--official", type=Path, required=True)
    chk.add_argument("--checkpoint", type=Path, required=True)
    chk.add_argument("--trace", type=Path, required=True)
    chk.add_argument("--weights", type=Path)
    chk.add_argument("--device", default="cuda")
    chk.add_argument("--kernel-override", type=Path)
    chk.add_argument("--head-numerics", default="fp8:32x32:ue8m0")
    chk.add_argument("--max-seq-len", type=int, default=1 << 17)
    chk.add_argument("--limit", type=int, default=256)
    chk.add_argument("--batch", type=int, default=32)
    ns = parser.parse_args(argv)
    if ns.command == "holdout":
        manifest = holdout_manifest(list(ns.traces), ns.ngram)
        ns.output.write_text(json.dumps(manifest))
        print(json.dumps({"traces": len(manifest["traces"]), "ngrams": len(manifest["generated_ngrams"])}))
        return 0
    if ns.command == "check":
        return _cli_check(ns)
    return _cli_train(ns, refit=ns.command == "refit")


if __name__ == "__main__":
    raise SystemExit(main())
