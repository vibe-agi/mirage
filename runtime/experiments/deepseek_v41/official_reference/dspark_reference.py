"""DSpark drafter reference for DeepSeek-V4.1-Flash-1017 (offline tooling; never online Mirage).

The arithmetic is the official ``inference/model.py`` (``DSparkBlock``, ``DSparkAttention``,
``DSparkMarkovHead``, ``DSparkConfidenceHead``, ``MoE``, mHC): every projection, norm, RoPE,
quantization, attention and MoE call goes to the official modules and kernel functions. Only
the drafter *state* handling is generalized, because the official decode path covers one
position per call (``window_kv_cache[start_pos % win] = main_kv``):

* ``append_main(rows, start)`` writes the window KV of every drafter layer for positions
  ``start .. start+n-1``, each from its own ``main_hidden`` row (main_x = main_norm(main_proj(.)),
  main_kv = act_quant(rope(kv_norm(wkv(main_x)))), slot = position % window). Only the last
  ``window`` rows can be read again, so only they are computed. It is the prefill seeding
  (``start = 0``), the one-row decode update and the post-verify update of ``e`` committed rows.
* ``draft(token)`` runs the block ``[token, noise x (B-1)]`` at positions ``P+1 .. P+B``, where
  ``P = next - 1`` is the last appended position: every block row attends to the valid window
  entries (positions ``max(0, P-window+1) .. P``) and to all ``B`` block rows (non-causal),
  then the target head over the ``B`` rows, the sequential Markov bias + sample per row, and
  the FP32 confidence head. Row ``i``'s token is the draft for position ``P+2+i``.

Equivalence (CPU tests, test_dspark_reference.py): ``append_main(rows[q:q+1], q)`` +
``draft(t)`` equals the official ``Transformer.forward_spec(t, rows[q:q+1], q)`` bit for bit,
and ``e`` single-row appends equal one ``e``-row append. CPU runs use a pure-Torch stand-in
for the TileLang ``kernel.py`` and are labelled ``CPU-override`` in their provenance.

GPU recorder (main session, one GB10, real weights, official kernels)::

    python3 dspark_reference.py record --official <dir with inference/> \
        --checkpoint <1017 checkpoint dir> --trace <trace.pt> --output <drafts.pt>

``trace.pt``: ``{"tokens": int64 [N+1], "main_hidden": bf16 [N, 3*5120], "prefill": L}``;
``tokens[q]`` is the input at position ``q`` and ``main_hidden[q]`` the target's
``cat(mean_hc(h))`` at the attention input of layers 37/38/39 for that row (what
``Transformer.forward`` returns). Drafts are recorded at every anchor ``q = L-1 .. N-1``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

CONFIDENCE_CAP = 0.1  # the reference stacks' `conf:0.1`


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


# ---- modules ---------------------------------------------------------------------------------

class DraftModules:
    """The official drafter modules: ``mtp`` (DSparkBlock x n_mtp_layers) plus the target's
    ``embed`` and ``head`` they share. Built with the official module's globals set for world 1
    (``official_source.set_globals``). Like the official generate.py, callers run the model
    with BF16 as torch's default dtype (the GEMM kernels return that dtype)."""

    def __init__(self, official, args, device: str | torch.device = "cpu"):
        require(args.dspark_block_size > 0 and args.n_mtp_layers > 0, "args carry no DSpark")
        self.official, self.args = official, args
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                self.embed = official.ParallelEmbedding(args.vocab_size, args.dim)
                self.head = official.ParallelHead(args.vocab_size, args.dim, args.norm_eps,
                                                  args.hc_eps)
                self.mtp = torch.nn.ModuleList(
                    official.DSparkBlock(args.n_layers + i, args) for i in range(args.n_mtp_layers))
        finally:
            torch.set_default_dtype(previous)
        for block in self.mtp:
            block.embed, block.head = self.embed, self.head

    def own_parameters(self):
        """(checkpoint name, parameter) of every drafter tensor, then the shared target ones."""
        for stage, block in enumerate(self.mtp):
            for name, param in block.named_parameters(remove_duplicate=False):
                if name.split(".", 1)[0] in ("embed", "head"):
                    continue
                yield f"mtp.{stage}.{name}", param
        yield "embed.weight", self.embed.weight
        yield "head.weight", self.head.weight

    @torch.no_grad()
    def load(self, source) -> int:
        """Copy every parameter from ``source.tensor(name)`` (an official_source.Checkpoint or a
        dict-backed stand-in). FP8 ``wo_a`` is folded to BF16 as convert.py does; FP4 experts
        are viewed as float4_e2m1fn_x2; BF16 heads are widened to FP32 as the official model
        declares them. Returns the number of tensors read."""
        from engine import fold_wo_a

        count = 0
        for name, param in self.own_parameters():
            if name.endswith("attn.wo_a.weight"):
                value = fold_wo_a(source.tensor(name), source.tensor(name.replace("weight", "scale")))
                count += 1
            else:
                value = source.tensor(name)
            count += 1
            require(tuple(value.shape) == tuple(param.shape), f"{name} shape differs")
            if param.dtype == torch.float4_e2m1fn_x2:
                # Raw bytes: torch 2.9 (NGC 25.09) has no copy kernel for float4_e2m1fn_x2.
                param.data.view(torch.uint8).copy_(value.view(torch.uint8).to(param.device))
                continue
            param.data.copy_(value.to(param.device).to(param.dtype))
        return count

    @torch.no_grad()
    def load_overrides(self, overrides: dict) -> int:
        """D4: replace drafter tensors by fine-tuned ones after ``load`` (dspark_train.py export:
        checkpoint names and dtypes, FP8 weights with their UE8M0 scales, BF16 heads). Refuses
        unknown names, shape or dtype changes and the frozen tensors (routed experts, the shared
        embed / head). Returns the number of parameters replaced."""
        from engine import fold_wo_a

        params = dict(self.own_parameters())
        count = 0
        for name, value in overrides.items():
            require(not name.startswith(("embed.", "head.")) and ".ffn.experts." not in name,
                    f"{name} is frozen: an override may not replace it")
            if name.endswith("attn.wo_a.scale"):
                require(name.replace(".scale", ".weight") in overrides, f"{name} without its weight")
                continue
            require(name in params, f"{name}: no such drafter tensor")
            param = params[name]
            if name.endswith("attn.wo_a.weight"):
                scale = overrides.get(name.replace(".weight", ".scale"))
                require(value.dtype == torch.float8_e4m3fn and scale is not None, f"{name}: FP8 with a scale")
                value = fold_wo_a(value, scale)
            require(tuple(value.shape) == tuple(param.shape), f"{name} shape differs")
            widened = param.dtype == torch.float32 and value.dtype == torch.bfloat16  # BF16 heads
            require(value.dtype == param.dtype or widened, f"{name}: {value.dtype}, expected {param.dtype}")
            param.data.copy_(value.to(param.device).to(param.dtype))
            count += 1
        require(count > 0, "the overrides replace nothing")
        return count

    def markov_head_weight(self) -> torch.nn.Parameter:
        """The last stage's Markov head [vocab, rank] (not its embedding)."""
        found = [p for n, p in self.mtp[-1].markov_head.named_parameters()
                 if p.dim() == 2 and p.shape[0] == self.args.vocab_size and "embed" not in n]
        require(len(found) == 1, "the Markov head weight is not unique")
        return found[0]

    def apply_numerics(self, head: str = "bf16", markov: str = "bf16") -> dict:
        """D4: fake-quantize the head / Markov head (draft_numerics.py) after ``load``."""
        import draft_numerics as dn

        return {"head": dn.apply(self.head.weight, dn.parse(head)),
                "markov_head": dn.apply(self.markov_head_weight(), dn.parse(markov))}

    def official_forward_spec(self, input_ids: torch.Tensor, main_hidden: torch.Tensor,
                              start_pos: int):
        """The unmodified official ``Transformer.forward_spec`` over these modules (it mutates
        the modules' own ``window_kv_cache`` buffers; the reference keeps separate state)."""
        holder = SimpleNamespace(mtp=self.mtp, hc_mult=self.args.hc_mult)
        return self.official.Transformer.forward_spec(holder, input_ids, main_hidden, start_pos)


# ---- reference ------------------------------------------------------------------------------

@dataclass
class DraftStep:
    anchor: int                  # P: the last position whose main KV is in the window
    input_token: int             # block row 0, at position P+1
    tokens: list[int]            # drafts for positions P+2 .. P+1+B
    logits: torch.Tensor         # [B, vocab] FP32, Markov bias included
    confidence: torch.Tensor     # [B] FP32 confidence logits (official output, no sigmoid)

    @property
    def positions(self) -> list[int]:
        return [self.anchor + 2 + i for i in range(len(self.tokens))]


Sampler = Callable[[torch.Tensor, int], int]  # (logits row [vocab] FP32, position) -> token


class DSparkReference:
    """Per-slot drafter state (one window ring per drafter layer) over the official modules."""

    def __init__(self, modules: DraftModules, sampler: Sampler | None = None):
        self.m = modules
        self.official = modules.official
        args = modules.args
        self.window = args.window_size
        self.block_size = args.dspark_block_size
        self.noise = args.dspark_noise_token_id
        self.sampler = sampler
        self.reset()

    # state ---------------------------------------------------------------------------------
    def reset(self) -> None:
        device = self.m.head.weight.device
        self.kv = [torch.zeros(self.window, block.attn.head_dim, dtype=torch.bfloat16, device=device)
                   for block in self.m.mtp]
        self.slot_position = [-1] * self.window  # position held by each ring slot, -1 = none
        self.next = 0                             # next position to append

    def truncate(self, length: int) -> None:
        """Keep positions < length (session truncate / rollback / prefix reuse). Ring entries
        of positions >= length become invalid; older ones that are still in the ring stay."""
        require(0 <= length <= self.next, "truncate beyond the appended positions")
        self.slot_position = [p if p < length else -1 for p in self.slot_position]
        self.next = length

    def state_dict(self) -> dict:
        return {"kv": [t.clone() for t in self.kv], "slot_position": list(self.slot_position),
                "next": self.next}

    def load_state_dict(self, state: dict) -> None:
        self.kv = [t.clone() for t in state["kv"]]
        self.slot_position = list(state["slot_position"])
        self.next = state["next"]

    @torch.inference_mode()
    def append_main(self, main_hidden: torch.Tensor, start: int) -> None:
        """Window KV for positions start .. start+n-1 from their own main_hidden rows."""
        require(start == self.next, f"append at {start}, expected {self.next}")
        if main_hidden.dim() == 2:
            main_hidden = main_hidden.unsqueeze(0)
        n = main_hidden.size(1)
        require(main_hidden.size(0) == 1 and n >= 1, "one slot, at least one row")
        keep = min(n, self.window)
        first = start + n - keep
        rows = main_hidden[:, n - keep:].to(self.m.head.weight.device)
        stage0 = self.m.mtp[0]
        main_x = stage0.main_norm(stage0.main_proj(rows))
        o = self.official
        for stage, block in enumerate(self.m.mtp):
            attn = block.attn
            main_kv = attn.kv_norm(attn.wkv(main_x))
            o.apply_rotary_emb(main_kv[..., -attn.rope_head_dim:], attn.freqs_cis[first:first + keep])
            o.act_quant(main_kv, o.fp8_block_size, o.scale_fmt, o.scale_dtype, True)
            for row in range(keep):
                position = first + row
                self.kv[stage][position % self.window] = main_kv[0, row]
        for row in range(keep):
            self.slot_position[(first + row) % self.window] = first + row
        self.next = start + n

    def window_indices(self, anchor: int) -> torch.Tensor:
        """[1, B, slots + B] int32: the official ``get_dspark_topk_idxs`` slot list
        (``arange(min(window, P+1))`` then the block rows), with slots whose position is not
        in (P - window, P] set to -1."""
        slots = min(self.window, anchor + 1)
        window = [s if anchor - self.window < self.slot_position[s] <= anchor else -1
                  for s in range(slots)]
        row = window + [self.window + i for i in range(self.block_size)]
        device = self.m.head.weight.device
        return torch.tensor(row, dtype=torch.int32, device=device).view(1, 1, -1).expand(
            1, self.block_size, -1).contiguous()

    # forward --------------------------------------------------------------------------------
    def _attention(self, stage: int, x: torch.Tensor, anchor: int, topk: torch.Tensor):
        """DSparkAttention.forward's block part (start_pos = anchor > 0, main seqlen 1)."""
        o = self.official
        attn = self.m.mtp[stage].attn
        bsz, rows, _ = x.size()
        rd = attn.rope_head_dim
        freqs = attn.freqs_cis[anchor + 1:anchor + 1 + rows]
        qr = attn.q_norm(attn.wq_a(x))
        q = attn.wq_b(qr).unflatten(-1, (attn.n_local_heads, attn.head_dim))
        o.apply_rotary_emb(q[..., -rd:], freqs)
        kv = attn.kv_norm(attn.wkv(x))
        o.apply_rotary_emb(kv[..., -rd:], freqs)
        o.act_quant(kv, o.fp8_block_size, o.scale_fmt, o.scale_dtype, True)
        kv = torch.cat([self.kv[stage].unsqueeze(0), kv], dim=1)
        out = o.sparse_attn(q, kv, attn.attn_sink, topk, attn.softmax_scale)
        o.apply_rotary_emb(out[..., -rd:], freqs, True)
        out = out.view(bsz, rows, attn.n_local_groups, -1)
        o.act_quant(out, o.fp8_block_size, o.scale_fmt, o.scale_dtype, True)
        wo_a = attn.wo_a.weight.view(attn.n_local_groups, attn.o_lora_rank, -1)
        out = torch.einsum("bsgd,grd->bsgr", out, wo_a)
        return attn.wo_b(out.flatten(2))

    def _block(self, stage: int, x, anchor: int, pre_mix, topk):
        """Block.forward with the DSpark attention (image_mask None: drafts are text)."""
        block = self.m.mtp[stage]
        residual = x
        attn_pre, attn_post, attn_comb = block.hc_mixes(x, block.hc_attn_fn, block.hc_attn_scale,
                                                        block.hc_attn_base)
        h = block.attn_norm(block.hc_pre(x, pre_mix))
        x = block.hc_post(self._attention(stage, h, anchor, topk), residual, attn_post, attn_comb)
        residual = x
        ffn_pre, ffn_post, ffn_comb = block.hc_mixes(x, block.hc_ffn_fn, block.hc_ffn_scale,
                                                     block.hc_ffn_base)
        h = block.ffn_norm(block.hc_pre(x, attn_pre))
        x = block.hc_post(block.ffn(h, None), residual, ffn_post, ffn_comb)
        return x, ffn_pre

    def _sample(self, row: torch.Tensor, position: int) -> int:
        if self.sampler is not None:
            return int(self.sampler(row, position))
        return int(self.official.sample(row.unsqueeze(0), 0.0).item())  # greedy: argmax

    @torch.inference_mode()
    def draft(self, token: int) -> DraftStep:
        anchor = self.next - 1
        require(anchor >= 0, "draft needs at least one appended position")
        require(anchor + 1 + self.block_size <= self.m.args.max_seq_len, "beyond max_seq_len")
        device = self.m.head.weight.device
        ids = torch.full((1, self.block_size), self.noise, dtype=torch.long, device=device)
        ids[0, 0] = token
        x = self.m.embed(ids).unsqueeze(2).repeat(1, 1, self.m.args.hc_mult, 1)
        pre_mix = self.official.make_identity_pre_mix(x, self.m.args.hc_mult)
        topk = self.window_indices(anchor)
        for stage in range(len(self.m.mtp)):
            x, pre_mix = self._block(stage, x, anchor, pre_mix, topk)
        last = self.m.mtp[-1]
        x = last.hc_pre(x, pre_mix)
        logits = last.head(last.norm(x), full_logits=True)
        tokens = [token]
        embeds = []
        for i in range(self.block_size):
            bias, markov_embed = last.markov_head(torch.tensor([tokens[i]], device=device))
            logits[:, i].add_(bias)
            embeds.append(markov_embed)
            tokens.append(self._sample(logits[0, i], anchor + 2 + i))
        confidence = last.confidence_head(x, torch.stack(embeds, dim=1))
        return DraftStep(anchor, token, tokens[1:], logits[0].float().clone(),
                         confidence[0].float().clone())


# ---- confidence cap, recorder, metrics ------------------------------------------------------

def confidence_k(confidence: torch.Tensor, threshold: float = CONFIDENCE_CAP,
                 k_max: int | None = None) -> int:
    """Drafts to verify: the largest k with prod_{i<k} sigmoid(confidence_i) >= threshold
    (k = 0: one-row decode). Row i's confidence goes with draft i (position P+2+i)."""
    k_max = confidence.numel() if k_max is None else min(k_max, confidence.numel())
    survival, k = 1.0, 0
    for value in confidence.double().sigmoid().tolist()[:k_max]:
        survival *= value
        if survival < threshold:
            break
        k += 1
    return k


def accepted_drafts(step: DraftStep, tokens: list[int]) -> int:
    """Leading drafts equal to the realised stream (tokens[q] = token at position q)."""
    count = 0
    for draft, position in zip(step.tokens, step.positions):
        if position >= len(tokens) or tokens[position] != draft:
            break
        count += 1
    return count


def record(reference: DSparkReference, main_hidden: torch.Tensor, tokens: list[int],
           prefill: int, limit: int | None = None) -> list[DraftStep]:
    """Drafts at every anchor q = prefill-1 .. N-1 along a recorded stream: the prefill seeds
    positions 0 .. prefill-1, then each anchor q >= prefill appends row q before drafting
    from tokens[q+1]. ``main_hidden``: [N, 3*dim]; ``tokens``: N+1 ids."""
    n = main_hidden.size(0)
    require(len(tokens) == n + 1 and 1 <= prefill <= n, "trace shapes differ")
    reference.reset()
    reference.append_main(main_hidden[:prefill], 0)
    steps = []
    for q in range(prefill - 1, n):
        if q >= prefill:
            reference.append_main(main_hidden[q:q + 1], q)
        steps.append(reference.draft(tokens[q + 1]))
        if limit is not None and len(steps) >= limit:
            break
    return steps


def summarize(steps: list[DraftStep], tokens: list[int]) -> dict:
    accepted = [accepted_drafts(s, tokens) for s in steps]
    capped = [min(a, confidence_k(s.confidence)) for a, s in zip(accepted, steps)]
    k_cap = [confidence_k(s.confidence) for s in steps]
    count = max(len(steps), 1)
    return {
        "steps": len(steps),
        "mean_accepted_drafts_k5": sum(accepted) / count,
        "mean_tokens_per_verify_k5": 1 + sum(accepted) / count,
        "mean_k_confidence_cap": sum(k_cap) / count,
        "mean_tokens_per_verify_capped": 1 + sum(capped) / count,
        "first_draft_hit_rate": sum(a > 0 for a in accepted) / count,
    }


def accepted_rows(drafts: torch.Tensor, anchors: torch.Tensor, tokens: list[int]) -> list[int]:
    """accepted_drafts over packed recordings: drafts [S, B], anchors [S]."""
    out = []
    for row, anchor in zip(drafts.tolist(), anchors.tolist()):
        count = 0
        for i, draft in enumerate(row):
            position = anchor + 2 + i
            if position >= len(tokens) or tokens[position] != draft:
                break
            count += 1
        out.append(count)
    return out


def paired_summary(a: dict, b: dict, tokens: list[int]) -> dict:
    """D4: b against a on the same anchors (a = the unmodified drafter): per-row draft agreement
    and the paired change of accepted drafts at k = 5 and under the confidence cap."""
    import draft_numerics as dn

    require(torch.equal(a["anchors"], b["anchors"]), "anchors differ")
    acc_a = accepted_rows(a["drafts"], a["anchors"], tokens)
    acc_b = accepted_rows(b["drafts"], b["anchors"], tokens)
    cap_a = [min(x, confidence_k(c)) for x, c in zip(acc_a, a["confidence"])]
    cap_b = [min(x, confidence_k(c)) for x, c in zip(acc_b, b["confidence"])]
    n = len(acc_a)
    return {
        "row_agreement": [float((a["drafts"][:, i] == b["drafts"][:, i]).double().mean())
                          for i in range(a["drafts"].size(1))],
        "tokens_per_verify_k5": [1 + sum(acc_a) / n, 1 + sum(acc_b) / n],
        "tokens_per_verify_capped": [1 + sum(cap_a) / n, 1 + sum(cap_b) / n],
        "k5": dn.paired(acc_a, acc_b),
        "capped": dn.paired(cap_a, cap_b),
    }


def break_even(a: dict, b: dict, tokens: list[int], t_ms: list[float], draft_ms: float,
               saving_ms: float, workloads: list[tuple[str, float, float]]) -> dict:
    """D4 break-even of candidate b (saving ``saving_ms`` per draft step) against a.

    * ``trace``: tokens per ms on the trace itself, each anchor verifying k = its confidence-capped
      k (<= 5) drafts at the measured cost T(k + 1 rows) + draft_ms (``t_ms[r-1]`` = T for r rows).
    * ``workloads``: (name, tokens/verify, mean cycle ms) of a production workload; the candidate
      pays there when the paired loss of tokens per verify (capped) stays below tau * saving / cycle,
      also with the loss raised by two standard errors (``pays_2se``)."""
    def rate(drafts, confidence, saving):
        acc = accepted_rows(drafts, a["anchors"], tokens)
        ks = [min(confidence_k(c), len(t_ms) - 1) for c in confidence]
        made = sum(min(x, k) + 1 for x, k in zip(acc, ks))
        spent = sum(t_ms[k] + draft_ms - saving for k in ks)
        return made / spent

    base = rate(a["drafts"], a["confidence"], 0.0)
    cand = rate(b["drafts"], b["confidence"], saving_ms)
    acc_a = accepted_rows(a["drafts"], a["anchors"], tokens)
    acc_b = accepted_rows(b["drafts"], b["anchors"], tokens)
    cap_a = [min(x, confidence_k(c)) for x, c in zip(acc_a, a["confidence"])]
    cap_b = [min(x, confidence_k(c)) for x, c in zip(acc_b, b["confidence"])]
    import draft_numerics as dn
    p = dn.paired(cap_a, cap_b)
    loss, se = -p["mean_delta"], p["se_delta"]
    out = {"trace": {"tokens_per_ms": [base, cand], "relative": cand / base - 1, "pays": cand > base},
           "paired_loss_tokens_per_verify": loss, "se": se}
    for name, tau, cycle in workloads:
        allowed = tau * saving_ms / cycle
        out[name] = {"allowed_loss": allowed, "pays": loss < allowed, "pays_2se": loss + 2 * se < allowed}
    return out


def agreement(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of equal greedy draft tokens ([S, B] each)."""
    require(a.shape == b.shape and a.numel() > 0, "draft tensors differ")
    return float((a == b).double().mean())


def pack(steps: list[DraftStep], top: int = 32, full_logits: bool = False) -> dict:
    out = {
        "anchors": torch.tensor([s.anchor for s in steps]),
        "inputs": torch.tensor([s.input_token for s in steps]),
        "drafts": torch.tensor([s.tokens for s in steps]),
        "confidence": torch.stack([s.confidence for s in steps]),
    }
    logits = torch.stack([s.logits for s in steps])
    values, ids = logits.topk(top, dim=-1)
    out["logits_top_values"], out["logits_top_ids"] = values, ids
    if full_logits:
        out["logits"] = logits
    return out


# ---- CLI (GPU, main session) ----------------------------------------------------------------

def _cli_record(ns) -> int:
    from official_source import (SOURCE_REVISIONS, Checkpoint, environment,
                                 install_gb10_sparse_attention, load_official, official_args,
                                 set_globals)

    trace = torch.load(ns.trace, map_location="cpu")
    tokens = [int(t) for t in trace["tokens"].tolist()]
    main_hidden = trace["main_hidden"]
    prefill = int(trace["prefill"])
    official, _, provenance = load_official(
        ns.official, kernel_override=ns.kernel_override, verify=ns.kernel_override is None,
        source_revision=SOURCE_REVISIONS[1] if ns.kernel_override is None else
        "dba1be0a40aa45a94ad051997016db3960a90277")
    set_globals(official, torch, world=1, rank=0)
    torch.set_default_dtype(torch.bfloat16)  # as the official generate.py
    if ns.device.startswith("cuda"):
        install_gb10_sparse_attention(official, torch)
    max_seq = 1 << max(8, math.ceil(math.log2(len(tokens) + 8)))
    args = official_args(official, ns.official, max_batch_size=1, max_seq_len=max_seq,
                         temperature=0.0)
    modules = DraftModules(official, args, ns.device)
    checkpoint = Checkpoint(ns.checkpoint)
    loaded = modules.load(checkpoint)
    weights = None
    if ns.weights is not None:  # D4: a fine-tuned drafter (dspark_train.py overrides)
        import hashlib

        weights = {"path": str(ns.weights), "sha256": hashlib.sha256(ns.weights.read_bytes()).hexdigest(),
                   "replaced": modules.load_overrides(
                       torch.load(ns.weights, map_location="cpu", weights_only=True))}
    numerics = modules.apply_numerics(ns.head_numerics, ns.markov_numerics)
    reference = DSparkReference(modules)
    steps = record(reference, main_hidden, tokens, prefill, ns.limit)
    result = pack(steps, full_logits=ns.full_logits)
    result["summary"] = summarize(steps, tokens)
    result["provenance"] = json.loads(json.dumps({
        **provenance,
        "label": "CPU-override" if ns.kernel_override else "official-kernels",
        "device": ns.device, "tensors_loaded": loaded, "bytes_read": checkpoint.bytes_read,
        "trace": str(ns.trace), "prefill": prefill, "environment": environment(torch),
        "numerics": numerics, "weights": weights,
    }, default=str))  # plain JSON values: the file loads with torch.load(weights_only=True)
    torch.save(result, ns.output)
    print(json.dumps(result["summary"], indent=2))
    return 0


def _cli_compare(ns) -> int:
    a, b = torch.load(ns.a, map_location="cpu"), torch.load(ns.b, map_location="cpu")
    require(torch.equal(a["anchors"], b["anchors"]), "anchors differ")
    value = agreement(a["drafts"], b["drafts"])
    print(json.dumps({"draft_token_agreement": value, "gate_0_99": value >= 0.99}))
    return 0 if value >= 0.99 else 1


def _cli_paired(ns) -> int:
    a, b = torch.load(ns.a, map_location="cpu"), torch.load(ns.b, map_location="cpu")
    tokens = [int(t) for t in torch.load(ns.trace, map_location="cpu")["tokens"].tolist()]
    result = paired_summary(a, b, tokens)
    if ns.saving_ms is not None:
        t_ms = [float(x) for x in ns.t_ms.split(",")]
        workloads = []
        for spec in ns.workload:
            name, tau, cycle = spec.split(":")
            workloads.append((name, float(tau), float(cycle)))
        result["break_even"] = break_even(a, b, tokens, t_ms, ns.draft_ms, ns.saving_ms, workloads)
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="drafts along a recorded trace")
    rec.add_argument("--official", type=Path, required=True)
    rec.add_argument("--checkpoint", type=Path, required=True)
    rec.add_argument("--trace", type=Path, required=True)
    rec.add_argument("--output", type=Path, required=True)
    rec.add_argument("--device", default="cuda")
    rec.add_argument("--limit", type=int)
    rec.add_argument("--full-logits", action="store_true")
    rec.add_argument("--head-numerics", default="bf16",
                     help="D4: head weight numerics (draft_numerics.py: bf16, fp8:RxC:fp32|ue8m0, mxfp4, nvfp4)")
    rec.add_argument("--markov-numerics", default="bf16", help="D4: Markov head weight numerics")
    rec.add_argument("--weights", type=Path, help="D4: fine-tuned drafter overrides (dspark_train.py)")
    rec.add_argument("--kernel-override", type=Path,
                     help="CPU stand-in for kernel.py (runs are labelled CPU-override)")
    cmp_ = sub.add_parser("compare", help="greedy draft-token agreement of two recordings")
    cmp_.add_argument("a", type=Path)
    cmp_.add_argument("b", type=Path)
    par = sub.add_parser("paired", help="D4: a candidate recording against the unmodified one")
    par.add_argument("a", type=Path, help="the unmodified drafter's recording")
    par.add_argument("b", type=Path, help="the candidate's recording (same trace)")
    par.add_argument("trace", type=Path, help="the trace both recorded (its tokens)")
    par.add_argument("--saving-ms", type=float, help="draft-step time the candidate saves")
    # Measured 2026-10-26 (A1c arm aS): rank-0 T for 1..8 rows and the draft step.
    par.add_argument("--t-ms", default="35.2,39.2,43.1,49.3,52.3,55.7,56.5,60.4",
                     help="T(rows) ms, rows 1..n (the verify of k drafts runs k+1 rows)")
    par.add_argument("--draft-ms", type=float, default=5.2, help="draft step ms today")
    par.add_argument("--workload", action="append", default=[],
                     help="name:tokens_per_verify:cycle_ms of a production workload (repeatable)")
    ns = parser.parse_args(argv)
    return {"record": _cli_record, "compare": _cli_compare, "paired": _cli_paired}[ns.command](ns)


if __name__ == "__main__":
    raise SystemExit(main())
