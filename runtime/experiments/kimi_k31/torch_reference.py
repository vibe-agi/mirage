"""Offline Kimi K3.1 short-prefix reference on JANGT or public MXFP4 files.

Process consecutive layers on any host that has the matching raw shards. No
service binary, repack, draft, cache, request parser or distributed collectives.
Both weight formats use BF16 projections here. This isolates weight changes
without emulating MXFP8 activations. The explicit attention path is limited to 8K.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def teacher_path(prompt, continuation):
    n = len(prompt)
    if not n or not len(continuation) or n + len(continuation) - 1 > 8192:
        raise ValueError("need a nonempty teacher path within the reference limit")
    return torch.tensor([*prompt, *continuation[:-1]], dtype=torch.long), slice(n - 1, None)


def recurrent(q, k, v, decay, beta):
    """Direct FP32 gated delta rule, one time step at a time."""
    _, h, d = k.shape
    state = k.new_zeros(h, d, d)
    output = torch.empty_like(v)
    for i in range(len(q)):
        state.mul_(decay[i, :, :, None])
        prediction = torch.bmm(k[i, :, None], state).squeeze(1)
        residual = beta[i, :, None] * (v[i] - prediction)
        state.baddbmm_(k[i, :, :, None], residual[:, None])
        torch.bmm(q[i, :, None], state, out=output[i, :, None])
    return output, state


def selection(iq, index, weights, top=2048):
    """Dense reference score matrix, including causal masking before top-k."""
    n = len(index)
    future = torch.ones(n, n, dtype=torch.bool, device=index.device).triu_(1)
    omit = torch.ones_like(future)
    for start in range(0, n, 256):
        part = slice(start, start + 256)
        dots = (iq[part] @ index.T).relu_()
        scores = (weights[part, None] @ dots).squeeze(1)
        scores.masked_fill_(future[part], -torch.inf)
        keep = scores.argsort(dim=-1, descending=True, stable=True)[:, :top]
        omit[part].scatter_(1, keep, False)
    return omit | future


def causal(q, k, v, mask=None):
    """Explicit causal matrix with independent K and V, no absorbed queries."""
    if mask is None:
        if len(q) > 2048:
            raise ValueError("missing sparse index mask")
        mask = torch.ones(len(q), len(q), dtype=torch.bool, device=q.device).triu_(1)
    result = torch.empty_like(v)
    for start in range(0, len(q), 512):
        part = slice(start, start + 512)
        dot = torch.bmm(q[part].transpose(0, 1), k.permute(1, 2, 0))
        dot.div_(math.sqrt(q.shape[-1])).masked_fill_(mask[part], -torch.inf)
        result[part] = torch.bmm(dot.softmax(-1), v.transpose(0, 1)).transpose(0, 1)
    return result


def shared_weight(packed, scale, bias):
    first, second, third = packed.int().reshape(*packed.shape[:-1], -1, 3).unbind(-1)
    words = first | (second << 8) | (third << 16)
    values = torch.stack([(words >> shift) & 63 for shift in (0, 6, 12, 18)], -1)
    return (values.reshape(*scale.shape, 64).float() * scale[..., None] + bias[..., None]).flatten(-2)


def unpack(packed, offsets, bits, book, rows, cols):
    """Decode each expert with its own stride. Offsets are int32 word indices."""
    rates = (bits.float() * 4).int()
    if packed.is_cuda:
        from torch_reference_unpack import decode
        return decode(packed, offsets, rates, book, rows, cols)
    pairs = torch.arange(cols // 2)
    rate = rates[:, None, None]
    bit = (pairs // 2) * rate + (pairs % 2) * (rate // 2)
    stride = cols * rate // 128 + 2
    address = offsets[:, None, None] + torch.arange(rows)[:, None] * stride + bit // 32
    words = (packed[address].long() & 0xffffffff) | (packed[address + 1].long() << 32)
    codes = (words >> (bit % 32)) & 4095
    return book[codes].flatten(-2).bfloat16()


def unpack_mxfp4(packed, scales):
    """OCP E2M1 pairs with a shared E8M0 exponent per 32 columns."""
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("expected uint8 MXFP4 weights and scales")
    if packed.shape[:-1] != scales.shape[:-1] or packed.size(-1) != scales.size(-1) * 16:
        raise ValueError("invalid MXFP4 group shape")
    if (scales == 255).any():
        raise ValueError("invalid E8M0 scale 255")
    values = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    table = torch.tensor(values + [-v for v in values], device=packed.device, dtype=torch.bfloat16)
    codes = torch.stack((packed & 15, packed >> 4), -1)
    dense = table.index_select(0, codes.flatten().int()).view(*scales.shape, 32)
    scale = torch.exp2(scales.float() - 127).bfloat16()
    return dense.mul_(scale[..., None]).flatten(-2)


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


def situ(gate, up):
    return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25)


class Weights:
    """Read one unmodified safetensors shard. All offsets are relative to the data area."""
    types = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16,
             "I8": torch.int8, "U8": torch.uint8, "I32": torch.int32}

    def __init__(self, root, layer, device, *, mxfp4=False):
        self.mxfp4 = mxfp4
        total = "000096" if mxfp4 else "00096"
        path = root / f"model-{layer + 1:05d}-of-{total}.safetensors"
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(size))
        prefix = f"language_model.model.layers.{layer}." if layer < 93 else "language_model."
        self.header = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix)}
        length = path.stat().st_size
        data = torch.from_file(str(path), size=length, dtype=torch.uint8)[size + 8:]
        self.data = data.to(device)
        self.device = device

    def __call__(self, name):
        entry = self.header[name]
        start, stop = entry["data_offsets"]
        return self.data[start:stop].view(self.types[entry["dtype"]]).reshape(entry["shape"])

    def linear(self, x, name):
        if name + ".weight" in self.header:
            w = self(name + ".weight")
        elif name + ".q8_weight" in self.header:
            w = self(name + ".q8_weight").float() * self(name + ".q8_scale")[:, None]
        else:
            w = shared_weight(*(self(name + ".q6_" + s) for s in ("packed", "scale", "bias")))
        return F.linear(x.bfloat16(), w.bfloat16()).float()

    def residual(self, bank, name, layernorm):
        score = (rms(bank) * self(name + "_norm.weight")) @ self(name + "_proj.weight").float().T
        mixed = (bank * score.softmax(1)).sum(1)
        return (rms(mixed) * self(layernorm + ".weight")).bfloat16().float()

    def attention(self, x, observe=None):
        def project(y, name):
            return self.linear(y, "self_attn." + name)

        if "self_attn.A_log" in self.header:
            def convolve(name):
                raw = project(x, name + "_proj")
                if observe:
                    observe(name, raw)
                taps = self("self_attn." + name + "_conv1d.weight").squeeze(1)
                padded = F.pad(raw, (0, 0, 3, 0))
                conv = (padded.unfold(0, 4, 1) * taps).sum(-1).bfloat16().float()
                return F.silu(conv).bfloat16().float().reshape(len(x), 96, 128)

            def unit(y):
                return y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)

            q = unit(convolve("q")) / math.sqrt(128)
            k, v = unit(convolve("k")), convolve("v")
            f = project(project(x, "f_a_proj"), "f_b_proj") + self("self_attn.dt_bias")
            slope = self("self_attn.A_log")[:96].exp()
            decay = (-5 * torch.sigmoid(f.reshape(len(x), 96, 128) * slope[:, None])).exp()
            beta = project(x, "b_proj").sigmoid().bfloat16().float()
            y, _ = recurrent(q, k, v, decay, beta)
            y = rms(y.bfloat16()) * self("self_attn.o_norm.weight")
        else:
            latent = rms(project(x, "q_a_proj")) * self("self_attn.q_a_layernorm.weight")
            q = project(latent, "q_b_proj").reshape(len(x), 96, 192)
            kv = project(x, "kv_a_proj_with_mqa")
            if observe:
                observe("kv", kv)
            base = rms(kv[:, :512]) * self("self_attn.kv_a_layernorm.weight")
            # Below index_topk all previous keys are retained. Expand the
            # latent vectors explicitly, without FP8 cache or index selection.
            expanded = project(base, "kv_b_proj").reshape(len(x), 96, 256)
            pos = kv[:, None, 512:].expand(-1, 96, -1)
            k = torch.cat([expanded[:, :, :128], pos], -1)
            mask = None
            if len(x) > 2048:
                key = F.layer_norm(project(x, "indexer.wk"), (128,),
                                   self("self_attn.indexer.k_norm.weight").float(),
                                   self("self_attn.indexer.k_norm.bias").float())
                iq = project(latent, "indexer.wq_b").reshape(len(x), 32, 128)
                mask = selection(iq, key, project(x, "indexer.weights_proj"))
            y = causal(q, k, expanded[:, :, 128:], mask)
        return project(y.reshape(len(x), -1) * project(x, "g_proj").sigmoid(), "o_proj")

    def mxfp4_projection(self, group, name):
        names = [f"block_sparse_moe.experts.{i}.{name}." for i in group]
        packed = torch.stack([self(n + "weight_packed") for n in names])
        scales = torch.stack([self(n + "weight_scale") for n in names])
        return unpack_mxfp4(packed, scales)

    def experts(self, x, book, rotation):
        root = "block_sparse_moe."
        gate = root + "gate"
        prob = (x @ self(gate + ".weight").float().T).sigmoid()
        idx = (prob + self(gate + ".e_score_correction_bias")).argsort(dim=1, descending=True, stable=True)[:, :16]
        gains = prob.gather(1, idx)
        gains /= gains.sum(-1, keepdim=True)
        latent = self.linear(x, root + "routed_expert_down_proj")
        values = x.new_empty(len(x), 16, 3584)
        # Group by load to limit padding for the most popular experts. Each
        # result is scattered back to its original (token, top-k slot).
        by_expert = {}
        for row, experts in enumerate(idx.tolist()):
            for slot, expert in enumerate(experts):
                by_expert.setdefault(expert, []).append((row, slot))
        used = sorted(by_expert, key=lambda i: -len(by_expert[i]))
        prefix = root + "experts."
        if not self.mxfp4:
            bits = self(prefix + "jt_kbits")
            words = self.data.view(torch.int32)
        # Unpacking E2M1 materializes one temporary index per weight.
        batch = 8 if self.mxfp4 else 48
        for first in range(0, len(used), batch):
            group = used[first:first+batch]
            count = len(by_expert[group[0]])
            grid = np.full((len(group), count, 2), -1, dtype=np.int64)
            for row, expert in enumerate(group):
                grid[row, :len(by_expert[expert])] = by_expert[expert]
            rows, slots = torch.as_tensor(grid, device=x.device).unbind(-1)
            if not self.mxfp4:
                rates = bits[group]

            def proj(inputs, name, out_dim):
                if self.mxfp4:
                    dense = self.mxfp4_projection(group, name)
                    return torch.bmm(inputs.bfloat16(), dense.transpose(1, 2)).float()
                width = inputs.size(-1)
                names = [prefix + str(i) + "." + name + ".jt_" for i in group]
                signs = self(prefix + ("jt_su_dn" if name == "w2" else "jt_su_gu"))
                scaled = inputs * torch.stack([self(n+"inv_dpre") for n in names])[:, None] * signs
                rotated = (scaled.reshape(-1, 128) @ rotation).reshape_as(inputs)
                starts = [self.header[n+"packed"]["data_offsets"][0] // 4 for n in names]
                dense = unpack(words, torch.tensor(starts, device=x.device), rates, book, out_dim, width)
                result = torch.bmm(rotated.bfloat16(), dense.transpose(1, 2)).float()
                return result * torch.stack([self(n+"scale") for n in names])[:, None]

            z = latent[rows]
            mid = situ(proj(z, "w1", 3072), proj(z, "w3", 3072))
            y = proj(mid, "w2", 3584)
            mask = rows >= 0
            values[rows[mask], slots[mask]] = y[mask]
        mixed = (values * gains[..., None]).sum(1)
        routed = rms(mixed) * self(root + "routed_expert_norm.weight")
        return self.linear(routed, root + "routed_expert_up_proj"), idx

    def forward(self, layer, bank, book, rotation, observe=None):
        x = self.residual(bank, "self_attention_res", "input_layernorm")
        y = self.attention(x, observe)
        if layer % 12 == 0:
            bank = torch.cat([bank, y[:, None]], dim=1)
        else:
            bank[:, -1] += y
        x = self.residual(bank, "mlp_res", "post_attention_layernorm")
        root = "block_sparse_moe.shared_experts." if layer else "mlp."
        mid = situ(self.linear(x, root+"gate_proj"), self.linear(x, root+"up_proj"))
        out = self.linear(mid, root+"down_proj")
        idx = None
        if layer:
            delta, idx = self.experts(x, book, rotation)
            out += delta
        bank[:, -1] += out
        return bank, idx


def rotation_matrix(device):
    h = torch.ones(1, 1, device=device)
    base = torch.tensor([[1., 1.], [1., -1.]], device=device)
    for _ in range(7):
        h = torch.kron(h, base)
    return h / math.sqrt(128)


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    root, work = args.raw, args.work
    prompt = np.fromfile(work / "prompt.ids", "<u4")
    labels = np.fromfile(work / "target.ids", "<u4")
    inputs, selected = teacher_path(prompt.tolist(), labels.tolist())
    device = torch.device("cuda")
    started = time.monotonic()
    if args.embed:
        vocab = Weights(root, 93, device, mxfp4=args.mxfp4)
        x = vocab("model.embed_tokens.weight")[inputs.to(device)].float()
        np.save(work / "frame-0.npy", x[:, None].cpu().numpy())
        return
    begin, end = args.layers
    if not 0 <= begin < end <= 93:
        raise ValueError("use a nonempty interval of transformer blocks")
    data = np.load(work / f"frame-{begin}.npy", allow_pickle=False)
    if data.shape != (len(inputs), 1 + (begin + 11) // 12, 7168) or data.dtype != np.float32:
        raise ValueError("frame does not match layer interval")
    bank = torch.as_tensor(data, device=device)
    book = rotation = None
    if not args.mxfp4:
        from verify import table

        book = torch.tensor(table(), device=device)
        rotation = rotation_matrix(device)
    trajectories = {}
    for layer in range(begin, end):
        def observe(name, x):
            trajectories[f"{layer}_{name}"] = x[len(prompt)-4:len(prompt)].cpu().numpy()

        w = Weights(root, layer, device, mxfp4=args.mxfp4)
        bank, routes = w.forward(layer, bank, book, rotation, observe)
        del w
        if routes is not None:
            trajectories[f"{layer}_experts"] = routes[len(prompt)-1:].cpu().numpy()
        if not bank.isfinite().all().item():
            raise ValueError(f"nonfinite state after layer {layer}")
        elapsed = time.monotonic() - started
        print("layer", layer, "elapsed", round(elapsed, 2), "peak GiB",
              round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    np.savez(work / f"trace-{begin}.npz", **trajectories)
    if end < 93:
        np.save(work / f"frame-{end}.npy", bank.cpu().numpy())
    else:
        vocab = Weights(root, 93, device, mxfp4=args.mxfp4)
        h = vocab.residual(bank[selected], "model.output_attn_res", "model.norm")
        logits = F.linear(h, vocab("lm_head.weight").float())
        if logits.shape != (len(labels), 163840) or not logits.isfinite().all().item():
            raise ValueError("invalid full-vocabulary outputs")
        logits.cpu().numpy().astype("<f4").tofile(work / "reference.scores")


def score_path(source, reference, teacher):
    from verify_route_pair import compare_scores
    stats = compare_scores(source, reference, teacher)
    first = stats["first_different_choice"]
    stats["matching_greedy_prefix"] = len(teacher) if first is None else first
    stats["reference_top"] = reference.argmax(1).tolist()
    return stats


def compare(capture, work, slot=0):
    for left, right in ((f"{slot}.ids", "prompt.ids"), (f"{slot}.teacher", "target.ids")):
        data = (work / right).read_bytes()
        if not data or len(data) % 4 or data != (capture / left).read_bytes():
            raise ValueError("reference input differs from the capture")
    labels = np.fromfile(work / "target.ids", "<u4")
    teacher_path(np.fromfile(work / "prompt.ids", "<u4").tolist(), labels.tolist())

    def read(path):
        if path.stat().st_size != len(labels) * 163840 * 4:
            raise ValueError("unexpected vocabulary score file size")
        return np.memmap(path, "<f4", mode="r", shape=(len(labels), 163840))

    return score_path(read(capture / f"{slot}.scores"), read(work / "reference.scores"), labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--mxfp4", action="store_true", help="use public MXFP4 shards with BF16 projections")
    p.add_argument("--work", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--embed", action="store_true")
    action.add_argument("--layers", nargs=2, type=int, metavar=("BEGIN", "END"))
    action.add_argument("--compare", type=Path, help="original worker capture directory")
    p.add_argument("--slot", type=int, choices=(0, 1), default=0)
    args = p.parse_args()
    if args.compare:
        print(json.dumps(compare(args.compare, args.work, args.slot), allow_nan=False))
    elif args.raw:
        run(args)
    else:
        p.error("supply --raw for inference")
