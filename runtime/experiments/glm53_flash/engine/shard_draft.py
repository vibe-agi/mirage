#!/usr/bin/env python3
"""Pack one tensor-parallel rank's share of the DFlash2 draft model (GLM-5.3-Flash-DFlash2, BF16) for the native
engine's speculative decoding (docs/plans/glm-red-snow-native.md; semantics: the DFlash2 spec in the plan log).

  python3 shard_draft.py --model DIR --rank R --world 4 --out DIR [--fp8]

Sharding of rank r (TP 4, as SGLang): per layer L
  qkv     q_proj rows 1024r.. (q heads 8r..8r+7) | k_proj rows 256r.. | v_proj rows 256r.. (kv heads 2r, 2r+1)
  o       o_proj columns 1024r..            gate_up  gate rows 3072r.. | up rows 3072r..    down  columns 3072r..
  attn_kp / mlp_kp (conv kernel projections [1024][4096]), conv base kernels, norms: replicated
  ctx_kv  [5 layers][k 256 | v 256][4096]: this rank's k / v rows of every layer (the context K/V projection)
  fc, hidden_norm, norm, selector (hidden_projection, the two codebooks): replicated
--fp8: every matrix read per step (qkv, o, gate_up, down, the kernel projections, ctx_kv, fc, hidden_projection)
is stored as E4M3 with a per-row FP32 scale (scale = max|row| / 448, w8 = e4m3_rn(w / scale)); the engine's w8a16
GEMV computes with bf16(w8 * scale). Drafting precision only moves the acceptance rate, never the output.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import struct

import numpy as np
import torch

ALIGN = 4096


class Writer:
    def __init__(self, path: Path):
        self.fh = open(path, "wb")
        self.off = 0
        self.entries = {}

    def put(self, name, t: torch.Tensor, dtype: str, **meta):
        pad = (-self.off) % ALIGN
        if pad:
            self.fh.write(b"\0" * pad)
            self.off += pad
        t = t.contiguous()
        data = t.view(torch.uint8).numpy().tobytes() if t.dtype in (torch.bfloat16, torch.float8_e4m3fn) else t.numpy().tobytes()
        self.fh.write(data)
        self.entries[name] = {"offset": self.off, "nbytes": len(data), "dtype": dtype, "shape": list(t.shape), **meta}
        self.off += len(data)

    def close(self):
        self.fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp8", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.model / "config.json").read_text())
    dc = cfg["dflash_config"]
    r, W = a.rank, a.world
    nh, nkv, hd, I = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]
    qn, kn, iv = nh * hd // W, nkv * hd // W, I // W
    a.out.mkdir(parents=True, exist_ok=True)
    w = Writer(a.out / ("draft%d.bin" % r))
    t0 = time.time()
    path = a.model / "model.safetensors"
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen))
    raw = np.memmap(path, dtype=np.uint8, mode="r")

    def g(name):  # BF16 tensor (every tensor of this checkpoint is BF16)
        e = header[name]
        assert e["dtype"] == "BF16", name
        b, c = 8 + hlen + e["data_offsets"][0], 8 + hlen + e["data_offsets"][1]
        return torch.from_numpy(np.array(raw[b:c]).view(np.int16)).view(torch.bfloat16).reshape(e["shape"])

    def mat(name, t: torch.Tensor):  # a per-step matrix: BF16, or E4M3 + per-row scale
        if not a.fp8:
            w.put(name, t.to(torch.bfloat16), "BF16")
            return
        x = t.float()
        s = (x.abs().amax(dim=1) / 448.0).clamp(min=1e-30)
        q = (x / s[:, None]).to(torch.float8_e4m3fn)
        w.put(name, q, "F8_E4M3")
        w.put(name + "_rs", s.to(torch.float32), "F32")

    for L in range(cfg["num_hidden_layers"]):
        p = "layers.%d." % L
        q = g(p + "self_attn.q_proj.weight")[r * qn:(r + 1) * qn]
        k = g(p + "self_attn.k_proj.weight")[r * kn:(r + 1) * kn]
        v = g(p + "self_attn.v_proj.weight")[r * kn:(r + 1) * kn]
        mat("L%d.qkv" % L, torch.cat([q, k, v]))
        mat("L%d.o" % L, g(p + "self_attn.o_proj.weight")[:, r * qn:(r + 1) * qn])
        gate = g(p + "mlp.gate_proj.weight")[r * iv:(r + 1) * iv]
        up = g(p + "mlp.up_proj.weight")[r * iv:(r + 1) * iv]
        mat("L%d.gate_up" % L, torch.cat([gate, up]))
        mat("L%d.down" % L, g(p + "mlp.down_proj.weight")[:, r * iv:(r + 1) * iv])
        mat("L%d.attn_kp" % L, g(p + "attention_conv.kernel_projection.weight"))
        mat("L%d.mlp_kp" % L, g(p + "mlp_conv.kernel_projection.weight"))
        for n, src in (("attn_base", "attention_conv.base_kernel"), ("mlp_base", "mlp_conv.base_kernel"),
                       ("in_ln", "input_layernorm.weight"), ("post_ln", "post_attention_layernorm.weight"),
                       ("q_norm", "self_attn.q_norm.weight"), ("k_norm", "self_attn.k_norm.weight")):
            w.put("L%d.%s" % (L, n), g(p + src), "BF16")
        print("layer %d done, %.2f GB, %.0f s" % (L, w.off / 1e9, time.time() - t0), flush=True)
    kv = []
    for L in range(cfg["num_hidden_layers"]):
        p = "layers.%d." % L
        kv += [g(p + "self_attn.k_proj.weight")[r * kn:(r + 1) * kn], g(p + "self_attn.v_proj.weight")[r * kn:(r + 1) * kn]]
    mat("ctx_kv", torch.cat(kv))
    mat("fc", g("fc.weight"))
    w.put("hidden_norm", g("hidden_norm.weight"), "BF16")
    w.put("norm", g("norm.weight"), "BF16")
    mat("sel_proj", g("candidate_selector.hidden_projection.weight"))
    w.put("sel_pred", g("candidate_selector.predecessor_codebook"), "BF16")
    w.put("sel_succ", g("candidate_selector.successor_codebook"), "BF16")
    w.close()
    manifest = {"schema": "mirage.glm53_flash.draft.v1", "model": str(a.model), "rank": r, "world": W,
                "fp8": a.fp8, "config": cfg, "bytes": w.off, "tensors": w.entries,
                "dims": {"q": qn, "kv": kn, "inter": iv, "heads": nh // W, "kv_heads": nkv // W, "head_dim": hd,
                         "layers": cfg["num_hidden_layers"], "mask_token": dc["mask_token_id"],
                         "target_layers": dc["target_layer_ids"], "group": dc["conv_group_size"],
                         "taps": dc["conv_kernel_size"], "sel_rank": dc["selector_rank"],
                         "sel_top_k": dc["selector_top_k"], "window": cfg["sliding_window"],
                         "rope_theta": cfg["rope_parameters"]["rope_theta"], "eps": cfg["rms_norm_eps"]}}
    (a.out / ("draft%d.json" % r)).write_text(json.dumps(manifest, indent=1))
    print("rank %d: %.2f GB in %.0f s" % (r, w.off / 1e9, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
