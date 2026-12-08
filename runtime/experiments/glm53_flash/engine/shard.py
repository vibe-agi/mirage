#!/usr/bin/env python3
"""Pack one tensor-parallel rank's weights of RED-SNOW-5.3-FLASH-FP8 (ModelOpt per-tensor FP8, glm5_next) into a
single aligned file + manifest for the native engine (docs/plans/glm-red-snow-native.md).

  python3 shard.py --model DIR --rank R --world 4 --out DIR [--layers N]

Bytes are copied unchanged from the checkpoint (FP8 E4M3, BF16, FP32); only slicing and packing happen here. The
per-tensor ModelOpt scales (weight_scale, input_scale) are FP32 scalars: kept in the manifest and, for the experts,
as [288] FP32 arrays in the file. Sharding (rank r of W):

  KDA (linear_attention)  heads 16r..16r+15: q/k/v rows (concatenated qkv [3*2048][4096] FP8, per-row scale),
                          conv1d channels, f_b / g_b / dt_bias rows, b_proj rows (16), A_log; o_proj K slice;
                          f_a (BF16), g_a (FP8), o_norm replicated
  DSA                     q_a, kv_a (+ norms) and the indexer replicated; q_b rows / kv_b rows of the rank's 16
                          heads; o_proj K slice
  dense FFN (layers 0-2)  intermediate 3072r..: gate / up rows, down K slice
  MoE                     router + correction bias replicated; every expert's (and the shared expert's)
                          intermediate 512r..: gate / up rows, down K slice
  mHC, norms, embedding   replicated; lm_head rows (vocab 38720r..)
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

ALIGN = 4096
P = "model.language_model."
NP_DT = {"F8_E4M3": np.uint8, "BF16": np.uint16, "F32": np.float32}
SIZE = {"F8_E4M3": 1, "BF16": 2, "F32": 4}


class Checkpoint:
    def __init__(self, root: Path):
        self.root = root
        self.index = {}
        for f in sorted(root.glob("*.safetensors")):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for k, v in header.items():
                if k != "__metadata__":
                    self.index[k] = (f, 8 + n + v["data_offsets"][0], v["dtype"], tuple(v["shape"]))
        self.maps = {}

    def _map(self, f):
        if f not in self.maps:
            self.maps[f] = np.memmap(f, dtype=np.uint8, mode="r")
        return self.maps[f]

    def has(self, name):
        return name in self.index

    def get(self, name) -> np.ndarray:
        f, off, dt, shape = self.index[name]
        count = int(np.prod(shape)) if shape else 1
        raw = self._map(f)[off: off + count * SIZE[dt]]
        return raw.view(NP_DT[dt]).reshape(shape)

    def scalar(self, name) -> float:
        return float(self.get(name).reshape(-1)[0])

    def dtype(self, name):
        return self.index[name][2]


class Writer:
    def __init__(self, path: Path):
        self.fh = open(path, "wb")
        self.off = 0
        self.entries = {}

    def put(self, name, arr: np.ndarray, dtype: str, **meta):
        pad = (-self.off) % ALIGN
        if pad:
            self.fh.write(b"\0" * pad)
            self.off += pad
        data = np.ascontiguousarray(arr)
        self.fh.write(data.tobytes())
        self.entries[name] = {"offset": self.off, "nbytes": data.nbytes, "dtype": dtype, "shape": list(data.shape), **meta}
        self.off += data.nbytes

    def close(self):
        self.fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=None, help="only the first N layers (smoke tests)")
    a = ap.parse_args()
    cfg = json.loads((a.model / "config.json").read_text())
    tc = cfg["text_config"]
    r, W = a.rank, a.world
    ck = Checkpoint(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    w = Writer(a.out / ("rank%d.bin" % r))
    t0 = time.time()

    def fp8(name):  # weight + its per-tensor scales
        s = {"weight_scale": ck.scalar(name + ".weight_scale")}
        if ck.has(name + ".input_scale"):
            s["input_scale"] = ck.scalar(name + ".input_scale")
        return ck.get(name + ".weight"), s

    def rows(x, n):
        return x[r * n:(r + 1) * n]

    def cols(x, n):
        return x[:, r * n:(r + 1) * n]

    H = tc["hidden_size"]
    KH, KD = tc["linear_attn_config"]["num_heads"], tc["linear_attn_config"]["head_dim"]
    NH = tc["num_attention_heads"]
    kda_n = KH // W * KD
    mla_h = NH // W
    I_moe = tc["moe_intermediate_size"] // W
    I_dense = tc["intermediate_size"] // W
    E = tc["n_routed_experts"]
    layers = tc["num_hidden_layers"] if a.layers is None else a.layers
    kinds = []
    for i in range(layers):
        p = "%slayers.%d." % (P, i)
        kind = tc["layer_types"][i]
        dense = tc["mlp_layer_types"][i] == "dense"
        kinds.append({"attn": "kda" if kind == "linear_attention" else "dsa", "ffn": "dense" if dense else "moe"})
        L = "L%d." % i
        for hc in ("attn", "ffn"):
            w.put(L + "hc_%s_fn" % hc, ck.get(p + "hc_%s_fn" % hc), "BF16")
            w.put(L + "hc_%s_base" % hc, ck.get(p + "hc_%s_base" % hc), "F32")
            w.put(L + "hc_%s_scale" % hc, ck.get(p + "hc_%s_scale" % hc), "F32")
        w.put(L + "in_ln", ck.get(p + "input_layernorm.weight"), "BF16")
        w.put(L + "post_ln", ck.get(p + "post_attention_layernorm.weight"), "BF16")
        a_ = p + "self_attn."
        if kind == "linear_attention":
            parts, scales = [], []
            for c in "qkv":
                x, s = fp8(a_ + "%s_proj" % c)
                parts.append(rows(x, kda_n))
                scales.append(np.full(kda_n, s["weight_scale"], np.float32))
            w.put(L + "qkv", np.concatenate(parts), "F8_E4M3")
            w.put(L + "qkv_row_scale", np.concatenate(scales), "F32")
            w.put(L + "conv", np.concatenate([rows(ck.get(a_ + "%s_conv1d.weight" % c).reshape(KH * KD, 4), kda_n)
                                              for c in "qkv"]), "BF16")
            w.put(L + "f_a", ck.get(a_ + "f_a_proj.weight"), "BF16")
            w.put(L + "f_b", rows(ck.get(a_ + "f_b_proj.weight"), kda_n), "BF16")
            w.put(L + "dt_bias", rows(ck.get(a_ + "dt_bias"), kda_n), "F32")
            w.put(L + "a_log", rows(ck.get(a_ + "A_log"), KH // W), "F32")
            x, s = fp8(a_ + "b_proj")
            w.put(L + "b_proj", rows(x, KH // W), "F8_E4M3", **s)
            x, s = fp8(a_ + "g_a_proj")
            w.put(L + "g_a", x, "F8_E4M3", **s)
            x, s = fp8(a_ + "g_b_proj")
            w.put(L + "g_b", rows(x, kda_n), "F8_E4M3", **s)
            w.put(L + "o_norm", ck.get(a_ + "o_norm.weight"), "BF16")
            x, s = fp8(a_ + "o_proj")
            w.put(L + "o_proj", cols(x, kda_n), "F8_E4M3", **s)
        else:
            x, s = fp8(a_ + "q_a_proj")
            w.put(L + "q_a", x, "F8_E4M3", **s)
            w.put(L + "q_a_ln", ck.get(a_ + "q_a_layernorm.weight"), "BF16")
            x, s = fp8(a_ + "kv_a_proj_with_mqa")
            w.put(L + "kv_a", x, "F8_E4M3", **s)
            w.put(L + "kv_a_ln", ck.get(a_ + "kv_a_layernorm.weight"), "BF16")
            x, s = fp8(a_ + "q_b_proj")
            w.put(L + "q_b", rows(x, mla_h * tc["qk_head_dim"]), "F8_E4M3", **s)
            x, s = fp8(a_ + "kv_b_proj")
            w.put(L + "kv_b", rows(x, mla_h * (tc["qk_nope_head_dim"] + tc["v_head_dim"])), "F8_E4M3", **s)
            x, s = fp8(a_ + "o_proj")
            w.put(L + "o_proj", cols(x, mla_h * tc["v_head_dim"]), "F8_E4M3", **s)
            ix = a_ + "indexer."
            for nm in ("wq_b", "wk", "weights_proj"):
                x, s = fp8(ix + nm)
                w.put(L + "idx_" + nm, x, "F8_E4M3", **s)
            w.put(L + "idx_k_norm_w", ck.get(ix + "k_norm.weight"), "BF16")
            w.put(L + "idx_k_norm_b", ck.get(ix + "k_norm.bias"), "BF16")
            w.put(L + "idx_gate", ck.get(ix + "index_kpool_compress_gate"), "BF16")
            w.put(L + "idx_ape", ck.get(ix + "index_kpool_compress_ape"), "BF16")
        m = p + "mlp."
        if dense:
            g, sg = fp8(m + "gate_proj")
            u, su = fp8(m + "up_proj")
            d, sd = fp8(m + "down_proj")
            w.put(L + "gate_up", np.concatenate([rows(g, I_dense), rows(u, I_dense)]), "F8_E4M3",
                  gate=sg, up=su)
            w.put(L + "down", cols(d, I_dense), "F8_E4M3", **sd)
        else:
            w.put(L + "router", ck.get(m + "gate.weight"), "BF16")
            w.put(L + "router_bias", ck.get(m + "gate.e_score_correction_bias"), "F32")
            gu = np.empty((E, 2 * I_moe, H), np.uint8)
            dn = np.empty((E, H, I_moe), np.uint8)
            sc = np.empty((6, E), np.float32)  # w_gate, w_up, w_down, in_gate, in_up, in_down
            for e in range(E):
                ep = "%sexperts.%d." % (m, e)
                g, sg = fp8(ep + "gate_proj")
                u, su = fp8(ep + "up_proj")
                d, sd = fp8(ep + "down_proj")
                gu[e, :I_moe] = rows(g, I_moe)
                gu[e, I_moe:] = rows(u, I_moe)
                dn[e] = cols(d, I_moe)
                sc[:, e] = (sg["weight_scale"], su["weight_scale"], sd["weight_scale"],
                            sg["input_scale"], su["input_scale"], sd["input_scale"])
            w.put(L + "experts_gate_up", gu, "F8_E4M3")
            w.put(L + "experts_down", dn, "F8_E4M3")
            w.put(L + "experts_scales", sc, "F32")
            g, sg = fp8(m + "shared_experts.gate_proj")
            u, su = fp8(m + "shared_experts.up_proj")
            d, sd = fp8(m + "shared_experts.down_proj")
            w.put(L + "shared_gate_up", np.concatenate([rows(g, I_moe), rows(u, I_moe)]), "F8_E4M3", gate=sg, up=su)
            w.put(L + "shared_down", cols(d, I_moe), "F8_E4M3", **sd)
        print("layer %d (%s/%s) done, %.1f GB, %.0f s" % (i, kinds[-1]["attn"], kinds[-1]["ffn"], w.off / 1e9,
                                                         time.time() - t0), flush=True)
    w.put("embed", ck.get(P + "embed_tokens.weight"), "BF16")
    w.put("final_norm", ck.get(P + "norm.weight"), "BF16")
    vocab = tc["vocab_size"]
    w.put("lm_head", rows(ck.get("lm_head.weight"), vocab // W), "BF16")
    w.close()
    manifest = {"schema": "mirage.glm53_flash.shard.v1", "model": str(a.model), "rank": r, "world": W,
                "layers": layers, "kinds": kinds, "text_config": tc, "bytes": w.off, "tensors": w.entries}
    (a.out / ("rank%d.json" % r)).write_text(json.dumps(manifest, indent=1))
    print("rank %d: %.1f GB in %.0f s" % (r, w.off / 1e9, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
