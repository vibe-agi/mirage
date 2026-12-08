"""Gate the glm53_flash kernels against a reference capture of the real checkpoint (window 2: capture-fp32 with
--sub-blocks, plus capture-fp64 for the reference's own noise floor).

For each chosen layer the kernels run on the reference's own inputs for that sub-block, so every check isolates
one kernel (or a short chain) and compares with the reference's output. The tolerance is stated per check as a
multiple of the reference's FP32-vs-FP64 difference where that is the meaningful floor, else as BF16 rounding.

  python3 gate_vs_capture.py --lib libglm53.so --model /model --capture /run/capture-fp32 [--fp64 /run/capture-fp64]
      [--layers 0,3,4,44] [--src /src]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--lib", required=True)
ap.add_argument("--model", type=Path, required=True)
ap.add_argument("--capture", type=Path, required=True)
ap.add_argument("--fp64", type=Path, default=None)
ap.add_argument("--layers", default="0,3,4,44")
ap.add_argument("--src", default="/src", help="directory with reference.py / w8a8.py")
ap.add_argument("--rows", type=int, default=16, help="token rows per check (from the end of the sequence)")
ap.add_argument("--kda-layers", default="", help="layers for the KDA decode-step check (linear-attention layers)")
ap.add_argument("--dsa-layers", default="", help="layers for the indexer check (sparse-attention layers)")
ap.add_argument("--mla-layers", default="", help="layers for the sparse MLA check (sparse-attention layers)")
args = ap.parse_args()
sys.path.insert(0, args.src)
import reference  # noqa: E402

lib = ctypes.CDLL(args.lib)
P, I, L, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
lib.mirage_glm53_mhc_pre.argtypes = [P, I, I, P, P, P, F, F, I, P, P, P, P]
lib.mirage_glm53_mhc_post.argtypes = [P, P, P, P, I, I, P, P]
lib.mirage_glm53_bf16_gemv.argtypes = [P, L, I, I, P, I, P, L, I, P]
lib.mirage_glm53_act_quant_128.argtypes = [P, L, I, I, P, P, P]
lib.mirage_glm53_fp8b128_gemv.argtypes = [P, P, I, I, P, P, I, P, L, P]
lib.mirage_glm53_kda_conv_step.argtypes = [P, P, P, P, I, P]
lib.mirage_glm53_kda_recurrent_step.argtypes = [P, I, P, P, P, P, F, P, P, P]
lib.mirage_glm53_gated_rmsnorm.argtypes = [P, P, P, F, P, I, P]
lib.mirage_glm53_indexer_pool_keys.argtypes = [P, P, I, I, P, P]
lib.mirage_glm53_indexer_select.argtypes = [P, P, P, I, I, P, P, P]
lib.mirage_glm53_sparse_mla.argtypes = [P, I, P, I, P, P, I, P, P, P]
lib.mirage_glm53_sparse_mla_scratch_bytes.argtypes = [I, I]
lib.mirage_glm53_sparse_mla_scratch_bytes.restype = ctypes.c_size_t
lib.mirage_glm53_rmsnorm.argtypes = [P, L, P, I, I, F, P, L, P]
lib.mirage_glm53_layernorm.argtypes = [P, L, P, P, I, I, F, P, L, P]
lib.mirage_glm53_router.argtypes = [P, P, I, I, I, F, P, P, P]
lib.mirage_glm53_swiglu.argtypes = [P, P, L, F, P, P]
lib.mirage_glm53_layernorm.restype = I
for f in (lib.mirage_glm53_rmsnorm, lib.mirage_glm53_layernorm, lib.mirage_glm53_router, lib.mirage_glm53_swiglu,
          lib.mirage_glm53_sparse_mla, lib.mirage_glm53_indexer_pool_keys, lib.mirage_glm53_indexer_select, lib.mirage_glm53_kda_conv_step, lib.mirage_glm53_kda_recurrent_step, lib.mirage_glm53_gated_rmsnorm,
          lib.mirage_glm53_mhc_pre, lib.mirage_glm53_mhc_post, lib.mirage_glm53_bf16_gemv,
          lib.mirage_glm53_act_quant_128, lib.mirage_glm53_fp8b128_gemv):
    f.restype = I
dev = torch.device("cuda")
ptr = lambda t: ctypes.c_void_p(t.data_ptr())  # noqa: E731


def ok(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: cudaError {rc}")
    torch.cuda.synchronize()


cfg = reference.text_config(args.model)
ckpt = reference.Checkpoint(args.model)
H = cfg.hidden_size
TEXT = reference.TEXT
results = []


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def record(layer, name, value, bound, note=""):
    results.append({"layer": layer, "check": name, "rel": value, "bound": bound, "pass": value <= bound, "note": note})
    print(f"{'PASS' if value <= bound else 'FAIL'} layer {layer:2d} {name:28s} rel {value:.3e}  bound {bound:.1e} {note}",
          flush=True)


def load(path, i):
    return torch.load(path / f"layer{i:02d}.pt", map_location="cpu")


def layer_input(i, rows):
    """Streams entering layer i, last `rows` tokens: the previous layer's output, or the embedding for layer 0."""
    if i == 0:
        ids = json.load(open(args.capture.parent / "tokens.json"))[-rows:]
        emb = ckpt.get(f"{TEXT}embed_tokens.weight")[torch.tensor(ids)]
        return emb.unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
    return load(args.capture, i - 1)["streams"][-rows:].contiguous()


def mhc_pre(streams, prefix, i):
    rows = streams.shape[0]
    fn = ckpt.get(f"{TEXT}layers.{i}.hc_{prefix}_fn").to(dev).contiguous()
    base = ckpt.get(f"{TEXT}layers.{i}.hc_{prefix}_base").float().to(dev).contiguous()
    scale = ckpt.get(f"{TEXT}layers.{i}.hc_{prefix}_scale").float().to(dev).contiguous()
    s = streams.to(dev).contiguous()
    post = torch.empty(rows, 4, device=dev); comb = torch.empty(rows, 4, 4, device=dev)
    col = torch.empty(rows, H, dtype=torch.bfloat16, device=dev)
    ok(lib.mirage_glm53_mhc_pre(ptr(s), rows, H, ptr(fn), ptr(base), ptr(scale), cfg.rms_norm_eps, cfg.hc_eps,
                                cfg.hc_sinkhorn_iters, ptr(post), ptr(comb), ptr(col), None), "mhc_pre")
    return post, comb, col


def mhc_post(hidden, residual, post, comb):
    rows = hidden.shape[0]
    out = torch.empty(rows, 4, H, dtype=torch.bfloat16, device=dev)
    # Keep the device copies referenced until the kernel has run: a temporary freed right after `ptr()` is
    # reused by the caching allocator for the next copy (seen: hidden overwritten by residual).
    h_dev, r_dev = hidden.to(dev).contiguous(), residual.to(dev).contiguous()
    ok(lib.mirage_glm53_mhc_post(ptr(h_dev), ptr(r_dev), ptr(post), ptr(comb), rows, H, ptr(out), None), "mhc_post")
    torch.cuda.synchronize()
    return out


def floor(i, key, rows):
    """The reference's own FP32-vs-FP64 relative difference of `key` (streams only are in the FP64 capture)."""
    if args.fp64 is None:
        return None
    a = load(args.capture, i)[key][-rows:]
    b = load(args.fp64, i)[key][-rows:]
    return rel(a.float(), b.float())


rows = args.rows
for i in [int(x) for x in args.layers.split(",")]:
    rec = load(args.capture, i)
    x_in = layer_input(i, rows)
    # --- mHC pre (attention) on the reference's layer input
    post, comb, col = mhc_pre(x_in, "attn", i)
    ref_post = rec["attn_hc_post"][0, -rows:]; ref_comb = rec["attn_hc_comb"][0, -rows:]
    ref_col = rec["attn_hc_collapsed"][0, -rows:]
    # Bound: the official module evaluated in FP64 on the same input; the kernel may be at most 3x as far from it
    # as the reference's own FP32 evaluation is (summation orders differ; neither is "the" answer).
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextHyperConnection
    hc = Glm5NextTextHyperConnection(cfg).double()
    for name, key in (("fn", "fn"), ("base", "base"), ("scale", "scale")):
        getattr(hc, name).data = ckpt.get(f"{TEXT}layers.{i}.hc_attn_{key}").double().clone()
    with torch.no_grad():
        p64, c64, _ = hc(x_in.double().unsqueeze(0))
    for nm, mine, ref, exact in (("post", post.cpu(), ref_post, p64[0]), ("comb", comb.cpu(), ref_comb, c64[0])):
        ref_err = rel(ref, exact)
        record(i, f"mhc_pre attn {nm} vs FP64", rel(mine, exact), max(3 * ref_err, 1e-6),
               f"(reference FP32 vs FP64 {ref_err:.1e}; kernel vs reference {rel(mine, ref):.1e})")
    record(i, "mhc_pre attn collapsed", rel(col.cpu().float(), ref_col.float()), 4e-3, "(BF16 output)")
    # --- input / post-attention RMSNorm on the reference's collapsed streams
    for nm, src, dst, wname in (("input_layernorm", "attn_hc_collapsed", "attn_in", "input_layernorm"),
                                ("post_attention_layernorm", "ffn_hc_collapsed", "ffn_in", "post_attention_layernorm")):
        xs = rec[src][0, -rows:].to(dev).contiguous()
        wn = ckpt.get(f"{TEXT}layers.{i}.{wname}.weight").to(dev).contiguous()
        yn = torch.empty_like(xs)
        ok(lib.mirage_glm53_rmsnorm(ptr(xs), H, ptr(wn), rows, H, cfg.rms_norm_eps, ptr(yn), H, None), "rmsnorm")
        record(i, f"rmsnorm {nm}", rel(yn.cpu().float(), rec[dst][0, -rows:].float()), 4e-3)
    # --- mHC post (attention) -> mHC pre (FFN): uses the reference's attention output
    attn_out = rec["attn_out"][0, -rows:]
    mid = mhc_post(attn_out, x_in, ref_post.to(dev).contiguous(), ref_comb.to(dev).contiguous())
    # the official expression (Glm5NextTextDecoderLayer.forward) on the same tensors, on the GPU
    official_mid = (ref_post.to(dev).to(torch.bfloat16).unsqueeze(-1) * attn_out.to(dev).unsqueeze(-2)
                    + torch.matmul(ref_comb.to(dev).to(torch.bfloat16).transpose(-1, -2), x_in.to(dev)))
    record(i, "mhc_post vs official expr", rel(mid.float(), official_mid.float()), 4e-3)
    fpost, fcomb, fcol = mhc_pre(mid.cpu(), "ffn", i)
    record(i, "mhc_post+pre ffn post", rel(fpost.cpu(), rec["ffn_hc_post"][0, -rows:]), 1e-4)
    record(i, "mhc_post+pre ffn comb", rel(fcomb.cpu(), rec["ffn_hc_comb"][0, -rows:]), 1e-4)
    record(i, "mhc_post+pre ffn collapsed", rel(fcol.cpu().float(), rec["ffn_hc_collapsed"][0, -rows:].float()), 4e-3)
    # --- layer output: mHC post (FFN) with the reference's FFN output
    out = mhc_post(rec["ffn_out"][0, -rows:], mid.cpu(), rec["ffn_hc_post"][0, -rows:].to(dev).contiguous(),
                   rec["ffn_hc_comb"][0, -rows:].to(dev).contiguous())
    fl = floor(i, "streams", rows)
    record(i, "mhc chain -> layer streams", rel(out.cpu().float(), rec["streams"][-rows:].float()), 4e-3,
           f"(reference fp32-vs-fp64 floor {fl:.1e})" if fl is not None else "")
    # --- router logits (FP32 out) on the reference's FFN input
    if "router_logits" in rec:
        w = ckpt.get(f"{TEXT}layers.{i}.mlp.gate.weight").to(dev).contiguous()
        xin = rec["ffn_in"][0, -rows:].to(dev).contiguous()
        logits = torch.empty(rows, cfg.n_routed_experts, device=dev)
        ok(lib.mirage_glm53_bf16_gemv(ptr(xin), H, rows, H, ptr(w), cfg.n_routed_experts, ptr(logits),
                                      cfg.n_routed_experts, 1, None), "router")
        record(i, "router logits (FP32)", rel(logits.cpu(), rec["router_logits"][-rows:]), 1e-5)
        # top-8 selection + weights on the reference's logits
        lg = rec["router_logits"][-rows:].to(dev).contiguous()
        bias = ckpt.get(f"{TEXT}layers.{i}.mlp.gate.e_score_correction_bias").float().to(dev).contiguous()
        ri = torch.empty(rows, cfg.num_experts_per_tok, dtype=torch.int32, device=dev)
        rw = torch.empty(rows, cfg.num_experts_per_tok, device=dev)
        ok(lib.mirage_glm53_router(ptr(lg), ptr(bias), rows, cfg.n_routed_experts, cfg.num_experts_per_tok,
                                   cfg.routed_scaling_factor, ptr(ri), ptr(rw), None), "router")
        ref_i, ref_w = rec["route_index"][-rows:], rec["route_weight"][-rows:]
        same = all(set(a.tolist()) == set(b.tolist()) for a, b in zip(ri.cpu(), ref_i))
        record(i, "router top-8 sets", 0.0 if same else 1.0, 0.0)
        order = lambda ix, w: torch.stack([w[r][ix[r].argsort()] for r in range(rows)])  # noqa: E731
        record(i, "router top-8 weights", rel(order(ri.cpu().long(), rw.cpu()), order(ref_i.long(), ref_w)), 1e-6)
        # --- routed + shared experts with the reference's routes: the FP8 kernels end to end
        idx = rec["route_index"][-rows:]; wts = rec["route_weight"][-rows:]
        p = f"{TEXT}layers.{i}.mlp."
        qa = torch.zeros(16, H, dtype=torch.uint8, device=dev); sa = torch.zeros(16, H // 128, device=dev)
        I_ = cfg.moe_intermediate_size
        qi = torch.zeros(16, I_, dtype=torch.uint8, device=dev); si = torch.zeros(16, I_ // 128, device=dev)
        total = torch.zeros(rows, H, dtype=torch.float32)

        def fp8(x, prefix, n, k):
            w = ckpt.get(prefix + ".weight").to(dev).contiguous()
            s = ckpt.get(prefix + ".weight_scale_inv").float().to(dev).contiguous()
            q, sq = (qa, sa) if k == H else (qi, si)
            ok(lib.mirage_glm53_act_quant_128(ptr(x), k, x.shape[0], k, ptr(q), ptr(sq), None), "act_quant")
            y = torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=dev)
            ok(lib.mirage_glm53_fp8b128_gemv(ptr(q), ptr(sq), x.shape[0], k, ptr(w), ptr(s), n, ptr(y), n, None), "fp8")
            return y

        def mlp(x, prefix):
            g = fp8(x, prefix + "gate_proj", I_, H).float().clamp(max=cfg.swiglu_limit)
            u = fp8(x, prefix + "up_proj", I_, H).float().clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
            a = (torch.nn.functional.silu(g.to(torch.bfloat16)) * u.to(torch.bfloat16)).contiguous()
            return fp8(a, prefix + "down_proj", H, I_)

        for r in range(rows):
            xr = xin[r : r + 1].contiguous()
            acc = torch.zeros(1, H, dtype=torch.bfloat16)
            for e, wt in zip(idx[r].tolist(), wts[r].tolist()):
                y = mlp(xr, f"{p}experts.{e}.")
                acc = acc + (y.cpu() * torch.tensor(wt, dtype=torch.float32)).to(torch.bfloat16)
            total[r] = (acc + mlp(xr, f"{p}shared_experts.").cpu()).float()[0]
        record(i, "MoE (routed + shared, FP8)", rel(total, rec["ffn_out"][0, -rows:].float()), 1e-2,
               "(expert sum order differs from the reference's index_add)")
        ckpt.release()

def kda_decode_check(i, positions=(-1, -100, -2000)):
    """One KDA decode step on layer i: the official functions (the decode branch of
    Glm5NextTextLinearAttention.forward) vs this backend's kernels, from the captured post-prefill state and
    the reference's attention input at a few positions (each a realistic next-token input)."""
    from transformers.models.glm5_next import modeling_glm5_next as M

    layer = reference.build_layer(ckpt, cfg, i, dev, reference.ActivationMode.FP8_DYNAMIC, torch.float32)
    la = layer.self_attn
    rec = load(args.capture, i)
    heads, d = cfg.linear_num_heads, cfg.linear_head_dim
    C = 3 * heads * d
    conv_w = la.conv1d.weight.squeeze(1).contiguous()
    pr = lambda n: f"{TEXT}layers.{i}.self_attn.{n}"  # noqa: E731
    for pos in positions:
        h = rec["attn_in"][0, pos].to(dev).view(1, 1, -1)
        with torch.no_grad():
            # --- official
            st_conv = rec["kda_conv_state"].to(dev).clone()
            st_rec = rec["kda_recurrent_state"].to(dev).clone()
            mixed = torch.cat([la.q_proj(h), la.k_proj(h), la.v_proj(h)], dim=-1).transpose(1, 2)
            mixed_o = M.causal_conv1d_update(mixed, st_conv, weight=conv_w, bias=la.conv1d.bias, activation=la.activation)
            q, k, v = torch.split(mixed_o.transpose(1, 2), [heads * d] * 3, dim=-1)
            shp = (1, 1, -1, d)
            g = la.forget_gate(h)
            beta = torch.sigmoid(la.b_proj(h))
            core, st_new = M.recurrent_kimi_delta_attention(q.view(shp), k.view(shp), v.view(shp), g=g, beta=beta,
                                                            initial_state=st_rec, output_final_state=True,
                                                            use_qk_l2norm_in_kernel=True)
            gate = la.g_b_proj(la.g_a_proj(h)).view(shp)
            normed = la.o_norm(core, gate).reshape(1, 1, -1)
            y_ref = la.o_proj(normed)
            # --- kernels (projections with the BF16 GEMV)
            x = h.view(1, -1).contiguous()

            def gemv(w, n, k, xin):
                y = torch.empty(1, n, dtype=torch.bfloat16, device=dev)
                ok(lib.mirage_glm53_bf16_gemv(ptr(xin), k, 1, k, ptr(w), n, ptr(y), n, 0, None), "gemv")
                return y

            qkv_w = torch.cat([la.q_proj.weight, la.k_proj.weight, la.v_proj.weight]).contiguous()
            proj = gemv(qkv_w, C, H, x)
            cs = rec["kda_conv_state"].to(dev).clone().view(C, 4).contiguous()
            conv_o = torch.empty(C, dtype=torch.bfloat16, device=dev)
            ok(lib.mirage_glm53_kda_conv_step(ptr(proj), ptr(cs), ptr(conv_w), ptr(conv_o), C, None), "conv")
            f = gemv(la.forget_gate.f_b_proj.weight.contiguous(), heads * d, d,
                     gemv(la.forget_gate.f_a_proj.weight.contiguous(), d, H, x))
            bproj = gemv(la.b_proj.weight.contiguous(), heads, H, x) if heads % 8 == 0 else None
            rs = rec["kda_recurrent_state"].to(dev).clone().contiguous()
            core_k = torch.empty(heads * d, dtype=torch.bfloat16, device=dev)
            ok(lib.mirage_glm53_kda_recurrent_step(ptr(conv_o), heads, ptr(f), ptr(bproj),
                                                   ptr(la.forget_gate.dt_bias.float().contiguous()),
                                                   ptr(la.forget_gate.A_log.float().contiguous()),
                                                   float(la.forget_gate.safe_gate_lower_bound), ptr(rs), ptr(core_k),
                                                   None), "recurrent")
            ga = gemv(la.g_b_proj.weight.contiguous(), heads * d, d, gemv(la.g_a_proj.weight.contiguous(), d, H, x))
            normed_k = torch.empty(heads * d, dtype=torch.bfloat16, device=dev)
            ok(lib.mirage_glm53_gated_rmsnorm(ptr(core_k), ptr(ga), ptr(la.o_norm.weight.contiguous()),
                                              float(la.o_norm.variance_epsilon), ptr(normed_k), heads, None), "gnorm")
            y_k = gemv(la.o_proj.weight.contiguous(), H, heads * d, normed_k.view(1, -1).contiguous())
            # isolated recurrent step: the official post-conv q | k | v, f_b and b_proj outputs as inputs
            f_off = la.forget_gate.f_b_proj(la.forget_gate.f_a_proj(h)).reshape(-1).contiguous()
            b_off = la.b_proj(h).reshape(-1).contiguous()
            qkv_off = mixed_o.reshape(-1).contiguous()
            rs_iso = rec["kda_recurrent_state"].to(dev).clone().contiguous()
            core_iso = torch.empty(heads * d, dtype=torch.bfloat16, device=dev)
            ok(lib.mirage_glm53_kda_recurrent_step(ptr(qkv_off), heads, ptr(f_off), ptr(b_off),
                                                   ptr(la.forget_gate.dt_bias.float().contiguous()),
                                                   ptr(la.forget_gate.A_log.float().contiguous()),
                                                   float(la.forget_gate.safe_gate_lower_bound), ptr(rs_iso),
                                                   ptr(core_iso), None), "recurrent-iso")
        tag = f"pos {pos}"
        record(i, f"kda recurrent isolated state ({tag})", rel(rs_iso, st_new.reshape(heads, d, d)), 1e-5)
        record(i, f"kda recurrent isolated out ({tag})", rel(core_iso.float(), core.reshape(-1).float()), 4e-3)
        record(i, f"kda conv out ({tag})", rel(conv_o.float(), mixed_o.reshape(-1).float()), 4e-3)
        record(i, f"kda state, chained ({tag})", rel(rs, st_new.reshape(heads, d, d)), 2e-4,
               "(inputs carry the projections' BF16 rounding)")
        record(i, f"kda core out ({tag})", rel(core_k.float(), core.reshape(-1).float()), 4e-3)
        record(i, f"kda gated norm ({tag})", rel(normed_k.float(), normed.reshape(-1).float()), 8e-3)
        record(i, f"kda attention out ({tag})", rel(y_k.float(), y_ref.reshape(1, -1).float()), 8e-3)
    del layer
    ckpt.release()
    torch.cuda.empty_cache()


def indexer_check(i, positions=(-1, -1500, -3000)):
    """The DSA indexer for the newest query: the official Glm5NextTextIndexer.forward (cache primed from the
    capture's prefix) vs this backend's pool-key / score / select kernels on the same q, w and packed cache.
    Selections are compared tie-aware: any differing pool must tie (official score) with the selection boundary."""
    layer = reference.build_layer(ckpt, cfg, i, dev, reference.ActivationMode.FP8_DYNAMIC, torch.float32)
    attn, idx = layer.self_attn, layer.self_attn.indexer
    rec = load(args.capture, i)
    latent, packed_all = rec["cache_keys"].to(dev), rec["cache_indexer_keys"].to(dev)
    for pos in positions:
        T = packed_all.shape[1] + pos + 1 if pos < 0 else pos + 1
        h = rec["attn_in"][0, T - 1].to(dev).view(1, 1, -1)
        with torch.no_grad():
            qr = attn.q_a_layernorm(attn.q_a_proj(h))
            cache = reference.new_cache(cfg)
            cl = cache.layers[i]
            cl.dtype, cl.device = latent.dtype, latent.device
            cl.keys, cl.values = latent[:, :, :T].contiguous(), latent[:, :, :T, :0].contiguous()
            cl.is_initialized = True
            cl.indexer_dtype, cl.indexer_device = packed_all.dtype, packed_all.device
            cl.indexer_keys = packed_all[:, : T - 1].contiguous()
            cl.is_indexer_initialized = True
            official = idx(hidden_states=h, q_resid=qr, attention_mask=torch.ones(1, 1, dtype=torch.bool, device=dev),
                           past_key_values=cache)[0, 0]
            packed = cl.indexer_keys[0].contiguous()  # [T][257], the official current row appended
            q = idx.wq_b(qr).reshape(-1).contiguous()
            w = idx.weights_proj(h).reshape(-1).contiguous()
            # official scores (Glm5NextTextIndexer.forward expressions)
            pk, _, _ = idx.get_pooled_states(packed_states=packed.unsqueeze(0))
            sc = torch.matmul(q.view(1, 1, 32, 128).float(), pk.transpose(-1, -2).float().unsqueeze(1))
            sc = torch.nn.functional.relu(sc * idx.softmax_scale)
            wt = w.view(1, 1, 32).float() * (idx.n_heads ** -0.5)
            off_scores = torch.matmul(wt.unsqueeze(-2), sc).squeeze(-2)[0, 0]
            P = T // 4
            off_scores = off_scores[:P]
            # kernels
            ape = idx.index_kpool_compress_ape.contiguous()
            pk_k = torch.empty(max(P, 1), 128, dtype=torch.bfloat16, device=dev)
            ok(lib.mirage_glm53_indexer_pool_keys(ptr(packed), ptr(ape), 0, P, ptr(pk_k), None), "pool_keys")
            scores = torch.empty(max(P, 1), device=dev)
            topk = torch.empty(cfg.index_topk + 3, dtype=torch.int32, device=dev)
            ok(lib.mirage_glm53_indexer_select(ptr(q), ptr(w), ptr(pk_k), T, cfg.index_topk, ptr(scores), ptr(topk),
                                               None), "select")
        tag = f"T {T}"
        # The capture computed this row inside a T-row prefill GEMM, the official call here with one row: cuBLAS
        # rounds differently by shape, so the two official rows differ at BF16 level (a property of the
        # reference, which is why kernels are tolerance-gated, never bit-gated, against it).
        # LayerNorm (indexer k_norm) on the official wk output
        kraw = idx.wk(h).reshape(1, -1).contiguous()
        kn = torch.empty_like(kraw)
        ok(lib.mirage_glm53_layernorm(ptr(kraw), kraw.shape[1], ptr(idx.k_norm.weight.contiguous()),
                                      ptr(idx.k_norm.bias.contiguous()), 1, kraw.shape[1], float(idx.k_norm.eps),
                                      ptr(kn), kraw.shape[1], None), "layernorm")
        record(i, f"layernorm indexer k_norm ({tag})", rel(kn.float(), idx.k_norm(kraw).float()), 4e-3)
        record(i, f"indexer packed row, M=1 vs prefill ({tag})",
               rel(packed[T - 1].float(), packed_all[0, T - 1].float()), 4e-3, "(reference vs itself)")
        record(i, f"indexer pool keys ({tag})", rel(pk_k[:P].float(), pk[0, :P].float()), 0.0, "(bit-exact)")
        record(i, f"indexer scores ({tag})", rel(scores[:P], off_scores), 1e-5)
        ours = set(int(t) for t in topk.tolist() if t >= 0)
        theirs = set(int(t) for t in official.tolist() if t >= 0)
        diff_pools = {t // 4 for t in ours ^ theirs if t < 4 * P}
        if diff_pools:
            sel = sorted({t // 4 for t in theirs if t < 4 * P})
            boundary = float(off_scores[sel].min())
            tied = all(abs(float(off_scores[p]) - boundary) <= 1e-6 * max(1.0, abs(boundary)) for p in diff_pools)
        else:
            tied = True
        record(i, f"indexer selection ({tag}, {len(theirs)} tok)", 0.0 if tied else float(len(ours ^ theirs)), 0.0,
               f"(differing pools {len(diff_pools)}, all ties)" if diff_pools else "(identical)")
    del layer
    ckpt.release()
    torch.cuda.empty_cache()


def sparse_mla_check(i, positions=(-1, -3000)):
    """Sparse MLA for the newest query: the official Glm5NextTextAttention.forward (cache primed from the
    capture's prefix; it appends the current latent and runs its own indexer) vs this backend's absorbed kernel
    on the official q, latent cache and selection; both against an FP64 evaluation of the attention."""
    layer = reference.build_layer(ckpt, cfg, i, dev, reference.ActivationMode.FP8_DYNAMIC, torch.float32)
    attn = layer.self_attn
    rec = load(args.capture, i)
    latent_all, packed_all = rec["cache_keys"].to(dev), rec["cache_indexer_keys"].to(dev)
    kv_b = attn.kv_b_proj.weight.contiguous()
    nh = cfg.num_attention_heads
    for pos in positions:
        T = packed_all.shape[1] + pos + 1
        h = rec["attn_in"][0, T - 1].to(dev).view(1, 1, -1)
        seen = {}
        hook = attn.o_proj.register_forward_hook(lambda m, a, o: seen.update(inp=a[0].detach().clone()))
        with torch.no_grad():
            cache = reference.new_cache(cfg)
            cl = cache.layers[i]
            cl.dtype, cl.device = latent_all.dtype, latent_all.device
            cl.keys, cl.values = latent_all[:, :, : T - 1].contiguous(), latent_all[:, :, : T - 1, :0].contiguous()
            cl.is_initialized = True
            cl.indexer_dtype, cl.indexer_device = packed_all.dtype, packed_all.device
            cl.indexer_keys = packed_all[:, : T - 1].contiguous()
            cl.is_indexer_initialized = True
            y_off, _, _ = attn(hidden_states=h, attention_mask=torch.ones(1, 1, dtype=torch.bool, device=dev),
                               past_key_values=cache, prev_topk_indices=None)
            hook.remove()
            pre_o_off = seen["inp"].reshape(nh, 256)
            latent = cl.keys[0, 0].contiguous()  # [T][512] incl. the official current latent
            qr = attn.q_a_layernorm(attn.q_a_proj(h))
            q = attn.q_b_proj(qr).reshape(nh, 256).contiguous()
            # the official selection of this step: rebuild from the indexer on the same cache state
            cl.indexer_keys = cl.indexer_keys[:, : T - 1]
            topk = attn.indexer(hidden_states=h, q_resid=qr,
                                attention_mask=torch.ones(1, 1, dtype=torch.bool, device=dev),
                                past_key_values=cache)[0, 0].contiguous()
            scratch = torch.empty(lib.mirage_glm53_sparse_mla_scratch_bytes(16, topk.numel()) // 4 + 1, device=dev)
            out = torch.empty(nh, 256, dtype=torch.bfloat16, device=dev)
            for r in range(nh // 16):
                o_r = out[16 * r : 16 * (r + 1)]
                ok(lib.mirage_glm53_sparse_mla(ptr(q[16 * r : 16 * (r + 1)].contiguous()), 16, ptr(kv_b), 16 * r,
                                               ptr(latent), ptr(topk), topk.numel(), ptr(scratch), ptr(o_r), None),
                   "sparse_mla")
            # FP64: k_t, v_t, scores, softmax and the sum without intermediate rounding
            toks = topk[topk >= 0].long()
            c = latent[toks].double()                                   # [n][512]
            W = kv_b.double().view(nh, 512, 512)
            k = torch.einsum("hdc,nc->hnd", W[:, :256], c)              # [h][n][256]
            v = torch.einsum("hec,nc->hne", W[:, 256:], c)
            sc = torch.einsum("hd,hnd->hn", q.double(), k) * 0.0625
            o64 = torch.einsum("hn,hne->he", torch.softmax(sc, -1), v)
            y_ours = attn.o_proj(out.reshape(1, 1, -1))
            # o_proj re-quantizes its input to FP8 (W8A8): the fair target is o_proj of the exact attention
            y_exact = attn.o_proj(o64.to(torch.bfloat16).reshape(1, 1, -1))
        tag = f"T {T}, {toks.numel()} keys"
        e_ours, e_off = rel(out.float(), o64), rel(pre_o_off.float(), o64)
        record(i, f"sparse MLA vs official ({tag})", rel(out.float(), pre_o_off.float()), 2e-2,
               f"(vs FP64: kernel {e_ours:.1e}, official {e_off:.1e})")
        record(i, f"sparse MLA vs FP64 ({tag})", e_ours, max(2 * e_off, 1e-3), "(<= 2x the official path's error)")
        e_y_ours, e_y_off = rel(y_ours.float(), y_exact.float()), rel(y_off.float(), y_exact.float())
        record(i, f"after o_proj vs o_proj(FP64 attn) ({tag})", e_y_ours, max(2 * e_y_off, 1e-3),
               f"(official {e_y_off:.1e}; kernel vs official {rel(y_ours.float(), y_off.float()):.1e})")
    del layer
    ckpt.release()
    torch.cuda.empty_cache()


for i in [int(x) for x in (args.mla_layers.split(",") if args.mla_layers else [])]:
    sparse_mla_check(i)
for i in [int(x) for x in (args.kda_layers.split(",") if args.kda_layers else [])]:
    kda_decode_check(i)
for i in [int(x) for x in (args.dsa_layers.split(",") if args.dsa_layers else [])]:
    indexer_check(i)

# SwiGLU with clamping (Glm5NextTextExperts._apply_gate / Glm5NextTextMLP): BF16 values across the clamp limits
gen = torch.Generator(device="cpu").manual_seed(5)
gt = (torch.randn(1 << 16, generator=gen) * 8).to(BF := torch.bfloat16).to(dev)
up = (torch.randn(1 << 16, generator=gen) * 8).to(BF).to(dev)
sw = torch.empty_like(gt)
ok(lib.mirage_glm53_swiglu(ptr(gt), ptr(up), gt.numel(), cfg.swiglu_limit, ptr(sw), None), "swiglu")
official_sw = torch.nn.functional.silu(gt.clamp(max=cfg.swiglu_limit)) * up.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
record(-1, "swiglu (clamped) vs official expr", rel(sw.float(), official_sw.float()), 0.0, "(bit-exact)")

bad = [r for r in results if not r["pass"]]
json.dump(results, open(args.capture.parent / "gate_vs_capture.json", "w"), indent=1)
print(f"{'FAIL' if bad else 'PASS'}: {len(results) - len(bad)}/{len(results)} checks")
sys.exit(1 if bad else 0)
