"""Apply the narrow GLM-5 Next no-RoPE fix to SGLang 0.5.20."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


TRITON_DSA_TARGET = Path(
    os.environ.get(
        "RED_SNOW_TRITON_DSA_PATH",
        "/sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsa/"
        "triton_sparse_mla_decode.py",
    )
)
TRITON_DSA_SHA256 = "756ee46c19f12aa3b971a5ceb80e1dac564e89169d731cf61756c6c5db73f67e"
TRITON_PREFILL_TARGET = Path(
    os.environ.get(
        "RED_SNOW_TRITON_PREFILL_PATH",
        "/sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsa/"
        "triton_sparse_mla.py",
    )
)
TRITON_PREFILL_SHA256 = (
    "f909eec30ec0ae30071ee09127195e14f305f0c82168dd51b45db1b639805452"
)
OVERRIDES_TARGET = Path(
    os.environ.get(
        "RED_SNOW_SGLANG_OVERRIDES_PATH",
        "/sgl-workspace/sglang/python/sglang/srt/arg_groups/overrides.py",
    )
)
OVERRIDES_SHA256 = "e33e52f0d33bd3472df33df91d063c2e66c5310c09ff3f7ceed88667474d491f"
KPOOL_TARGET = Path(
    os.environ.get(
        "RED_SNOW_SGLANG_KPOOL_PATH",
        "/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsa/"
        "dsa_backend_kpool.py",
    )
)
KPOOL_SHA256 = "0f97ab85f50646b824348e949cbcc6bb7ec823b589796a2e6efb96639059d8b7"
DSA_BACKEND_TARGET = Path(
    os.environ.get(
        "RED_SNOW_SGLANG_DSA_BACKEND_PATH",
        "/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsa_backend.py",
    )
)
DSA_BACKEND_SHA256 = "312f8477a9ddb9fcb358595b6c986ee825e0a773d9e5d185224f37972bee5d8c"
KDA_RECURRENT_TARGET = Path(
    os.environ.get(
        "RED_SNOW_SGLANG_KDA_RECURRENT_PATH",
        "/sgl-workspace/sglang/python/sglang/kernels/ops/attention/fla/"
        "fused_sigmoid_gating_recurrent.py",
    )
)
KDA_RECURRENT_SHA256 = (
    "0cf7b4dbed432cec721c60b69629a4cb53d1600b865699f461da82618098b505"
)


def _replace_count(source: str, old: str, new: str, expected: int) -> str:
    count = source.count(old)
    if count != expected:
        raise RuntimeError(f"expected {expected} SGLang patch sites, found {count}")
    return source.replace(old, new)


def _replace_twice(source: str, old: str, new: str) -> str:
    return _replace_count(source, old, new, 2)


def _patch_triton_no_rope() -> None:
    source = TRITON_DSA_TARGET.read_text()
    patched_marker = "    if D_TAIL > 0:\n        dt = tl.arange(0, D_TAIL)\n"
    if source.count(patched_marker) == 2:
        return

    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != TRITON_DSA_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected SGLang source {TRITON_DSA_TARGET}: {digest}"
        )

    source = _replace_twice(
        source,
        "    dt = tl.arange(0, D_TAIL)\n",
        patched_marker,
    )
    source = _replace_twice(
        source,
        """    q_tail = tl.load(
        q_rope_ptr + t * STRIDE_QR_T + h_offs[:, None] * STRIDE_QR_H + dt[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(input_type)
""",
        """    if D_TAIL > 0:
        q_tail = tl.load(
            q_rope_ptr
            + t * STRIDE_QR_T
            + h_offs[:, None] * STRIDE_QR_H
            + dt[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(input_type)
""",
    )
    source = _replace_twice(
        source,
        """        kv_tail = tl.load(
            kv_base + (D_V + dt)[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(input_type)
""",
        """        if D_TAIL > 0:
            kv_tail = tl.load(
                kv_base + (D_V + dt)[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(input_type)
""",
    )
    source = _replace_twice(
        source,
        "        scores += tl.dot(q_tail, tl.trans(kv_tail))\n",
        "        if D_TAIL > 0:\n"
        "            scores += tl.dot(q_tail, tl.trans(kv_tail))\n",
    )
    TRITON_DSA_TARGET.write_text(source)


def _patch_triton_prefill_no_rope() -> None:
    source = TRITON_PREFILL_TARGET.read_text()
    patched_marker = "    if D_TAIL > 0:\n        dt = tl.arange(0, D_TAIL)\n"
    if source.count(patched_marker) == 3:
        return

    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != TRITON_PREFILL_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected SGLang source {TRITON_PREFILL_TARGET}: {digest}"
        )

    source = _replace_count(
        source,
        "    dt = tl.arange(0, D_TAIL)\n",
        patched_marker,
        3,
    )
    source = _replace_count(
        source,
        """    q_tail = tl.load(
        q_rope_ptr + s_i * STRIDE_QR_T + h[:, None] * STRIDE_QR_H + dt[None, :]
    ).to(input_type)
""",
        """    if D_TAIL > 0:
        q_tail = tl.load(
            q_rope_ptr + s_i * STRIDE_QR_T + h[:, None] * STRIDE_QR_H + dt[None, :]
        ).to(input_type)
""",
        1,
    )
    source = _replace_twice(
        source,
        """    q_tail = tl.load(
        q_rope_ptr + t * STRIDE_QR_T + h_offs[:, None] * STRIDE_QR_H + dt[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(input_type)
""",
        """    if D_TAIL > 0:
        q_tail = tl.load(
            q_rope_ptr
            + t * STRIDE_QR_T
            + h_offs[:, None] * STRIDE_QR_H
            + dt[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(input_type)
""",
    )
    source = _replace_count(
        source,
        """        kv_tail = tl.load(
            kbase + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
        ).to(input_type)
""",
        """        if D_TAIL > 0:
            kv_tail = tl.load(
                kbase + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
            ).to(input_type)
""",
        1,
    )
    source = _replace_twice(
        source,
        """        kv_tail = tl.load(
            kv_base + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
        ).to(input_type)
""",
        """        if D_TAIL > 0:
            kv_tail = tl.load(
                kv_base + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
            ).to(input_type)
""",
    )
    source = _replace_count(
        source,
        "        qk += tl.dot(q_tail, tl.trans(kv_tail))\n",
        "        if D_TAIL > 0:\n"
        "            qk += tl.dot(q_tail, tl.trans(kv_tail))\n",
        1,
    )
    source = _replace_twice(
        source,
        "        scores += tl.dot(q_tail, tl.trans(kv_tail))\n",
        "        if D_TAIL > 0:\n"
        "            scores += tl.dot(q_tail, tl.trans(kv_tail))\n",
    )
    TRITON_PREFILL_TARGET.write_text(source)


def _allow_validated_cuda_triton_dsa() -> None:
    source = OVERRIDES_TARGET.read_text()
    original = '    rocm_only = {"triton"} & chosen\n'
    replacement = "    rocm_only = set() & chosen  # RED-SNOW: validated on SM121\n"
    if replacement in source:
        return

    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != OVERRIDES_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected SGLang source {OVERRIDES_TARGET}: {digest}"
        )
    if source.count(original) != 1:
        raise RuntimeError("expected one SGLang CUDA Triton constraint")
    OVERRIDES_TARGET.write_text(source.replace(original, replacement))


def _allow_validated_triton_kpool_tail() -> None:
    source = KPOOL_TARGET.read_text()
    original = '            or dsa_impl in ("fa3", "tilelang", "trtllm")\n'
    replacement = (
        '            or dsa_impl in ("fa3", "tilelang", "triton", "trtllm")\n'
    )
    if replacement in source:
        return

    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != KPOOL_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected SGLang source {KPOOL_TARGET}: {digest}"
        )
    if source.count(original) != 1:
        raise RuntimeError("expected one SGLang KPool backend constraint")
    KPOOL_TARGET.write_text(source.replace(original, replacement))


def _preserve_token_first_triton_dsa_outputs() -> None:
    source = DSA_BACKEND_TARGET.read_text()
    prefill_original = """            return triton_sparse_mla_fwd(
                q_nope=q_nope,
                q_rope=q_rope,
                kv=kv_cache,
                indices=page_table_1.unsqueeze(1),
                sm_scale=layer.scaling,
                d_v=layer.v_head_dim,
            )
"""
    prefill_replacement = prefill_original[:-1] + ".squeeze(0)\n"
    decode_original = """        return triton_sparse_mla_decode_splitk(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv_cache,
            indices=page_table_1.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=v_head_dim,
        )
"""
    decode_replacement = decode_original[:-1] + ".squeeze(0)\n"
    if prefill_replacement in source and decode_replacement in source:
        return

    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != DSA_BACKEND_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected SGLang source {DSA_BACKEND_TARGET}: {digest}"
        )
    source = _replace_count(
        source, prefill_original, prefill_replacement, 1
    )
    source = _replace_count(source, decode_original, decode_replacement, 1)
    DSA_BACKEND_TARGET.write_text(source)


def _zero_kda_graph_padding() -> None:
    source = KDA_RECURRENT_TARGET.read_text()
    marker = "Graph padding has no tokens in cu_seqlens"
    if marker in source:
        return

    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != KDA_RECURRENT_SHA256:
        raise RuntimeError(
            f"refusing to patch unexpected SGLang source {KDA_RECURRENT_TARGET}: {digest}"
        )
    original = """    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
"""
    replacement = """    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    if IS_VARLEN:
        num_seqs = tl.num_programs(1) if SPLIT_N_HV_GRID else tl.num_programs(2) // HV
        if i_n == num_seqs - 1:
            # Graph padding has no tokens in cu_seqlens, so the recurrent loop
            # never writes its output. Clear the unused tail in the last
            # sequence's programs, without touching real tokens or state slots.
            for pad_token in range(eos, all):
                p_pad = o + ((i_k * all + pad_token) * HV + i_hv) * V + o_v
                tl.store(p_pad, 0.0, mask=mask_v)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
"""
    KDA_RECURRENT_TARGET.write_text(
        _replace_count(source, original, replacement, 1)
    )


def install() -> None:
    _patch_triton_no_rope()
    _patch_triton_prefill_no_rope()
    _allow_validated_cuda_triton_dsa()
    _allow_validated_triton_kpool_tail()
    _preserve_token_first_triton_dsa_outputs()
    _zero_kda_graph_padding()
