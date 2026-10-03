"""Run bounded official V4 layers/prefixes and record full-layer boundaries.

Offline TP1 numerical reference only. Unselected routed Experts are never read.
The FP8 pipeline is changed from stage 4 to 1 for deterministic GB10 execution.
Sparse Attention's K tile is reduced from 64 to 16 because its original
141,312-byte shared-memory launch exceeds GB10's 101,376-byte limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(root: Path, output: Path, token_id: int, steps: int = 1,
        layer_id: int = 0, window_prefix2: bool = False,
        hash_prefix3: bool = False, prefix4: bool = False,
        checkpoints: tuple[int, ...] = (), max_seq_len: int | None = None,
        indexer_score_library: Path | None = None) -> None:
    """``checkpoints`` selects the long-position mode (M2 gate): ``steps``
    positions (up to 2^20) with the same input each step, one pass, artifacts
    only at the checkpoint positions, the official ring-order window list, and
    the Attention traces capped to the Mirage harness trace sizes (1152 KV
    rows, 640 indices, 64 compressed rows). ``max_seq_len`` must equal the
    Mirage Package capacity so the official KV cache has the same rows.

    ``indexer_score_library`` (libmirage_deepseek_v4_indexer_score.so) swaps
    the Indexer einsum for the pinned R-idx kernel (contract R-idx; the rest of
    the Indexer stays official). The long-position mode requires it: Mirage
    scores every position with that kernel, and the cuBLAS einsum's bits
    change with the row count."""
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be new under an existing directory")
    long_mode = bool(checkpoints)
    if not 1 <= steps <= (1 << 20 if long_mode else 128):
        raise ValueError("bounded window reference admits one through 128 positions")
    if long_mode and (sorted(set(checkpoints)) != list(checkpoints) or
                      checkpoints[0] < 0 or checkpoints[-1] >= steps or
                      max_seq_len is None or max_seq_len < steps or max_seq_len % 128):
        raise ValueError("long-position checkpoints/max_seq_len differ")
    recording = [True]
    exact_raw = globals()["raw"]

    def raw(value: torch.Tensor) -> bytes:  # noqa: F811 - skipped between checkpoints
        return exact_raw(value) if recording[0] else b""
    source = (root / "inference/kernel.py").read_bytes()
    old = b"T.Pipelined(K_iters, num_stages=4)"
    if source.count(old) != 1:
        raise ValueError("pinned official FP8 kernel patch point differs")
    patched = source.replace(old, b"T.Pipelined(K_iters, num_stages=1)")
    start = patched.index(b"def sparse_attn_kernel(")
    end = patched.index(b"\ndef sparse_attn(", start)
    attention = patched[start:end]
    if attention.count(b"block = 64") != 1:
        raise ValueError("pinned official sparse Attention tile differs")
    patched = (patched[:start] + attention.replace(b"block = 64", b"block = 16") +
               patched[end:])
    with tempfile.TemporaryDirectory(prefix="v4-layer0-kernel-") as staging:
        (Path(staging) / "kernel.py").write_bytes(patched)
        sys.path[:0] = [staging, str(root / "inference")]
        import model as official  # noqa: PLC0415 - pinned offline reference

        pinned = None
        if indexer_score_library is not None:
            from indexer_score_hook import PinnedIndexerScore  # noqa: PLC0415
            pinned = PinnedIndexerScore(str(indexer_score_library))
        if long_mode and pinned is None:
            raise ValueError("long-position mode needs --indexer-score-library (contract R-idx)")
        config = json.loads((root / "inference/config.json").read_bytes())
        index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        args = official.ModelArgs(**config)
        if long_mode:
            if prefix4 or hash_prefix3 or window_prefix2:
                raise ValueError("long-position mode covers one layer")
            # KV cache rows = window + max_seq_len // ratio, as in the Package.
            args.max_seq_len = max_seq_len
        if sum((window_prefix2, hash_prefix3, prefix4)) > 1:
            raise ValueError("only one prefix reference may be selected")
        layer_ids = ((0, 1, 2, 3) if prefix4 else
                     (0, 1, 2) if hash_prefix3 else
                     (0, 1) if window_prefix2 else (layer_id,))
        if (not 0 <= token_id < args.vocab_size or
                any(not 0 <= layer < args.n_layers or
                    args.compress_ratios[layer] not in (0, 4, 128)
                    for layer in layer_ids) or
                ((window_prefix2 or hash_prefix3 or prefix4) and layer_id != 0) or
                (window_prefix2 and any(
                    args.compress_ratios[layer] != 0 for layer in layer_ids))):
            raise ValueError("token or bounded layer is outside the reference")
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device("cuda")
        torch.set_float32_matmul_precision("highest")
        official.world_size = 1
        official.rank = 0
        official.default_dtype = torch.float8_e4m3fn
        official.scale_fmt = "ue8m0"
        official.scale_dtype = torch.float8_e8m0fnu

        def tensor(name: str) -> torch.Tensor:
            with safe_open(root / index[name], framework="pt", device="cpu") as shard:
                return shard.get_tensor(name)

        static_routes = {
            layer: tuple(int(value) for value in tensor(
                f"layers.{layer}.ffn.gate.tid2eid")[token_id].tolist())
            for layer in layer_ids if layer < args.n_hash_layers}
        if any(len(selected) != args.n_activated_experts or
               len(set(selected)) != len(selected)
               for selected in static_routes.values()):
            raise ValueError("official hash routes differ")
        loaded_experts = {
            layer: static_routes.get(layer, tuple(range(args.n_routed_experts)))
            for layer in layer_ids}
        blocks = [official.Block(layer, args).to("cuda") for layer in layer_ids]
        loaded = 0
        for current_layer, block in zip(layer_ids, blocks):
            prefix = f"layers.{current_layer}"
            selected = loaded_experts[current_layer]
            for name, parameter in block.named_parameters():
                if (name.startswith("ffn.experts.") and
                        int(name.split(".")[2]) not in selected):
                    continue
                full_name = prefix + "." + name
                if name == "attn.wo_a.weight":
                    weight = tensor(full_name)
                    scale = tensor(f"{prefix}.attn.wo_a.scale")
                    value = (weight.unflatten(0, (-1, 128))
                             .unflatten(-1, (-1, 128)).float() *
                             scale[:, None, :, None].float())
                    value = value.flatten(2, 3).flatten(0, 1).bfloat16()
                else:
                    value = tensor(full_name)
                    if (parameter.dtype == torch.float4_e2m1fn_x2 and
                            value.dtype == torch.int8):
                        value = value.view(torch.float4_e2m1fn_x2)
                if value.shape != parameter.shape:
                    raise ValueError(
                        f"official window-layer parameter shape differs: {full_name}")
                parameter.data.copy_(value.to("cuda"))
                loaded += 1
        block = blocks[-1]
        selected = loaded_experts[layer_ids[-1]]

        embed = tensor("embed.weight")[token_id].to("cuda")
        expanded = embed.reshape(1, 1, 1, args.dim).repeat(1, 1, args.hc_mult, 1)
        token = torch.tensor([[token_id]], dtype=torch.int64, device="cuda")
        traces = []
        current = {}
        expert_values = {}

        def capture(role: str):
            def hook(_module, _inputs, value):
                if role == "router":
                    current["route_weights_fp32"] = (raw(value[0]), value[0])
                    ids = value[1].to(torch.int32)
                    current["route_ids_i32"] = (raw(ids), ids)
                else:
                    current[role] = (raw(value), value)
            return hook

        def capture_expert(expert_id: int):
            def hook(_module, _inputs, value):
                expert_values[expert_id] = value
                current[f"expert_{expert_id}_bf16"] = (raw(value), value)
            return hook

        original_sparse = official.sparse_attn
        original_hc_pre = block.hc_pre
        original_indexer = (block.attn.indexer.forward
                            if block.attn.indexer is not None else None)
        hc_phase = 0

        def trace_sparse(q, kv, sink, indices, scale):
            for role, value in (("sparse_q_bf16", q), ("sparse_kv_bf16", kv),
                                ("sparse_sink_fp32", sink),
                                ("sparse_indices_i32", indices)):
                current[role] = (raw(value), value)
            result = original_sparse(q, kv, sink, indices, scale)
            current["sparse_output_bf16"] = (raw(result), result)
            return result

        def trace_hc_pre(x, *args):
            nonlocal hc_phase
            result = original_hc_pre(x, *args)
            if hc_phase == 1:
                for role, value in (("ffn_residual_bf16", x),
                                    ("ffn_post_fp32", result[1]),
                                    ("ffn_comb_fp32", result[2])):
                    current[role] = (raw(value), value)
            hc_phase += 1
            return result

        def trace_indexer(self, x, qr, start_pos, offset):
            bsz, seqlen, _ = x.size()
            end_pos = start_pos + seqlen
            frequencies = self.freqs_cis[start_pos:end_pos]
            if self.compressor.kv_cache is None:
                self.compressor.kv_cache = self.kv_cache
                self.compressor.freqs_cis = self.freqs_cis
            q = self.wq_b(qr)
            q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
            official.apply_rotary_emb(q[..., -self.rope_head_dim:], frequencies)
            q = official.rotate_activation(q)
            official.fp4_act_quant(q, official.fp4_block_size, True)
            self.compressor(x, start_pos)
            weights = self.weights_proj(x) * (
                self.softmax_scale * self.n_heads ** -0.5)
            index_rows = self.kv_cache[:bsz, :end_pos // self.compress_ratio]
            logits = (pinned.einsum(q, index_rows) if pinned is not None else
                      torch.einsum("bshd,btd->bsht", q, index_rows))
            products = logits.relu_() * weights.unsqueeze(-1)
            scores = products.sum(dim=2)
            current["index_query_bf16"] = (raw(q), q)
            current["index_weights_bf16"] = (raw(weights), weights)
            current["index_logits_bf16"] = (raw(logits), logits)
            current["index_products_bf16"] = (raw(products), products)
            current["index_scores_bf16"] = (raw(scores), scores)
            topk = scores.topk(min(self.index_topk,
                                   end_pos // self.compress_ratio), dim=-1)[1]
            if start_pos == 0:
                mask = topk >= (torch.arange(1, seqlen + 1).unsqueeze(1) //
                                self.compress_ratio)
                topk = torch.where(mask, -1, topk + offset)
            else:
                topk += offset
            return topk

        official.sparse_attn = trace_sparse
        block.hc_pre = trace_hc_pre
        if block.attn.indexer is not None:
            block.attn.indexer.forward = MethodType(
                trace_indexer, block.attn.indexer)
        hooks = [module.register_forward_hook(capture(role)) for role, module in (
            ("attention_input_bf16", block.attn_norm),
            ("wq_a_bf16", block.attn.wq_a),
            ("q_norm_bf16", block.attn.q_norm),
            ("wq_b_bf16", block.attn.wq_b),
            ("wkv_bf16", block.attn.wkv),
            ("kv_norm_bf16", block.attn.kv_norm),
            ("attention_output_bf16", block.attn),
            ("ffn_input_bf16", block.ffn_norm),
            ("router", block.ffn.gate),
            ("ffn_output_bf16", block.ffn),
            ("shared_bf16", block.ffn.shared_experts),
        )]
        hooks.extend(block.ffn.experts[expert_id].register_forward_hook(
            capture_expert(expert_id)) for expert_id in sorted(selected))
        checkpoint_set = set(checkpoints)
        try:
            with torch.inference_mode():
                for _ in range(1 if long_mode else 3):
                    for item in blocks:
                        item.attn.kv_cache.zero_()
                        if item.attn.compress_ratio:
                            item.attn.compressor.kv_state.zero_()
                            item.attn.compressor.score_state.fill_(float("-inf"))
                            if item.attn.indexer is not None:
                                item.attn.indexer.kv_cache.zero_()
                                item.attn.indexer.compressor.kv_state.zero_()
                                item.attn.indexer.compressor.score_state.fill_(
                                    float("-inf"))
                    sequence = []
                    recorded = []
                    for position in range(steps):
                        recording[0] = not long_mode or position in checkpoint_set
                        hc_phase = 0
                        expert_values = {}
                        current = {"expanded_input_bf16": (raw(expanded), expanded),
                                   "token_i64": (raw(token.reshape(1)),
                                                 token.reshape(1))}
                        final = expanded.clone()
                        for index, item in enumerate(blocks):
                            final = item(final, position, token)
                            if len(blocks) > 1 and index + 1 < len(blocks):
                                current[f"layer{index}_output_bf16"] = (
                                    raw(final), final)
                        if not recording[0]:
                            continue
                        current["layer_output_bf16"] = (raw(final), final)
                        actual_selected = tuple(int(value) for value in
                                                current["route_ids_i32"][1]
                                                .flatten().tolist())
                        if (layer_ids[-1] in static_routes and
                                actual_selected != static_routes[layer_ids[-1]]):
                            raise RuntimeError("official hash Router output differs")
                        if set(expert_values) != set(actual_selected):
                            raise RuntimeError("official routed Expert hook closure differs")
                        routed = torch.zeros_like(
                            next(iter(expert_values.values())), dtype=torch.float32)
                        for expert_id in sorted(actual_selected):
                            routed += expert_values[expert_id].float()
                        composed = (routed +
                                    current["shared_bf16"][1].float()).bfloat16()
                        if raw(composed) != current["ffn_output_bf16"][0]:
                            raise RuntimeError("official routed/shared composition differs")
                        current["routed_fp32"] = (raw(routed), routed)
                        current["ffn_bf16"] = current["ffn_output_bf16"]
                        window = block.attn.kv_cache[:1, :args.window_size]
                        current["window_kv_bf16"] = (raw(window), window)
                        if block.attn.compress_ratio:
                            compressed_rows = max(
                                1, (position + 1) // block.attn.compress_ratio)
                            if long_mode:  # the harness traces 64 rows at most
                                compressed_rows = min(64, compressed_rows)
                            compressed = block.attn.kv_cache[
                                :1, args.window_size:
                                args.window_size + compressed_rows]
                            state_values = [
                                ("compressed_kv_bf16", compressed),
                                ("compressor_kv_state_fp32",
                                 block.attn.compressor.kv_state[:1]),
                                ("compressor_score_state_fp32",
                                 block.attn.compressor.score_state[:1]),
                            ]
                            if block.attn.indexer is not None:
                                state_values.extend([
                                    ("indexer_kv_bf16",
                                     block.attn.indexer.kv_cache[
                                         :1, :compressed_rows]),
                                    ("indexer_compressor_kv_state_fp32",
                                     block.attn.indexer.compressor.kv_state[:1]),
                                    ("indexer_compressor_score_state_fp32",
                                     block.attn.indexer.compressor.score_state[:1]),
                                ])
                            for role, value in state_values:
                                current[role] = (raw(value), value)
                        if long_mode:
                            # Mirage copies at most 1152 KV rows and 640 indices.
                            kv_payload, kv_value = current["sparse_kv_bf16"]
                            current["sparse_kv_bf16"] = (kv_payload[:1152 * 512 * 2], kv_value)
                            index_payload, index_value = current["sparse_indices_i32"]
                            current["sparse_indices_i32"] = (index_payload[:640 * 4],
                                                             index_value)
                        sequence.append(current)
                        recorded.append(position)
                    traces.append(sequence)
        finally:
            official.sparse_attn = original_sparse
            block.hc_pre = original_hc_pre
            if block.attn.indexer is not None:
                block.attn.indexer.forward = original_indexer
            for hook in hooks:
                hook.remove()
        for position in range(0 if long_mode else steps):
            for role in traces[1][position]:
                if (set(traces[1][position]) != set(traces[2][position]) or
                        traces[1][position][role][0] != traces[2][position][role][0]):
                    raise RuntimeError(
                        f"official layer-0 fixed-reference replay differs: p{position} {role}")
        artifacts = traces[-1]
        positions = recorded if long_mode else list(range(steps))
        routes_by_position: list[list[int]] = []
        for position, values in zip(positions, artifacts):
            actual_routes = [int(value) for value in
                             values["route_ids_i32"][1].flatten().tolist()]
            routes_by_position.append(actual_routes)
            if (layer_ids[-1] in static_routes and
                    tuple(actual_routes) !=
                    static_routes[layer_ids[-1]]):
                raise ValueError("official layer-0 hash route output differs")
            indices = values["sparse_indices_i32"][1].flatten().tolist()
            # Official decode order (get_window_topk_idxs): oldest slot first
            # once the ring is full.
            expected_window = ([0] if position == 0 else
                               list(range(position + 1)) +
                               [-1] * (127 - position) if position < 127 else
                               list(range(position % 128 + 1, 128)) +
                               list(range(position % 128 + 1)))
            ratio = block.attn.compress_ratio
            compressed = indices[len(expected_window):]
            compressed_rows = (position + 1) // ratio if ratio else 0
            compressed_count = (min(args.index_topk, compressed_rows) if ratio == 4
                                else compressed_rows)
            if (indices[:len(expected_window)] != expected_window or
                    len(compressed) != compressed_count or
                    len(set(compressed)) != compressed_count or
                    any(not args.window_size <= index <
                        args.window_size + compressed_rows
                        for index in compressed)):
                raise ValueError("official sliding-window Attention index differs")
        router_kind = ("hash" if layer_ids[-1] < args.n_hash_layers else
                       "learned")
        common = {
            "schema_version": 1,
            "kind": ("deepseek-v4-official-prefix4-full-tp1-reference"
                     if prefix4 else
                     "deepseek-v4-official-hash-prefix3-full-tp1-reference"
                     if hash_prefix3 else
                     "deepseek-v4-official-window-prefix2-full-tp1-reference"
                     if window_prefix2 else
                     "deepseek-v4-official-ratio4-layer-full-tp1-reference"
                     if block.attn.compress_ratio == 4 else
                     "deepseek-v4-official-ratio128-layer-full-tp1-reference"
                     if block.attn.compress_ratio == 128 else
                     "deepseek-v4-official-window-layer-full-tp1-reference"),
            "scope": ("official four-Block hash/learned prefix TP1"
                      if prefix4 else
                      "official three-Block hash prefix TP1"
                      if hash_prefix3 else
                      "official two-Block ratio-0 hash prefix TP1"
                      if window_prefix2 else
                      f"official ratio-{block.attn.compress_ratio} "
                      f"{router_kind}-router Block TP1") +
                     ", real embedding and selected checkpoint Experts; not TP2",
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "config_sha256": sha((root / "config.json").read_bytes()),
            "index_sha256": sha((root / "model.safetensors.index.json").read_bytes()),
            "reference_model_sha256": sha((root / "inference/model.py").read_bytes()),
            "reference_kernel_sha256": sha(source),
            "patched_kernel_sha256": sha(patched),
            "kernel_patches": ["fp8 gemm num_stages 4 to 1",
                               "sparse attention K tile 64 to 16 for GB10 shared memory"],
            "script_sha256": sha(Path(__file__).read_bytes()),
            "token_id": token_id, "layer_id": layer_id,
            "layer_ids": list(layer_ids),
            "compress_ratio": block.attn.compress_ratio,
            "route_ids": ({**{str(layer): list(route)
                               for layer, route in static_routes.items()},
                           str(layer_ids[-1]): routes_by_position}
                          if prefix4 else
                          {str(layer): list(static_routes[layer])
                           for layer in layer_ids}
                          if (window_prefix2 or hash_prefix3) else
                          routes_by_position),
            "attention_softmax_scale": block.attn.softmax_scale,
            "loaded_parameters": loaded, "steps": steps,
        }
        if pinned is not None:
            common["kind"] += "-r-idx"
            common["indexer_score"] = pinned.contract
            common["indexer_score_library_sha256"] = sha(
                Path(indexer_score_library).read_bytes())
        if long_mode:
            common["kind"] += "-long-checkpoints"
            common["checkpoints"] = list(checkpoints)
            common["max_seq_len"] = max_seq_len
        output.mkdir()
        if long_mode:
            (output / "checkpoints.json").write_text(json.dumps(
                {"steps": steps, "checkpoints": list(checkpoints),
                 "max_seq_len": max_seq_len}, indent=1) + "\n")
        receipts = []
        for position, values in zip(positions, artifacts):
            destination = output if steps == 1 else output / f"position-{position}"
            if steps != 1:
                destination.mkdir()
            rows = []
            for role, (payload, value) in values.items():
                (destination / f"{role}.bin").write_bytes(payload)
                rows.append({"role": role,
                             "dtype": str(value.dtype).removeprefix("torch."),
                             "shape": list(value.shape), "bytes": len(payload),
                             "sha256": sha(payload)})
            receipt = {**common, "position": position, "artifacts": rows}
            payload = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
            (destination / "receipt.json").write_bytes(payload)
            receipts.append({"position": position, "receipt_sha256": sha(payload),
                             "layer_output_sha256": next(
                                 row["sha256"] for row in rows
                                 if row["role"] == "layer_output_bf16")})
        if steps > 1:
            receipt = {**common,
                       "kind": ("deepseek-v4-official-prefix4-sequence-tp1-reference"
                                if prefix4 else
                                "deepseek-v4-official-hash-prefix3-sequence-tp1-reference"
                                if hash_prefix3 else
                                "deepseek-v4-official-window-prefix2-sequence-tp1-reference"
                                if window_prefix2 else
                                "deepseek-v4-official-ratio4-layer-sequence-tp1-reference"
                                if block.attn.compress_ratio == 4 else
                                "deepseek-v4-official-ratio128-layer-sequence-tp1-reference"
                                if block.attn.compress_ratio == 128 else
                                "deepseek-v4-official-window-layer-sequence-tp1-reference"),
                       "positions": receipts}
            (output / "receipt.json").write_text(
                json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        print(json.dumps({"positions": receipts, "loaded_parameters": loaded,
                          "route_ids": common["route_ids"]},
                         sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--token-id", type=int, default=671)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--checkpoints", default="",
                        help="long-position mode: comma-separated positions to dump")
    parser.add_argument("--max-seq-len", type=int, default=None,
                        help="long-position mode: the Mirage Package capacity")
    parser.add_argument("--window-prefix2", action="store_true")
    parser.add_argument("--hash-prefix3", action="store_true")
    parser.add_argument("--prefix4", action="store_true")
    parser.add_argument("--indexer-score-library", type=Path, default=None,
                        help="contract R-idx: libmirage_deepseek_v4_indexer_score.so")
    args = parser.parse_args()
    run(args.model, args.output, args.token_id, args.steps, args.layer,
        args.window_prefix2, args.hash_prefix3, args.prefix4,
        tuple(int(item) for item in args.checkpoints.split(",") if item),
        args.max_seq_len, args.indexer_score_library)
