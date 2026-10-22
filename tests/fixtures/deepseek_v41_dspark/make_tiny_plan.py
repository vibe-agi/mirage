"""Regenerate tiny_rank3_plan.json: the drafter rank Plan of the reduced drafter geometry
(1 stage, 4 experts, 4 heads, vocab 1024, window 8; the Gate parameters of the router
kernel family), rank 3, 65,536 positions. Pinned by tests/test_deepseek_v41_dspark_activation.py
(Python) and consumed by runtime/experiments/deepseek_v41/serve/tests/dspark_drafter_test.cpp
(C++), so the two sides cannot drift.

    PYTHONPATH=src python3 tests/fixtures/deepseek_v41_dspark/make_tiny_plan.py
"""
from __future__ import annotations

import json
from pathlib import Path

from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters import deepseek_v41_dspark_plan as pl

IDENTITY = {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
            "source_layout_sha256": "a" * 64, "source_manifest_sha256": "b" * 64,
            "config_sha256": "c" * 64}
TOKENIZER = "d" * 64
RANK = 3
MAX_POSITIONS = 65_536


def tiny_config() -> dict:
    return {"text_config": {
        "num_hidden_layers": 2, "num_nextn_predict_layers": 1, "dspark_target_layer_ids": [1],
        "compress_ratios": [0, 0, 0], "n_shared_experts": 1, "dspark_noise_token_id": 1000,
        "hidden_size": 5120, "moe_intermediate_size": 2304, "num_attention_heads": 4,
        "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 128, "o_lora_rank": 64,
        "o_groups": 4, "vocab_size": 1024, "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 3, "dspark_markov_rank": 8, "dspark_block_size": 5,
        "sliding_window": 8, "hc_mult": 4, "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc",
        "norm_topk_prob": True, "routed_scaling_factor": 1.5}}


def tiny_plan() -> dict:
    config = tiny_config()
    geo = d.geometry(config)
    weight_map = {t.name: "s.safetensors" for t in d.tensor_specs(geo) + d.shared_specs(geo)}
    inv = d.inventory(config, weight_map)
    return pl.compile_deepseek_v41_dspark_rank_plan(config, RANK, inv, identity=IDENTITY,
                                                    tokenizer_sha256=TOKENIZER, max_positions=MAX_POSITIONS)


def render(plan: dict) -> bytes:
    return (json.dumps(plan, allow_nan=False, indent=1, sort_keys=True) + "\n").encode()


if __name__ == "__main__":
    target = Path(__file__).with_name("tiny_rank3_plan.json")
    target.write_bytes(render(tiny_plan()))
    print(target, len(target.read_bytes()), "bytes")
