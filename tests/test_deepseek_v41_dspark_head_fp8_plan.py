"""D4 (H8): a drafter inventory with head_numerics "fp8" (the FP8 head quarter).

The package keeps every M12 view, the BF16 head quarter included (the target's decode and span
heads read it: D2 shared head), and appends the head quarter's E4M3 values and UE8M0 32 x 32
scales (cut from the same BF16 rows by deepseek_v41_dspark_head_fp8). The rank bytes grow by
that copy, the drafter's draft-step reads shrink, the Plan's lm_head node runs
deepseek_v41.dspark_lm_head.tp4_local_fp8.v1 on the two FP8 views (its kernel contract names
them exactly) and the drafter reserve grows by the copy. The BF16 default is unchanged
(test_deepseek_v41_dspark_plan.py).
"""
from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters import deepseek_v41_dspark_package as dp
from mirage.adapters import deepseek_v41_dspark_plan as pl
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json"
FIXTURE = ROOT / "tests/fixtures/deepseek_v41_dspark/weight_map_mtp.json.gz"
IDENTITY = {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
            "source_layout_sha256": "a" * 64, "source_manifest_sha256": "b" * 64,
            "config_sha256": "c" * 64}
TOKENIZER = "d" * 64
PART, HIDDEN = 32320, 5120
FP8_HEAD = PART * HIDDEN + PART // 32 * (HIDDEN // 32)


def _config() -> dict:
    return json.loads(CONFIG.read_bytes())


@pytest.fixture(scope="module")
def inventories():
    weight_map = json.loads(gzip.decompress(FIXTURE.read_bytes()))["weight_map"]
    bf16 = d.inventory(_config(), weight_map)
    return bf16, dataclasses.replace(bf16, head_numerics="fp8")


def _compile(inv, rank):
    return pl.compile_deepseek_v41_dspark_rank_plan(_config(), rank, inv, identity=IDENTITY,
                                                    tokenizer_sha256=TOKENIZER, max_positions=1_048_576)


@pytest.mark.parametrize("rank", range(4))
def test_views_bytes_and_cost(inventories, rank):
    bf16, fp8 = inventories
    a, b = dp.resident_views(bf16, rank), dp.resident_views(fp8, rank)
    assert a == b[:-2]                       # every M12 view, the BF16 head quarter included
    values, scales = b[-2:]
    assert (values.view_id, values.dtype, values.shape, values.transform) == (
        f"resident.head.fp8.rank{rank}", "fp8_e4m3", (PART, HIDDEN), f"tp4-rank{rank}-rows-fp8-e4m3-32x32")
    assert (scales.view_id, scales.dtype, scales.shape, scales.transform) == (
        f"resident.head.scale.rank{rank}", "uint8", (PART // 32, HIDDEN // 32), f"tp4-rank{rank}-rows-ue8m0-32x32")
    assert values.name == scales.name == "head.weight"
    assert values.bytes + scales.bytes == FP8_HEAD == d.head_quarter_bytes(fp8.geometry, 4, "fp8")
    rb, rf = d.rank_bytes(bf16)[rank], d.rank_bytes(fp8)[rank]
    assert rb["by_component"]["target_head"] == PART * HIDDEN * 2
    assert rf["by_component"]["target_head"] == PART * HIDDEN * 2 + FP8_HEAD
    assert rf["bytes"] - rb["bytes"] == FP8_HEAD
    cb, cf = d.draft_step_cost(bf16, 4, rank), d.draft_step_cost(fp8, 4, rank)
    assert cb["bytes_read"]["target_head"] - cf["bytes_read"]["target_head"] == PART * HIDDEN * 2 - FP8_HEAD


@pytest.mark.parametrize("rank", range(4))
def test_plan_runs_the_fp8_head_on_its_two_views(inventories, rank):
    bf16, fp8 = inventories
    plan, base = _compile(fp8, rank), _compile(bf16, rank)
    validation = validate_model_plan(plan)
    assert validation.node_count == validate_model_plan(base).node_count
    head = {n["node_id"]: n for n in plan["nodes"]}["lm_head"]
    assert head["kernel_id"] == pl.LM_HEAD_FP8_KERNEL == "deepseek_v41.dspark_lm_head.tp4_local_fp8.v1"
    # The BF16 quarter the target's shared head exports rides first (held, not read by the kernel).
    assert head["resident_views"] == [f"resident.head.weight.rank{rank}", f"resident.head.fp8.rank{rank}",
                                      f"resident.head.scale.rank{rank}"]
    base_head = {n["node_id"]: n for n in base["nodes"]}["lm_head"]
    assert base_head["resident_views"][0] == head["resident_views"][0]   # the same BF16 view id
    assert head["workspace_bytes"] == 0
    stub = dp.plan_stub(fp8, rank, identity=IDENTITY, tokenizer_sha256=TOKENIZER)
    assert plan["resident_operands"][:len(stub["resident_operands"])] == stub["resident_operands"]
    # Everything but the head node, the head operands and the identity is the BF16 Plan.
    strip = lambda p: [n for n in p["nodes"] if n["node_id"] != "lm_head"]  # noqa: E731
    assert strip(plan) == strip(base) and plan["buffers"] == base["buffers"]
    assert plan["identity"]["graph_sha256"] != base["identity"]["graph_sha256"]
    contracts = pl.kernel_contracts(fp8.geometry, rank, "fp8")
    assert set(contracts) == set(pl.new_kernels("fp8")) and pl.LM_HEAD_KERNEL not in contracts
    operands = {v["view_id"]: v for v in plan["resident_operands"]}
    contract = contracts[pl.LM_HEAD_FP8_KERNEL]
    assert [c[0] for c in contract["resident_operands"]] == head["resident_views"]
    for name, dtype, shape in contract["resident_operands"]:
        assert (operands[name]["dtype"], operands[name]["shape"]) == (dtype, shape)
    assert set(pl.deepseek_v41_dspark_workspace_bytes(fp8.geometry, "fp8")) == {n["kernel_id"] for n in plan["nodes"]}


@pytest.mark.parametrize("rank", range(4))
def test_reserve_grows_by_the_fp8_copy(inventories, rank):
    from mirage.adapters.deepseek_v41_tp_profile import RESIDENT_STATES, TP4_DSPARK_RESERVE_BYTES
    bf16, fp8 = inventories
    a = pl.deepseek_v41_dspark_reserve_bytes(_compile(bf16, rank), bf16, rank, resident_states=RESIDENT_STATES)
    b = pl.deepseek_v41_dspark_reserve_bytes(_compile(fp8, rank), fp8, rank, resident_states=RESIDENT_STATES)
    grown = b["resident_device_image"] - a["resident_device_image"]
    assert abs(grown - FP8_HEAD) < 2 * 1024**2
    assert b["total"] - a["total"] == grown and a["total"] == TP4_DSPARK_RESERVE_BYTES
    with pytest.raises(MirageError):                             # a BF16 Plan against the FP8 package
        pl.deepseek_v41_dspark_reserve_bytes(_compile(bf16, rank), fp8, rank, resident_states=RESIDENT_STATES)


def test_cut_quantizes_the_rank_rows():
    np = pytest.importorskip("numpy")
    from mirage.adapters import deepseek_v41_dspark_head_fp8 as h
    config = {"text_config": {
        "num_hidden_layers": 2, "num_nextn_predict_layers": 1, "dspark_target_layer_ids": [1],
        "compress_ratios": [0, 0, 0], "n_shared_experts": 1, "dspark_noise_token_id": 1000,
        "hidden_size": 5120, "moe_intermediate_size": 2304, "num_attention_heads": 4,
        "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 128, "o_lora_rank": 64,
        "o_groups": 4, "vocab_size": 1024, "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 3, "dspark_markov_rank": 8, "dspark_block_size": 5,
        "sliding_window": 8, "hc_mult": 4, "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc",
        "norm_topk_prob": True, "routed_scaling_factor": 1.5}}
    geo = d.geometry(config)
    weight_map = {t.name: "s.safetensors" for t in d.tensor_specs(geo) + d.shared_specs(geo)}
    inv = dataclasses.replace(d.inventory(config, weight_map), head_numerics="fp8")
    rng = np.random.default_rng(7)
    bits = (rng.standard_normal((1024, 5120)).astype(np.float32) * 0.02).view(np.uint32) >> 16
    payload = bits.astype("<u2").tobytes()
    for rank in range(4):
        values, scales = dp.resident_views(inv, rank)[-2:]
        want = h.quantize_head_rows(payload[rank * 256 * 5120 * 2:(rank + 1) * 256 * 5120 * 2], 256, 5120)
        assert dp.cut_resident_view(values, payload, rank) == want[0]
        assert dp.cut_resident_view(scales, payload, rank) == want[1]
    plan = pl.compile_deepseek_v41_dspark_rank_plan(config, 3, inv, identity=IDENTITY,
                                                    tokenizer_sha256=TOKENIZER, max_positions=65_536)
    assert validate_model_plan(plan).node_count == 16


def test_unknown_head_numerics_fail_closed(inventories):
    bf16, _ = inventories
    with pytest.raises(MirageError):
        _compile(dataclasses.replace(bf16, head_numerics="fp4"), 0)
    with pytest.raises(MirageError):
        d.head_quarter_bytes(bf16.geometry, 4, "nvfp4")
    with pytest.raises(MirageError):
        pl.lm_head_kernel("int8")
