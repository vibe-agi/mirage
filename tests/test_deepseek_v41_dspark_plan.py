"""The drafter rank Plan (mirage.adapters.deepseek_v41_dspark_plan, module M3a).

Real inventory (pinned index fixture, no payloads): the Plan validates, its operands are
M2's stub in pack order (since M12 ending with the drafter's own BF16 head quarter) plus the
shared target embedding view, the routed domains are the
dspark Expert pool's, the buffers/state/outputs are the drafter's, and the node sequence
is the official forward_spec step by step. A reduced geometry compiles too.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters import deepseek_v41_dspark_package as dp
from mirage.adapters import deepseek_v41_dspark_plan as pl
from mirage.adapters.deepseek_v41_plan import deepseek_v41_graph_sha256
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
B, W = 5, 128
GLUE = {"ffn_prepare": "deepseek_v41.ffn_prepare.v1", "ffn_finish": "deepseek_v41.ffn_finish.v1",
        "draft_norm": "deepseek_v41.final_norm.v1",
        "experts": "deepseek_v41.fp4_routed_expert.colsplit4.v1"}


def _config() -> dict:
    return json.loads(CONFIG.read_bytes())


@pytest.fixture(scope="module")
def inventory():
    weight_map = json.loads(gzip.decompress(FIXTURE.read_bytes()))["weight_map"]
    return d.inventory(_config(), weight_map)


@pytest.fixture(scope="module")
def plans(inventory):
    return [pl.compile_deepseek_v41_dspark_rank_plan(
        _config(), rank, inventory, identity=IDENTITY, tokenizer_sha256=TOKENIZER,
        max_positions=1_048_576) for rank in range(4)]


def _nodes(plan):
    return {node["node_id"]: node for node in plan["nodes"]}


def _buffers(plan):
    return {b["buffer_id"]: b for b in plan["buffers"]}


# ---- validity, operands, identity ------------------------------------------------------------

@pytest.mark.parametrize("rank", range(4))
def test_plan_validates_and_lists_the_stub_operands_in_order(inventory, plans, rank):
    plan = plans[rank]
    validation = validate_model_plan(plan)
    assert (validation.node_count, validation.routed_domain_count, validation.buffer_count) == (26, 3, 56)
    stub = dp.plan_stub(inventory, rank, identity=IDENTITY, tokenizer_sha256=TOKENIZER)
    count = len(stub["resident_operands"])
    # M2's pack order is an exact prefix (its last view the drafter's own BF16 head quarter,
    # M12); the shared target embedding follows (the validator closes node operands over
    # this list, so it cannot be left out).
    assert plan["resident_operands"][:count] == stub["resident_operands"]
    head = stub["resident_operands"][-1]
    assert (head["view_id"], head["dtype"], head["shape"], head["element_bytes"]) == (
        f"resident.head.weight.rank{rank}", "bf16", [32320, 5120], 2)
    trailing = plan["resident_operands"][count:]
    assert [view["view_id"] for view in trailing] == stub["shared_target_views"] == [
        f"resident.embed.weight.rank{rank}"]
    # The target TP4 Plan's own descriptor (test_deepseek_v41_tp4_plan): the BF16 embedding quarter.
    assert [(v["dtype"], v["shape"], v["element_bytes"]) for v in trailing] == [("bf16", [32320, 5120], 2)]
    assert validation.resident_operand_bytes == sum(v["bytes"] for v in stub["resident_operands"]) + 32320 * 5120 * 2
    # Identity: M2's graph variant, the target's digest recipe over the drafter contract.
    identity = plan["identity"]
    assert identity["graph_variant"] == stub["identity"]["graph_variant"] == \
        f"deepseek-v41-flash-1017-dspark-draft-tp4-rank{rank}"
    assert set(identity) == set(stub["identity"])
    assert {k: v for k, v in identity.items() if k != "graph_sha256"} == \
        {k: v for k, v in stub["identity"].items() if k != "graph_sha256"}
    assert identity["graph_sha256"] == deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=IDENTITY["config_sha256"],
        provider_contract=pl.deepseek_v41_dspark_provider_contract(rank, inventory.geometry))
    assert plan["schema_version"] == 2 and plan["limits"] == {
        "max_sessions": 1, "max_positions": 1_048_576, "vocab_size": 129_280}


def test_ranks_share_the_graph_except_rank_fields(plans):
    def strip(plan):
        value = json.dumps({k: plan[k] for k in ("buffers", "nodes", "routed_domains", "limits", "outputs")},
                           sort_keys=True)
        for rank in range(4):
            value = value.replace(f".rank{rank}", ".rankR")
        return value
    assert len({strip(plan) for plan in plans}) == 1
    assert len({plan["identity"]["graph_sha256"] for plan in plans}) == 4
    contract = pl.deepseek_v41_dspark_provider_contract(2, d.geometry(_config()))
    assert (contract["layer_ids"], contract["experts"], contract["top_k"], contract["block_size"],
            contract["window"], contract["noise_token_id"]) == ([40, 41, 42], 128, 3, 5, 128, 128_799)
    assert contract["main_proj"]["rows"] == [2560, 1280] and contract["markov_head"]["head_rows"] == [64640, 32320]
    assert contract["expert_column_split"]["w1_w3_rows"] == [1280, 512]
    assert contract["shared_expert"]["w1_w3_rows"] == [1152, 576]


# ---- routed domains = the dspark Expert pool ----------------------------------------------

@pytest.mark.parametrize("rank", range(4))
def test_routed_domains_are_128_experts_top3_at_layers_40_to_42(inventory, plans, rank):
    plan = plans[rank]
    pool = dp.expert_pool(inventory, rank)
    domains = plan["routed_domains"]
    assert [dom["layer_id"] for dom in domains] == pool["layer_ids"] == [40, 41, 42]
    buffers = _buffers(plan)
    for dom in domains:
        layer = dom["layer_id"]
        assert (dom["expert_id_start"], dom["expert_count"], dom["owned_expert_start"],
                dom["owned_expert_count"], dom["top_k"]) == (0, 128, 0, 128, 3)
        # Fixed routed rows (M3c): the Runtime reads B x top-3 route ids whatever E is.
        assert dom["rows"] == B == buffers[dom["route_ids_buffer"]]["shape"][0]
        assert dom["expert_count"] == pool["experts_per_layer"]
        assert dom["expert_kernel_id"] == pool["kernel_id"] == GLUE["experts"]
        assert dom["quantization_id"] == pool["quantization_id"] == "fp4-e2m1-ue8m0-group32-v1"
        assert (dom["router_node_id"], dom["expert_node_id"]) == (f"layer.{layer}.router", f"layer.{layer}.experts")
        assert buffers[dom["route_ids_buffer"]]["shape"] == buffers[dom["route_weights_buffer"]]["shape"] == [B, 3]
    assert sum(dom["expert_count"] for dom in domains) == pool["blocks"] == 384


# ---- buffers: inputs, session state, outputs ------------------------------------------------

def test_buffers_inputs_state_and_outputs(plans):
    plan = plans[0]
    buffers = _buffers(plan)
    by_storage = {}
    for buf in plan["buffers"]:
        by_storage.setdefault(buf["storage"], []).append(buf["buffer_id"])
    assert by_storage["input"] == ["input.anchor_token", "input.main_hidden"]
    assert (buffers["input.anchor_token"]["dtype"], buffers["input.anchor_token"]["shape"]) == ("int64", [1])
    # Capacity = the window: more rows of an append can never be read (prefill seeds
    # the last <= 128 rows; decode/verify commits use E <= 6 of them).
    assert (buffers["input.main_hidden"]["dtype"], buffers["input.main_hidden"]["shape"]) == ("bf16", [W, 15360])
    assert by_storage["session-state"] == ["state.dspark.kv.40", "state.dspark.kv.41", "state.dspark.kv.42",
                                           "state.dspark.slot_position"]
    for layer in (40, 41, 42):
        ring = buffers[f"state.dspark.kv.{layer}"]
        assert (ring["dtype"], ring["shape"], ring["bytes"], ring["initialization"]) == ("bf16", [W, 512], 131_072, "zero")
    slots = buffers["state.dspark.slot_position"]
    assert (slots["dtype"], slots["shape"], slots["initialization"]) == ("int64", [W], "zero")
    assert validate_model_plan(plan).session_state_bytes == 3 * 128 * 512 * 2 + 128 * 8 == 394_240
    assert by_storage["output"] == ["output.dspark.drafts", "output.dspark.confidence"]
    assert (buffers["output.dspark.drafts"]["dtype"], buffers["output.dspark.drafts"]["shape"]) == ("int64", [B])
    assert (buffers["output.dspark.confidence"]["dtype"], buffers["output.dspark.confidence"]["shape"]) == ("fp32", [B])
    assert plan["outputs"] == [{"name": "drafts", "buffer_id": "output.dspark.drafts"},
                               {"name": "confidence", "buffer_id": "output.dspark.confidence"}]
    # Every block activation has B rows; the hc stream keeps the 4 copies.
    assert buffers["activation.embedding"]["shape"] == [B, 4, 5120]
    assert buffers["activation.layer.41.ffn_input"]["shape"] == [B, 5120]
    assert buffers["activation.layer.41.routed"]["dtype"] == "fp32" and buffers["activation.layer.41.shared"]["dtype"] == "bf16"
    assert buffers["activation.logits"]["shape"] == [B, 129_280] and buffers["activation.logits"]["storage"] == "scratch"
    assert buffers["activation.markov.3.embed"]["shape"] == [1, 256]
    # Outputs live through the end; the window scratch dies at the append.
    assert buffers["output.dspark.drafts"]["live_through"] == len(plan["nodes"])
    assert buffers["activation.window.main_x"]["live_through"] == 1
    assert buffers["state.dspark.slot_position"]["live_from"] == 0


# ---- the dataflow is forward_spec step by step ---------------------------------------------

@pytest.mark.parametrize("rank", range(4))
def test_node_sequence_matches_forward_spec(inventory, plans, rank):
    plan = plans[rank]
    nodes = _nodes(plan)
    r = f".rank{rank}"
    assert [n["node_id"] for n in plan["nodes"]] == pl.draft_step_node_sequence(inventory.geometry) == [
        "window.main_proj", "window.append", "embedding",
        *[f"layer.{L}.{name}" for L in (40, 41, 42)
          for name in ("attention", "ffn_prepare", "router", "experts", "ffn_finish")],
        "draft_norm", "lm_head", "markov.0", "markov.1", "markov.2", "markov.3", "markov.4", "finish"]
    # Linear dependency chain, as the target's rank Plans.
    for previous, node in zip(plan["nodes"], plan["nodes"][1:]):
        assert node["dependencies"] == [previous["node_id"]]
    assert plan["nodes"][0]["dependencies"] == []

    # (a) append_main: main_proj rows + gather + main_norm, then the three rings + slot map.
    main_proj = nodes["window.main_proj"]
    assert (main_proj["kernel_id"], main_proj["inputs"], main_proj["outputs"]) == (
        pl.MAIN_PROJ_KERNEL, ["input.main_hidden"], ["activation.window.main_x"])
    assert main_proj["resident_views"] == [f"resident.mtp.0.main_proj.weight{r}", f"resident.mtp.0.main_proj.scale{r}",
                                           "resident.mtp.0.main_norm.weight"]
    append = nodes["window.append"]
    assert (append["kernel_id"], append["inputs"], append["outputs"]) == (
        pl.WINDOW_APPEND_KERNEL, ["activation.window.main_x"], [])
    assert append["mutable_state"] == ["state.dspark.kv.40", "state.dspark.kv.41", "state.dspark.kv.42",
                                       "state.dspark.slot_position"]
    assert append["resident_views"] == [f"resident.mtp.{s}.attn.{role}" for s in range(3)
                                        for role in ("wkv.weight", "wkv.scale", "kv_norm.weight")]
    # (b) forward_embed: [t, noise x 4] from the target's embedding quarter.
    embedding = nodes["embedding"]
    assert (embedding["kernel_id"], embedding["inputs"], embedding["outputs"], embedding["resident_views"]) == (
        pl.EMBEDDING_KERNEL, ["input.anchor_token"], ["activation.embedding", "activation.pre_mix.initial"],
        [f"resident.embed.weight{r}"])
    hidden, pre_mix = "activation.embedding", "activation.pre_mix.initial"
    for stage, layer in enumerate((40, 41, 42)):
        p = f"layer.{layer}"
        attention = nodes[f"{p}.attention"]
        assert attention["kernel_id"] == pl.ATTENTION_KERNEL
        assert attention["inputs"] == [hidden, pre_mix]
        assert attention["outputs"] == [f"activation.{p}.attention", f"activation.{p}.attention_pre"]
        assert attention["mutable_state"] == [f"state.dspark.kv.{layer}", "state.dspark.slot_position"]
        s = f"resident.mtp.{stage}"
        # The target's window-attention operand closure (17 views, same order).
        assert attention["resident_views"] == [
            f"{s}.hc_attn_fn", f"{s}.hc_attn_scale", f"{s}.hc_attn_base", f"{s}.attn_norm.weight",
            f"{s}.attn.wq_a.weight", f"{s}.attn.wq_a.scale", f"{s}.attn.q_norm.weight",
            f"{s}.attn.wq_b.weight{r}", f"{s}.attn.wq_b.scale{r}", f"{s}.attn.wkv.weight", f"{s}.attn.wkv.scale",
            f"{s}.attn.kv_norm.weight", f"{s}.attn.attn_sink{r}", f"{s}.attn.wo_a.weight{r}",
            f"{s}.attn.wo_a.scale{r}", f"{s}.attn.wo_b.weight{r}", f"{s}.attn.wo_b.scale{r}"]
        prepare = nodes[f"{p}.ffn_prepare"]
        assert (prepare["kernel_id"], prepare["inputs"]) == (GLUE["ffn_prepare"], attention["outputs"])
        assert prepare["outputs"] == [f"activation.{p}.{n}" for n in ("ffn_input", "ffn_pre", "ffn_post", "ffn_comb")]
        assert prepare["resident_views"] == [f"{s}.hc_ffn_fn", f"{s}.hc_ffn_scale", f"{s}.hc_ffn_base", f"{s}.ffn_norm.weight"]
        router = nodes[f"{p}.router"]
        assert (router["kernel_id"], router["node_kind"], router["inputs"]) == (
            pl.ROUTER_KERNEL, "router", [f"activation.{p}.ffn_input"])
        assert router["outputs"] == [f"activation.{p}.route_ids", f"activation.{p}.route_weights"]
        assert router["resident_views"] == [f"{s}.ffn.gate.weight", f"{s}.ffn.gate.bias"]
        experts = nodes[f"{p}.experts"]
        assert (experts["kernel_id"], experts["node_kind"]) == (GLUE["experts"], "routed-expert")
        assert experts["inputs"] == [f"activation.{p}.ffn_input", f"activation.{p}.route_ids", f"activation.{p}.route_weights"]
        assert experts["outputs"] == [f"activation.{p}.routed", f"activation.{p}.shared"]
        assert experts["resident_views"] == [f"{s}.ffn.shared_experts.{n}{r}" for n in
                                             ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale")]
        finish = nodes[f"{p}.ffn_finish"]
        assert (finish["kernel_id"], finish["inputs"], finish["outputs"]) == (
            GLUE["ffn_finish"], [f"activation.{p}.attention", f"activation.{p}.routed", f"activation.{p}.shared",
                                 f"activation.{p}.ffn_post", f"activation.{p}.ffn_comb"], [f"activation.{p}.output"])
        hidden, pre_mix = f"activation.{p}.output", f"activation.{p}.ffn_pre"
    # (c) forward_head: hc_pre + mtp.2.norm, the drafter's own BF16 head quarter over the five rows.
    norm = nodes["draft_norm"]
    assert (norm["kernel_id"], norm["inputs"], norm["outputs"], norm["resident_views"]) == (
        GLUE["draft_norm"], [hidden, pre_mix], ["activation.head.input"], ["resident.mtp.2.norm.weight"])
    head = nodes["lm_head"]
    assert (head["kernel_id"], head["inputs"], head["outputs"], head["resident_views"]) == (
        pl.LM_HEAD_KERNEL, ["activation.head.input"], ["activation.logits"], [f"resident.head.weight{r}"])
    assert pl.LM_HEAD_KERNEL == "deepseek_v41.dspark_lm_head.tp4_local_bf16.v1"
    # (d) five sequential Markov steps: tok_0 = t, step i consumes tok_i, emits tok_{i+1}.
    token = "input.anchor_token"
    for i in range(B):
        step = nodes[f"markov.{i}"]
        assert step["kernel_id"] == pl.MARKOV_KERNEL
        assert step["inputs"] == ["activation.logits", token]
        assert step["outputs"] == [f"activation.markov.{i + 1}.token", f"activation.markov.{i}.embed"]
        assert step["resident_views"] == ["resident.mtp.2.markov_head.embed.weight",
                                          f"resident.mtp.2.markov_head.head.weight{r}"]
        token = f"activation.markov.{i + 1}.token"
    # (e) confidence over x before the norm, plus the draft pack.
    finish = nodes["finish"]
    assert finish["kernel_id"] == pl.CONFIDENCE_KERNEL
    assert finish["inputs"] == [hidden, pre_mix, *[f"activation.markov.{i}.embed" for i in range(B)],
                                *[f"activation.markov.{i + 1}.token" for i in range(B)]]
    assert finish["outputs"] == ["output.dspark.drafts", "output.dspark.confidence"]
    assert finish["resident_views"] == ["resident.mtp.2.confidence_head.proj.weight"]


# ---- kernels: workspace and the M3b contracts ----------------------------------------------

@pytest.mark.parametrize("rank", range(4))
def test_kernel_contracts_describe_the_plan_nodes(inventory, plans, rank):
    plan = plans[rank]
    geo = inventory.geometry
    nodes = _nodes(plan)
    operands = {v["view_id"]: v for v in plan["resident_operands"]}
    buffers = _buffers(plan)
    workspace = pl.deepseek_v41_dspark_workspace_bytes(geo)
    assert {n["kernel_id"] for n in plan["nodes"]} == set(workspace)
    for node in plan["nodes"]:
        assert node["workspace_bytes"] == workspace[node["kernel_id"]]
    assert workspace[GLUE["experts"]] == 5 * 91_392                     # colsplit4 bytes per token x rows
    # M12: the BF16 rows twin reads the BF16 input rows directly (no cuBLAS, no collective).
    assert workspace[pl.LM_HEAD_KERNEL] == 0
    # M3b-glue's pinned values (runtime/backends/deepseek_v41_ffn/include/.../dspark_glue_plugin.hpp).
    assert workspace[pl.ROUTER_KERNEL] == 0                              # fused FP32 Gate + top-3, no cuBLAS
    assert workspace[pl.MAIN_PROJ_KERNEL] == 128 * 15360 + 128 * 480 + 4 * 128 * 1280 * 2 == 3_338_240
    assert workspace[pl.MARKOV_KERNEL] == 4_096 + 256
    assert workspace[pl.EMBEDDING_KERNEL] == workspace[pl.CONFIDENCE_KERNEL] == 0
    contracts = pl.kernel_contracts(geo, rank)
    assert set(contracts) == set(pl.NEW_KERNELS)
    assert set(pl.REUSED_KERNEL_NEEDS) == set(workspace) - set(pl.NEW_KERNELS)
    for kernel, contract in contracts.items():
        assert {"inputs", "outputs", "resident_operands", "collectives", "semantics"} <= set(contract)
    # Untemplated contracts name the plan's buffers and operands exactly.
    for node_id, kernel in (("embedding", pl.EMBEDDING_KERNEL), ("window.main_proj", pl.MAIN_PROJ_KERNEL),
                            ("window.append", pl.WINDOW_APPEND_KERNEL), ("lm_head", pl.LM_HEAD_KERNEL),
                            ("finish", pl.CONFIDENCE_KERNEL)):
        contract, node = contracts[kernel], nodes[node_id]
        assert [c[0] for c in contract["inputs"]] == node["inputs"]
        assert [c[0] for c in contract["outputs"]] == node["outputs"]
        assert [c[0] for c in contract["resident_operands"]] == node["resident_views"]
        for name, dtype, shape in contract["inputs"] + contract["outputs"]:
            assert (buffers[name]["dtype"], buffers[name]["shape"]) == (dtype, shape), name
        for name, dtype, shape in contract["resident_operands"]:
            assert (operands[name]["dtype"], operands[name]["shape"]) == (dtype, shape), name
        for name, dtype, shape in contract.get("mutable_state", ()):
            assert name in node["mutable_state"] and (buffers[name]["dtype"], buffers[name]["shape"]) == (dtype, shape)
    # Templated contracts (per stage / step) resolve to the plan's operands.
    for stage in range(3):
        for kernel, node_id in ((pl.ATTENTION_KERNEL, f"layer.{40 + stage}.attention"),
                                (pl.ROUTER_KERNEL, f"layer.{40 + stage}.router")):
            names = [c[0].replace("mtp.s.", f"mtp.{stage}.") for c in contracts[kernel]["resident_operands"]]
            assert names == nodes[node_id]["resident_views"]
            for (_, dtype, shape), name in zip(contracts[kernel]["resident_operands"], names):
                assert (operands[name]["dtype"], operands[name]["shape"]) == (dtype, shape), name
    markov = contracts[pl.MARKOV_KERNEL]
    assert [c[0] for c in markov["resident_operands"]] == nodes["markov.2"]["resident_views"]
    assert operands[f"resident.mtp.2.markov_head.head.weight.rank{rank}"]["shape"] == [32320, 256]
    # The shared quarter operands the reused colsplit4 kernel must read at row offset 0.
    assert operands[f"resident.mtp.1.ffn.shared_experts.w1.weight.rank{rank}"]["shape"] == [576, 5120]
    assert operands[f"resident.mtp.1.ffn.shared_experts.w2.weight.rank{rank}"]["shape"] == [1280, 2304]


# ---- fail closed, reduced geometry ------------------------------------------------------------

def test_fails_closed(inventory):
    kw = dict(identity=IDENTITY, tokenizer_sha256=TOKENIZER, max_positions=1_048_576)
    with pytest.raises(MirageError, match="tp_rank"):
        pl.compile_deepseek_v41_dspark_rank_plan(_config(), 4, inventory, **kw)
    with pytest.raises(MirageError, match="position capacity"):
        pl.compile_deepseek_v41_dspark_rank_plan(_config(), 0, inventory, **dict(kw, max_positions=100))
    other = _config()
    other["text_config"]["routed_scaling_factor"] = 1.0
    with pytest.raises(MirageError, match="routed_scaling_factor"):
        pl.compile_deepseek_v41_dspark_rank_plan(other, 0, inventory, **kw)
    other = _config()
    other["text_config"]["dspark_num_experts_per_tok"] = 2
    with pytest.raises(MirageError, match="geometry differs"):
        pl.compile_deepseek_v41_dspark_rank_plan(other, 0, inventory, **kw)
    short = dict(pl.deepseek_v41_dspark_workspace_bytes(inventory.geometry))
    del short[pl.MARKOV_KERNEL]
    with pytest.raises(MirageError, match="workspace map"):
        pl.compile_deepseek_v41_dspark_rank_plan(_config(), 0, inventory, workspace_bytes=short, **kw)
    with pytest.raises(MirageError, match="identity"):
        pl.compile_deepseek_v41_dspark_rank_plan(_config(), 0, inventory,
                                                 **dict(kw, identity={"model_id": "m"}))


def test_reduced_geometry_compiles():
    """The package test's tiny drafter (1 stage, 4 experts, 4 heads, vocab 1024, window 8)
    with the Gate parameters the router kernel family needs."""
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
    inv = d.inventory(config, weight_map)
    plan = pl.compile_deepseek_v41_dspark_rank_plan(config, 3, inv, identity=IDENTITY,
                                                    tokenizer_sha256=TOKENIZER, max_positions=65_536)
    validation = validate_model_plan(plan)
    assert (validation.node_count, validation.routed_domain_count) == (16, 1)
    assert plan["routed_domains"][0]["layer_id"] == 2 and plan["routed_domains"][0]["expert_count"] == 4
    buffers = _buffers(plan)
    assert buffers["input.main_hidden"]["shape"] == [8, 5120] and buffers["state.dspark.kv.2"]["shape"] == [8, 512]
    assert [n["node_id"] for n in plan["nodes"]] == pl.draft_step_node_sequence(geo)
    stub = dp.plan_stub(inv, 3, identity=IDENTITY, tokenizer_sha256=TOKENIZER)
    assert plan["resident_operands"][:len(stub["resident_operands"])] == stub["resident_operands"]


# ---- M5: the TP4 budget's dspark_drafter_reserve term ------------------------------------

@pytest.mark.parametrize("rank", range(4))
def test_drafter_reserve_derivation_equals_the_tp4_pin(inventory, plans, rank):
    from mirage.adapters.deepseek_v41_tp_profile import RESIDENT_STATES, TP4_DSPARK_RESERVE_BYTES
    reserve = pl.deepseek_v41_dspark_reserve_bytes(plans[rank], inventory, rank, resident_states=RESIDENT_STATES)
    pool = dp.expert_pool(inventory, rank)
    views = dp.resident_views(inventory, rank)
    pack = sum(-(-v.bytes // 4096) * 4096 for v in views)
    assert reserve["expert_arena"] == pool["pack_bytes"] == 3 * 128 * 5_050_368 == 1_939_341_312
    # M12: the M2 pack (260,677,632) + the drafter's own BF16 head quarter (330,956,800, no padding).
    assert pack == 260_677_632 + 32320 * 5120 * 2
    assert reserve["resident_device_image"] == -(-(pack + 2 * 1024**2) // 1024**2) * 1024**2 == 594_542_592
    assert reserve["main_hidden_export"] == 128 * 15360 * 2 == 3_932_160
    assert reserve["expert_page_table"] == 384 * 24
    # The bank holds RESIDENT_STATES x 394,240 B of rings + the shared buffers + 2 x the
    # largest workspace (M12: the attention's 8 MiB; the head needs none) + 16 MiB metadata.
    state = validate_model_plan(plans[rank]).session_state_bytes
    assert state == 394_240
    assert validate_model_plan(plans[rank]).maximum_workspace_bytes == 8 * 1024**2
    assert reserve["runtime_state_bank"] > RESIDENT_STATES * state + 2 * (8 * 1024**2) + 16 * 1024**2
    assert reserve["runtime_state_bank"] == 44_686_450
    assert reserve["scratch_margin"] == pl.DSPARK_SCRATCH_MARGIN_BYTES == 64 * 1024**2
    assert reserve["total"] == sum(v for k, v in reserve.items() if k != "total")
    assert reserve["total"] == TP4_DSPARK_RESERVE_BYTES == 2_649_623_144
    # Two banks is the fallback: the reserve shrinks by one slot's state (+ alignment).
    two = pl.deepseek_v41_dspark_reserve_bytes(plans[rank], inventory, rank, resident_states=2)
    assert 0 < reserve["total"] - two["total"] < state + 2 * 4096
    with pytest.raises(MirageError):
        pl.deepseek_v41_dspark_reserve_bytes(plans[rank], inventory, (rank + 1) % 4, resident_states=3)
    with pytest.raises(MirageError):
        pl.deepseek_v41_dspark_reserve_bytes(plans[rank], inventory, rank, resident_states=0)
