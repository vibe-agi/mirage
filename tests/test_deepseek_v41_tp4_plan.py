"""World-4 (TP4) rank Plans: official world_size=4 shards, kernel ids, ownership.

The expected rank shard is derived here independently of the Plan compiler,
from the official ``inference/convert.py`` ``mapping`` (name key -> split dim)
applied at ``mp=4`` to the 1017 tensor inventory (whose names equal the official
``model.safetensors.index.json``), plus Mirage's declared substitutions:

* S5 ``index32``: the Indexer ``wq_b`` (+ scale) and ``weights_proj`` of the 8
  index sources stay whole on every rank (decode reads heads [8 r, +8));
* the shared expert stays whole on every rank, as officially (prefill uses
  it replicated); decode computes rows W1/W3 [576 r, +576), W2 [1280 r, +1280)
  in place inside the routed-expert node it is folded into (module M4);
* the ratio-2 compressor ``wkv``/``wgate`` are widened to FP32 (as at TP2);
* every view keeps the checkpoint dtype (FP8 ``wo_a``, BF16 head).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from frozen_metadata import read_frozen
from test_deepseek_v41_fp4 import official_inspection

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters import deepseek_v41_plan as plan_module
from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_plan import (
    compile_deepseek_v41_rank_plan,
    configured_deepseek_v41_tp_world,
    deepseek_v41_graph_sha256,
    deepseek_v41_provider_contract,
    deepseek_v41_rank_graph_variant,
    deepseek_v41_workspace_bytes,
)
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan

EVIDENCE = "deepseek-v41-flash-admission-20260919"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
# sha256 of "\n".join(sorted(weight_map)) of the official 1017
# model.safetensors.index.json (96,085 names).
OFFICIAL_INDEX_NAMES_SHA256 = "7c4b9fcea70b91388266aedd9dde46a9b32e77e798c6c08588275a188136fd27"
SCRATCH_INDEX = Path("/tmp/claude-1000/-workspace-github-vibe-agi-mirage/"
                     "1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/official1017/"
                     "model.safetensors.index.json")
CONVERT_MAPPING = {"embed": 0, "wq_b": 0, "wo_a": 0, "wo_b": 1, "head": 0,
                   "attn_sink": 0, "weights_proj": 0}
WIDTH = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1}
DTYPE = {"BF16": "bf16", "F32": "fp32", "F8_E4M3": "fp8_e4m3", "F8_E8M0": "uint8"}
TP4_KERNELS = {
    "window": "deepseek_v41.attention.window.tp4_local_h16x1.v2",
    "full": "deepseek_v41.attention.full.tp4_local_h16x1_index32.v2",
    "reindex": "deepseek_v41.attention.reindex.tp4_local_h16x1_index32.v2",
    "reuse": "deepseek_v41.attention.reuse.tp4_local_h16x1.v2",
    "embedding": "deepseek_v41.embedding.tp4_local.v1",
    "engram": "deepseek_v41.engram_streamed.tp4_local.v1",
    "lm_head": "deepseek_v41.lm_head.tp4_local.v2",
    "experts": "deepseek_v41.fp4_routed_expert.colsplit4.v1",
}
UP_ROWS = ((0, 640), (640, 640), (1280, 512), (1792, 512))


@pytest.fixture(scope="module")
def native():
    inspection = official_inspection(json.loads(read_frozen(f"{EVIDENCE}/inspection.json")))
    sizes: dict[str, int] = {}
    for tensor in inspection.tensor_records:
        sizes[tensor.shard] = max(sizes.get(tensor.shard, 0), tensor.offset + tensor.storage_bytes)
    inspection = replace(inspection, model_id=MODEL, revision=REVISION,
                         shard_file_bytes=sizes, warnings=())
    profile = Path(__file__).resolve().parents[1] / (
        "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json")
    return inspection, inspect_deepseek_v41(json.loads(profile.read_bytes()), inspection)


@pytest.fixture(scope="module")
def plans(native):
    _, contract = native
    return [compile_deepseek_v41_rank_plan(
        contract, tp_rank=rank, model_id=MODEL, revision=REVISION, tokenizer_sha256="c" * 64,
        max_positions=1_048_576, attention_profile="flash_1017_v1", tp_world=4)
        for rank in range(4)]


def _convert_key(name: str) -> str:
    # inference/convert.py: names "without .weight" use their last component.
    if any(x in name for x in ("hc", "attn_sink", "tie2eid", "tid2eid", "ape", "image_")):
        return name.split(".")[-1]
    return name.split(".")[-2]


def official_tp4_shard(inspection, compress_ratios, rank, world=4):
    """{view_id: (dtype, shape)} of rank ``rank`` (independent derivation)."""
    expected = {}
    for tensor in inspection.tensor_records:
        name = tensor.name
        if (name.startswith(("mtp.", "vision.", "aligner.", "image_")) or ".ffn.experts." in name
                or ".engram.embed." in name or name.endswith("ffn.gate.bias_vl")):
            continue  # experts (Expert pools), Engram tables, vision/DSpark scopes
        dtype, shape = DTYPE[tensor.dtype], tuple(tensor.shape)
        dim = CONVERT_MAPPING.get(_convert_key(name))
        if ".attn.indexer." in name:
            dim = None  # S5 index32: whole on every rank
        if ".attn.compressor.w" in name and compress_ratios[int(name.split(".")[1])] > 1:
            dtype = "fp32"
        if name == "head.weight" and world == 4:
            dtype = "fp32"  # the official ParallelHead's FP32 parameter
        if dim is None:
            expected[f"resident.{name}"] = (dtype, shape)
            continue
        assert shape[dim] % world == 0, name
        local = list(shape)
        local[dim] //= world
        expected[f"resident.{name}.rank{rank}"] = (dtype, tuple(local))
    return expected


def test_tp_world_configuration_admits_two_and_four(monkeypatch):
    for name in ("DEEPSEEK_V41_TP_WORLD", "MIRAGE_V41_TP_WORLD"):
        monkeypatch.delenv(name, raising=False)
    assert configured_deepseek_v41_tp_world() == 2
    for value in ("2", "4"):
        monkeypatch.setenv("MIRAGE_V41_TP_WORLD", value)
        assert configured_deepseek_v41_tp_world() == int(value)
        monkeypatch.delenv("MIRAGE_V41_TP_WORLD")
        monkeypatch.setenv("DEEPSEEK_V41_TP_WORLD", value)
        assert configured_deepseek_v41_tp_world() == int(value)
        monkeypatch.delenv("DEEPSEEK_V41_TP_WORLD")
    for value in ("6", "8", "3", "0", "x", "-4"):
        monkeypatch.setenv("DEEPSEEK_V41_TP_WORLD", value)
        with pytest.raises(MirageError):
            configured_deepseek_v41_tp_world()
    monkeypatch.setenv("DEEPSEEK_V41_TP_WORLD", "4")
    monkeypatch.setenv("MIRAGE_V41_TP_WORLD", "2")
    assert configured_deepseek_v41_tp_world() == 4  # the Plan variable wins
    assert plan_module.DEEPSEEK_V41_TP_WORLD == 2  # import-time default unchanged


def test_inventory_names_equal_the_official_1017_index(native):
    inspection, _ = native
    names = sorted(t.name for t in inspection.tensor_records)
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == OFFICIAL_INDEX_NAMES_SHA256
    if not SCRATCH_INDEX.exists():
        pytest.skip("official 1017 index copy not present; pinned name digest checked")
    official = json.loads(SCRATCH_INDEX.read_bytes())["weight_map"]
    assert sorted(official) == names


@pytest.mark.parametrize("rank", range(4))
def test_tp4_views_are_the_official_world4_shards(native, plans, rank):
    inspection, contract = native
    plan = plans[rank]
    validation = validate_model_plan(plan)
    # 207 target nodes + the M6 main_hidden export node.
    assert (validation.node_count, validation.routed_domain_count) == (208, 40)
    observed = {v["view_id"]: (v["dtype"], tuple(v["shape"])) for v in plan["resident_operands"]
                if v["view_id"] not in {"resident.engram.token_map", "resident.engram.primes",
                                        "resident.engram.offsets", "resident.engram.multipliers",
                                        "resident.rope.compressed"}}
    assert observed == official_tp4_shard(inspection, contract.compress_ratios, rank)
    views = {v["view_id"]: v for v in plan["resident_operands"]}
    for view in views.values():
        assert view["bytes"] == math.prod(view["shape"]) * view["element_bytes"]
    a = "resident.layers.20.attn"
    shared = "resident.layers.20.ffn.shared_experts"
    assert {name: views[name]["shape"] for name in (
        f"resident.embed.weight.rank{rank}", f"resident.head.weight.rank{rank}",
        f"{a}.wq_b.weight.rank{rank}", f"{a}.wq_b.scale.rank{rank}",
        f"{a}.wo_a.weight.rank{rank}", f"{a}.wo_a.scale.rank{rank}",
        f"{a}.wo_b.weight.rank{rank}", f"{a}.wo_b.scale.rank{rank}",
        f"{a}.attn_sink.rank{rank}",
        f"{shared}.w1.weight", f"{shared}.w1.scale", f"{shared}.w3.weight",
        f"{shared}.w3.scale", f"{shared}.w2.weight", f"{shared}.w2.scale",
        f"{a}.indexer.wq_b.weight", f"{a}.indexer.wq_b.scale",
        f"{a}.indexer.weights_proj.weight")} == {
        f"resident.embed.weight.rank{rank}": [32320, 5120],
        f"resident.head.weight.rank{rank}": [32320, 5120],
        f"{a}.wq_b.weight.rank{rank}": [8192, 1280], f"{a}.wq_b.scale.rank{rank}": [256, 40],
        f"{a}.wo_a.weight.rank{rank}": [2048, 4096], f"{a}.wo_a.scale.rank{rank}": [64, 128],
        f"{a}.wo_b.weight.rank{rank}": [5120, 2048], f"{a}.wo_b.scale.rank{rank}": [160, 64],
        f"{a}.attn_sink.rank{rank}": [16],
        f"{shared}.w1.weight": [2304, 5120], f"{shared}.w1.scale": [72, 160],
        f"{shared}.w3.weight": [2304, 5120], f"{shared}.w3.scale": [72, 160],
        f"{shared}.w2.weight": [5120, 2304], f"{shared}.w2.scale": [160, 72],
        f"{a}.indexer.wq_b.weight": [4096, 1280], f"{a}.indexer.wq_b.scale": [128, 40],
        f"{a}.indexer.weights_proj.weight": [32, 5120]}
    assert (views[f"resident.embed.weight.rank{rank}"]["dtype"],
            views[f"resident.head.weight.rank{rank}"]["dtype"],
            views[f"{a}.wo_a.weight.rank{rank}"]["dtype"],
            views[f"{a}.wo_a.scale.rank{rank}"]["dtype"]) == ("bf16", "fp32", "fp8_e4m3", "uint8")


@pytest.mark.parametrize("rank", range(4))
def test_tp4_kernels_ownership_identity_and_workspace(native, plans, rank):
    _, contract = native
    plan = plans[rank]
    nodes = {node["node_id"]: node for node in plan["nodes"]}
    kinds = {0: "window", 1: "window", 2: "full", 3: "reuse", 8: "full", 20: "full",
             21: "reuse", 24: "reindex", 39: "reuse"}
    for layer, kind in kinds.items():
        assert nodes[f"layer.{layer}.attention"]["kernel_id"] == TP4_KERNELS[kind]
        assert f"layer.{layer}.shared" not in nodes
        experts = nodes[f"layer.{layer}.experts"]
        assert experts["resident_views"] == [
            f"resident.layers.{layer}.ffn.shared_experts.{name}" for name in (
                "w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale")]
        assert experts["outputs"] == [f"activation.layer.{layer}.routed",
                                      f"activation.layer.{layer}.shared"]
        assert nodes[f"layer.{layer}.ffn_finish"]["dependencies"] == [f"layer.{layer}.experts"]
        assert nodes[f"layer.{layer}.experts"]["kernel_id"] == TP4_KERNELS["experts"]
    assert nodes["embedding"]["kernel_id"] == TP4_KERNELS["embedding"]
    assert nodes["layer.1.engram"]["kernel_id"] == TP4_KERNELS["engram"]
    assert nodes["lm_head"]["kernel_id"] == TP4_KERNELS["lm_head"]
    assert not any("tp2" in node["kernel_id"] or "h16x2" in node["kernel_id"]
                   for node in plan["nodes"])
    for domain in plan["routed_domains"]:
        assert (domain["expert_id_start"], domain["expert_count"], domain["owned_expert_start"],
                domain["owned_expert_count"], domain["expert_kernel_id"],
                domain["quantization_id"]) == (0, 384, 0, 384, colsplit.TP4_EXPERTS.kernel_id,
                                               "fp4-e2m1-ue8m0-group32-v1")
    workspace = deepseek_v41_workspace_bytes(tp_world=4)
    for node in plan["nodes"]:
        assert node["workspace_bytes"] == workspace[node["kernel_id"]]
    assert workspace[TP4_KERNELS["experts"]] == 91_392  # M4: routed + folded shared, per token
    assert not any("shared_expert" in kernel for kernel in workspace)
    assert all(workspace[TP4_KERNELS[k]] == 8 * 1024**2
               for k in ("window", "full", "reindex", "reuse"))
    identity = plan["identity"]
    assert identity["graph_variant"] == f"deepseek-v41-flash-1017-text-decode-tp4-rank{rank}"
    assert identity["graph_variant"] == deepseek_v41_rank_graph_variant(
        rank, attention_profile="flash_1017_v1", tp_world=4)
    provider = deepseek_v41_provider_contract(rank, attention_profile="flash_1017_v1", tp_world=4)
    assert identity["graph_sha256"] == deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=contract.config_canonical_sha256, provider_contract=provider)
    begin, count = UP_ROWS[rank]
    assert provider == {
        "execution_topology": "spmd-tp4-colsplit4-v1", "tp_world_size": 4, "tp_rank": rank,
        "local_heads": 16, "csa2_head_chunk": 16, "csa2_launches_per_rank": 1,
        "local_index_heads": 8, "index_decode_heads": [8 * rank, 8], "local_o_groups": 2,
        "vocab_shard": [32320 * rank, 32320], "expert_owner_range": [0, 384],
        "expert_column_split": {"transform": "tp4-colsplit4-v1", "rank": rank,
                                "w1_w3_rows": [begin, count], "w2_rows": [1280 * rank, 1280],
                                "group_experts": 96, "groups": 4},
        "shared_expert": {"storage": "replicated", "prefill": "replicated",
                          "decode": "column-split-in-routed-node",
                          "decode_w1_w3_rows": [576 * rank, 576],
                          "decode_w2_rows": [1280 * rank, 1280]},
        "reduction": "r4-rank-ordered-fold-v1",
        "collectives": {
            "embedding": "bf16-r4-all-reduce", "engram_rows": "bf16-r4-all-reduce",
            "index_score": "bf16-r4-all-reduce", "wo_b": "fp32-r4-all-reduce",
            "routed_experts": "fp32-all-gather-columns",
            "routed_activation": "bf16-all-gather-columns",
            "shared_expert": "fused-into-routed-gathers", "lm_head": "fp32-all-gather"},
        "engram_row_store": ("verified-random-access-artifact-v1" if rank == 0
                             else "peer-contributes-zero-v1"),
        "attention_profile": "flash_1017_v1",
    }


@pytest.mark.parametrize("rank", range(4))
def test_tp4_main_hidden_export_node(native, plans, rank):
    """M6: main_hidden = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39)) as output 3.

    h_L is the hc stream at layer L's attention input, i.e. layer L-1's output
    buffer (37..39 are not Engram layers). The node is appended after the head
    so every pre-existing node ordinal and output ordinal is unchanged; the
    plan carries the fourth output through the schema-2 named list.
    """
    _, contract = native
    plan = plans[rank]
    assert plan["schema_version"] == 2
    assert plan["outputs"] == [
        {"name": "final_hidden", "buffer_id": "output.final_hidden"},
        {"name": "logits", "buffer_id": "output.logits"},
        {"name": "greedy_token", "buffer_id": "output.greedy_token"},
        {"name": "main_hidden", "buffer_id": "output.main_hidden"}]
    nodes = plan["nodes"]
    ids = [node["node_id"] for node in nodes]
    assert ids[-4:] == ["final_norm", "lm_head", "greedy", "main_hidden"]
    assert ids.index("main_hidden") == 207
    export = nodes[-1]
    assert export["kernel_id"] == "deepseek_v41.main_hidden.tp4_local.v1"
    assert export["kernel_plugin_abi"] == 1 and export["node_kind"] == "resident"
    assert export["inputs"] == [f"activation.layer.{layer - 1}.output" for layer in (37, 38, 39)]
    assert export["outputs"] == ["output.main_hidden"]
    assert export["mutable_state"] == [] and export["resident_views"] == []
    assert export["dependencies"] == ["layer.38.ffn_finish"]
    assert (export["workspace_bytes"], export["workspace_alignment"]) == (0, 256)
    buffers = {b["buffer_id"]: b for b in plan["buffers"]}
    out = buffers["output.main_hidden"]
    assert (out["dtype"], out["shape"], out["storage"], out["bytes"]) == (
        "bf16", [1, 15360], "output", 30720)
    assert out["element_strides"] == [15360, 1]
    for layer in (37, 38, 39):
        source = buffers[f"activation.layer.{layer - 1}.output"]
        assert (source["dtype"], source["shape"], source["storage"]) == ("bf16", [1, 4, 5120], "scratch")
        assert source["live_through"] == 207  # kept live until the export node
    assert contract.dspark_target_layer_ids == (37, 38, 39)
    assert 37 not in contract.engram_layer_ids and 38 not in contract.engram_layer_ids
    # The export changes nothing upstream: the 207 target nodes are the same
    # records a plan without the export would carry (digest impact is the new
    # buffer, node and liveness only).
    assert all("main_hidden" not in node["inputs"] for node in nodes[:-1])
    with pytest.raises(MirageError):
        validate_model_plan({**plan, "outputs": plan["outputs"][:3]})


def test_tp4_ranks_share_the_graph_except_rank_fields(plans):
    def strip(plan):
        value = json.loads(json.dumps({k: plan[k] for k in (
            "buffers", "nodes", "routed_domains", "limits", "outputs")}))
        return json.dumps(value, sort_keys=True).replace(".rank1", ".rankR").replace(
            ".rank2", ".rankR").replace(".rank3", ".rankR").replace(".rank0", ".rankR")
    assert len({strip(plan) for plan in plans}) == 1
    assert len({plan["identity"]["graph_sha256"] for plan in plans}) == 4


def test_tp4_rank_resident_bytes(native, plans):
    inspection, contract = native
    width = {"bf16": 2, "fp32": 4, "fp8_e4m3": 1, "uint8": 1}
    totals = [validate_model_plan(plan).resident_operand_bytes for plan in plans]
    for rank, plan in enumerate(plans):
        shard = sum(math.prod(shape) * width[dtype] for dtype, shape in
                    official_tp4_shard(inspection, contract.compress_ratios, rank).values())
        literals = sum(v["bytes"] for v in plan["resident_operands"]
                       if not v["view_id"].startswith(("resident.layers.", "resident.embed.",
                                                       "resident.head.", "resident.norm.")))
        assert totals[rank] == shard + literals
        assert literals == TP4_LITERAL_BYTES
    assert totals == [TP4_RESIDENT_OPERAND_BYTES] * 4


def test_tp4_requires_the_1017_profile_and_mxfp4_experts(native):
    _, contract = native
    with pytest.raises(MirageError):
        compile_deepseek_v41_rank_plan(contract, tp_rank=0, model_id=MODEL, revision=REVISION,
                                       tokenizer_sha256="c" * 64, max_positions=1_048_576,
                                       tp_world=4)
    with pytest.raises(MirageError):
        compile_deepseek_v41_rank_plan(contract, tp_rank=4, model_id=MODEL, revision=REVISION,
                                       tokenizer_sha256="c" * 64, max_positions=1_048_576,
                                       attention_profile="flash_1017_v1", tp_world=4)
    for world in (3, 6, 8, True):
        with pytest.raises(MirageError):
            compile_deepseek_v41_rank_plan(
                contract, tp_rank=0, model_id=MODEL, revision=REVISION,
                tokenizer_sha256="c" * 64, max_positions=1_048_576,
                attention_profile="flash_1017_v1", tp_world=world)
    with pytest.raises(MirageError):
        deepseek_v41_provider_contract(0, tp_world=4)  # TP4 is defined for 1017 only


# Per rank at 1,048,576 positions (literal views: Engram hash tables + the
# 268 MB compressed RoPE table, identical on every rank).
TP4_RESIDENT_OPERAND_BYTES = (3_571_973_376 + 1_062_720_000  # + the other 3/4 of the shared expert
                              + 330_956_800)  # the FP32 LM head quarter (BF16 x 2)
TP4_LITERAL_BYTES = 268_953_408
