"""World-2 golden digests, frozen at 27e463e before the TP-N generalization.

Every value below was computed on the unmodified world-2 code. The TP4 work
(docs/plans/deepseek-v41-tp4-dspark.md, module M2) must leave all of them
byte-identical: Plan JSON, resident view lists, resident recipes, provider
contracts, the workspace map, the colsplit2 layout, the rank byte audit and the
Rule H budget document. Never regenerate these to make a test pass.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from frozen_metadata import read_frozen
from test_deepseek_v41_fp4 import official_inspection

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_budget import deepseek_v41_memory_budget
from mirage.adapters.deepseek_v41_plan import (
    DEEPSEEK_V41_TP_WORLD,
    compile_deepseek_v41_rank_plan,
    deepseek_v41_provider_contract,
    deepseek_v41_rank_graph_variant,
    deepseek_v41_workspace_bytes,
)
from mirage.adapters.deepseek_v41_rank_audit import audit_rank_resident
from mirage.adapters.deepseek_v41_resident import compile_deepseek_v41_rank_resident_recipes

EVIDENCE = "deepseek-v41-flash-admission-20260919"
NATIVE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
NATIVE_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
SEPTEMBER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
SEPTEMBER_REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"

GOLDEN = {
    "1017.rank0.graph": "6f986f1467b854c001c3c5013b1bca24e2b86616f4c2904932ec9a638667d9d0",
    "1017.rank0.plan": "5d917fd47c23a391c785299d19a04ecc4300cb4f4f98909ad76b9ac652f62349",
    "1017.rank0.recipes": "6744fed1820b180ed4ec35b9f69c025d112e22baa6d3e7f4194d347ce83e816e",
    "1017.rank0.views": "1f6d5518de29d9a983a7cc1f3da271b67a2ca0bf327a4581f0946de15acfa404",
    "1017.rank1.graph": "b2803b987d2b569a5b3d0fb04713c48e4ee0ad20fa4740e2cd37d0b6d08a820c",
    "1017.rank1.plan": "dff7ff6cfd8800c069eb7ed738296621b0041d3e92d8e250298ada2f920632de",
    "1017.rank1.recipes": "f9e8bef2872846c018ab91701c1cd934917c0b19db153b02570c9515d2cf6d4d",
    "1017.rank1.views": "8d0e4219dcb63d651ba027a569e07f9e5d6c2e413ebe8f5747ff0ea590a1706f",
    "sep.rank0.graph": "531c8b766ffccf4e7ae16ac9173f1e65268d4cc50887eeb22a30c3357b75a595",
    "sep.rank0.plan": "ed57eff7be184e41487f15c44dca30c36e9e9ddc374f187450d7ad9c33f5e6c6",
    "sep.rank0.recipes": "6744fed1820b180ed4ec35b9f69c025d112e22baa6d3e7f4194d347ce83e816e",
    "sep.rank0.views": "1cee598e3b5dc5840d70e728db404efb940c0866bf9753df9e49c283a539091e",
    "sep.rank1.graph": "5cf8fa1311864c134e91889ef97e0db0ca9acc2d56091bba551934b8f5d90ebc",
    "sep.rank1.plan": "405371f29f2002c15448973065a7685c5559816627631cdbe816e92a79f38445",
    "sep.rank1.recipes": "f9e8bef2872846c018ab91701c1cd934917c0b19db153b02570c9515d2cf6d4d",
    "sep.rank1.views": "6e4ec7e9fc599dc0a3bcf606934ecdbae16d82f71cbc5689ef3d93ab22b1a3fd",
}
PROVIDER_GOLDEN = {
    "provider.rank0": "47e7af9d3c316c1f6231b0014cc5087ceefd58f820dd9eaf22541c32c4515c3f",
    "provider.rank1": "8573694ffd6ac07123704b1639b95458e9df74db289dd1d6c27910f3e81acd27",
    "provider.colsplit.rank0": "f6a815273f41c2ab840c44240265044723f13218a54b518ace2273b53ac4c432",
    "provider.colsplit.rank1": "1e18763d0a20370b83ff736ac912228bcea9168ced3064920222854098c96747",
    "provider.1017.rank0": "e21d0c8cdf6127d19e51f4efe288287fda016ca49a25134aecbcad89dd93714f",
    "provider.1017.rank1": "b295c64bcd7dd6aef289fec10943858f3569df5fd0dc779f552e4e8e3ebaa4a1",
}
WORKSPACE_GOLDEN = "9c5d56083602eba2d6a4e59ccbe3bc92868f727739ec0be8fa01ba2517d83895"
COLSPLIT2_GOLDEN = {
    "colsplit2.pieces.rank0": "96b7e379d34b512760f3acf52b03446fce0a95cf8917c21a8bafc5e972942082",
    "colsplit2.pieces.rank1": "880c69f3396dcd2fd3b8baf2e834c2d56351b769f353a801b7f1c084d79d169b",
    "colsplit2.views": "fa830d9b449a868204f9467a64f2adff3da9c02dcd17a6c66faf9321eae48ddb",
}
COLSPLIT2_CONSTANTS = dict(
    KERNEL_ID="deepseek_v41.nvfp4_routed_expert.colsplit2.v1",
    LAYOUT_ID="mirage.nvfp4.cutlass.sm121.colsplit2.v1", RANKS=2, EXPERTS=384,
    SPLIT_EXPERT=192, UP_ROWS=1152, DOWN_ROWS=2560, WEIGHT_BYTES=2_949_120,
    SCALE_BYTES=368_640, PROJECTION_SPAN=3_317_768, PAYLOAD_BYTES=9_953_304,
    SLOT_BYTES=9_957_376, FULL_PROJECTION_SPAN=6_635_528, FULL_SLOT_BYTES=19_910_656,
    COMPILER_ID="mirage.deepseek_v41.nvfp4.colsplit2.v1",
)
AUDIT_GOLDEN = {
    0: "1dfb2234ab45ec7d4f21c8daa62c911cbc2d995fd3bbb8877b4c21bc19de9bc3",
    1: "c417844d26e802982ac8bbd9a2dcd144b82b2a254d86b8070c126ad1d002a4d0",
}
BUDGET_GOLDEN = {
    0: "febbd53e267219664040134da2286d68481be4e09d675a63d92b31b3540bd9fc",
    1: "29e2e577a3a5212fe0ca5c00915eff8364d1a537134dba5edb0d25b2f24d58cc",
}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@pytest.fixture(scope="module")
def contracts():
    inspection = official_inspection(json.loads(read_frozen(f"{EVIDENCE}/inspection.json")))
    config = json.loads(read_frozen(f"{EVIDENCE}/bounded-inputs/reference/config.json"))
    september = inspect_deepseek_v41(config, inspection)
    sizes: dict[str, int] = {}
    for tensor in inspection.tensor_records:
        sizes[tensor.shard] = max(sizes.get(tensor.shard, 0), tensor.offset + tensor.storage_bytes)
    native_inspection = replace(inspection, model_id=NATIVE_MODEL, revision=NATIVE_REVISION,
                                shard_file_bytes=sizes, warnings=())
    profile = Path(__file__).resolve().parents[1] / (
        "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json")
    native = inspect_deepseek_v41(json.loads(profile.read_bytes()), native_inspection)
    return {"sep": (september, "september_v1", 131_072, SEPTEMBER_MODEL, SEPTEMBER_REVISION),
            "1017": (native, "flash_1017_v1", 1_048_576, NATIVE_MODEL, NATIVE_REVISION),
            "headers": [(t.name, t.dtype, t.shape) for t in inspection.tensor_records]}


def _plan(contracts, name, rank):
    contract, profile, positions, model, revision = contracts[name]
    return contract, compile_deepseek_v41_rank_plan(
        contract, tp_rank=rank, model_id=model, revision=revision, tokenizer_sha256="c" * 64,
        max_positions=positions, attention_profile=profile)


def test_default_world_is_two():
    assert DEEPSEEK_V41_TP_WORLD == 2


@pytest.mark.parametrize("name", ("sep", "1017"))
@pytest.mark.parametrize("rank", (0, 1))
def test_world2_plans_views_and_recipes_are_frozen(contracts, name, rank):
    contract, plan = _plan(contracts, name, rank)
    recipes = compile_deepseek_v41_rank_resident_recipes(contract, plan, rank)
    observed = {
        f"{name}.rank{rank}.plan": _digest(plan),
        f"{name}.rank{rank}.views": _digest([(v["view_id"], v["dtype"], v["shape"], v["bytes"])
                                            for v in plan["resident_operands"]]),
        f"{name}.rank{rank}.recipes": _digest([
            (r.recipe_id, r.transform_id, list(r.view_ids), [s.name for s in r.sources])
            for r in recipes]),
        f"{name}.rank{rank}.graph": plan["identity"]["graph_sha256"],
    }
    assert observed == {key: GOLDEN[key] for key in observed}


@pytest.mark.parametrize("rank", (0, 1))
def test_world2_provider_contracts_variants_and_workspace_are_frozen(rank):
    assert _digest(deepseek_v41_provider_contract(rank)) == PROVIDER_GOLDEN[f"provider.rank{rank}"]
    assert _digest(deepseek_v41_provider_contract(rank, column_split=True)) == \
        PROVIDER_GOLDEN[f"provider.colsplit.rank{rank}"]
    assert _digest(deepseek_v41_provider_contract(rank, attention_profile="flash_1017_v1")) == \
        PROVIDER_GOLDEN[f"provider.1017.rank{rank}"]
    assert deepseek_v41_rank_graph_variant(rank) == f"deepseek-v41-flash-text-decode-tp2-rank{rank}"
    assert deepseek_v41_rank_graph_variant(rank, column_split=True) == \
        f"deepseek-v41-flash-text-decode-colsplit2-tp2-rank{rank}"
    assert deepseek_v41_rank_graph_variant(rank, attention_profile="flash_1017_v1") == \
        f"deepseek-v41-flash-1017-text-decode-tp2-rank{rank}"
    assert _digest(deepseek_v41_workspace_bytes()) == WORKSPACE_GOLDEN


def test_world2_colsplit2_layout_is_frozen():
    for name, value in COLSPLIT2_CONSTANTS.items():
        assert getattr(colsplit, name) == value, name
    observed = {f"colsplit2.pieces.rank{rank}": _digest([(p.source, p.destination, p.bytes)
                                                         for p in colsplit.pieces(rank)])
                for rank in (0, 1)}
    observed["colsplit2.views"] = _digest([colsplit.FULL_VIEWS, colsplit.HALF_VIEWS])
    assert observed == COLSPLIT2_GOLDEN


@pytest.mark.parametrize("rank", (0, 1))
def test_world2_rank_audit_and_rule_h_budget_are_frozen(contracts, rank):
    contract, plan = _plan(contracts, "1017", rank)
    audit = audit_rank_resident(contracts["headers"], plan["resident_operands"], tp_rank=rank,
                                compress_ratios=contract.compress_ratios)
    budget = deepseek_v41_memory_budget(
        plan, tp_rank=rank, model_index_sha256="a" * 64, plan_sha256="b" * 64,
        resident_pack_bytes=6_500_000_000, expert_block_count=7680, slot_bytes=18_800_640)
    assert (_digest(audit), _digest(budget)) == (AUDIT_GOLDEN[rank], BUDGET_GOLDEN[rank])
