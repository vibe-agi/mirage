"""Private full-inventory metadata fixtures for native 1017 stage plans.

These fixtures describe geometry only and cannot pass public source admission.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from frozen_metadata import read_frozen
from test_deepseek_v41_fp4 import official_inspection

from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract
from mirage.adapters.deepseek_v41_plan import (
    compile_deepseek_v41_rank_plan,
    deepseek_v41_graph_sha256,
    deepseek_v41_provider_contract,
    deepseek_v41_rank_graph_variant,
)
from mirage.errors import MirageError


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
TOKENIZER = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
EVIDENCE = "deepseek-v41-flash-admission-20260919"


@pytest.fixture(scope="module")
def september_metadata():
    inspection = official_inspection(json.loads(read_frozen(f"{EVIDENCE}/inspection.json")))
    config = json.loads(read_frozen(f"{EVIDENCE}/bounded-inputs/reference/config.json"))
    return SimpleNamespace(inspection=inspection, contract=inspect_deepseek_v41(config, inspection))


@pytest.fixture(scope="module")
def native_metadata(september_metadata):
    old = september_metadata.inspection
    # official_inspection intentionally exposes an aggregate extent to old tests.
    sizes = {}
    for tensor in old.tensor_records:
        sizes[tensor.shard] = max(sizes.get(tensor.shard, 0), tensor.offset + tensor.storage_bytes)
    inspection = replace(old, model_id=MODEL, revision=REVISION,
                         shard_file_bytes=sizes, warnings=())
    profile = Path(__file__).resolve().parents[1] / (
        "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json")
    config = json.loads(profile.read_bytes())
    return SimpleNamespace(inspection=inspection, contract=inspect_deepseek_v41(config, inspection))


def _plan_kwargs(rank):
    return dict(tp_rank=rank, model_id=MODEL, revision=REVISION,
                tokenizer_sha256=TOKENIZER, max_positions=1_048_576)


@pytest.mark.parametrize("rank", (0, 1))
def test_native_plan_binds_attention_profile(native_metadata, rank):
    contract = native_metadata.contract
    old = compile_deepseek_v41_rank_plan(contract, **_plan_kwargs(rank))
    new = compile_deepseek_v41_rank_plan(
        contract, attention_profile="flash_1017_v1", **_plan_kwargs(rank))
    assert new["identity"]["graph_variant"] == (
        f"deepseek-v41-flash-1017-text-decode-tp2-rank{rank}")
    assert deepseek_v41_rank_graph_variant(rank, attention_profile="flash_1017_v1") == (
        new["identity"]["graph_variant"])
    for key in ("buffers", "resident_operands", "nodes", "routed_domains"):
        assert new[key] == old[key]
    provider = deepseek_v41_provider_contract(rank, attention_profile="flash_1017_v1")
    assert provider == {**deepseek_v41_provider_contract(rank),
                        "attention_profile": "flash_1017_v1"}
    assert new["identity"]["graph_sha256"] == deepseek_v41_graph_sha256(
        new, config_canonical_sha256=contract.config_canonical_sha256,
        provider_contract=provider)
    assert new["identity"]["graph_sha256"] != old["identity"]["graph_sha256"]


@pytest.mark.parametrize("rank,expected", (
    (0, "f52d21036bd8bb47e1e3c541817a230f6d300d1aed568eadd1965ecdabb2caa0"),
    (1, "7bae75035a1c3866806622c029d919c00dab82a4fc9a5f76c74f1527f7f4ad12"),
))
def test_legacy_plan_file_bytes_are_unchanged(september_metadata, rank, expected):
    kwargs = dict(_plan_kwargs(rank), model_id="deepseek-ai/DeepSeek-V4.1-Flash",
                  revision="dba1be0a40aa45a94ad051997016db3960a90277")
    plan = compile_deepseek_v41_rank_plan(september_metadata.contract, **kwargs)
    raw = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == expected
    assert compile_deepseek_v41_rank_plan(
        september_metadata.contract, attention_profile="september_v1", **kwargs) == plan


@pytest.mark.parametrize("profile", ("unknown", "", "FLASH_1017_V1", None, 1))
def test_plan_rejects_unknown_attention_profile(native_metadata, profile):
    with pytest.raises(MirageError, match="unsupported V4.1 attention profile"):
        compile_deepseek_v41_rank_plan(
            native_metadata.contract, attention_profile=profile, **_plan_kwargs(0))
    for helper in (deepseek_v41_rank_graph_variant, deepseek_v41_provider_contract):
        with pytest.raises(MirageError, match="unsupported V4.1 attention profile"):
            helper(0, attention_profile=profile)


@pytest.mark.parametrize("helper", (
    deepseek_v41_rank_graph_variant, deepseek_v41_provider_contract,
))
def test_native_plan_profile_rejects_column_split(helper):
    with pytest.raises(MirageError, match="1017 native attention requires EP2"):
        helper(0, column_split=True, attention_profile="flash_1017_v1")


def test_native_plan_profile_rejects_nvfp4_contract(native_metadata):
    contract = native_metadata.contract
    expert = DeepseekV41Nvfp4ExpertContract(
        5120, 2304, 40, 384, 6, 10.0, (), contract.config_canonical_sha256,
        contract.source_layout_sha256, "c" * 64)
    with pytest.raises(MirageError, match="1017 native attention requires native FP4"):
        compile_deepseek_v41_rank_plan(
            replace(contract, expert=expert), attention_profile="flash_1017_v1", **_plan_kwargs(0))
