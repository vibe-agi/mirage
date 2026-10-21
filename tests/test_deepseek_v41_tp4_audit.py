"""TP4 rank byte audit against the official world-4 shard (header level)."""

from __future__ import annotations

import pytest

from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters.deepseek_v41_tp4_audit import audit_tp4_rank_resident, convert_split_dim
from mirage.errors import MirageError

# Per rank (identical for every rank); see the report's view table.
EXPECTED = {
    "views": 1219, "official_split_views": 282,
    # embed + head quarters 661,913,600 + 40 x (wq_b 10,496,000 + sink 64 +
    # wo_a 8,396,800 + wo_b 10,496,000)
    "official_split_bytes": 1_837_468_160,
    "index_whole_bytes": 44_605_440, "index_replication_bytes": 33_454_080,
    # 40 x 3 x (576 x 5120 + 18 x 160) (W2: 1280 x 2304 + 40 x 72, same size)
    "shared_split_bytes": 354_240_000, "shared_split_saving_bytes": 1_062_720_000,
    "replicated_bytes": 1_066_706_368, "generated_literal_bytes": 268_953_408,
    "package_resident_bytes": 3_571_973_376,
    "official_rank_shard_bytes": 4_332_285_888,
}


def test_convert_mapping_keys():
    assert convert_split_dim("embed.weight") == 0
    assert convert_split_dim("head.weight") == 0
    assert convert_split_dim("layers.3.attn.wq_b.scale") == 0
    assert convert_split_dim("layers.3.attn.indexer.wq_b.weight") == 0
    assert convert_split_dim("layers.3.attn.wo_b.scale") == 1
    assert convert_split_dim("layers.3.attn.attn_sink") == 0
    assert convert_split_dim("layers.3.hc_attn_fn") is None
    assert convert_split_dim("layers.3.ffn.shared_experts.w1.weight") is None
    assert convert_split_dim("layers.3.attn.wq_a.weight") is None


@pytest.mark.parametrize("rank", range(4))
def test_tp4_plan_views_pass_the_byte_audit(native, plans, rank):  # noqa: F811
    inspection, contract = native
    headers = [(t.name, t.dtype, t.shape) for t in inspection.tensor_records]
    audit = audit_tp4_rank_resident(headers, plans[rank]["resident_operands"], tp_rank=rank,
                                    compress_ratios=contract.compress_ratios)
    assert {key: audit[key] for key in EXPECTED} == EXPECTED
    bad = [dict(v) for v in plans[rank]["resident_operands"]]
    bad[7] = dict(bad[7], shape=[1] + bad[7]["shape"][1:])
    with pytest.raises(MirageError):
        audit_tp4_rank_resident(headers, bad, tp_rank=rank, compress_ratios=contract.compress_ratios)
    with pytest.raises(MirageError):
        audit_tp4_rank_resident(headers, plans[(rank + 1) % 4]["resident_operands"], tp_rank=rank,
                                compress_ratios=contract.compress_ratios)
