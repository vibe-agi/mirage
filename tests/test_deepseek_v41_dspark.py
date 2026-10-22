"""DSpark drafter inventory and TP-N layout (mirage.adapters.deepseek_v41_dspark).

The pinned fixture is the ``mtp.*`` + ``embed.weight``/``head.weight`` subset of the official
1017 ``model.safetensors.index.json`` (sha256 recorded in the fixture). Optional checks:
DEEPSEEK_V41_INDEX=<full index json> re-derives the subset; DEEPSEEK_V41_OFFICIAL=<dir with
inference/model.py> compares every spec against the official DSparkBlock parameters built
on the meta device (CPU kernel stub, no TileLang).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_dspark as d
from mirage.errors import MirageError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json"
FIXTURE = ROOT / "tests/fixtures/deepseek_v41_dspark/weight_map_mtp.json.gz"
INDEX_SHA = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"


def _config():
    return json.loads(CONFIG.read_bytes())


def _fixture():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))


def _inv(**kw):
    return d.inventory(_config(), _fixture()["weight_map"], **kw)


def test_fixture_is_the_pinned_index_subset():
    doc = _fixture()
    assert doc["index_sha256"] == INDEX_SHA and doc["index_tensors"] == 96085
    assert len(doc["weight_map"]) == 2403


def test_inventory_closes_the_mtp_namespace():
    inv = _inv()
    s = inv.summary()
    assert s["tensors"] == 2401
    assert s["bytes"] == 7_932_874_632
    assert s["bytes_by_component"] == {
        "attention": 380_229_120, "norm": 71_680, "mhc": 11_797_128, "router": 3_935_232,
        "shared_expert": 106_272_000, "routed_expert": 7_219_445_760, "main_proj": 78_730_240,
        "markov": 132_382_720, "confidence": 10_752}
    assert s["unused_tensors"] == [f"mtp.{i}.ffn.gate.bias_vl" for i in range(3)]
    assert s["shared_target_tensors"] == {"embed.weight": 1_323_827_200,
                                          "head.weight": 1_323_827_200}
    assert s["files"] == [f"model-000{i}-of-00048.safetensors" for i in (44, 45, 46)]
    routed = [t for t in inv.tensors if t.component == "routed_expert"]
    assert len(routed) == 3 * 128 * 6 and {t.expert_id for t in routed} == set(range(128))
    by = {t.name: t for t in inv.tensors}
    assert by["mtp.0.main_proj.weight"].shape == (5120, 15360)
    assert by["mtp.0.main_proj.scale"].shape == (160, 480)
    assert by["mtp.2.markov_head.head.weight"].shape == (129280, 256)
    assert by["mtp.2.confidence_head.proj.weight"].shape == (1, 5376)
    assert by["mtp.1.ffn.experts.7.w2.weight"].shape == (5120, 1152)
    assert by["mtp.1.ffn.experts.7.w2.weight"].dtype == "I8"
    assert by["mtp.1.attn.wo_a.weight"].shape == (8192, 4096)
    assert "mtp.1.main_proj.weight" not in by and "mtp.0.norm.weight" not in by


def test_geometry_matches_the_drafter_config():
    geo = _inv().geometry
    assert (geo.stages, geo.experts, geo.topk, geo.block_size, geo.noise_token_id) == \
        (3, 128, 3, 5, 128_799)
    assert geo.hidden_sources == (37, 38, 39) and geo.main_hidden_width == 15360
    assert (geo.window, geo.markov_rank, geo.mix_hc) == (128, 256, 24)


def test_missing_and_unexpected_names_fail_closed():
    weight_map = dict(_fixture()["weight_map"])
    with pytest.raises(MirageError, match="missing: mtp.2.norm.weight"):
        d.inventory(_config(), {k: v for k, v in weight_map.items() if k != "mtp.2.norm.weight"})
    with pytest.raises(MirageError, match="unexpected tensor: mtp.0.embed.weight"):
        d.inventory(_config(), {**weight_map, "mtp.0.embed.weight": "x"})
    with pytest.raises(MirageError, match="unexpected tensor: mtp.1.ffn.experts.128"):
        d.inventory(_config(), {**weight_map, "mtp.1.ffn.experts.128.w1.weight": "x"})
    with pytest.raises(MirageError, match="shared target tensor is missing: head.weight"):
        d.inventory(_config(), {k: v for k, v in weight_map.items() if k != "head.weight"})


def test_config_relationships_fail_closed():
    config = _config()
    config["text_config"]["compress_ratios"][41] = 1
    with pytest.raises(MirageError, match="window-only"):
        d.geometry(config)
    config = _config()
    config["text_config"]["dspark_num_experts_per_tok"] = 200
    with pytest.raises(MirageError, match="relationships"):
        d.geometry(config)


def test_headers_must_match_every_drafter_and_shared_tensor():
    inv = _inv()
    headers = {t.name: (t.dtype, list(t.shape)) for t in inv.tensors + inv.shared}
    assert d.inventory(_config(), _fixture()["weight_map"], headers).headers_checked
    bad = dict(headers, **{"mtp.0.attn.wkv.weight": ("BF16", [512, 5120])})
    with pytest.raises(MirageError, match="tensor differs: mtp.0.attn.wkv.weight"):
        d.inventory(_config(), _fixture()["weight_map"], bad)
    bad = dict(headers, **{"head.weight": ("BF16", [129280, 4096])})
    with pytest.raises(MirageError, match="tensor differs: head.weight"):
        d.inventory(_config(), _fixture()["weight_map"], bad)


def test_read_headers_reads_only_the_header(tmp_path):
    header = json.dumps({"__metadata__": {}, "a": {"dtype": "BF16", "shape": [2, 3],
                                                    "data_offsets": [0, 12]}}).encode()
    (tmp_path / "f.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    assert d.read_headers(tmp_path, ["f.safetensors"]) == {"a": ("BF16", [2, 3])}


@pytest.mark.skipif(not os.environ.get("DEEPSEEK_V41_INDEX"), reason="DEEPSEEK_V41_INDEX unset")
def test_full_index_subset_matches_fixture():
    import hashlib
    raw = Path(os.environ["DEEPSEEK_V41_INDEX"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INDEX_SHA
    weight_map = json.loads(raw)["weight_map"]
    inv = d.inventory(_config(), weight_map)
    assert inv.total_bytes == 7_932_874_632


# ---- TP-N layout ---------------------------------------------------------------------------

def test_colsplit4_tiles_are_5_5_4_4():
    assert [d.tile_rows(2304, 4, r) for r in range(4)] == [(0, 640), (640, 640), (1280, 512),
                                                           (1792, 512)]
    assert [d.tile_rows(2304, 2, r) for r in range(2)] == [(0, 1152), (1152, 1152)]


def _shards(rank, world=4):
    return {s.name: s for s in d.rank_layout(_inv(), world, rank)}


def test_tp4_shards_follow_the_target_layout():
    for rank in range(4):
        s = _shards(rank)
        assert s["mtp.0.attn.attn_sink"].shape == (16,) and s["mtp.0.attn.attn_sink"].start == 16 * rank
        assert s["mtp.0.attn.wq_b.weight"].shape == (8192, 1280)       # 16 heads x 512
        assert s["mtp.0.attn.wq_b.scale"].shape == (256, 40)
        assert s["mtp.1.attn.wo_a.weight"].shape == (2048, 4096)       # 2 groups x 1024
        assert s["mtp.1.attn.wo_a.weight"].start == 2048 * rank
        assert s["mtp.2.attn.wo_b.weight"].shape == (5120, 2048)       # K quarter
        assert s["mtp.2.attn.wo_b.scale"].shape == (160, 64) and s["mtp.2.attn.wo_b.scale"].axis == 1
        assert s["mtp.0.attn.wq_a.weight"].placement == "replicated"
        assert s["mtp.0.attn.wkv.weight"].placement == "replicated"
        rows = d.tile_rows(2304, 4, rank)
        for proj in ("w1", "w3"):
            assert (s[f"mtp.0.ffn.experts.5.{proj}.weight"].start,
                    s[f"mtp.0.ffn.experts.5.{proj}.weight"].length) == rows
            assert s[f"mtp.0.ffn.experts.5.{proj}.scale"].shape == (rows[1], 160)
        assert s["mtp.0.ffn.experts.5.w2.weight"].shape == (1280, 1152)
        assert s["mtp.0.ffn.experts.5.w2.scale"].shape == (1280, 72)
        assert s["mtp.0.ffn.shared_experts.w1.weight"].shape == (576, 5120)
        assert s["mtp.0.ffn.shared_experts.w1.scale"].shape == (18, 160)
        assert s["mtp.0.ffn.shared_experts.w2.weight"].shape == (1280, 2304)
        assert s["mtp.0.main_proj.weight"].shape == (1280, 15360)
        assert s["mtp.0.main_proj.scale"].shape == (40, 480)
        assert s["mtp.2.markov_head.head.weight"].shape == (32320, 256)
        assert s["mtp.2.markov_head.embed.weight"].placement == "replicated"
        assert s["mtp.2.confidence_head.proj.weight"].placement == "replicated"
        assert s["mtp.0.ffn.gate.bias_vl"].bytes == 0
        # M12: the drafter's own BF16 copy of the target's vocab quarter (the embedding stays shared).
        assert s["head.weight"].placement == "rows" and s["head.weight"].shape == (32320, 5120)
        assert s["head.weight"].start == 32320 * rank and s["head.weight"].bytes == 32320 * 5120 * 2
        assert s["embed.weight"].placement == "target"
        assert s["embed.weight"].start == 32320 * rank


def test_split_shards_cover_each_tensor_exactly():
    inv = _inv()
    layouts = [d.rank_layout(inv, 4, r) for r in range(4)]
    for index, tensor in enumerate(inv.tensors):
        shards = [layout[index] for layout in layouts]
        if shards[0].placement in ("rows", "columns", "tiles"):
            assert sum(s.bytes for s in shards) == tensor.bytes, tensor.name
            ranges = sorted((s.start, s.start + s.length) for s in shards)
            assert ranges[0][0] == 0 and ranges[-1][1] == tensor.shape[shards[0].axis]
            assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))


def test_rank_bytes():
    out = d.rank_bytes(_inv())
    head = 32320 * 5120 * 2  # M12: the drafter's own BF16 head quarter
    assert [r["bytes"] for r in out] == [2_199_094_920 + head, 2_199_094_920 + head, 1_931_708_040 + head,
                                         1_931_708_040 + head]
    assert all(r["by_component"]["target_head"] == head and "target_embed" not in r["by_component"] for r in out)
    assert [t.name for t in _inv().owned][-1] == "head.weight" and len(_inv().owned) == len(_inv().tensors) + 1
    assert [d.expert_rank_bytes(_inv(), 4, r) for r in range(4)] == [5_048_320] * 2 + [4_352_000] * 2
    assert d.expert_rank_bytes(_inv(), 1, 0) == 18_800_640
    assert d.rank_bytes(_inv(), 1)[0]["bytes"] == 7_932_874_632 - 3 * 512 + 129280 * 5120 * 2


def test_draft_step_cost_model():
    cost = d.draft_step_cost(_inv(), 4, 0)
    assert cost["union_experts"] == 15 and cost["collective_calls"] == 16
    assert cost["bytes_read"]["target_head"] == 330_956_800
    assert cost["bytes_read"]["markov"] == 5 * 32320 * 256 * 2 + 5 * 256 * 2
    assert cost["bytes_read"]["routed_expert"] == 3 * 15 * 5_048_320
    assert cost["total_bytes_read"] == 818_684_040
    sampled = d.draft_step_cost(_inv(), 4, 0, greedy=False)
    assert sampled["collectives"][-1]["bytes_per_rank"] == 32320 * 4
    assert d.draft_step_cost(_inv(), 1, 0)["collective_calls"] == 0


# ---- against the official parameters (optional) --------------------------------------------

@pytest.mark.skipif(not os.environ.get("DEEPSEEK_V41_OFFICIAL"), reason="DEEPSEEK_V41_OFFICIAL unset")
def test_specs_equal_the_official_dspark_parameters():
    torch = pytest.importorskip("torch")
    reference = ROOT / "runtime/experiments/deepseek_v41/official_reference"
    sys.path.insert(0, str(reference))
    import test_dspark_reference as tdr
    official, args = tdr.load_official_cpu(Path(os.environ["DEEPSEEK_V41_OFFICIAL"]),
                                           tdr.full_config_overrides())
    inv = _inv()
    expected = {t.name: t for t in inv.tensors}
    seen = set()
    with torch.device("meta"):
        for stage in range(args.n_mtp_layers):
            block = official.DSparkBlock(args.n_layers + stage, args)
            for name, param in block.named_parameters():
                full = f"mtp.{stage}.{name}"
                spec = expected[full]
                shape = tuple(param.shape)
                if param.dtype == torch.float4_e2m1fn_x2:
                    assert spec.dtype == "I8" and spec.shape == shape, full
                elif name.endswith("attn.wo_a.weight"):
                    assert spec.dtype == "F8_E4M3" and spec.shape == shape  # folded to BF16
                    seen.add(full.replace("weight", "scale"))
                else:
                    assert spec.shape == shape, full
                seen.add(full)
    assert args.vision_n_layers > 0  # so Gate holds bias_vl, as the checkpoint does
    assert seen == set(expected)
