"""colsplit2 layout, plan and package derivation over real block geometry (CPU)."""
import copy
import hashlib
import json
import random
import struct
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_nvfp4_colsplit as c
from mirage.adapters import deepseek_v41_nvfp4_pack as pack
from mirage.adapters import deepseek_v41_plan as plans
from mirage.errors import MirageError
from mirage.package import verify_execution_package

LAYOUT = Path("tests/fixtures/model_metadata/deepseek-v41-nvfp4-source/kernel-layout.synthetic.json")


def _sha(value) -> str:
    return hashlib.sha256(value).hexdigest()


# ---- layout -----------------------------------------------------------------

def colsplit_layout(tmp_path, full=None):
    full = full or pack.load_nvfp4_kernel_layout(LAYOUT)
    path = tmp_path / "colsplit-layout.json"
    path.write_bytes(pack.colsplit_kernel_layout_bytes(full))
    return full, pack.load_nvfp4_kernel_layout(path), path


def test_colsplit_layout_is_the_full_layout_with_n_halved(tmp_path):
    full, split, path = colsplit_layout(tmp_path)
    assert (full.column_split, full.kernel_id, full.layer_blocks) == (False, pack.KERNEL_ID, 192)
    assert (split.column_split, split.kernel_id, split.layer_blocks) == (True, c.KERNEL_ID, 384)
    assert (split.slot_bytes, split.projection_span, split.scratch_bytes) == \
        (c.SLOT_BYTES, c.PROJECTION_SPAN, full.scratch_bytes)
    assert split.raw["column_split"]["base_layout_sha256"] == full.layout_sha256
    for key in set(full.raw) - {"views", "slot_bytes", "layout_id", "layout_sha256"}:
        assert split.raw[key] == full.raw[key]
    names = {"weight_fp4": "weight", "scale_e4m3": "block_scale"}
    for role, (offset, length, dtype, shape) in c.HALF_VIEWS.items():
        name, kind = role.split("_", 1)
        view = split.views[name][names.get(kind, kind)]
        assert (c.PROJECTIONS.index(name) * c.PROJECTION_SPAN + view["offset"], view["bytes"],
                view["dtype"], view["shape"]) == (offset, length, dtype, shape)
    assert path.read_bytes() == pack.colsplit_kernel_layout_bytes(full)
    with pytest.raises(MirageError, match="full NVFP4 layout"):
        pack.derive_colsplit_kernel_layout(split)


@pytest.mark.parametrize("mutation", ("facts", "slot", "rows", "full-with-facts"))
def test_layout_loader_rejects_inconsistent_column_split(tmp_path, mutation):
    full, _, path = colsplit_layout(tmp_path)
    value = json.loads(path.read_bytes())
    if mutation == "facts":
        value["column_split"]["split_expert"] = 191
    elif mutation == "slot":
        value["slot_bytes"] = c.FULL_SLOT_BYTES
    elif mutation == "rows":
        value["views"]["w2"]["weight"]["shape"] = [5120, 1152]
    else:
        facts = value["column_split"]
        value = json.loads(json.dumps(full.raw))
        value["column_split"] = facts
    value.pop("layout_sha256")
    value["layout_sha256"] = hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path.write_text(json.dumps(value))
    with pytest.raises(MirageError):
        pack.load_nvfp4_kernel_layout(path)


def test_build_identity_separates_the_two_variants(tmp_path):
    full, split, _ = colsplit_layout(tmp_path)
    ep2, cs = pack.nvfp4_build_identity(full), pack.nvfp4_build_identity(split)
    assert ep2["compiler_id"] == "mirage.deepseek_v41.nvfp4.v1" and ep2["kernel_id"] == pack.KERNEL_ID
    assert cs["compiler_id"] == pack.COLSPLIT_COMPILER_ID and cs["kernel_id"] == c.KERNEL_ID
    assert cs["kernel_layout_sha256"] == split.layout_sha256 != ep2["kernel_layout_sha256"]


# ---- scales -----------------------------------------------------------------

def _reference_swizzle(logical, rows, columns):
    """The layout's declared scale_offset formula, byte by byte."""
    full = pack.load_nvfp4_kernel_layout(LAYOUT)
    assert full.scale_offset == "(row/128)*(K/64)*512+(group/4)*512+(row%32)*16+((row%128)/32)*4+group%4"
    groups = columns // 16
    out = bytearray(len(logical))
    for row in range(rows):
        base = (row // 128) * (columns // 64) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4
        for group in range(groups):
            out[base + (group // 4) * 512 + group % 4] = logical[row * groups + group]
    return bytes(out)


@pytest.mark.parametrize("rows,columns", ((2304, 5120), (5120, 2304), (1152, 5120), (2560, 2304), (128, 64)))
def test_scale_permutation_matches_the_declared_layout_formula_and_inverts(rows, columns):
    logical = random.Random(rows + columns).randbytes(rows * columns // 16)
    physical = c.scale_physical(logical, rows, columns)
    assert physical == _reference_swizzle(logical, rows, columns)
    assert c.scale_logical(physical, rows, columns) == logical


def test_scale_halves_are_whole_tiles_of_the_full_permutation():
    for rows, columns, half in ((2304, 5120, 1152), (5120, 2304, 2560)):
        logical = random.Random(7).randbytes(rows * columns // 16)
        physical = c.scale_physical(logical, rows, columns)
        size = half * columns // 16
        for rank in (0, 1):
            assert physical[rank * size:(rank + 1) * size] == \
                c.scale_physical(logical[rank * size:(rank + 1) * size], half, columns)


# ---- EP2 package fixture with real block geometry -----------------------------

def _ep2_block(rng, layer, expert, cursor):
    block = bytearray(c.FULL_SLOT_BYTES)
    tensors = []
    for index, name in enumerate(c.PROJECTIONS):
        rows, k = (5120, 2304) if name == "w2" else (2304, 5120)
        base = index * c.FULL_PROJECTION_SPAN
        weight = rng.randbytes(rows * k // 2)
        logical = rng.randbytes(rows * k // 16)
        physical = c.scale_physical(logical, rows, k)
        scale2 = struct.pack("<f", 0.5 + expert + index)
        input_scale = struct.pack("<f", 0.25 + layer + index)
        shard = f"model-{layer + 1:05d}-of-00048.safetensors"
        for suffix, offset, payload, source_payload in (
                ("weight_fp4", 0, weight, weight),
                ("scale_e4m3", c.FULL_SCALE_OFFSET, physical, logical),
                ("weight_scale_2", c.FULL_SCALARS_OFFSET, scale2, scale2),
                ("input_scale", c.FULL_SCALARS_OFFSET + 4, input_scale, input_scale)):
            block[base + offset:base + offset + len(payload)] = payload
            role = f"{name}_{suffix}"
            _, length, dtype, shape = c.FULL_VIEWS[role]
            tensors.append({"role": role, "block_offset": base + offset, "length": length, "dtype": dtype,
                            "shape": shape, "element_strides": [shape[1], 1] if len(shape) == 2 else [1],
                            "sha256": _sha(payload),
                            "sources": [{"name": f"layers.{layer}.ffn.experts.{expert}.{name}.{suffix}",
                                         "shard": shard, "offset": cursor[0], "length": len(source_payload),
                                         "sha256": _sha(source_payload)}]})
            cursor[0] += len(source_payload)
    return bytes(block), tensors


def ep2_packages(root, *, layers=(0,), experts=4, seed=3, identity=None, layout_sha256="c" * 64,
                 config_sha256="e" * 64):
    """Both ranks' EP2 packages (rank 0 owns the lower half of each layer)."""
    identity = identity or {"model_id": "fixture/overlay", "revision": "fixture-revision",
                            "source_layout_sha256": "a" * 64}
    rng = random.Random(seed)
    cursor = [4096]
    sources = {}
    for rank in (0, 1):
        directory = root / f"ep2-rank{rank}"
        directory.mkdir(parents=True)
        payload, blocks = bytearray(), []
        for layer in layers:
            for expert in range(rank * experts // 2, (rank + 1) * experts // 2):
                data, tensors = _ep2_block(rng, layer, expert, cursor)
                blocks.append({"layer_id": layer, "expert_id": expert, "owner": f"rank{rank}",
                               "pack_offset": len(payload), "useful_bytes": 3 * c.FULL_PROJECTION_SPAN,
                               "stored_bytes": c.FULL_SLOT_BYTES,
                               "padding_bytes": c.FULL_SLOT_BYTES - 3 * c.FULL_PROJECTION_SPAN,
                               "sha256": _sha(data), "tensors": tensors})
                payload.extend(data)
        (directory / "experts.pack").write_bytes(payload)
        index = {"schema_version": 1, "package_kind": "mirage-expert-execution-package",
                 "scope": "routed-experts", "compiler_id": "mirage.deepseek_v41.nvfp4.v1",
                 **identity, "source_manifest_sha256": "b" * 64,
                 "config_sha256": config_sha256, "owner": f"rank{rank}", "target_sm": "sm_121",
                 "kernel_id": pack.KERNEL_ID, "kernel_plugin_abi": 1,
                 "quantization_id": pack.QUANTIZATION_ID,
                 "quantization": {"group_size": 16, "layout_sha256": layout_sha256,
                                  "source_layout_sha256": identity["source_layout_sha256"]},
                 "workspace": {"bytes_per_token": 11_149_568, "max_tokens": 1},
                 "alignment": 4096, "pack_gap_bytes": 0, "arena_slot_bytes": c.FULL_SLOT_BYTES,
                 "data_bytes": len(blocks) * 3 * c.FULL_PROJECTION_SPAN,
                 "padding_bytes": len(blocks) * (c.FULL_SLOT_BYTES - 3 * c.FULL_PROJECTION_SPAN),
                 "pack_bytes": len(payload), "pack_sha256": _sha(payload), "blocks": blocks}
        (directory / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        verify_execution_package(directory)
        sources[rank] = (index, directory / "experts.pack")
    return sources


@pytest.fixture(scope="module")
def ep2(tmp_path_factory):
    return ep2_packages(tmp_path_factory.mktemp("ep2"))


def test_derived_packages_are_verified_literal_cuts(ep2, tmp_path):
    outputs = {rank: tmp_path / f"cs-rank{rank}" for rank in (0, 1)}
    results = c.derive_colsplit_packages(ep2, outputs, layout_sha256="d" * 64, workers=3)
    source_blocks = {(b["layer_id"], b["expert_id"]): (rank, b)
                     for rank in (0, 1) for b in ep2[rank][0]["blocks"]}
    for rank in (0, 1):
        value = results[rank]
        assert json.loads((outputs[rank] / "index.json").read_bytes()) == value
        verify_execution_package(outputs[rank])
        assert c.verify_colsplit_package(outputs[rank], rank, ep2, layout_sha256="d" * 64,
                                         workers=2)["verified"]
        assert (value["kernel_id"], value["owner"], value["arena_slot_bytes"], value["compiler_id"]) == \
            (c.KERNEL_ID, f"rank{rank}", c.SLOT_BYTES, c.COMPILER_ID)
        assert value["quantization"]["layout_sha256"] == "d" * 64
        assert [(b["layer_id"], b["expert_id"]) for b in value["blocks"]] == sorted(source_blocks)
        data = (outputs[rank] / "experts.pack").read_bytes()
        for position, block in enumerate(value["blocks"]):
            owner, ep2_block = source_blocks[(block["layer_id"], block["expert_id"])]
            raw = ep2[owner][1].read_bytes()[ep2_block["pack_offset"]:][:c.FULL_SLOT_BYTES]
            assert data[position * c.SLOT_BYTES:(position + 1) * c.SLOT_BYTES] == c.colsplit_block(raw, rank)
    # Both ranks' halves of every weight/scale partition the EP2 source range.
    for b0, b1 in zip(results[0]["blocks"], results[1]["blocks"]):
        owner, ep2_block = source_blocks[(b0["layer_id"], b0["expert_id"])]
        originals = {t["role"]: t["sources"][0] for t in ep2_block["tensors"]}
        for t0, t1 in zip(b0["tensors"], b1["tensors"]):
            s0, s1, full = t0["sources"][0], t1["sources"][0], originals[t0["role"]]
            if t0["role"].endswith(("weight_fp4", "scale_e4m3")):
                assert s0["offset"] == full["offset"] and s1["offset"] == s0["offset"] + s0["length"]
                assert s0["length"] + s1["length"] == full["length"]
            else:
                assert s0 == s1 == full


def test_interrupted_derivation_resumes_to_identical_packages(ep2, tmp_path, monkeypatch):
    clean = {rank: tmp_path / f"clean{rank}" for rank in (0, 1)}
    c.derive_colsplit_packages(ep2, clean, layout_sha256="d" * 64, workers=1)
    outputs = {rank: tmp_path / f"resumed{rank}" for rank in (0, 1)}
    original, calls = c.derive_blocks, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("simulated crash")
        return original(*args, **kwargs)
    monkeypatch.setattr(c, "derive_blocks", failing)
    with pytest.raises(RuntimeError, match="simulated"):
        c.derive_colsplit_packages(ep2, outputs, layout_sha256="d" * 64, workers=1, checkpoint_blocks=1)
    monkeypatch.setattr(c, "derive_blocks", original)
    progress = json.loads((outputs[0] / "colsplit-progress.json").read_bytes())
    assert progress["blocks_done"] == 2
    c.derive_colsplit_packages(ep2, outputs, layout_sha256="d" * 64, workers=2)
    for rank in (0, 1):
        assert (outputs[rank] / "index.json").read_bytes() == (clean[rank] / "index.json").read_bytes()
        assert (outputs[rank] / "experts.pack").read_bytes() == (clean[rank] / "experts.pack").read_bytes()
        assert not (outputs[rank] / "colsplit-progress.json").exists()


def test_corrupt_or_inconsistent_ep2_inputs_are_rejected(ep2, tmp_path):
    index, path = ep2[1]
    corrupt = tmp_path / "corrupt.pack"
    data = bytearray(path.read_bytes())
    data[c.FULL_SLOT_BYTES + 17] ^= 1
    corrupt.write_bytes(data)
    with pytest.raises(MirageError, match="differs from its hash"):
        c.derive_colsplit_packages({0: ep2[0], 1: (index, corrupt)}, {0: tmp_path / "a"},
                                   layout_sha256="d" * 64, workers=1)
    changed = copy.deepcopy(index)
    scale = next(t for t in changed["blocks"][0]["tensors"] if t["role"] == "w2_scale_e4m3")
    scale["sources"][0]["sha256"] = "0" * 64
    with pytest.raises(MirageError, match="logical source"):
        c.derive_colsplit_packages({0: ep2[0], 1: (changed, path)}, {1: tmp_path / "b"},
                                   layout_sha256="d" * 64, workers=1)
    swapped = copy.deepcopy(ep2[0][0])
    swapped["blocks"][0]["expert_id"] = 3
    with pytest.raises(MirageError, match="order|complementary"):
        c.derive_colsplit_packages({0: (swapped, ep2[0][1]), 1: ep2[1]}, {0: tmp_path / "c"},
                                   layout_sha256="d" * 64)


def test_verifier_detects_a_changed_colsplit_block(ep2, tmp_path):
    outputs = {0: tmp_path / "cs0"}
    c.derive_colsplit_packages(ep2, outputs, layout_sha256="d" * 64, workers=2)
    path = outputs[0] / "experts.pack"
    data = bytearray(path.read_bytes())
    data[c.SLOT_BYTES + 5] ^= 1
    path.write_bytes(data)
    with pytest.raises(MirageError, match="not the cut"):
        c.verify_colsplit_package(outputs[0], 0, ep2, layout_sha256="d" * 64, workers=1)


# ---- plan -------------------------------------------------------------------

def ep2_plan(rank, config="e" * 64):
    from test_model_package import _plan
    plan = _plan()
    for node in plan["nodes"]:
        if node["node_kind"] == "routed-expert":
            node["kernel_id"] = pack.KERNEL_ID
    for domain in plan["routed_domains"]:
        domain.update(expert_kernel_id=pack.KERNEL_ID, quantization_id=pack.QUANTIZATION_ID,
                      owned_expert_start=rank, owned_expert_count=1)
    plan["identity"]["graph_variant"] = plans.deepseek_v41_rank_graph_variant(rank)
    plan["identity"]["graph_sha256"] = plans.deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=config, provider_contract=plans.deepseek_v41_provider_contract(rank))
    return plan


def test_provider_contract_matches_the_audited_ep2_package_contract():
    from runtime.experiments.deepseek_v41.nvfp4.build_package import _expected_provider_contract
    for rank in (0, 1):
        assert plans.deepseek_v41_provider_contract(rank) == _expected_provider_contract(rank)
        split = plans.deepseek_v41_provider_contract(rank, column_split=True)
        assert split["expert_owner_range"] == [0, 384]
        assert split["execution_topology"] == "spmd-tp2-colsplit2-v1"
        assert split["expert_column_half"]["w2_rows"] == [2560 * rank, 2560]


@pytest.mark.parametrize("rank", (0, 1))
def test_colsplit_plan_changes_only_routed_ownership_kernel_and_graph(rank):
    plan = ep2_plan(rank)
    split = plans.deepseek_v41_colsplit_rank_plan(plan, tp_rank=rank, config_canonical_sha256="e" * 64)
    assert split["identity"]["graph_variant"] == f"deepseek-v41-flash-text-decode-colsplit2-tp2-rank{rank}"
    assert split["identity"]["graph_sha256"] == plans.deepseek_v41_graph_sha256(
        split, config_canonical_sha256="e" * 64,
        provider_contract=plans.deepseek_v41_provider_contract(rank, column_split=True))
    assert {k: v for k, v in split["identity"].items() if k not in ("graph_sha256", "graph_variant")} == \
        {k: v for k, v in plan["identity"].items() if k not in ("graph_sha256", "graph_variant")}
    (domain,) = split["routed_domains"]
    assert (domain["owned_expert_start"], domain["owned_expert_count"], domain["expert_kernel_id"]) == \
        (0, domain["expert_count"], c.KERNEL_ID)
    assert [n["kernel_id"] for n in split["nodes"] if n["node_kind"] == "routed-expert"] == [c.KERNEL_ID]
    for name in ("buffers", "resident_operands", "outputs", "limits"):
        assert split[name] == plan[name]
    assert [n["node_id"] for n in split["nodes"]] == [n["node_id"] for n in plan["nodes"]]


def test_colsplit_plan_requires_the_audited_ep2_plan_of_its_rank():
    plan = ep2_plan(0)
    with pytest.raises(MirageError, match="audited EP2"):
        plans.deepseek_v41_colsplit_rank_plan(plan, tp_rank=1, config_canonical_sha256="e" * 64)
    with pytest.raises(MirageError, match="audited EP2"):
        plans.deepseek_v41_colsplit_rank_plan(plan, tp_rank=0, config_canonical_sha256="f" * 64)
    split = plans.deepseek_v41_colsplit_rank_plan(plan, tp_rank=0, config_canonical_sha256="e" * 64)
    with pytest.raises(MirageError, match="audited EP2"):
        plans.deepseek_v41_colsplit_rank_plan(split, tp_rank=0, config_canonical_sha256="e" * 64)
