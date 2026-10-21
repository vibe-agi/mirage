"""colsplit4 Expert packages derived from (tiny) verified EP2 packages.

NVFP4 (the colsplit4 interface): the colsplit2 test's EP2 fixture with real
block geometry and valid scale swizzles. MXFP4 (the proposal over the official
1017 blocks): synthetic packs in the registered native layout.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_deepseek_v41_nvfp4_colsplit_package import ep2_packages

from mirage.adapters import deepseek_v41_nvfp4_colsplit as c
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
from mirage.errors import MirageError
from mirage.package import verify_execution_package

C4, M4X = c.COLSPLIT4, c.COLSPLIT4_MXFP4
REPO = Path(__file__).resolve().parents[1]


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _cli(*arguments):
    env = dict(os.environ, PYTHONPATH=f"{REPO / 'src'}:{REPO}")
    out = subprocess.run([sys.executable, "-m", "runtime.experiments.deepseek_v41.nvfp4.colsplit",
                          *arguments], cwd=REPO, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


# ---- NVFP4 colsplit4 ----------------------------------------------------------

@pytest.fixture(scope="module")
def nvfp4(tmp_path_factory):
    root = tmp_path_factory.mktemp("nvfp4")
    sources = ep2_packages(root, layers=(0, 1), experts=4)
    outputs = {rank: root / f"rank{rank}" for rank in range(4)}
    layout_sha = c.colsplit4_kernel_layout()["layout_sha256"]
    results = c.derive_colsplit_packages(sources, outputs, layout_sha256=layout_sha, workers=2,
                                         direct_io=False, checkpoint_blocks=3,
                                         geometry=c.COLSPLIT4_GEOMETRY)
    return root, sources, outputs, results, layout_sha


def test_nvfp4_world2_generic_derivation_equals_colsplit2(nvfp4):
    _, sources, *_ = nvfp4
    index, pack = sources[1]
    block = index["blocks"][0]
    raw = pack.read_bytes()[block["pack_offset"]:][:c.FULL_SLOT_BYTES]
    assert c.derive_blocks_n(block, raw, (0, 1), 2) == c.derive_blocks(block, raw, (0, 1))


def test_nvfp4_rank_packages_are_literal_cuts_with_rank_descriptors(nvfp4):
    root, sources, outputs, results, layout_sha = nvfp4
    originals = {(b["layer_id"], b["expert_id"]): (rank, b) for rank in (0, 1)
                 for b in sources[rank][0]["blocks"]}
    for rank in range(4):
        value = results[rank]
        assert json.loads((outputs[rank] / "index.json").read_bytes()) == value
        verify_execution_package(outputs[rank])  # the generic package verifier (M7's loader)
        assert (value["kernel_id"], value["compiler_id"], value["arena_slot_bytes"], value["owner"]) == (
            C4.kernel_id, C4.compiler_id, C4.slot_bytes, f"rank{rank}")
        assert value["data_bytes"] == len(originals) * C4.useful_bytes(rank)
        data = (outputs[rank] / "experts.pack").read_bytes()
        views = C4.views(rank)
        for position, block in enumerate(value["blocks"]):
            owner, full = originals[(block["layer_id"], block["expert_id"])]
            raw = sources[owner][1].read_bytes()[full["pack_offset"]:][:c.FULL_SLOT_BYTES]
            assert data[position * C4.slot_bytes:(position + 1) * C4.slot_bytes] == C4.block(raw, rank)
            for tensor in block["tensors"]:
                offset, length, dtype, shape = views[tensor["role"]]
                assert (tensor["block_offset"], tensor["length"], tensor["dtype"], tensor["shape"]) == \
                    (offset, length, dtype, shape)
        assert c.verify_colsplit_package(outputs[rank], rank, sources, layout_sha256=layout_sha, workers=2,
                                         direct_io=False, geometry=c.COLSPLIT4_GEOMETRY)["verified"]
    # The four ranks' weight/scale sources partition each original source range.
    for blocks in zip(*(results[rank]["blocks"] for rank in range(4))):
        owner, full = originals[(blocks[0]["layer_id"], blocks[0]["expert_id"])]
        source = {t["role"]: t["sources"][0] for t in full["tensors"]}
        for role in source:
            parts = [next(t for t in b["tensors"] if t["role"] == role)["sources"][0] for b in blocks]
            if role.endswith(("weight_fp4", "scale_e4m3")):
                assert parts[0]["offset"] == source[role]["offset"]
                for left, right in zip(parts, parts[1:]):
                    assert left["offset"] + left["length"] == right["offset"]
                assert sum(p["length"] for p in parts) == source[role]["length"]
            else:
                assert all(p == source[role] for p in parts)


def test_nvfp4_cli_derives_and_verifies_one_rank(nvfp4, tmp_path):
    root, sources, outputs, results, _ = nvfp4
    ep2 = ["--ep2-rank0", str(root / "ep2-rank0"), "--ep2-rank1", str(root / "ep2-rank1")]
    summary = _cli("derive-colsplit4", *ep2, "--rank", "2", "--output-root", str(tmp_path / "cli"),
                   "--buffered-io", "--reserve-gib", "0", "--workers", "2")
    assert summary["ranks"]["2"]["pack_sha256"] == results[2]["pack_sha256"]
    assert _cli("verify-colsplit4", *ep2, "--rank", "2", "--package", str(tmp_path / "cli/rank2"),
                "--workers", "2")["verified"] is True


# ---- MXFP4 proposal over the official 1017 blocks -------------------------------

def _mxfp4_packages(root: Path, layers=2, experts=4):
    layout = load_native_expert_layout()
    sources, fulls = {}, {}
    for rank in (0, 1):
        blocks, pack = [], bytearray()
        for layer in range(layers):
            for expert in range(rank * experts // 2, (rank + 1) * experts // 2):
                data = os.urandom(layout.block_bytes)
                fulls[(layer, expert)] = data
                tensors = []
                for view in layout.views:
                    payload = data[view.block_offset:view.block_offset + view.length]
                    projection, kind = view.role.split("_", 1)
                    name = (f"layers.{layer}.ffn.experts.{expert}.{projection}."
                            f"{'scale' if 'scale' in kind else 'weight'}")
                    tensors.append({"role": view.role, "block_offset": view.block_offset,
                                    "length": view.length, "dtype": view.dtype, "shape": list(view.shape),
                                    "element_strides": list(view.element_strides), "sha256": _sha(payload),
                                    "sources": [{"name": name, "shard": "model-x.safetensors",
                                                 "offset": 1000 + view.block_offset,
                                                 "length": view.length, "sha256": _sha(payload)}]})
                blocks.append({"layer_id": layer, "expert_id": expert, "owner": f"rank{rank}",
                               "pack_offset": len(pack), "useful_bytes": layout.block_bytes,
                               "stored_bytes": layout.block_bytes, "padding_bytes": 0,
                               "sha256": _sha(data), "tensors": tensors})
                pack += data
        directory = root / f"ep2-rank{rank}"
        directory.mkdir()
        (directory / "experts.pack").write_bytes(pack)
        index = {"schema_version": 1, "package_kind": "mirage-expert-execution-package",
                 "scope": "routed-experts", "compiler_id": "mirage.deepseek_v41.fp4_direct.v1",
                 "model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                 "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
                 "source_layout_sha256": "e" * 64, "source_manifest_sha256": "f" * 64,
                 "config_sha256": "d" * 64, "owner": f"rank{rank}", "target_sm": "sm_121",
                 "kernel_id": "deepseek_v41.fp4_routed_expert.v1", "kernel_plugin_abi": 1,
                 "quantization_id": "fp4-e2m1-ue8m0-group32-v1",
                 "quantization": {"group_size": 32, "layout_sha256": layout.layout_sha256,
                                  "method": "fp4", "scale": "e8m0", "weight": "e2m1-packed"},
                 "workspace": {"bytes_per_token": 52480, "max_tokens": 1}, "alignment": 4096,
                 "pack_gap_bytes": 0, "arena_slot_bytes": layout.block_bytes,
                 "data_bytes": len(pack), "padding_bytes": 0, "pack_bytes": len(pack),
                 "pack_sha256": _sha(pack), "blocks": blocks}
        (directory / "index.json").write_text(json.dumps(index))
        sources[rank] = (index, directory / "experts.pack")
    return sources, fulls


@pytest.fixture(scope="module")
def mxfp4(tmp_path_factory):
    root = tmp_path_factory.mktemp("mxfp4")
    sources, fulls = _mxfp4_packages(root)
    return root, sources, fulls


def test_formats_reject_each_others_packs_and_bad_ranks(nvfp4, mxfp4, tmp_path):
    with pytest.raises(MirageError):
        c.derive_colsplit_packages(mxfp4[1], {0: tmp_path / "x"}, layout_sha256="d" * 64,
                                   geometry=c.COLSPLIT4_GEOMETRY)
    with pytest.raises(MirageError):
        c.derive_colsplit_packages(nvfp4[1], {0: tmp_path / "y"}, layout_sha256="d" * 64,
                                   geometry=c.COLSPLIT4_MXFP4_GEOMETRY)
    with pytest.raises(MirageError):
        c.derive_colsplit_packages(nvfp4[1], {4: tmp_path / "z"}, layout_sha256="d" * 64,
                                   geometry=c.COLSPLIT4_GEOMETRY)


def test_mxfp4_proposal_packages_are_literal_cuts(mxfp4, tmp_path):
    root, sources, fulls = mxfp4
    layout_sha = c.colsplit4_mxfp4_kernel_layout()["layout_sha256"]
    outputs = {rank: tmp_path / f"rank{rank}" for rank in range(4)}
    results = c.derive_colsplit_packages(sources, outputs, layout_sha256=layout_sha, workers=2,
                                         direct_io=False, checkpoint_blocks=3,
                                         geometry=c.COLSPLIT4_MXFP4_GEOMETRY)
    order = sorted(fulls)
    for rank in range(4):
        index = results[rank]
        pack = (outputs[rank] / "experts.pack").read_bytes()
        verify_execution_package(outputs[rank])
        assert (index["kernel_id"], index["arena_slot_bytes"], index["quantization_id"]) == (
            M4X.kernel_id, M4X.slot_bytes, M4X.quantization_id)
        for position, key in enumerate(order):
            assert pack[position * M4X.slot_bytes:(position + 1) * M4X.slot_bytes] == M4X.block(fulls[key], rank)
            w1 = index["blocks"][position]["tensors"][0]
            begin, count = M4X.rows("w1", rank)
            assert (w1["shape"], w1["sources"][0]["offset"]) == ([count, 5120], 1000 + begin * 2560)
        assert c.verify_colsplit_package(outputs[rank], rank, sources, layout_sha256=layout_sha, workers=2,
                                         direct_io=False, geometry=c.COLSPLIT4_MXFP4_GEOMETRY)["verified"]
    summary = _cli("derive-colsplit4", "--format", "mxfp4", "--ep2-rank0", str(root / "ep2-rank0"),
                   "--ep2-rank1", str(root / "ep2-rank1"), "--rank", "3", "--output-root",
                   str(tmp_path / "cli"), "--buffered-io", "--reserve-gib", "0", "--workers", "2")
    assert summary["ranks"]["3"]["pack_sha256"] == results[3]["pack_sha256"]
    index, pack = sources[1]
    broken = tmp_path / "broken.pack"
    data = bytearray(pack.read_bytes())
    data[12_345] ^= 1
    broken.write_bytes(bytes(data))
    with pytest.raises(MirageError):
        c.derive_colsplit_packages({0: sources[0], 1: (index, broken)}, {2: tmp_path / "bad"},
                                   layout_sha256=layout_sha, workers=1, direct_io=False,
                                   geometry=c.COLSPLIT4_MXFP4_GEOMETRY)
