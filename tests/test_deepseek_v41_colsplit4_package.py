"""colsplit4 Expert packages derived from (tiny) verified EP2 MXFP4 packages."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_nvfp4_colsplit as c
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
from mirage.errors import MirageError

C4 = c.COLSPLIT4
LAYERS, EXPERTS = 2, 4  # two EP2 owners of 2 experts each per layer


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _ep2_packages(root: Path):
    layout = load_native_expert_layout()
    sources, fulls = {}, {}
    for rank in (0, 1):
        blocks, pack = [], bytearray()
        for layer in range(LAYERS):
            for expert in range(rank * EXPERTS // 2, (rank + 1) * EXPERTS // 2):
                data = os.urandom(layout.block_bytes)
                fulls[(layer, expert)] = data
                tensors = []
                for view in layout.views:
                    payload = data[view.block_offset:view.block_offset + view.length]
                    projection, kind = view.role.split("_", 1)
                    name = (f"layers.{layer}.ffn.experts.{expert}.{projection}."
                            f"{'scale' if 'scale' in kind else 'weight'}")
                    tensors.append({"role": view.role, "block_offset": view.block_offset,
                                    "length": view.length, "dtype": view.dtype,
                                    "shape": list(view.shape),
                                    "element_strides": list(view.element_strides),
                                    "sha256": _sha(payload),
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
        sources[rank] = (index, directory / "experts.pack")
    return sources, fulls


@pytest.fixture(scope="module")
def derived(tmp_path_factory):
    root = tmp_path_factory.mktemp("colsplit4")
    sources, fulls = _ep2_packages(root)
    outputs = {rank: root / f"rank{rank}" for rank in range(4)}
    layout_sha = c.colsplit4_kernel_layout()["layout_sha256"]
    results = c.derive_colsplit_packages(sources, outputs, layout_sha256=layout_sha, workers=2,
                                         direct_io=False, checkpoint_blocks=3,
                                         geometry=c.COLSPLIT4_GEOMETRY)
    return root, sources, fulls, outputs, results, layout_sha


def test_every_rank_package_is_the_literal_cut(derived):
    root, sources, fulls, outputs, results, layout_sha = derived
    order = sorted(fulls)
    for rank in range(4):
        index = json.loads((outputs[rank] / "index.json").read_bytes())
        assert index == results[rank]
        pack = (outputs[rank] / "experts.pack").read_bytes()
        assert len(pack) == len(order) * C4.slot_bytes == index["pack_bytes"]
        assert index["pack_sha256"] == _sha(pack)
        assert (index["kernel_id"], index["compiler_id"], index["arena_slot_bytes"],
                index["owner"], index["quantization_id"]) == (
            C4.kernel_id, C4.compiler_id, C4.slot_bytes, f"rank{rank}", C4.quantization_id)
        assert index["quantization"]["layout_sha256"] == layout_sha
        assert index["data_bytes"] == len(order) * C4.useful_bytes(rank)
        for position, key in enumerate(order):
            block = index["blocks"][position]
            data = pack[position * C4.slot_bytes:(position + 1) * C4.slot_bytes]
            assert (block["layer_id"], block["expert_id"]) == key
            assert data == C4.block(fulls[key], rank) and block["sha256"] == _sha(data)
            assert block["useful_bytes"] == C4.useful_bytes(rank)
            begin, count = C4.rows("w1", rank)
            w1 = block["tensors"][0]
            assert (w1["role"], w1["shape"], w1["length"]) == ("w1_weight_fp4", [count, 5120],
                                                               count * 2560)
            assert w1["sources"][0]["offset"] == 1000 + begin * 2560
            assert w1["sha256"] == w1["sources"][0]["sha256"] == _sha(data[:count * 2560])
        verified = c.verify_colsplit_package(outputs[rank], rank, sources, layout_sha256=layout_sha,
                                             workers=2, direct_io=False,
                                             geometry=c.COLSPLIT4_GEOMETRY)
        assert verified["verified"] and verified["blocks"] == len(order)


def test_tampered_source_block_fails_closed(derived, tmp_path):
    root, sources, fulls, outputs, results, layout_sha = derived
    index, pack = sources[1]
    broken = tmp_path / "broken.pack"
    data = bytearray(pack.read_bytes())
    data[12_345] ^= 1
    broken.write_bytes(bytes(data))
    with pytest.raises(MirageError):
        c.derive_colsplit_packages({0: sources[0], 1: (index, broken)}, {2: tmp_path / "out"},
                                   layout_sha256=layout_sha, workers=1, direct_io=False,
                                   geometry=c.COLSPLIT4_GEOMETRY)
    with pytest.raises(MirageError):
        c.derive_colsplit_packages(sources, {4: tmp_path / "out4"}, layout_sha256=layout_sha,
                                   geometry=c.COLSPLIT4_GEOMETRY)
    with pytest.raises(MirageError):  # an EP2 NVFP4 geometry check rejects MXFP4 packs
        c.derive_colsplit_packages(sources, {0: tmp_path / "out2"}, layout_sha256=layout_sha)
