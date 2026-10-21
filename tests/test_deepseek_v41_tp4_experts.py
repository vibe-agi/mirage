"""TP4 colsplit4 Expert packages derived directly from (synthetic) safetensors."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters import deepseek_v41_tp4_experts as tx
from mirage.errors import MirageError
from mirage.inspection import TensorRecord
from mirage.model import ExpertKey
from mirage.package import verify_execution_package

LAYOUT = colsplit.TP4_EXPERTS
IDENTITY = {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
            "source_layout_sha256": "a" * 64, "source_manifest_sha256": "b" * 64,
            "config_sha256": "c" * 64}
WORKSPACE = 84_480


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]):
    header, cursor = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, cursor + len(data)]}
        cursor += len(data)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)) + raw)
        for _, _, data in tensors.values():
            stream.write(data)
    base = 8 + len(raw)
    return {name: base + header[name]["data_offsets"][0] for name in tensors}


def _checkpoint(root: Path, keys):
    """Experts spread over two shards; returns sources, manifest, full blocks."""
    shards = {"model-00001-of-00002.safetensors": {}, "model-00002-of-00002.safetensors": {}}
    fulls, meta = {}, {}
    for index, (layer, expert) in enumerate(keys):
        shard = sorted(shards)[index % 2]
        full = b""
        for role, _, dtype, rows, row_bytes in tx.ROLES:
            data = os.urandom(rows * row_bytes)
            name = f"layers.{layer}.ffn.experts.{expert}.{role}"
            shards[shard][name] = (dtype, (rows, row_bytes), data)
            meta[name] = (shard, role, layer, expert, dtype, (rows, row_bytes), len(data))
            full += data
        fulls[(layer, expert)] = full
    offsets, manifest = {}, {}
    for shard, tensors in shards.items():
        offsets.update(_write_safetensors(root / shard, tensors))
        payload = (root / shard).read_bytes()
        manifest[shard] = {"oid": "0" * 40, "sha256": hashlib.sha256(payload).hexdigest(),
                           "size": len(payload)}
    sources = [SimpleNamespace(role=role, expert=ExpertKey(layer, expert),
                               tensor=TensorRecord(name, shard, offsets[name], size, dtype, shape,
                                                   "routed_expert", ExpertKey(layer, expert)))
               for name, (shard, role, layer, expert, dtype, shape, size) in meta.items()]
    return sources, manifest, fulls


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("official")
    keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
    sources, manifest, fulls = _checkpoint(root, keys)
    grid = tx.expert_tensor_grid(sources)
    receipt = tx.verify_official_shards(root, manifest, tx._shards(grid), model_id=IDENTITY["model_id"],
                                        revision=IDENTITY["revision"], workers=2)
    return root, grid, manifest, receipt, fulls


def test_cut_equals_the_layout_cut_of_the_registered_full_block(checkpoint):
    root, grid, _, _, fulls = checkpoint
    reader = tx._ShardReader(root)
    try:
        for key, tensors in grid.items():
            payloads = {role: reader.read(record) for role, record in tensors.items()}
            cut = tx.cut_rank_blocks(payloads, tensors, range(4))
            for rank in range(4):
                assert cut[rank][0] == LAYOUT.block(fulls[key], rank)
                w2 = cut[rank][1][2]
                begin, count = LAYOUT.rows("w2", rank)
                assert (w2["role"], w2["shape"], w2["sources"][0]["offset"]) == (
                    "w2_weight_fp4", [count, 2304], tensors["w2.weight"].offset + begin * 1152)
    finally:
        reader.close()


def test_packages_from_safetensors_are_verified_and_resume(checkpoint, tmp_path):
    root, grid, _, receipt, fulls = checkpoint
    outputs = {rank: tmp_path / f"rank{rank}" for rank in range(4)}
    results = tx.derive_tp4_expert_packages(root, grid, outputs, shard_receipt=receipt, identity=IDENTITY,
                                            workspace_bytes=WORKSPACE, workers=2, direct_io=False,
                                            checkpoint_blocks=1)
    for rank in range(4):
        value = results[rank]
        verify_execution_package(outputs[rank])
        assert (value["kernel_id"], value["quantization_id"], value["arena_slot_bytes"],
                value["owner"], value["workspace"]["bytes_per_token"]) == (
            LAYOUT.kernel_id, "fp4-e2m1-ue8m0-group32-v1", 5_050_368, f"rank{rank}", WORKSPACE)
        pack = (outputs[rank] / "experts.pack").read_bytes()
        for position, key in enumerate(fulls):
            assert pack[position * LAYOUT.slot_bytes:(position + 1) * LAYOUT.slot_bytes] == \
                LAYOUT.block(fulls[key], rank)
        assert tx.verify_tp4_expert_package(outputs[rank], rank, root, grid, shard_receipt=receipt,
                                            identity=IDENTITY, workspace_bytes=WORKSPACE,
                                            workers=2)["verified"]
    # An interrupted run (simulated by a crash after the second checkpoint) resumes identically.
    crashed = {2: tmp_path / "crash2"}
    calls = []

    def stop(state):
        calls.append(state)
        if state["blocks_done"] == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        tx.derive_tp4_expert_packages(root, grid, crashed, shard_receipt=receipt, identity=IDENTITY,
                                      workspace_bytes=WORKSPACE, workers=1, direct_io=False,
                                      checkpoint_blocks=1, progress=stop)
    resumed = tx.derive_tp4_expert_packages(root, grid, crashed, shard_receipt=receipt, identity=IDENTITY,
                                            workspace_bytes=WORKSPACE, workers=1, direct_io=False,
                                            checkpoint_blocks=1)
    assert resumed[2] == results[2]


def test_shard_verification_and_identity_fail_closed(checkpoint, tmp_path):
    root, grid, manifest, receipt, _ = checkpoint
    shard = sorted(manifest)[0]
    with pytest.raises(MirageError):
        tx.verify_official_shards(root, {shard: dict(manifest[shard], sha256="0" * 64)}, [shard],
                                  model_id="m", revision="r")
    with pytest.raises(MirageError):
        tx.verify_official_shards(root, {}, [shard], model_id="m", revision="r")
    changed = json.loads(json.dumps(receipt))
    changed["files"][shard]["identity"]["mtime_ns"] += 1
    with pytest.raises(MirageError):
        tx.derive_tp4_expert_packages(root, grid, {0: tmp_path / "x"}, shard_receipt=changed,
                                      identity=IDENTITY, workspace_bytes=WORKSPACE)
    with pytest.raises(MirageError):
        tx.derive_tp4_expert_packages(root, grid, {4: tmp_path / "y"}, shard_receipt=receipt,
                                      identity=IDENTITY, workspace_bytes=WORKSPACE)


def test_grid_rejects_wrong_shapes(checkpoint):
    _, grid, *_ = checkpoint
    record = grid[(0, 0)]["w1.scale"]
    bad = SimpleNamespace(role="w1.scale", expert=ExpertKey(0, 0),
                          tensor=TensorRecord(record.name, record.shard, record.offset,
                                              record.storage_bytes, "F8_E4M3", record.shape,
                                              "routed_expert", ExpertKey(0, 0)))
    with pytest.raises(MirageError):
        tx.expert_tensor_grid([bad])


def test_cli_verifies_shards_then_derives_and_verifies_from_the_checkpoint(checkpoint, tmp_path, monkeypatch,
                                                                         capsys):
    import sys
    from runtime.experiments.deepseek_v41.nvfp4 import colsplit as cli
    root, grid, manifest, _, fulls = checkpoint
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    identity = dict(IDENTITY, source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
    monkeypatch.setattr(cli, "tp4_official_experts", lambda source, path: (grid, identity, manifest))

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["colsplit", *arguments])
        cli.main()
        return json.loads(capsys.readouterr().out)

    common = ["--source", str(root), "--manifest", str(manifest_path)]
    receipt = tmp_path / "shards.json"
    assert run("verify-official-shards", *common, "--output", str(receipt))["shards"] == 2
    summary = run("derive-colsplit4", *common, "--shard-receipt", str(receipt), "--rank", "1",
                  "--rank", "3", "--output-root", str(tmp_path / "out"), "--buffered-io",
                  "--reserve-gib", "0", "--workers", "2")
    assert sorted(summary["ranks"]) == ["1", "3"]
    pack = (tmp_path / "out/rank3/experts.pack").read_bytes()
    assert pack[:LAYOUT.slot_bytes] == LAYOUT.block(fulls[(0, 0)], 3)
    assert run("verify-colsplit4", *common, "--shard-receipt", str(receipt), "--rank", "3",
               "--package", str(tmp_path / "out/rank3"), "--workers", "2")["verified"] is True
