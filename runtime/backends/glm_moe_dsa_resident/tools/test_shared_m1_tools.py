"""Host-only regression checks for the standalone shared acceptance tools."""

import json
from pathlib import Path

import pytest
from compare_shared_m1 import ComparisonError, canonical, compare, digest
from shared_m1_oracle import (
    MODEL_ID,
    MODEL_REVISION,
    OUTPUT_BYTES,
    REFERENCE_IMAGE_ID,
    SOURCE_HASHES,
    VLLM_REVISION,
    AotFreezeError,
    source_shard,
)


def test_offline_source_allows_hf_blob_links_but_not_index_traversal(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"fixture")
    (snapshot / "model.safetensors").symlink_to(blob)
    assert source_shard(snapshot, "model.safetensors") == blob
    for name in ("", ".", "..", "../blob", "/blob", "a\\b"):
        with pytest.raises(AotFreezeError):
            source_shard(snapshot, name)


def write_result(root: Path, *, oracle: bool, fixture: str):
    root.mkdir()
    report = {
        "schema_version": 1,
        "kind": "mirage-glm-shared-m1-upstream-oracle"
        if oracle
        else "mirage-glm-shared-m1-native-result",
        "fixture_sha256": fixture,
        "artifacts": {},
    }
    for role, size in OUTPUT_BYTES.items():
        payload = bytes(size)
        filename = f"{role}.raw"
        (root / filename).write_bytes(payload)
        report["artifacts"][role] = {
            "file": filename,
            "bytes": size,
            "sha256": digest(payload),
        }
    if oracle:
        report.update(
            model_id=MODEL_ID,
            revision=MODEL_REVISION,
            layer_id=3,
            vllm_revision=VLLM_REVISION,
            reference_image_id=REFERENCE_IMAGE_ID,
            source_sha256=SOURCE_HASHES,
            bitwise_repeatable=True,
            source_to_final_operand_equality=True,
            independent_loads=2,
        )
    else:
        report.update(
            workspace_bytes=16896,
            traced_nontraced_equal=True,
            glue_source_sha256="1" * 64,
            glue_cubin_sha256="2" * 64,
        )
    filename = root / ("oracle.json" if oracle else "result.json")
    filename.write_bytes(canonical(report))
    return report, filename


def test_comparison_rejects_short_tma_nonfinite_and_unbound_evidence(tmp_path):
    fixture = "a" * 64
    native, oracle = tmp_path / "native", tmp_path / "oracle"
    report, metadata = write_result(native, oracle=False, fixture=fixture)
    write_result(oracle, oracle=True, fixture=fixture)
    assert compare(native, oracle, fixture)["passed"]
    with pytest.raises(ComparisonError):
        compare(native, oracle, "b" * 64)

    original = metadata.read_bytes()
    report["artifacts"]["activation_scale_i32"]["bytes"] = 52
    metadata.write_bytes(canonical(report))
    with pytest.raises(ComparisonError, match="descriptor"):
        compare(native, oracle, fixture)
    metadata.write_bytes(original)

    report = json.loads(original)
    payload = b"\xc0\x7f" + bytes(OUTPUT_BYTES["activation_bf16"] - 2)
    (native / "activation_bf16.raw").write_bytes(payload)
    report["artifacts"]["activation_bf16"]["sha256"] = digest(payload)
    metadata.write_bytes(canonical(report))
    result = compare(native, oracle, fixture)
    assert not result["passed"]
    assert not result["stages"]["activation_bf16"]["all_finite"]
