"""Tiny synthetic acquisition only: these bytes are never NVIDIA qualification evidence.

Private fixture authority/digest patches exercise the production gate authentication,
file verification, hashing and filesystem workflow without admitting model payloads.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mirage.errors import MirageError
from runtime.experiments.deepseek_v41.nvfp4 import acquire


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


class Response(io.BytesIO):
    def __init__(self, raw, *, status=200, headers=None, interrupted=False):
        super().__init__(raw)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(raw))}
        self.interrupted = interrupted

    def read(self, size=-1):
        if self.interrupted and self.tell() == len(self.getvalue()):
            raise OSError("synthetic interrupted connection")
        return super().read(size)


@pytest.fixture
def tiny(tmp_path):
    shard = "model-00001-of-00001.safetensors"
    header = encoded({"synthetic": True})
    blobs = {
        "config.json": encoded({"synthetic": "config"}),
        "hf_quant_config.json": encoded({"synthetic": "quantization"}),
        "model.safetensors.index.json": encoded({"synthetic": "index"}),
        shard: len(header).to_bytes(8, "little") + header + b"tiny synthetic tensor payload",
    }
    files = {name: {"bytes": len(raw)} for name, raw in blobs.items()}
    tree = [{"path": shard, "size": len(blobs[shard]),
             "lfs": {"oid": digest(blobs[shard]), "size": len(blobs[shard])}}]
    metadata = encoded({"model_id": acquire.MODEL_ID, "revision": acquire.REVISION,
                        "payload_verified": False, "files": files})
    controller = {**acquire._CONTROLLER_FIELDS, "exact_headers": 1,
                  "index_sha256": digest(blobs["model.safetensors.index.json"]),
                  "controller_source_receipt_sha256": digest(metadata)}
    root = tmp_path / "synthetic-authority"
    (root / "source-metadata").mkdir(parents=True)
    controller_raw, tree_raw = encoded(controller), encoded(tree)
    (root / "task-1-controller-provenance.json").write_bytes(controller_raw)
    (root / "source-tree.json").write_bytes(tree_raw)
    (root / "source-metadata" / "receipt.json").write_bytes(metadata)
    pins = {
        "SHARD_COUNT": 1,
        "CONFIG_CANONICAL_SHA256": digest(blobs["config.json"]),
        "QUANTIZATION_METADATA_SHA256": digest(blobs["hf_quant_config.json"]),
        "ORIGINAL_INDEX_SHA256": digest(blobs["model.safetensors.index.json"]),
        "SHARD_HEADERS_SHA256": {shard: digest(header)},
        "CONTROLLER_PROVENANCE_SHA256": digest(controller_raw),
        "SOURCE_TREE_SHA256": digest(tree_raw),
        "SOURCE_METADATA_SHA256": digest(metadata),
        "CONTROLLER_SOURCE_RECEIPT_SHA256": digest(metadata),
        "_CONTROLLER_FIELDS": controller,
    }
    output = tmp_path / "source"
    output.mkdir()
    gate = {"qualified": True, "task2_commit": "8310200", "hardware_runtime_sm": "sm_121",
            "shard_headers_sha256": pins["SHARD_HEADERS_SHA256"],
            "controller_provenance_sha256": pins["CONTROLLER_PROVENANCE_SHA256"],
            "controller_source_receipt_sha256": pins["SOURCE_METADATA_SHA256"],
            "source_tree_sha256": pins["SOURCE_TREE_SHA256"],
            "source_metadata_sha256": pins["SOURCE_METADATA_SHA256"]}
    (output / "task2-gate.json").write_bytes(encoded(gate))
    requests = []
    replies = {}

    def open_response(request, timeout):
        name = request.full_url.rsplit("/", 1)[-1]
        requests.append((name, request.get_header("Range")))
        if name in replies:
            return replies.pop(name)
        start = int(request.get_header("Range").split("=")[1][:-1]) if request.get_header("Range") else 0
        raw = blobs[name][start:]
        headers = {"Content-Length": str(len(raw))}
        if start:
            headers["Content-Range"] = f"bytes {start}-{len(blobs[name]) - 1}/{len(blobs[name])}"
        return Response(raw, status=206 if start else 200, headers=headers)

    with patch.multiple(acquire, **pins), patch.object(acquire, "_authority_root", return_value=root), \
            patch.object(acquire, "urlopen", side_effect=open_response), \
            patch.object(acquire, "_verify_pinned_file", wraps=acquire._verify_pinned_file) as verify:
        yield output, blobs, requests, replies, verify


def run(tiny):
    return acquire.acquire(acquire.REVISION, tiny[0], endpoint="https://synthetic.invalid")


def assert_complete(tiny, receipt):
    output, blobs, _, _, verify = tiny
    assert {item["path"] for item in receipt["files"]} == set(blobs)
    for item in receipt["files"]:
        assert (output / item["path"]).read_bytes() == blobs[item["path"]]
        assert item["sha256"] == digest(blobs[item["path"]])
        assert item["bytes"] == len(blobs[item["path"]])
    assert receipt["payload_verified"] is True
    assert json.loads((output / "acquisition.json").read_bytes()) == receipt
    expected = acquire._authoritative_files()
    assert all(call.args[2] == expected[call.args[1]] for call in verify.call_args_list)
    assert set(blobs) <= {call.args[1] for call in verify.call_args_list}


@pytest.mark.parametrize("name", ["config.json", "hf_quant_config.json",
    "model.safetensors.index.json", "model-00001-of-00001.safetensors"])
def test_verified_file_returns_raw_digest_of_real_bytes(tiny, name):
    output, blobs, _, _, _ = tiny
    raw = blobs[name]
    if name in ("config.json", "hf_quant_config.json"):
        # Canonically identical metadata must return its raw file identity,
        # rather than the canonical authority digest.
        raw = json.dumps(json.loads(raw), indent=2).encode() + b"\n"
        assert digest(raw) != digest(blobs[name])
    path = output / name
    path.write_bytes(raw)
    expected = {**acquire._authoritative_files()[name], "bytes": len(raw)}
    assert acquire._verify_pinned_file(path, name, expected) == digest(raw)


@pytest.mark.parametrize("fault,message", [
    ("extent", "source extent differs"),
    ("config", "config does not match pinned source"),
    ("quantization", "quantization metadata does not match pinned source"),
    ("index", "index differs from pinned original index"),
    ("lfs", "LFS object differs from pinned source"),
    ("header", "shard header differs from pinned source"),
])
def test_verified_digest_is_not_returned_for_rejected_bytes(tiny, fault, message):
    output, blobs, _, _, _ = tiny
    name = {"config": "config.json", "quantization": "hf_quant_config.json",
            "index": "model.safetensors.index.json"}.get(
                fault, "model-00001-of-00001.safetensors")
    raw = blobs[name]
    expected = dict(acquire._authoritative_files()[name])
    if fault == "extent":
        raw += b"!"
    elif fault in ("config", "quantization"):
        raw = raw.replace(b"synthetic", b"corrupted")
    elif fault == "header":
        # Authenticate this test object's complete bytes, then independently
        # require the pinned header. This isolates the retained header check.
        raw = raw[:8] + raw[8:].replace(b"synthetic", b"corrupted")
        expected["lfs_oid"] = digest(raw)
    else:
        raw = raw[:-1] + b"!"
    path = output / name
    path.write_bytes(raw)
    with pytest.raises(MirageError, match=message):
        acquire._verify_pinned_file(path, name, expected)


def test_interruption_reuses_verified_metadata_and_resumes_later_file(tiny):
    output, blobs, requests, replies, verify = tiny
    name = "hf_quant_config.json"
    prefix = blobs[name][:7]
    replies[name] = Response(prefix, headers={"Content-Length": str(len(blobs[name]))}, interrupted=True)
    with pytest.raises(MirageError, match="interrupted"):
        run(tiny)
    assert (output / "config.json").read_bytes() == blobs["config.json"]
    assert (output / (name + ".partial")).read_bytes() == prefix
    assert not (output / name).exists()
    assert not (output / "acquisition.json").exists()
    requests.clear()
    receipt = run(tiny)
    assert requests[0] == (name, "bytes=7-")
    assert all(name != "config.json" for name, _ in requests)
    assert sum(call.args[1] == "config.json" for call in verify.call_args_list) == 2
    assert next(item for item in receipt["files"] if item["path"] == name)["resumed"] is True
    assert_complete(tiny, receipt)


def test_complete_partial_is_verified_and_promoted_without_request(tiny):
    output, blobs, requests, _, verify = tiny
    (output / "config.json.partial").write_bytes(blobs["config.json"])
    receipt = run(tiny)
    assert all(name != "config.json" for name, _ in requests)
    assert not (output / "config.json.partial").exists()
    assert any(call.args[0].name == "config.json.partial" for call in verify.call_args_list)
    assert receipt["files"][0]["resumed"] is True
    assert_complete(tiny, receipt)


def test_truncated_response_keeps_partial_without_final_or_receipt(tiny):
    output, blobs, _, replies, _ = tiny
    replies["config.json"] = Response(blobs["config.json"][:4], headers={"Content-Length": str(len(blobs["config.json"]))})
    with pytest.raises(MirageError):
        run(tiny)
    assert (output / "config.json.partial").read_bytes() == blobs["config.json"][:4]
    assert not (output / "config.json").exists()
    assert not (output / "acquisition.json").exists()
    assert_complete(tiny, run(tiny))


@pytest.mark.parametrize("kind", ["final", "partial"])
def test_corrupt_completed_bytes_are_preserved_and_rejected(tiny, kind):
    output, blobs, requests, _, _ = tiny
    name = next(name for name in blobs if name.endswith(".safetensors"))
    target = output / (name + (".partial" if kind == "partial" else ""))
    bad = blobs[name][:-1] + b"!"
    target.write_bytes(bad)
    with pytest.raises(MirageError, match="LFS object differs"):
        run(tiny)
    assert target.read_bytes() == bad
    assert not (output / "acquisition.json").exists()
    assert all(request_name != name for request_name, _ in requests)
    if kind == "partial":
        assert not (output / name).exists()


def test_failed_download_hash_never_publishes_final(tiny):
    output, blobs, _, replies, _ = tiny
    name = next(name for name in blobs if name.endswith(".safetensors"))
    bad = blobs[name][:-1] + b"!"
    replies[name] = Response(bad)
    with pytest.raises(MirageError, match="LFS object differs"):
        run(tiny)
    assert (output / (name + ".partial")).read_bytes() == bad
    assert not (output / name).exists()
    assert not (output / "acquisition.json").exists()


@pytest.mark.parametrize("status,range_value,length", [
    (200, None, "17"), (206, "bytes 2-20/22", "19"),
    (206, "bytes 5-20/23", "16"), (206, "bytes 5-20/22", "16"),
    (206, "bytes 5-21/22", "16"), (206, "invalid", "17"),
])
def test_invalid_range_never_appends(tiny, status, range_value, length):
    output, blobs, _, replies, _ = tiny
    name = "config.json"
    assert len(blobs[name]) == 22
    prefix = blobs[name][:5]
    (output / (name + ".partial")).write_bytes(prefix)
    headers = {"Content-Length": length}
    if range_value:
        headers["Content-Range"] = range_value
    replies[name] = Response(blobs[name][5:], status=status, headers=headers)
    with pytest.raises(MirageError, match="interrupted"):
        run(tiny)
    assert (output / (name + ".partial")).read_bytes() == prefix
    assert not (output / name).exists()
    assert not (output / "acquisition.json").exists()


@pytest.mark.parametrize("length", [None, "garbage", "1"])
def test_initial_content_length_must_match_pinned_extent(tiny, length):
    output, blobs, _, replies, _ = tiny
    headers = {"Unrelated": "header"}
    if length is not None:
        headers["Content-Length"] = length
    replies["config.json"] = Response(blobs["config.json"], headers=headers)
    with pytest.raises(MirageError):
        run(tiny)
    assert not (output / "config.json").exists()
    assert not (output / "acquisition.json").exists()


def test_completed_receipt_preserves_resumed_history_and_bytes(tiny):
    output, blobs, requests, _, _ = tiny
    (output / "config.json.partial").write_bytes(blobs["config.json"][:5])
    first = run(tiny)
    assert first["files"][0]["resumed"] is True
    path = output / "acquisition.json"
    raw, stat = path.read_bytes(), path.stat()
    requests.clear()
    assert run(tiny) == first
    assert path.read_bytes() == raw
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    assert not requests


@pytest.mark.parametrize("mutation", ["foreign", "missing", "duplicate", "extra", "unsafe"])
def test_receipt_file_set_rejected_before_payload_reads(tiny, mutation):
    output, _, _, _, _ = tiny
    receipt = run(tiny)
    if mutation in ("foreign", "unsafe"):
        receipt["files"][0]["path"] = "/foreign/source" if mutation == "foreign" else "../foreign"
    elif mutation == "missing":
        receipt["files"].pop()
    elif mutation == "duplicate":
        receipt["files"][0] = receipt["files"][1]
    else:
        receipt["files"].append({"path": "foreign"})
    (output / "acquisition.json").write_bytes(encoded(receipt))
    original_read = Path.read_bytes
    allowed = {"acquisition.json", "task2-gate.json", "task-1-controller-provenance.json", "source-tree.json", "receipt.json"}
    def guard(path):
        assert path.name in allowed, f"receipt consumed payload before checking file set: {path}"
        return original_read(path)
    with patch.object(Path, "read_bytes", guard), patch.object(acquire, "_sha", wraps=acquire._sha) as sha:
        with pytest.raises(MirageError, match="file set differs"):
            run(tiny)
        assert all(call.args[0].name == "task2-gate.json" for call in sha.call_args_list)


@pytest.mark.parametrize("field,value", [("lfs_oid", "foreign"), ("bytes", 1), ("sha256", "foreign"), ("resumed", "yes")])
def test_prior_file_identity_must_match_authority_and_payload(tiny, field, value):
    output, _, _, _, _ = tiny
    receipt = run(tiny)
    receipt["files"][-1][field] = value
    (output / "acquisition.json").write_bytes(encoded(receipt))
    with pytest.raises(MirageError):
        run(tiny)


def test_gate_authentication_precedes_consuming_receipt(tiny):
    output, _, _, _, _ = tiny
    gate = json.loads((output / "task2-gate.json").read_bytes())
    gate["source_tree_sha256"] = "foreign"
    (output / "task2-gate.json").write_bytes(encoded(gate))
    (output / "acquisition.json").write_bytes(b"invalid receipt")
    with pytest.raises(MirageError, match="source_tree_sha256 is not bound"):
        run(tiny)


def test_http_error_retains_partial_for_correct_range_on_retry(tiny):
    output, blobs, requests, _, _ = tiny
    prefix = blobs["config.json"][:5]
    (output / "config.json.partial").write_bytes(prefix)
    from urllib.error import HTTPError
    with patch.object(acquire, "urlopen", side_effect=HTTPError("synthetic", 503, "interrupted", {}, None)):
        with pytest.raises(MirageError, match="interrupted"):
            run(tiny)
    assert (output / "config.json.partial").read_bytes() == prefix
    assert not (output / "config.json").exists()
    assert not (output / "acquisition.json").exists()
    receipt = run(tiny)
    assert requests[0] == ("config.json", "bytes=5-")
    assert_complete(tiny, receipt)


def test_forged_receipt_digest_cannot_admit_mutated_payload(tiny):
    output, blobs, requests, _, _ = tiny
    receipt = run(tiny)
    name = receipt["files"][-1]["path"]
    bad = blobs[name][:-1] + b"!"
    (output / name).write_bytes(bad)
    receipt["files"][-1]["sha256"] = digest(bad)
    raw = encoded(receipt)
    (output / "acquisition.json").write_bytes(raw)
    requests.clear()
    with pytest.raises(MirageError, match="LFS object differs"):
        run(tiny)
    assert (output / name).read_bytes() == bad
    assert (output / "acquisition.json").read_bytes() == raw
    assert not requests


@pytest.mark.parametrize("field", ["schema_version", "kind", "source_tree", "model_id", "revision",
    "payload_verified", "gate_sha256", "controller_provenance_sha256", "controller_source_receipt_sha256",
    "source_tree_sha256", "source_metadata_sha256", "disk"])
def test_prior_receipt_authority_identity_is_required(tiny, field):
    output, _, requests, _, _ = tiny
    receipt = run(tiny)
    receipt[field] = "foreign"
    raw = encoded(receipt)
    (output / "acquisition.json").write_bytes(raw)
    requests.clear()
    with pytest.raises(MirageError):
        run(tiny)
    assert (output / "acquisition.json").read_bytes() == raw
    assert not requests


def test_oversized_partial_is_preserved_without_request(tiny):
    output, blobs, requests, _, _ = tiny
    bad = blobs["config.json"] + b"extra"
    (output / "config.json.partial").write_bytes(bad)
    with pytest.raises(MirageError, match="partial source extent exceeds"):
        run(tiny)
    assert (output / "config.json.partial").read_bytes() == bad
    assert not (output / "config.json").exists()
    assert not (output / "acquisition.json").exists()
    assert not requests


def test_complete_receipt_revalidates_all_actual_payloads(tiny):
    output, blobs, requests, _, verify = tiny
    receipt = run(tiny)
    verify.reset_mock()
    requests.clear()
    assert run(tiny) == receipt
    assert {call.args[1] for call in verify.call_args_list} == set(blobs)
    assert not requests


@pytest.mark.parametrize("path", [None, [], {}])
def test_non_string_receipt_paths_are_rejected(tiny, path):
    output, _, _, _, _ = tiny
    receipt = run(tiny)
    receipt["files"][0]["path"] = path
    (output / "acquisition.json").write_bytes(encoded(receipt))
    with pytest.raises(MirageError, match="file set differs"):
        run(tiny)
