from __future__ import annotations

import json
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from mirage.cli import build_parser
from mirage.errors import MirageError
from mirage.hf_inspection import _request, inspect_hf_model
from mirage.hf_snapshot import freeze_hf_snapshot
from mirage.inspection import compare_models, inspect_model, verify_model_inspection


def write_model(
    root: Path,
    *,
    router_payload: bytes = b"router00",
    expert_payload: bytes = b"ex",
    shape_overrides: dict[str, list[int]] | None = None,
) -> None:
    root.mkdir()
    config = {
        "architectures": ["TestMoEForCausalLM"],
        "model_type": "test_moe",
        "quantization_config": {
            "quant_method": "test_quant",
            "scope": "routed_experts_only",
        },
        "text_config": {
            "num_hidden_layers": 4,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
        },
    }
    (root / "config.json").write_text(json.dumps(config))

    payloads = {
        "model.layers.3.mlp.gate.weight": ("BF16", router_payload),
        "model.layers.3.mlp.experts.0.down_proj.weight": ("U8", expert_payload),
        "model.layers.3.mlp.experts.1.down_proj.weight": ("U8", expert_payload),
        "model.layers.3.mlp.shared_experts.down_proj.weight": ("BF16", b"shar"),
        "model.embed_tokens.weight": ("BF16", b"embe"),
        "model.layers.4.mlp.gate.weight": ("BF16", b"auxr"),
        "model.layers.4.mlp.experts.0.down_proj.weight": ("U8", b"auxe"),
    }
    offset = 0
    header: dict[str, object] = {}
    data = bytearray()
    shape_overrides = shape_overrides or {}
    for name, (dtype, payload) in payloads.items():
        element_bytes = 2 if dtype == "BF16" else 1
        header[name] = {
            "dtype": dtype,
            "shape": shape_overrides.get(name, [len(payload) // element_bytes]),
            "data_offsets": [offset, offset + len(payload)],
        }
        data.extend(payload)
        offset += len(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    shard = "model-00001-of-00001.safetensors"
    (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    index = {
        "metadata": {"total_size": len(data)},
        "weight_map": {name: shard for name in payloads},
    }
    (root / "model.safetensors.index.json").write_text(json.dumps(index))


class InspectionTest(unittest.TestCase):
    def test_local_inspection_must_equal_portable_expected_report(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(root)
            expected = inspect_model(root).to_dict()
            expected["model_id"] = "owner/model"
            expected["revision"] = "revision"
            expected["root"] = "hf://owner/model@revision"
            report = Path(raw) / "expected.json"
            report.write_text(json.dumps(expected))
            result = verify_model_inspection(root, report)
            self.assertEqual(result.source, expected["root"])
            self.assertNotIn(str(root), json.dumps(result.to_dict()))

            expected["layout_sha256"] = "0" * 64
            report.write_text(json.dumps(expected))
            with self.assertRaisesRegex(MirageError, "layout_sha256"):
                verify_model_inspection(root, report)

    def test_snapshot_receipt_uses_mirror_only_as_transport(self) -> None:
        revision = "a" * 40
        files = {
            "LICENSE": b"license",
            "README.md": b"readme",
            "chat_template.jinja": b"template",
            "config.json": b"{}",
            "generation_config.json": b"{}",
            "model.safetensors.index.json": b"{}",
            "tokenizer.json": b"{}",
            "tokenizer_config.json": b"{}",
        }
        siblings = [
            {
                "rfilename": path,
                "blobId": f"{index + 1:040x}",
                "size": len(payload),
            }
            for index, (path, payload) in enumerate(files.items())
        ]
        siblings.append(
            {
                "rfilename": "model.safetensors",
                "blobId": "f" * 40,
                "size": 16,
                "lfs": {"size": 16, "sha256": "e" * 64},
            }
        )
        metadata = json.dumps(
            {
                "sha": revision,
                "modelId": "owner/model",
                "cardData": {"license": "other"},
                "siblings": siblings,
            }
        ).encode()
        observed: list[str] = []

        def fake_request(url: str, **kwargs: object) -> bytes:
            observed.append(url)
            if "/api/models/" in url:
                return metadata
            filename = url.rsplit("/", 1)[-1]
            return files[filename]

        with patch("mirage.hf_snapshot._request", side_effect=fake_request):
            receipt = freeze_hf_snapshot(
                "owner/model",
                revision,
                endpoint="https://hf-mirror.example/",
            )
        value = receipt.to_dict()
        self.assertEqual(receipt.file_count, 9)
        self.assertEqual(receipt.repository_bytes, sum(map(len, files.values())) + 16)
        self.assertEqual(len(receipt.content_identities), 8)
        self.assertEqual(value["source"], f"hf://owner/model@{revision}")
        self.assertNotIn("hf-mirror", json.dumps(value))
        self.assertTrue(
            all(url.startswith("https://hf-mirror.example/") for url in observed)
        )

    def test_snapshot_receipt_rejects_revision_drift(self) -> None:
        metadata = json.dumps(
            {
                "sha": "b" * 40,
                "modelId": "owner/model",
                "siblings": [
                    {"rfilename": "config.json", "blobId": "c" * 40, "size": 2}
                ],
            }
        ).encode()
        with (
            patch("mirage.hf_snapshot._request", return_value=metadata),
            self.assertRaisesRegex(MirageError, "revision drift"),
        ):
            freeze_hf_snapshot("owner/model", "a" * 40)

    def test_remote_transport_follows_308_and_preserves_range(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/redirect":
                    self.send_response(308)
                    self.send_header("Location", "/blob")
                    self.end_headers()
                    return
                if self.path == "/blob" and self.headers.get("Range") == "bytes=0-7":
                    self.send_response(206)
                    self.send_header("Content-Range", "bytes 0-7/16")
                    self.send_header("Content-Length", "8")
                    self.end_headers()
                    self.wfile.write(b"01234567")
                    return
                self.send_error(400)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/redirect"
            self.assertEqual(_request(url, byte_range=(0, 7)), b"01234567")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_cli_can_emit_checked_tensor_records(self) -> None:
        parser = build_parser()
        local = parser.parse_args(
            ["inspect-model", "--model", "/tmp/model", "--include-tensors"]
        )
        remote = parser.parse_args(
            [
                "inspect-hf-model",
                "--repo",
                "owner/model",
                "--revision",
                "abc",
                "--hf-endpoint",
                "https://hf-mirror.com/",
                "--include-tensors",
            ]
        )
        self.assertTrue(local.include_tensors)
        self.assertTrue(remote.include_tensors)
        self.assertEqual(remote.hf_endpoint, "https://hf-mirror.com/")

    def test_inspects_tensor_classes_and_expert_layout(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(root)
            result = inspect_model(root)
        self.assertEqual(result.model_type, "test_moe")
        self.assertEqual(result.hidden_layers, 4)
        self.assertEqual(result.routed_experts, 2)
        self.assertEqual(result.category("router").tensor_count, 1)
        self.assertEqual(result.category("routed_expert").storage_bytes, 4)
        self.assertEqual(result.category("shared_expert").storage_bytes, 4)
        self.assertEqual(result.category("auxiliary_router").storage_bytes, 4)
        self.assertEqual(result.category("auxiliary_expert").storage_bytes, 4)
        self.assertEqual(len(result.expert_resident_bytes), 2)
        self.assertEqual(len(result.shard_file_bytes), 1)
        self.assertEqual(len(result.tensor_records), 7)
        serialized = result.to_dict(include_tensors=True)
        self.assertEqual(len(serialized["tensor_records"]), 7)
        expert_records = [
            item for item in result.tensor_records if item.category == "routed_expert"
        ]
        self.assertEqual({item.expert.expert_id for item in expert_records}, {0, 1})
        self.assertEqual(result.observed_storage_bytes, 28)
        self.assertEqual(result.warnings, ())
        self.assertEqual(len(result.router_content_sha256), 64)

    def test_compares_topology_router_and_compression(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            proxy_root = root / "proxy"
            target_root = root / "target"
            write_model(proxy_root, expert_payload=b"ex")
            write_model(target_root, expert_payload=b"expr")
            proxy = inspect_model(proxy_root)
            target = inspect_model(target_root)
            comparison = compare_models(proxy, target)
        self.assertTrue(comparison.topology_compatible)
        self.assertTrue(comparison.router_content_equal)
        self.assertEqual(comparison.routed_expert_storage_ratio, 0.5)
        self.assertEqual(comparison.issues, ())

    def test_router_hash_detects_content_difference(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first_root = root / "first"
            second_root = root / "second"
            write_model(first_root, router_payload=b"router00")
            write_model(second_root, router_payload=b"router01")
            first = inspect_model(first_root)
            second = inspect_model(second_root)
        self.assertNotEqual(first.router_content_sha256, second.router_content_sha256)

    def test_missing_shard_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(root)
            (root / "model-00001-of-00001.safetensors").unlink()
            with self.assertRaisesRegex(MirageError, "shard is missing"):
                inspect_model(root)

    def test_unindexed_header_tensor_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(root)
            index_path = root / "model.safetensors.index.json"
            index = json.loads(index_path.read_text())
            del index["weight_map"]["model.embed_tokens.weight"]
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(MirageError, "unindexed tensor"):
                inspect_model(root)

    def test_dtype_shape_storage_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(
                root,
                shape_overrides={"model.layers.3.mlp.gate.weight": [5]},
            )
            with self.assertRaisesRegex(MirageError, "does not match dtype/shape"):
                inspect_model(root)

    def test_remote_adapter_reads_only_headers_and_router_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "source"
            write_model(root)
            config = (root / "config.json").read_bytes()
            index = (root / "model.safetensors.index.json").read_bytes()
            shard_name = "model-00001-of-00001.safetensors"
            shard = (root / shard_name).read_bytes()

        def fake_get(url: str) -> bytes:
            return index if url.endswith("model.safetensors.index.json") else config

        def fake_range(url: str, start: int, end: int) -> tuple[bytes, int]:
            self.assertTrue(url.endswith(shard_name))
            return shard[start : end + 1], len(shard)

        with (
            patch("mirage.hf_inspection._http_get", side_effect=fake_get),
            patch("mirage.hf_inspection._http_range", side_effect=fake_range),
        ):
            result = inspect_hf_model("owner/model", "revision", workers=2)
        self.assertEqual(result.root, "hf://owner/model@revision")
        self.assertEqual(result.model_id, "owner/model")
        self.assertEqual(result.revision, "revision")
        self.assertEqual(result.category("router").storage_bytes, 8)
        self.assertEqual(len(result.router_content_sha256), 64)

    def test_remote_adapter_uses_alternate_transport_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "source"
            write_model(root)
            config = (root / "config.json").read_bytes()
            index = (root / "model.safetensors.index.json").read_bytes()
            shard_name = "model-00001-of-00001.safetensors"
            shard = (root / shard_name).read_bytes()

        observed: list[str] = []

        def fake_get(url: str) -> bytes:
            observed.append(url)
            return index if url.endswith("model.safetensors.index.json") else config

        def fake_range(url: str, start: int, end: int) -> tuple[bytes, int]:
            observed.append(url)
            return shard[start : end + 1], len(shard)

        with (
            patch("mirage.hf_inspection._http_get", side_effect=fake_get),
            patch("mirage.hf_inspection._http_range", side_effect=fake_range),
        ):
            result = inspect_hf_model(
                "owner/model",
                "revision",
                workers=2,
                endpoint="https://hf-mirror.example/base/",
            )
        self.assertEqual(result.root, "hf://owner/model@revision")
        self.assertTrue(observed)
        self.assertTrue(
            all(url.startswith("https://hf-mirror.example/base/") for url in observed)
        )

    def test_remote_adapter_rejects_endpoint_credentials(self) -> None:
        with self.assertRaisesRegex(MirageError, "without credentials"):
            inspect_hf_model(
                "owner/model",
                "revision",
                endpoint="https://token@example.invalid",
            )

    def test_remote_adapter_reuses_range_cache(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "source"
            cache = root / "cache"
            write_model(source)
            config = (source / "config.json").read_bytes()
            index = (source / "model.safetensors.index.json").read_bytes()
            shard_name = "model-00001-of-00001.safetensors"
            shard = (source / shard_name).read_bytes()

            def fake_get(url: str) -> bytes:
                return index if url.endswith("model.safetensors.index.json") else config

            def fake_range(url: str, start: int, end: int) -> tuple[bytes, int]:
                return shard[start : end + 1], len(shard)

            with (
                patch("mirage.hf_inspection._http_get", side_effect=fake_get) as get,
                patch(
                    "mirage.hf_inspection._http_range", side_effect=fake_range
                ) as ranges,
            ):
                inspect_hf_model("owner/model", "revision", cache_dir=cache)
                first_counts = (get.call_count, ranges.call_count)
                inspect_hf_model("owner/model", "revision", cache_dir=cache)
                self.assertEqual((get.call_count, ranges.call_count), first_counts)


if __name__ == "__main__":
    unittest.main()
