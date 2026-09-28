from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rope_table


CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
SOURCES = {
    "vllm/model_executor/layers/rotary_embedding/__init__.py":
        "f703d3f7ca6be6b41837d4a07a27b94d1442149554bb4f4837cd3722671a5bbd",
    "vllm/model_executor/layers/rotary_embedding/base.py":
        "c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5",
    "vllm/utils/torch_utils.py":
        "996a632d3c41d9fa0f64e9b0407010105fa320813472c376ec8d4071c7200192",
    "vllm/models/deepseek_v32/attention.py":
        "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
    "vllm/model_executor/custom_op.py":
        "967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f",
}


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fixture() -> tuple[bytes, dict[str, object]]:
    # Host file-contract fixture only: these are not native RoPE Oracle bytes.
    payload = struct.pack("<64H", *([0x3F80] * 32 + [0] * 32)) * 128
    return payload, {
        "schema_version": 1,
        "kind": "glm-moe-dsa-rope-table",
        "profile": "glm53-sm121-bf16-default-rope-v1",
        "target": {
            "model_id": "zai-org/GLM-5.3",
            "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
            "config_sha256": CONFIG_SHA256,
        },
        "generation": {
            "native_callable": "vllm.model_executor.layers.rotary_embedding.get_rope",
            "head_size": 64,
            "rotary_dim": 64,
            "max_position": 1048576,
            "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
            "main_is_neox_style": False,
            "indexer_is_neox_style": False,
            "dtype_argument": None,
            "dual_chunk_attention_config": None,
            "default_device": "cuda:0",
            "default_dtype": "bfloat16",
            "compute_dtype": "float32",
            "vllm_compilation_mode": "NONE",
            "vllm_cudagraph_mode": "NONE",
            "main_use_flashinfer": False,
            "indexer_use_flashinfer": False,
            "same_rope_object": True,
            "same_cos_sin_cache": True,
            "source_table_shape": [1048576, 64],
            "source_table_element_strides": [64, 1],
            "source_table_sha256": "d" * 64,
            "prefix_start": 0,
            "prefix_positions": 128,
            "rms_norm_eps": 1e-5,
            "indexer_layer_norm_eps": 1e-6,
            "rope_interleave": True,
            "indexer_rope_interleave": True,
            "qk_head_dim": 256,
            "qk_nope_head_dim": 192,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
        },
        "reference": {
            "vllm_revision": "487ecf187d3dfe74d2cf6119a92881dba403c219",
            "source_sha256": dict(SOURCES),
            "capture_tool_sha256": "a" * 64,
            "file_io_source_sha256": "b" * 64,
        },
        "environment": {
            "torch_version": "2.13.0+cu130",
            "torch_git_version": "c" * 40,
            "cuda_runtime_version": "13.0",
            "cuda_driver_version": 13000,
            "torch_build_config": "host fixture, not numerical evidence",
            "torch_build_config_sha256": sha256(
                b"host fixture, not numerical evidence"
            ),
            "vllm_version": "0.1.dev20051+g487ecf187",
            "cuda_device": "NVIDIA GB10",
            "cuda_capability": [12, 1],
        },
        "tensor": {
            "view_id": "resident.rope.cos_sin_cache",
            "file": "cos_sin_cache.bf16.bin",
            "dtype": "bf16",
            "shape": [128, 64],
            "element_strides": [64, 1],
            "bytes": 16384,
            "sha256": sha256(payload),
        },
    }


def write_fixture(root: Path, payload: bytes, receipt: dict[str, object]) -> str:
    root.mkdir(exist_ok=True)
    (root / "cos_sin_cache.bf16.bin").write_bytes(payload)
    raw = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    (root / "receipt.json").write_bytes(raw)
    return sha256(raw)


class RopeTableTests(unittest.TestCase):
    def verify(self, root: Path, digest: str, **overrides: object) -> object:
        arguments = {
            "expected_receipt_sha256": digest,
            "expected_config_sha256": CONFIG_SHA256,
            "max_positions": 128,
            **overrides,
        }
        return rope_table.validate_rope_table(root, **arguments)

    def test_validates_bound_host_files_without_torch_or_vllm(self) -> None:
        payload, receipt = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "table"
            digest = write_fixture(root, payload, receipt)
            verified = rope_table.validate_rope_table(
                root,
                expected_receipt_sha256=digest,
                expected_config_sha256=CONFIG_SHA256,
                max_positions=128,
            )
            self.assertEqual(verified, (payload, receipt))
            self.assertNotIn("torch", sys.modules)
            self.assertNotIn("vllm", sys.modules)

    def test_rejects_rehashed_receipts_with_wrong_contract(self) -> None:
        changes = (
            (("schema_version",), True),
            (("profile",), "other-profile"),
            (("target", "model_id"), "other/model"),
            (("target", "revision"), "0" * 40),
            (("target", "config_sha256"), "0" * 64),
            (("generation", "rms_norm_eps"), 1e-6),
            (("generation", "rope_parameters", "rope_theta"), 10000),
            (("generation", "rope_parameters", "rope_theta"), 8000000.0),
            (("generation", "default_device"), "cpu"),
            (("generation", "default_dtype"), "float32"),
            (("generation", "main_use_flashinfer"), True),
            (("generation", "same_cos_sin_cache"), 1),
            (("generation", "source_table_sha256"), "not-a-digest"),
            (("generation", "prefix_positions"), 64),
            (("reference", "vllm_revision"), "0" * 40),
            (("reference", "source_sha256", next(iter(SOURCES))), "0" * 64),
            (("environment", "cuda_capability"), [12, True]),
            (("environment", "cuda_runtime_version"), "12.8"),
            (("environment", "torch_build_config_sha256"), "0" * 64),
            (("tensor", "file"), "../cos_sin_cache.bf16.bin"),
            (("tensor", "file"), "/tmp/rope-table.bin"),
            (("tensor", "dtype"), "fp32"),
            (("tensor", "shape"), [64, 128]),
            (("tensor", "element_strides"), [1, 128]),
            (("tensor", "bytes"), 16384.0),
            (("tensor", "sha256"), "0" * 64),
        )
        for path, value in changes:
            with self.subTest(path=path, value=value):
                payload, receipt = fixture()
                cursor = receipt
                for key in path[:-1]:
                    cursor = cursor[key]
                cursor[path[-1]] = value
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary).resolve() / "table"
                    digest = write_fixture(root, payload, receipt)
                    with self.assertRaises(rope_table.RopeTableError):
                        rope_table.validate_rope_table(
                            root,
                            expected_receipt_sha256=digest,
                            expected_config_sha256=CONFIG_SHA256,
                            max_positions=128,
                        )

    def test_rejects_missing_extra_and_wrongly_typed_fields(self) -> None:
        objects = (
            (), ("target",), ("generation",),
            ("generation", "rope_parameters"), ("reference",),
            ("reference", "source_sha256"), ("environment",), ("tensor",),
        )
        for path in objects:
            for mutation in ("missing", "extra", "type"):
                with self.subTest(path=path, mutation=mutation):
                    payload, receipt = fixture()
                    cursor = receipt
                    for key in path:
                        cursor = cursor[key]
                    if mutation == "missing":
                        del cursor[next(iter(cursor))]
                    elif mutation == "extra":
                        cursor["unexpected"] = 1
                    elif path:
                        owner = receipt
                        for key in path[:-1]:
                            owner = owner[key]
                        owner[path[-1]] = []
                    else:
                        receipt = []
                    with tempfile.TemporaryDirectory() as temporary:
                        root = Path(temporary).resolve() / "table"
                        digest = write_fixture(root, payload, receipt)
                        with self.assertRaises(rope_table.RopeTableError):
                            self.verify(root, digest)

    def test_requires_external_identity_and_exact_prefix_request(self) -> None:
        requests = (
            {"expected_receipt_sha256": "0" * 64},
            {"expected_receipt_sha256": "G" * 64},
            {"expected_config_sha256": "0" * 64},
            {"max_positions": 64},
            {"max_positions": 0},
            {"max_positions": True},
            {"max_positions": 128.0},
            {"max_positions": 1048577},
        )
        payload, receipt = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "table"
            digest = write_fixture(root, payload, receipt)
            for request in requests:
                with self.subTest(request=request):
                    with self.assertRaises(rope_table.RopeTableError):
                        self.verify(root, digest, **request)

    def test_rejects_duplicate_fields_nonfinite_and_invalid_json(self) -> None:
        payload, receipt = fixture()
        raw = json.dumps(receipt).encode()
        invalid = (
            b'{"schema_version":1,' + raw[1:],
            raw.replace(b'"prefix_start": 0', b'"prefix_start": NaN'),
            raw.replace(b'"prefix_start": 0', b'"prefix_start": Infinity'),
            raw[:-1],
            b"\xff",
        )
        for value in invalid:
            with self.subTest(value=value[:48]):
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary).resolve() / "table"
                    write_fixture(root, payload, receipt)
                    (root / "receipt.json").write_bytes(value)
                    with self.assertRaises(rope_table.RopeTableError):
                        self.verify(root, sha256(value))

    def test_rejects_corrupt_truncated_oversized_or_nonregular_payload(self) -> None:
        for mutation in ("corrupt", "truncated", "oversized", "directory", "fifo"):
            with self.subTest(mutation=mutation):
                payload, receipt = fixture()
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary).resolve() / "table"
                    digest = write_fixture(root, payload, receipt)
                    path = root / "cos_sin_cache.bf16.bin"
                    path.unlink()
                    if mutation == "corrupt":
                        path.write_bytes(b"\x00" + payload[1:])
                    elif mutation == "truncated":
                        path.write_bytes(payload[:-1])
                    elif mutation == "oversized":
                        path.write_bytes(payload + b"\x00")
                    elif mutation == "directory":
                        path.mkdir()
                    else:
                        os.mkfifo(path)
                    with self.assertRaises(rope_table.RopeTableError):
                        self.verify(root, digest)

    def test_rejects_file_links_unknown_files_and_incomplete_directory(self) -> None:
        for filename in ("receipt.json", "cos_sin_cache.bf16.bin"):
            for mutation in ("symlink", "hardlink", "missing"):
                with self.subTest(filename=filename, mutation=mutation):
                    payload, receipt = fixture()
                    with tempfile.TemporaryDirectory() as temporary:
                        parent = Path(temporary).resolve()
                        root = parent / "table"
                        digest = write_fixture(root, payload, receipt)
                        path = root / filename
                        external = parent / "external"
                        path.rename(external)
                        if mutation == "symlink":
                            path.symlink_to(external)
                        elif mutation == "hardlink":
                            os.link(external, path)
                        with self.assertRaises(rope_table.RopeTableError):
                            self.verify(root, digest)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "table"
            digest = write_fixture(root, *fixture())
            (root / "extra").write_bytes(b"unexpected")
            with self.assertRaises(rope_table.RopeTableError):
                self.verify(root, digest)

    def test_rejects_directory_links_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary).resolve()
            root = parent / "table"
            digest = write_fixture(root, *fixture())
            (parent / "table-link").symlink_to(root, target_is_directory=True)
            (parent / "parent-link").symlink_to(parent, target_is_directory=True)
            (parent / "other").mkdir()
            for unsafe in (
                parent / "table-link", parent / "parent-link" / "table",
                parent / "other" / ".." / "table",
            ):
                with self.subTest(path=unsafe):
                    with self.assertRaises(rope_table.RopeTableError):
                        self.verify(unsafe, digest)

    def test_capture_rejects_inputs_without_importing_gpu_stack_or_publishing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary).resolve()
            config = parent / "config.json"
            config.write_bytes(b'{"model_type":"glm_moe_dsa"}\n')
            output = parent / "table"
            for invalid_config in (parent / "missing.json", config):
                with self.subTest(config=invalid_config):
                    with self.assertRaises(rope_table.RopeTableError):
                        rope_table.capture_rope_table(invalid_config, output)
                    self.assertFalse(output.exists())
            self.assertNotIn("torch", sys.modules)
            self.assertNotIn("vllm", sys.modules)

    def test_capture_rejects_unsafe_output_without_changing_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary).resolve()
            existing = parent / "existing"
            existing.mkdir()
            marker = existing / "keep"
            marker.write_bytes(b"user file")
            linked = parent / "linked"
            linked.symlink_to(existing, target_is_directory=True)
            for output in (existing, linked, parent / "elsewhere" / ".." / "new"):
                with self.subTest(output=output):
                    with self.assertRaises(rope_table.RopeTableError):
                        rope_table.capture_rope_table(parent / "missing.json", output)
            self.assertEqual(marker.read_bytes(), b"user file")
            self.assertEqual({path.name for path in parent.iterdir()}, {"existing", "linked"})

    def test_validate_cli_returns_bound_identity_and_rejects_wrong_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "table"
            payload, receipt = fixture()
            digest = write_fixture(root, payload, receipt)
            command = [
                sys.executable, "-B", str(Path(rope_table.__file__).resolve()), "validate",
                "--artifact-dir", str(root), "--expected-config-sha256", CONFIG_SHA256,
                "--max-positions", "128", "--expected-receipt-sha256",
            ]
            result = subprocess.run(command + [digest], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {
                "status": "verified", "receipt_sha256": digest,
                "payload_sha256": sha256(payload), "shape": [128, 64],
                "profile": "glm53-sm121-bf16-default-rope-v1",
            })
            failed = subprocess.run(command + ["0" * 64], capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(failed.stdout, "")
            self.assertIn("receipt hash differs", failed.stderr)


if __name__ == "__main__":
    unittest.main()
