from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

FIXTURE_DIR = Path(__file__).parent
sys.path.insert(0, str(FIXTURE_DIR))

import freezer


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class BridgeFixtureFreezerTests(unittest.TestCase):
    def _capture(self) -> dict[str, freezer.CapturedTensor]:
        weights = struct.pack("<8f", *([0.3125] * 8))
        return {
            "ffn_input": freezer.CapturedTensor(
                "bf16", (1, 6144), (6144, 1), bytes(6144 * 2)
            ),
            "router_logits": freezer.CapturedTensor(
                "fp32", (1, 256), (256, 1), bytes(256 * 4)
            ),
            "route_ids": freezer.CapturedTensor(
                "int32",
                (1, 8),
                (8, 1),
                struct.pack("<8i", *freezer.OFFICIAL_LAYER3_ROUTE_IDS),
            ),
            "route_weights": freezer.CapturedTensor("fp32", (1, 8), (8, 1), weights),
            "routed_output": freezer.CapturedTensor(
                "bf16", (1, 6144), (6144, 1), bytes(6144 * 2)
            ),
            "shared_output": freezer.CapturedTensor(
                "bf16", (1, 6144), (6144, 1), bytes(6144 * 2)
            ),
            "combined_output": freezer.CapturedTensor(
                "bf16", (1, 6144), (6144, 1), bytes(6144 * 2)
            ),
        }

    def _target(self) -> dict[str, object]:
        return {
            "model_id": freezer.MODEL_ID,
            "revision": freezer.MODEL_REVISION,
            "source": f"hf://{freezer.MODEL_ID}@{freezer.MODEL_REVISION}",
            "config_sha256": freezer.CONFIG_SHA256,
            "index_sha256": freezer.INDEX_SHA256,
            "source_layout_sha256": freezer.SOURCE_LAYOUT_SHA256,
            "model_plan_sha256": "1" * 64,
        }

    def _reference(self) -> dict[str, object]:
        return {
            "container_image": freezer.REFERENCE_IMAGE,
            "container_image_id": freezer.REFERENCE_IMAGE_ID,
            "image_binding_sha256": freezer.REFERENCE_BINDING_SHA256,
            "vllm_revision": freezer.VLLM_REVISION,
            "capture_runner_sha256": "2" * 64,
            "capture_hook_sha256": "3" * 64,
            "full_model_reference_sha256": "4" * 64,
            "layer_forward_support_sha256": "5" * 64,
            "freezer_sha256": "6" * 64,
            "resident_evidence_sha256": "7" * 64,
            "resident_adapter_sha256": "8" * 64,
            "fp8_transform_sha256": "9" * 64,
            "source_reader_sha256": "a" * 64,
            "native_operand_oracle_sha256": "b" * 64,
        }

    def _input(self) -> dict[str, object]:
        return {
            "execution_mode": "official-layer-streamed-single-rank",
            "token_id": 42,
            "position": 0,
            "upstream_layer_ids": [0, 1, 2],
            "capture_layer_id": 3,
            "max_positions": 128,
            "block_size": 64,
        }

    def _environment(self) -> dict[str, object]:
        return {
            "cuda_device": "NVIDIA GB10",
            "cuda_capability": [12, 1],
            "torch_version": "test",
            "vllm_version": "test",
        }

    def _sources(self, view_id: str) -> list[dict[str, object]]:
        stem = "model.layers.3.mlp."
        if view_id.endswith("router.weight"):
            descriptors = {stem + "gate.weight": 3145728}
        elif view_id.endswith("router.correction_bias"):
            descriptors = {stem + "gate.e_score_correction_bias": 1024}
        elif ".gate_up." in view_id:
            descriptors = {
                stem + "shared_experts.gate_proj.weight": 12582912,
                stem + "shared_experts.gate_proj.weight_scale_inv": 3072,
                stem + "shared_experts.up_proj.weight": 12582912,
                stem + "shared_experts.up_proj.weight_scale_inv": 3072,
            }
        else:
            descriptors = {
                stem + "shared_experts.down_proj.weight": 12582912,
                stem + "shared_experts.down_proj.weight_scale_inv": 3072,
            }
        return [
            {
                "name": name,
                "shard": "model-00001-of-00001.safetensors",
                "offset": 128 + index * 16777216,
                "length": length,
                "sha256": _sha256(bytes(length)),
            }
            for index, (name, length) in enumerate(sorted(descriptors.items()))
        ]

    def _resident_payloads(self) -> dict[str, bytes]:
        return {
            "resident.layer.3.router.weight": bytes(3145728),
            "resident.layer.3.router.correction_bias": bytes(1024),
            "resident.layer.3.shared.gate_up.weight": bytes(25165824),
            "resident.layer.3.shared.gate_up.inverse_scale": bytes(196608),
            "resident.layer.3.shared.down.weight": bytes(12582912),
            "resident.layer.3.shared.down.inverse_scale": bytes(98304),
        }

    def _native_operands(self) -> dict[str, freezer.CapturedTensor]:
        # Independent synthetic native storage, never produced by an Adapter.
        return {
            "resident.layer.3.router.weight": freezer.CapturedTensor(
                "bf16", (256, 6144), (6144, 1), bytes(3145728)
            ),
            "resident.layer.3.router.correction_bias": freezer.CapturedTensor(
                "fp32", (256,), (1,), bytes(1024)
            ),
            "resident.layer.3.shared.gate_up.weight": freezer.CapturedTensor(
                "fp8_e4m3", (4096, 6144), (6144, 1), bytes(25165824)
            ),
            "resident.layer.3.shared.gate_up.inverse_scale": freezer.CapturedTensor(
                "int32", (4096, 12), (1, 4096), bytes(196608)
            ),
            "resident.layer.3.shared.down.weight": freezer.CapturedTensor(
                "fp8_e4m3", (6144, 2048), (2048, 1), bytes(12582912)
            ),
            "resident.layer.3.shared.down.inverse_scale": freezer.CapturedTensor(
                "int32", (6144, 4), (1, 6144), bytes(98304)
            ),
        }

    def _resident_views(self) -> dict[str, dict[str, object]]:
        descriptors = {
            "resident.layer.3.router.weight": (
                "bf16",
                2,
                [256, 6144],
                [6144, 1],
                256 * 6144 * 2,
                "glm-moe-dsa.identity.v1",
            ),
            "resident.layer.3.router.correction_bias": (
                "fp32",
                4,
                [256],
                [1],
                256 * 4,
                "glm-moe-dsa.identity.v1",
            ),
            "resident.layer.3.shared.gate_up.weight": (
                "fp8_e4m3",
                1,
                [4096, 6144],
                [6144, 1],
                4096 * 6144,
                "glm-moe-dsa.deepgemm-fp8-e8m0.v1",
            ),
            "resident.layer.3.shared.gate_up.inverse_scale": (
                "int32",
                4,
                [4096, 12],
                [1, 4096],
                4096 * 12 * 4,
                "glm-moe-dsa.deepgemm-fp8-e8m0.v1",
            ),
            "resident.layer.3.shared.down.weight": (
                "fp8_e4m3",
                1,
                [6144, 2048],
                [2048, 1],
                6144 * 2048,
                "glm-moe-dsa.deepgemm-fp8-e8m0.v1",
            ),
            "resident.layer.3.shared.down.inverse_scale": (
                "int32",
                4,
                [6144, 4],
                [1, 6144],
                6144 * 4 * 4,
                "glm-moe-dsa.deepgemm-fp8-e8m0.v1",
            ),
        }
        result: dict[str, dict[str, object]] = {}
        for view_id, descriptor in descriptors.items():
            dtype, element_bytes, shape, strides, length, transform = descriptor
            sources = self._sources(view_id)
            digest = _sha256(bytes(length))
            result[view_id] = {
                "view_id": view_id,
                "file": f"{view_id}.{digest}.bin",
                "transform_id": transform,
                "dtype": dtype,
                "element_bytes": element_bytes,
                "shape": shape,
                "element_strides": strides,
                "bytes": length,
                "sha256": digest,
                "sources": sources,
                "source_set_sha256": freezer.canonical_sha256(sources),
            }
        return result

    def _freeze(
        self,
        root: Path,
        capture_once=None,
    ) -> dict[str, object]:
        if capture_once is None:
            capture_once = self._capture

        def capture_pass():
            value = capture_once()
            if isinstance(value, freezer.CapturePass):
                return value
            return freezer.CapturePass(value, self._native_operands())

        return freezer.freeze_bridge_fixture(
            root,
            capture_once=capture_pass,
            target=self._target(),
            reference=self._reference(),
            input_binding=self._input(),
            environment=self._environment(),
            resident_views=self._resident_views(),
            resident_payloads=self._resident_payloads(),
        )

    def test_publishes_exact_content_addressed_receipt_after_two_captures(self) -> None:
        calls = 0

        def capture_once() -> dict[str, freezer.CapturedTensor]:
            nonlocal calls
            calls += 1
            return self._capture()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            receipt = self._freeze(root, capture_once)
            self.assertEqual(calls, 2)
            self.assertEqual(set(receipt), freezer.RECEIPT_FIELDS)
            self.assertEqual(set(receipt["artifacts"]), set(freezer.ARTIFACT_SPECS))
            self.assertEqual(
                set(receipt["resident_views"]), freezer.REQUIRED_RESIDENT_VIEW_IDS
            )
            self.assertTrue(receipt["bitwise_repeatable"])
            self.assertEqual(
                receipt["first_capture_sha256"], receipt["second_capture_sha256"]
            )
            self.assertEqual(
                sorted(path.name for path in root.iterdir()),
                sorted(
                    ["receipt.json"]
                    + [spec.filename for spec in freezer.ARTIFACT_SPECS.values()]
                    + [row["file"] for row in receipt["resident_views"].values()]
                ),
            )
            for name, descriptor in receipt["artifacts"].items():
                payload = (root / descriptor["file"]).read_bytes()
                self.assertEqual(descriptor["bytes"], len(payload), name)
                self.assertEqual(descriptor["sha256"], _sha256(payload), name)
            self.assertEqual(freezer.verify_bridge_fixture(root), receipt)

    def test_rejects_flash_route_or_repeat_drift_without_visible_output(self) -> None:
        captures = [self._capture(), self._capture()]
        captures[1]["route_ids"] = freezer.CapturedTensor(
            "int32",
            (1, 8),
            (8, 1),
            struct.pack("<8i", 10, 128, 134, 42, 236, 19, 221, 22),
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "official route"):
                self._freeze(root, lambda: captures.pop(0))
            self.assertFalse(root.exists())

    def test_repeat_mismatch_fails_closed(self) -> None:
        captures = [self._capture(), self._capture()]
        second = captures[1]["ffn_input"]
        captures[1]["ffn_input"] = freezer.CapturedTensor(
            second.dtype,
            second.shape,
            second.element_strides,
            second.payload[:-1] + b"\x01",
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "not bitwise"):
                self._freeze(root, lambda: captures.pop(0))
            self.assertFalse(root.exists())

    def test_complete_fixture_is_idempotent_without_recapture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            expected = self._freeze(root)

            def forbidden_capture() -> dict[str, freezer.CapturedTensor]:
                raise AssertionError("durable fixture must not be recaptured")

            self.assertEqual(self._freeze(root, forbidden_capture), expected)

    def test_complete_fixture_must_match_the_current_request(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            self._freeze(root)
            target = self._target()
            target["model_plan_sha256"] = "a" * 64
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "request differs"):
                freezer.freeze_bridge_fixture(
                    root,
                    capture_once=lambda: self.fail("must not recapture"),
                    target=target,
                    reference=self._reference(),
                    input_binding=self._input(),
                    environment=self._environment(),
                    resident_views=self._resident_views(),
                    resident_payloads=self._resident_payloads(),
                )

    def test_completed_staging_directory_is_promoted_after_rename_crash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            real_replace = freezer.os.replace

            def crash_only_on_publication(source, destination) -> None:
                if Path(destination).name == root.name:
                    raise OSError("injected publication crash")
                real_replace(source, destination)

            with (
                mock.patch.object(freezer.os, "replace", crash_only_on_publication),
                self.assertRaisesRegex(OSError, "publication crash"),
            ):
                self._freeze(root)
            self.assertFalse(root.exists())

            def forbidden_capture() -> dict[str, freezer.CapturedTensor]:
                raise AssertionError("complete staging directory must be recovered")

            receipt = self._freeze(root, forbidden_capture)
            self.assertTrue(receipt["bitwise_repeatable"])
            self.assertTrue(root.is_dir())

    def test_capture_crash_leaves_no_visible_partial_and_can_retry(self) -> None:
        calls = 0

        def interrupted() -> dict[str, freezer.CapturedTensor]:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected capture crash")
            return self._capture()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            with self.assertRaisesRegex(RuntimeError, "capture crash"):
                self._freeze(root, interrupted)
            self.assertFalse(root.exists())
            self._freeze(root)
            self.assertTrue(root.is_dir())

    def test_incomplete_private_staging_is_rebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            staging = root.parent / f".{root.name}.partial"
            staging.mkdir()
            (staging / "ffn_input.bf16.bin").write_bytes(b"torn")
            self._freeze(root)
            self.assertTrue(root.is_dir())
            self.assertFalse(staging.exists())

    def test_verifier_rejects_corruption_and_unknown_receipt_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            self._freeze(root)
            artifact = root / freezer.ARTIFACT_SPECS["ffn_input"].filename
            artifact.write_bytes(b"x" + artifact.read_bytes()[1:])
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "hash differs"):
                freezer.verify_bridge_fixture(root)

            self._freeze(Path(temporary) / "clean")
            clean = Path(temporary) / "clean"
            receipt_path = clean / "receipt.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["unknown"] = True
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "receipt keys"):
                freezer.verify_bridge_fixture(clean)

    def test_verifier_rejects_semantically_wrong_but_rehashed_route(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            self._freeze(root)
            route = struct.pack("<8i", 10, 128, 134, 42, 236, 19, 221, 22)
            route_path = root / freezer.ARTIFACT_SPECS["route_ids"].filename
            route_path.write_bytes(route)
            receipt_path = root / "receipt.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["artifacts"]["route_ids"]["sha256"] = _sha256(route)
            capture_hash = freezer.canonical_sha256(receipt["artifacts"])
            receipt["first_capture_sha256"] = capture_hash
            receipt["second_capture_sha256"] = capture_hash
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "official route"):
                freezer.verify_bridge_fixture(root)

    def test_rejects_stale_target_and_noncanonical_source_set(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = self._target()
            target["revision"] = "0" * 40
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "pinned Target"):
                freezer.freeze_bridge_fixture(
                    Path(temporary) / "stale",
                    capture_once=self._capture,
                    target=target,
                    reference=self._reference(),
                    input_binding=self._input(),
                    environment=self._environment(),
                    resident_views=self._resident_views(),
                    resident_payloads=self._resident_payloads(),
                )

            views = self._resident_views()
            first = next(iter(views.values()))
            first["source_set_sha256"] = "0" * 64
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "source set"):
                freezer.freeze_bridge_fixture(
                    Path(temporary) / "sources",
                    capture_once=self._capture,
                    target=self._target(),
                    reference=self._reference(),
                    input_binding=self._input(),
                    environment=self._environment(),
                    resident_views=views,
                    resident_payloads=self._resident_payloads(),
                )

    def test_rejects_extra_capture_artifact_and_bad_descriptor(self) -> None:
        capture = self._capture()
        capture["invented"] = copy.deepcopy(capture["ffn_input"])
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "artifact set"):
                self._freeze(Path(temporary) / "extra", lambda: capture)

            capture = self._capture()
            current = capture["router_logits"]
            capture["router_logits"] = freezer.CapturedTensor(
                "bf16", current.shape, current.element_strides, current.payload
            )
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "descriptor"):
                self._freeze(Path(temporary) / "dtype", lambda: capture)

    def test_short_write_fails_closed(self) -> None:
        class ShortStream:
            def write(self, payload: bytes) -> int:
                return len(payload) - 1

        with self.assertRaisesRegex(freezer.BridgeFixtureError, "short write"):
            freezer._write_exact(ShortStream(), b"payload", "fixture")

    def test_capture_without_independent_native_operands_cannot_be_published(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "native"):
                freezer.freeze_bridge_fixture(
                    root,
                    capture_once=self._capture,
                    target=self._target(),
                    reference=self._reference(),
                    input_binding=self._input(),
                    environment=self._environment(),
                    resident_views=self._resident_views(),
                    resident_payloads=self._resident_payloads(),
                )
            self.assertFalse(root.exists())

    def test_each_native_operand_drift_in_second_pass_prevents_publication(
        self,
    ) -> None:
        for view_id in sorted(freezer.REQUIRED_RESIDENT_VIEW_IDS):
            with (
                self.subTest(view_id=view_id),
                tempfile.TemporaryDirectory() as temporary,
            ):
                native = self._native_operands()
                value = native[view_id]
                native[view_id] = freezer.CapturedTensor(
                    value.dtype,
                    value.shape,
                    value.element_strides,
                    b"\x01" + value.payload[1:],
                )
                passes = [
                    freezer.CapturePass(self._capture(), self._native_operands()),
                    freezer.CapturePass(self._capture(), native),
                ]
                root = Path(temporary) / "bridge"
                with self.assertRaisesRegex(
                    freezer.BridgeFixtureError, "second capture native Resident"
                ):
                    self._freeze(root, lambda pending=passes: pending.pop(0))
                self.assertFalse(root.exists())

    def test_native_scale_stride_drift_prevents_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            native = self._native_operands()
            view_id = "resident.layer.3.shared.down.inverse_scale"
            value = native[view_id]
            native[view_id] = freezer.CapturedTensor(
                value.dtype, value.shape, (4, 1), value.payload
            )
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "native Resident"):
                self._freeze(
                    Path(temporary) / "bridge",
                    lambda: freezer.CapturePass(self._capture(), native),
                )

    def test_symlink_output_lock_and_staging_never_touch_the_target(self) -> None:
        for leaf in ("bridge", ".bridge.lock", ".bridge.partial"):
            with self.subTest(leaf=leaf), tempfile.TemporaryDirectory() as temporary:
                parent = Path(temporary)
                target = parent / "target"
                target.mkdir()
                sentinel = target / "user-data"
                sentinel.write_bytes(b"must survive")
                link_target = sentinel if leaf.endswith("lock") else target
                (parent / leaf).symlink_to(link_target)
                with self.assertRaisesRegex(freezer.BridgeFixtureError, "unsafe"):
                    self._freeze(
                        parent / "bridge",
                        lambda: self.fail("unsafe path must fail before capture"),
                    )
                self.assertEqual(sentinel.read_bytes(), b"must survive")
                self.assertTrue((parent / leaf).is_symlink())

    def test_unknown_private_staging_is_preserved_not_recursively_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            staging = parent / ".bridge.partial"
            staging.mkdir()
            sentinel = staging / "user-data"
            sentinel.write_bytes(b"must survive")
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "unknown"):
                self._freeze(parent / "bridge", lambda: self.fail("must reject first"))
            self.assertEqual(sentinel.read_bytes(), b"must survive")

    def test_verifier_rejects_linked_receipt_activation_and_resident_files(
        self,
    ) -> None:
        for kind in ("receipt", "activation", "resident"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "bridge"
                receipt = self._freeze(root)
                filename = {
                    "receipt": "receipt.json",
                    "activation": "ffn_input.bf16.bin",
                    "resident": receipt["resident_views"][
                        "resident.layer.3.router.weight"
                    ]["file"],
                }[kind]
                path = root / filename
                target = root.parent / "outside"
                path.rename(target)
                path.symlink_to(target)
                with self.assertRaisesRegex(freezer.BridgeFixtureError, "unsafe"):
                    freezer.verify_bridge_fixture(root)
                path.unlink()
                os.link(target, path)
                with self.assertRaisesRegex(freezer.BridgeFixtureError, "unsafe"):
                    freezer.verify_bridge_fixture(root)

    def test_corrupt_resident_payload_and_traversal_descriptor_fail_verification(
        self,
    ) -> None:
        for mutation in ("payload", "file", "source", "oracle", "duplicate-json"):
            with (
                self.subTest(mutation=mutation),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary) / "bridge"
                receipt = self._freeze(root)
                row = receipt["resident_views"]["resident.layer.3.router.weight"]
                if mutation == "payload":
                    path = root / row["file"]
                    path.write_bytes(b"\x01" + path.read_bytes()[1:])
                elif mutation == "file":
                    row["file"] = "../outside"
                elif mutation == "source":
                    row["sources"][0]["shard"] = "../outside"
                    row["source_set_sha256"] = freezer.canonical_sha256(row["sources"])
                elif mutation == "oracle":
                    receipt["resident_oracle"]["capture_passes"] = 1
                receipt_path = root / "receipt.json"
                text = json.dumps(receipt)
                if mutation == "duplicate-json":
                    text = text.replace(
                        '"schema_version": 1',
                        '"schema_version": 1, "schema_version": 1',
                    )
                receipt_path.write_text(text)
                with self.assertRaises(freezer.BridgeFixtureError):
                    freezer.verify_bridge_fixture(root)

    def test_fsync_interruption_during_staging_is_recoverable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            real_fsync = os.fsync
            remaining = 3

            def interrupted_fsync(descriptor):
                nonlocal remaining
                remaining -= 1
                if remaining == 0:
                    raise OSError("injected data fsync interruption")
                return real_fsync(descriptor)

            with (
                mock.patch.object(os, "fsync", interrupted_fsync),
                self.assertRaisesRegex(OSError, "interruption"),
            ):
                self._freeze(root)
            self.assertFalse(root.exists())
            receipt = self._freeze(root)
            self.assertEqual(freezer.verify_bridge_fixture(root), receipt)

    def test_verify_only_cli_uses_an_external_receipt_content_address_without_gpu(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            receipt = self._freeze(root)
            command = [
                sys.executable,
                "-B",
                str(FIXTURE_DIR / "capture_official.py"),
                "--verify-only",
                "--output-dir",
                str(root),
                "--expected-receipt-sha256",
                freezer.canonical_sha256(receipt),
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("bridge_fixture=pass", result.stdout)
            command[-1] = "0" * 64
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("externally bound receipt hash differs", result.stderr)

    def test_boolean_artifact_extent_cannot_alias_integer_one(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bridge"
            receipt = self._freeze(root)
            receipt["artifacts"]["ffn_input"]["shape"][0] = True
            (root / "receipt.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(freezer.BridgeFixtureError, "descriptor"):
                freezer.verify_bridge_fixture(root)

    def test_final_add_is_bf16_round_to_nearest_even_not_an_unchecked_output(
        self,
    ) -> None:
        # 1 + 1/256 is the tie between BF16 1 and 1 + 1/128, and rounds to 1.
        for result_word, accepted in ((0x3F80, True), (0x3F81, False)):
            capture = self._capture()
            for name, word in (
                ("shared_output", 0x3F80),
                ("routed_output", 0x3B80),
                ("combined_output", result_word),
            ):
                capture[name] = freezer.CapturedTensor(
                    "bf16", (1, 6144), (6144, 1), struct.pack("<H", word) * 6144
                )
            with (
                self.subTest(accepted=accepted),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary) / "bridge"
                if accepted:
                    self._freeze(root, lambda observed=capture: observed)
                    freezer.verify_bridge_fixture(root)
                else:
                    with self.assertRaisesRegex(
                        freezer.BridgeFixtureError, "final-add"
                    ):
                        self._freeze(root, lambda observed=capture: observed)
                    self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
