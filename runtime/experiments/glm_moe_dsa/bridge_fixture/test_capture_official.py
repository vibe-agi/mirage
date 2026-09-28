from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent
sys.path.insert(0, str(FIXTURE_DIR))

import capture_official
from freezer import BridgeFixtureError


class OfficialBridgeCaptureTests(unittest.TestCase):
    def test_test_entrypoint_fails_closed_when_discovery_finds_zero_tests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(FIXTURE_DIR / "run_tests.py"),
                    "--start-directory",
                    temporary,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("zero tests", result.stderr)

    def test_changed_image_binding_cannot_authorize_an_installation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = root / "binding.json"
            binding.write_text('{"container": {"image_id": "invented"}}\n')
            with self.assertRaisesRegex(
                capture_official.OfficialBridgeCaptureError, "binding hash"
            ):
                capture_official.verify_reference_installation(binding, site_root=root)

    def test_runner_rejects_output_symlink_before_importing_gpu_dependencies(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target"
            target.mkdir()
            output = root / "output"
            output.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(BridgeFixtureError, "unsafe"):
                capture_official.run(
                    model_root=root / "no-model",
                    plan_path=root / "no-plan",
                    output_dir=output,
                    memory_ceiling_bytes=96 * 1024**3,
                )
            self.assertEqual(list(target.iterdir()), [])

    def _execution(self, layer_id: int) -> dict[str, object]:
        expected = capture_official.UPSTREAM_LAYER_RECEIPTS[layer_id]
        return {
            "hidden": {"sha256": expected["hidden_sha256"]},
            "residual": {"sha256": expected["residual_sha256"]},
            "attention": {"topk_token_indices": {"sha256": expected["topk_sha256"]}},
        }

    def test_accepts_only_the_frozen_official_upstream_prefix(self) -> None:
        for layer_id in range(3):
            capture_official.validate_upstream_execution(
                layer_id, self._execution(layer_id)
            )

    def test_rejects_each_upstream_prefix_drift(self) -> None:
        for field, path in (
            ("hidden", ("hidden", "sha256")),
            ("residual", ("residual", "sha256")),
            ("topk", ("attention", "topk_token_indices", "sha256")),
        ):
            execution = copy.deepcopy(self._execution(2))
            cursor = execution
            for key in path[:-1]:
                cursor = cursor[key]
            cursor[path[-1]] = "0" * 64
            with (
                self.subTest(field=field),
                self.assertRaises(capture_official.OfficialBridgeCaptureError),
            ):
                capture_official.validate_upstream_execution(2, execution)

    def test_rejects_non_prefix_layer(self) -> None:
        with self.assertRaises(capture_official.OfficialBridgeCaptureError):
            capture_official.validate_upstream_execution(3, {})

    def test_layer3_must_match_existing_official_hidden_and_residual(self) -> None:
        hidden = "255a897dcad6e1f593949354f30066e05993e2d274a88a641a00a834825f3716"
        residual = "f796558b1d875e578b0007a2126d833dba319530d85fcfd28aee7695792fdaf4"
        capture_official.validate_layer3_execution(hidden, residual)
        for observed in (("0" * 64, residual), (hidden, "0" * 64)):
            with self.assertRaisesRegex(
                capture_official.OfficialBridgeCaptureError, "layer 3"
            ):
                capture_official.validate_layer3_execution(*observed)


if __name__ == "__main__":
    unittest.main()
