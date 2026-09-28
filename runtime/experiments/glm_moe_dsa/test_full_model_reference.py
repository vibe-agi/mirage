from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "full_model_reference.py"
SPEC = importlib.util.spec_from_file_location("full_model_reference", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
reference = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reference
SPEC.loader.exec_module(reference)


@contextmanager
def host_route_layer(runner_count=1):
    """Only the external MoERunner/Router/Tensor boundary is a host double."""

    class Router:
        def __init__(self):
            self.capture_fn = None
            self.callback_updates = []

        def set_capture_fn(self, callback):
            self.callback_updates.append(callback)
            self.capture_fn = callback

        def route(self, ids):
            if self.capture_fn is not None:
                self.capture_fn(ids)

    class MoERunner:
        def __init__(self):
            self.router = Router()

    runners = [MoERunner() for _ in range(runner_count)]
    native = ModuleType("vllm.model_executor.layers.fused_moe.runner.moe_runner")
    native.MoERunner = MoERunner
    with patch.dict(sys.modules, {native.__name__: native}):
        yield SimpleNamespace(
            layer=SimpleNamespace(modules=lambda: list(runners)),
            routers=[runner.router for runner in runners],
        )


class FullModelReferenceTest(unittest.TestCase):
    def test_disabled_capture_rejects_existing_callback_without_clearing_it(
        self,
    ) -> None:
        with host_route_layer() as host:
            existing = Mock()
            host.routers[0].capture_fn = existing
            with (
                self.assertRaisesRegex(
                    reference.support.ForwardProbeError, "existing Router capture"
                ),
                reference._capture_route(host.layer, True, capture=False),
            ):
                self.fail("existing callback was hidden")
            self.assertIs(host.routers[0].capture_fn, existing)
            self.assertEqual(host.routers[0].callback_updates, [])
            existing.assert_not_called()

    def test_default_route_capture_clones_and_clears_after_success_or_failure(
        self,
    ) -> None:
        for fails in (False, True):
            with self.subTest(fails=fails), host_route_layer() as host:
                ids = Mock()
                ids.detach.return_value = ids
                copied = object()
                ids.clone.return_value = copied
                error = RuntimeError("native route failure")
                with (
                    self.assertRaisesRegex(RuntimeError, "native route failure")
                    if fails
                    else nullcontext(),
                    reference._capture_route(host.layer, True) as captures,
                ):
                    host.routers[0].route(ids)
                    self.assertEqual(captures, [copied])
                    if fails:
                        raise error
                ids.detach.assert_called_once_with()
                ids.clone.assert_called_once_with()
                self.assertEqual(len(host.routers[0].callback_updates), 2)
                self.assertIsNone(host.routers[0].capture_fn)
                self.assertIsNone(host.routers[0].callback_updates[-1])

    def test_runner_count_remains_mandatory_in_both_capture_modes(self) -> None:
        for capture in (False, True):
            for count, expected in ((0, True), (2, True), (1, False)):
                with (
                    self.subTest(capture=capture, count=count, expected=expected),
                    host_route_layer(count) as host,
                ):
                    with (
                        self.assertRaisesRegex(
                            reference.support.ForwardProbeError, "MoE runners"
                        ),
                        reference._capture_route(host.layer, expected, capture=capture),
                    ):
                        self.fail("wrong runner count entered")
                    self.assertTrue(
                        all(not router.callback_updates for router in host.routers)
                    )
            with (
                host_route_layer(0) as host,
                reference._capture_route(
                    host.layer, False, capture=capture
                ) as captures,
            ):
                self.assertEqual(captures, [])

    def test_route_capture_rejects_non_boolean_before_native_import(self) -> None:
        for capture in (None, 0, 1, "false"):
            with (
                self.subTest(capture=capture),
                self.assertRaisesRegex(
                    reference.support.ForwardProbeError, "capture must be a bool"
                ),
                reference._capture_route(None, True, capture=capture),
            ):
                self.fail("invalid capture mode entered")

    def test_route_capture_disabled_never_installs_callback_or_clones(self) -> None:
        with host_route_layer() as host:
            ids = Mock()
            with reference._capture_route(host.layer, True, capture=False) as captures:
                host.routers[0].route(ids)
                self.assertEqual(captures, [])
            self.assertEqual(host.routers[0].callback_updates, [])
            ids.detach.assert_not_called()
            ids.clone.assert_not_called()

    def test_read_source_rejects_missing_tensor_before_safetensors_import(self) -> None:
        # Missing metadata is rejected through the common fail-closed loader.
        with self.assertRaisesRegex(Exception, "missing safetensors index"):
            reference._read_source_tensor(Path("/definitely-absent"), "weight")

    def test_resume_window_never_moves_a_durable_state_backwards(self) -> None:
        self.assertEqual(list(reference._remaining_layers(3, 5)), [3, 4, 5])
        self.assertEqual(list(reference._remaining_layers(4, 3)), [])
        with self.assertRaisesRegex(Exception, "beyond the requested stop layer"):
            reference._remaining_layers(5, 3)

    def test_profile_drift_rejects_progress_before_loading_carry(self) -> None:
        expected = {
            "worker_reference_profile": {"source": "pinned", "provider": "vllm_c"}
        }
        tensors = ModuleType("safetensors.torch")
        tensors.load_file = Mock(side_effect=AssertionError("stale carry was read"))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, {"safetensors.torch": tensors}),
        ):
            state = Path(directory)
            for stale in (
                {},
                {
                    "worker_reference_profile": {
                        "source": "changed",
                        "provider": "vllm_c",
                    }
                },
                {
                    "worker_reference_profile": {
                        "source": "pinned",
                        "provider": "native",
                    }
                },
            ):
                with self.subTest(identity=stale):
                    (state / "progress.json").write_text(
                        json.dumps({"schema_version": 1, "identity": stale})
                    )
                    with self.assertRaisesRegex(
                        Exception, "incompatible reference progress"
                    ):
                        reference._load_progress(state, expected, None)
            tensors.load_file.assert_not_called()

    def test_final_logits_constructor_matches_upstream_contract(self) -> None:
        source = inspect.getsource(reference._finish_logits)
        self.assertIn("LogitsProcessor(config.vocab_size)", source)
        self.assertNotIn("scale=", source)


if __name__ == "__main__":
    unittest.main()
