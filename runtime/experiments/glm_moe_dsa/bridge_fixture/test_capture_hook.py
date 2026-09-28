from __future__ import annotations

import sys
import unittest
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent
sys.path.insert(0, str(FIXTURE_DIR))

from capture_hook import BridgeCaptureHook, BridgeCaptureHookError


class _Tensor:
    def __init__(self, label: str) -> None:
        self.label = label

    def detach(self):
        return self

    def clone(self):
        return _Tensor(self.label)


class _Handle:
    def __init__(self, remove) -> None:
        self._remove = remove

    def remove(self) -> None:
        self._remove()


class _Gate:
    def __init__(self) -> None:
        self._hooks = []

    def register_forward_hook(self, hook):
        self._hooks.append(hook)
        return _Handle(lambda: self._hooks.remove(hook))

    def __call__(self, value):
        output = (_Tensor("router_logits"), None)
        for hook in list(self._hooks):
            hook(self, (value,), output)
        return output


class _Router:
    eplb_state = None

    def select_experts(self, **_kwargs):
        return _Tensor("route_weights"), _Tensor("route_ids")


class _Runner:
    def __init__(self, gate: _Gate) -> None:
        self.gate = gate
        self.router = _Router()
        self.shared_experts = object()
        self.routed_input_transform = None
        self.routed_output_transform = None
        self.routed_scaling_factor = 1.0
        self._fse_fuse_gate = False
        self.do_naive_dispatch_combine = False
        self._quant_method = type("Quant", (), {"is_monolithic": False})()

    def _apply_quant_method(self, **kwargs):
        self.router.select_experts(
            hidden_states=kwargs["hidden_states"],
            router_logits=kwargs["router_logits"],
        )
        return _Tensor("shared_output"), _Tensor("routed_output")


class _MLP:
    is_sequence_parallel = False

    def __init__(self, gate: _Gate, runner: _Runner) -> None:
        self.gate = gate
        self.runner = runner
        self._pre_hooks = []
        self._hooks = []

    def register_forward_pre_hook(self, hook):
        self._pre_hooks.append(hook)
        return _Handle(lambda: self._pre_hooks.remove(hook))

    def register_forward_hook(self, hook):
        self._hooks.append(hook)
        return _Handle(lambda: self._hooks.remove(hook))

    def __call__(self, value):
        for hook in list(self._pre_hooks):
            hook(self, (value,))
        logits, _ = self.gate(value)
        shared, routed = self.runner._apply_quant_method(
            hidden_states=value,
            router_logits=logits,
            shared_experts_input=value,
        )
        del shared, routed
        output = _Tensor("combined_output")
        for hook in list(self._hooks):
            hook(self, (value,), output)
        return output


class BridgeCaptureHookTests(unittest.TestCase):
    def test_partial_hook_installation_restores_preexisting_upstream_state(
        self,
    ) -> None:
        class FailingGate(_Gate):
            def register_forward_hook(self, _hook):
                raise RuntimeError("injected registration failure")

        gate = FailingGate()
        runner = _Runner(gate)
        mlp = _MLP(gate, runner)
        original_select = runner.router.select_experts
        original_apply = runner._apply_quant_method
        with (
            self.assertRaisesRegex(RuntimeError, "registration failure"),
            BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner),
        ):
            self.fail("failed installation must not enter capture")
        self.assertEqual(mlp._pre_hooks, [])
        self.assertEqual(mlp._hooks, [])
        self.assertEqual(gate._hooks, [])
        self.assertEqual(runner.router.select_experts, original_select)
        self.assertEqual(runner._apply_quant_method, original_apply)

    def _seam(self):
        gate = _Gate()
        runner = _Runner(gate)
        mlp = _MLP(gate, runner)
        return mlp, gate, runner

    def test_observes_all_values_and_restores_original_upstream_methods(self) -> None:
        mlp, gate, runner = self._seam()
        original_select = runner.router.select_experts
        original_apply = runner._apply_quant_method
        with BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner) as capture:
            output = mlp(_Tensor("ffn_input"))
            self.assertEqual(output.label, "combined_output")
            tensors = capture.finish()
        self.assertEqual(
            {name: tensor.label for name, tensor in tensors.items()},
            {
                "ffn_input": "ffn_input",
                "router_logits": "router_logits",
                "route_ids": "route_ids",
                "route_weights": "route_weights",
                "routed_output": "routed_output",
                "shared_output": "shared_output",
                "combined_output": "combined_output",
            },
        )
        self.assertEqual(runner.router.select_experts, original_select)
        self.assertEqual(runner._apply_quant_method, original_apply)
        self.assertEqual(mlp._pre_hooks, [])
        self.assertEqual(mlp._hooks, [])
        self.assertEqual(gate._hooks, [])

    def test_missing_modular_router_call_fails_closed(self) -> None:
        mlp, gate, runner = self._seam()

        def no_route(**_kwargs):
            return _Tensor("shared_output"), _Tensor("routed_output")

        runner._apply_quant_method = no_route
        with BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner) as capture:
            mlp(_Tensor("ffn_input"))
            with self.assertRaisesRegex(BridgeCaptureHookError, "capture set"):
                capture.finish()

    def test_rejects_upstream_seams_that_change_branch_semantics(self) -> None:
        mutations = {
            "_fse_fuse_gate": True,
            "do_naive_dispatch_combine": True,
            "routed_scaling_factor": 2.5,
            "routed_input_transform": object(),
            "routed_output_transform": object(),
        }
        for field, value in mutations.items():
            mlp, gate, runner = self._seam()
            setattr(runner, field, value)
            with (
                self.subTest(field=field),
                self.assertRaises(BridgeCaptureHookError),
            ):
                BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner)

    def test_rejects_duplicate_forward_observations(self) -> None:
        mlp, gate, runner = self._seam()
        with BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner):
            mlp(_Tensor("ffn_input"))
            with self.assertRaisesRegex(BridgeCaptureHookError, "captured twice"):
                mlp(_Tensor("ffn_input"))


if __name__ == "__main__":
    unittest.main()
