"""Read-only observation hook for the pinned vLLM routed-MLP seam.

The public vLLM route callback exposes logical Expert IDs only.  This offline
hook additionally snapshots routing weights and routed/shared branch outputs by
wrapping the already-selected Python methods.  Every original method still
performs the computation; wrappers only detach and clone returned tensors.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any


class BridgeCaptureHookError(RuntimeError):
    """Raised if the pinned upstream seam is absent or observed ambiguously."""


_CAPTURE_NAMES = frozenset(
    (
        "ffn_input",
        "router_logits",
        "route_ids",
        "route_weights",
        "routed_output",
        "shared_output",
        "combined_output",
    )
)


def _snapshot(value: object, label: str) -> object:
    try:
        detached = value.detach()  # type: ignore[attr-defined]
        return detached.clone()
    except (AttributeError, TypeError, RuntimeError) as exc:
        raise BridgeCaptureHookError(f"{label} is not a cloneable tensor") from exc


class BridgeCaptureHook:
    """Capture one exact modular routed-MLP invocation.

    The accepted seam intentionally matches the pinned single-rank official
    reference.  Fused gates, EPLB, monolithic MoE, DP/EP dispatch, latent
    transforms, output-side routed scaling, and sequence parallelism would
    alter where branch values become authoritative and therefore fail closed.
    """

    def __init__(self, *, mlp: object, gate: object, runner: object) -> None:
        self._mlp = mlp
        self._gate = gate
        self._runner = runner
        self._router = getattr(runner, "router", None)
        quant_method = getattr(runner, "_quant_method", None)
        constraints = (
            self._router is not None,
            getattr(runner, "gate", None) is gate,
            getattr(runner, "shared_experts", None) is not None,
            getattr(runner, "_fse_fuse_gate", None) is False,
            getattr(runner, "do_naive_dispatch_combine", None) is False,
            getattr(runner, "routed_scaling_factor", None) == 1.0,
            getattr(runner, "routed_input_transform", None) is None,
            getattr(runner, "routed_output_transform", None) is None,
            getattr(quant_method, "is_monolithic", None) is False,
            getattr(self._router, "eplb_state", None) is None,
            getattr(mlp, "is_sequence_parallel", None) is False,
        )
        if not all(constraints):
            raise BridgeCaptureHookError(
                "pinned modular single-rank routed-MLP capture seam differs"
            )
        for owner, name in (
            (mlp, "register_forward_pre_hook"),
            (mlp, "register_forward_hook"),
            (gate, "register_forward_hook"),
            (runner, "_apply_quant_method"),
            (self._router, "select_experts"),
        ):
            if not callable(getattr(owner, name, None)):
                raise BridgeCaptureHookError(f"upstream hook is missing: {name}")
        self._values: dict[str, object] = {}
        self._handles: list[object] = []
        self._entered = False
        self._old_select: Any = None
        self._old_apply: Any = None
        self._select_was_instance = False
        self._apply_was_instance = False

    def _store(self, name: str, value: object) -> None:
        if name in self._values:
            raise BridgeCaptureHookError(f"{name} was captured twice")
        self._values[name] = _snapshot(value, name)

    def _pre_mlp(self, _module: object, arguments: tuple[object, ...]) -> None:
        if len(arguments) != 1:
            raise BridgeCaptureHookError("MLP input signature differs")
        self._store("ffn_input", arguments[0])

    def _post_gate(
        self, _module: object, _arguments: tuple[object, ...], output: object
    ) -> None:
        if not isinstance(output, tuple) or len(output) != 2:
            raise BridgeCaptureHookError("Router Gate output signature differs")
        self._store("router_logits", output[0])

    def _post_mlp(
        self, _module: object, _arguments: tuple[object, ...], output: object
    ) -> None:
        self._store("combined_output", output)

    def __enter__(self) -> BridgeCaptureHook:  # noqa: PYI034
        if self._entered:
            raise BridgeCaptureHookError("capture hook cannot be entered twice")
        self._entered = True
        self._old_select = self._router.select_experts
        self._old_apply = self._runner._apply_quant_method
        self._select_was_instance = "select_experts" in vars(self._router)
        self._apply_was_instance = "_apply_quant_method" in vars(self._runner)

        def select_experts(*args: object, **kwargs: object):
            result = self._old_select(*args, **kwargs)
            if not isinstance(result, tuple) or len(result) != 2:
                raise BridgeCaptureHookError("Router selection signature differs")
            route_weights, route_ids = result
            self._store("route_weights", route_weights)
            self._store("route_ids", route_ids)
            return result

        def apply_quant_method(*args: object, **kwargs: object):
            result = self._old_apply(*args, **kwargs)
            if not isinstance(result, tuple) or len(result) != 2:
                raise BridgeCaptureHookError("MoE branch output signature differs")
            shared_output, routed_output = result
            if shared_output is None:
                raise BridgeCaptureHookError("official shared output is absent")
            self._store("shared_output", shared_output)
            self._store("routed_output", routed_output)
            return result

        try:
            self._router.select_experts = select_experts
            self._runner._apply_quant_method = apply_quant_method
            # Retain each handle immediately: evaluating a list first would
            # leak earlier hooks if registration of a later hook raises.
            self._handles.append(self._mlp.register_forward_pre_hook(self._pre_mlp))
            self._handles.append(self._gate.register_forward_hook(self._post_gate))
            self._handles.append(self._mlp.register_forward_hook(self._post_mlp))
        except BaseException:
            self._restore()
            raise
        return self

    def _restore(self) -> None:
        for handle in reversed(self._handles):
            remove = getattr(handle, "remove", None)
            if callable(remove):
                remove()
        self._handles.clear()
        if self._old_select is not None:
            if self._select_was_instance:
                self._router.select_experts = self._old_select
            elif "select_experts" in vars(self._router):
                delattr(self._router, "select_experts")
            self._old_select = None
        if self._old_apply is not None:
            if self._apply_was_instance:
                self._runner._apply_quant_method = self._old_apply
            elif "_apply_quant_method" in vars(self._runner):
                delattr(self._runner, "_apply_quant_method")
            self._old_apply = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self._restore()

    def finish(self) -> dict[str, object]:
        """Return the complete capture, or reject any missing observation."""

        if set(self._values) != _CAPTURE_NAMES:
            raise BridgeCaptureHookError(
                f"bridge capture set differs: {sorted(self._values)}"
            )
        return dict(self._values)
