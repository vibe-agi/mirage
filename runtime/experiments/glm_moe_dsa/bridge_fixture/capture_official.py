"""Capture and freeze the pinned official GLM-5.3 layer-3 MoE bridge.

This is an offline acceptance runner.  It executes token 42 through official
layers 0..2 with the existing layer-streamed vLLM reference, then observes the
real post-attention-normalized layer-3 routed MLP.  It is not part of Mirage's
online Runtime.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_EXPERIMENT_DIR = _HERE.parent
for _entry in (str(_HERE), str(_EXPERIMENT_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import bind_reference_image as image_support
import full_model_reference as full_reference
import layer_forward_probe as forward_support
import layer_load_probe as load_support
from capture_hook import BridgeCaptureHook, BridgeCaptureHookError
from freezer import (
    CONFIG_SHA256,
    INDEX_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    REFERENCE_BINDING_SHA256,
    REFERENCE_IMAGE,
    REFERENCE_IMAGE_ID,
    REQUIRED_RESIDENT_VIEW_IDS,
    SOURCE_LAYOUT_SHA256,
    VLLM_REVISION,
    BridgeFixtureError,
    CapturedTensor,
    CapturePass,
    canonical_sha256,
    fixture_output_path,
    freeze_bridge_fixture,
    verify_bridge_fixture,
)
from resident_evidence import ResidentEvidenceError, compile_bridge_resident_evidence

_TOKEN_ID = 42
_POSITION = 0
_UPSTREAM_LAYERS = (0, 1, 2)
_CAPTURE_LAYER = 3
_MAX_POSITIONS = 128
_BLOCK_SIZE = 64
_MAX_MEMORY_CEILING = 96 * 1024**3
_DEFAULT_IMAGE_BINDING = (
    _EXPERIMENT_DIR.parents[2] / "reports/glm53-753b-vllm-reference-image.json"
)
# Additional methods wrapped by this capture, all from VLLM_REVISION. The
# original immutable image binding already closes the other 35 source files.
_CAPTURE_UPSTREAM_FILES = {
    "vllm/model_executor/layers/fused_moe/runner/moe_runner.py": "a19ecf2417c80b93c0fe5594e74528f686665847732196f9b29ef967b38110b0",
    "vllm/model_executor/layers/fused_moe/router/base_router.py": "47fa2324bcd9b6ebdc138d69ae6b6ecc0f2463d34bda8c5988bdb0a2a76d3fae",
    "vllm/model_executor/layers/fused_moe/runner/shared_experts.py": "13ec6272802ceeca754c4907c738eed23afc093c2b7b93658983a211e51c754d",
}
_TOPK_BUFFER_SHA256 = "5ac016058df4d721ed2c7d636c198e66a20def64f582181c9b0ff2067c908005"
UPSTREAM_LAYER_RECEIPTS = (
    {
        "hidden_sha256": "9c0582d1ae3d54b0c7f96a8d5cae5615069d4504bd82fb69d90a8892590832e4",
        "residual_sha256": "86d4e204b69bfeea1f96a508ff94da3361e896f1721306e849b2b76e934095cf",
        "topk_sha256": _TOPK_BUFFER_SHA256,
    },
    {
        "hidden_sha256": "d51fbcb450e37b334d0f0844b37599e2ecf96856dda6cb3ae3a5253468622058",
        "residual_sha256": "8a9950d8dfe06aaa9b39be552d1cea0d9a413c6e86922d32c8fcfa912a4e125e",
        "topk_sha256": _TOPK_BUFFER_SHA256,
    },
    {
        "hidden_sha256": "964fdfc39c513df36d5c89a7f77a6ce5ccdc46c2ffc5ea528e8e805c3beb0885",
        "residual_sha256": "fd1bb2fb4edf80787cddd8f4dae6b28d788fc18e9fe03a7ad7e950808bd361f5",
        "topk_sha256": _TOPK_BUFFER_SHA256,
    },
)


class OfficialBridgeCaptureError(RuntimeError):
    """Raised when the official reference cannot expose the exact bridge."""


def validate_upstream_execution(layer_id: int, execution: object) -> None:
    """Bind the capture input to the already-frozen official dense prefix."""

    if (
        isinstance(layer_id, bool)
        or not isinstance(layer_id, int)
        or not 0 <= layer_id < len(UPSTREAM_LAYER_RECEIPTS)
        or not isinstance(execution, dict)
    ):
        raise OfficialBridgeCaptureError("upstream layer receipt is invalid")
    try:
        observed = {
            "hidden_sha256": execution["hidden"]["sha256"],
            "residual_sha256": execution["residual"]["sha256"],
            "topk_sha256": execution["attention"]["topk_token_indices"]["sha256"],
        }
    except (KeyError, TypeError) as exc:
        raise OfficialBridgeCaptureError(
            f"upstream layer {layer_id} receipt is incomplete"
        ) from exc
    if observed != UPSTREAM_LAYER_RECEIPTS[layer_id]:
        raise OfficialBridgeCaptureError(
            f"upstream layer {layer_id} differs from the frozen official reference"
        )


def validate_layer3_execution(hidden_sha256: str, residual_sha256: str) -> None:
    """Bind the newly observed seam to the immutable layer-3 terminal receipt."""

    if (hidden_sha256, residual_sha256) != (
        "255a897dcad6e1f593949354f30066e05993e2d274a88a641a00a834825f3716",
        "f796558b1d875e578b0007a2126d833dba319530d85fcfd28aee7695792fdaf4",
    ):
        raise OfficialBridgeCaptureError(
            "layer 3 differs from the frozen official reference"
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_reference_installation(
    binding_path: Path, *, site_root: Path | None = None
) -> dict[str, object]:
    """Reconcile actual installed files with the existing immutable binding."""

    if _file_sha256(binding_path) != REFERENCE_BINDING_SHA256:
        raise OfficialBridgeCaptureError("reference image binding hash differs")
    binding = image_support._load_object(binding_path, "frozen image binding")
    if (
        binding.get("status") != "pass"
        or binding.get("container", {}).get("image_id") != REFERENCE_IMAGE_ID
        or binding.get("container", {}).get("image") != REFERENCE_IMAGE
        or binding.get("runtime", {}).get("vllm_revision") != VLLM_REVISION
    ):
        raise OfficialBridgeCaptureError("reference image binding identity differs")
    if site_root is None:
        spec = find_spec("vllm")
        if spec is None or spec.origin is None:
            raise OfficialBridgeCaptureError("pinned vLLM installation is absent")
        site_root = Path(spec.origin).resolve(strict=True).parent.parent
    rows = binding["python_source"]["files"]
    graph = {
        "reference_sources": {
            "vllm": {
                "revision": VLLM_REVISION,
                "files": [
                    {
                        "path": row["path"],
                        "sha256": row["expected_sha256"],
                        "bytes": row["expected_bytes"],
                    }
                    for row in rows
                ],
            }
        }
    }
    allowances = {
        row["path"]: (row["observed_sha256"], row["reason"])
        for row in rows
        if row["status"] == "allowed-mismatch"
    }
    observed = image_support.build_binding(
        graph,
        site_root,
        allowances,
        tuple(row["path"] for row in binding["native_artifacts"]),
    )
    if any(
        observed[key] != binding[key] for key in ("python_source", "native_artifacts")
    ):
        raise OfficialBridgeCaptureError("installed reference image files differ")
    for relative, digest in _CAPTURE_UPSTREAM_FILES.items():
        if _file_sha256(site_root / relative) != digest:
            raise OfficialBridgeCaptureError(
                f"capture upstream source differs: {relative}"
            )
    return binding


def _validate_model_root(model_root: Path) -> Path:
    root = Path(model_root).expanduser().resolve(strict=True)
    if _file_sha256(root / "config.json") != CONFIG_SHA256:
        raise OfficialBridgeCaptureError("official Target config hash differs")
    if _file_sha256(root / "model.safetensors.index.json") != INDEX_SHA256:
        raise OfficialBridgeCaptureError("official Target index hash differs")
    config = load_support._load_object(root / "config.json", "Target config")
    text = load_support._validate_target(config, _CAPTURE_LAYER)
    expected = {
        "hidden_size": 6144,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
    }
    if any(text.get(key) != value for key, value in expected.items()):
        raise OfficialBridgeCaptureError("official bridge topology differs")
    if load_support._is_moe_layer(text, _CAPTURE_LAYER) is not True or any(
        load_support._is_moe_layer(text, layer_id) for layer_id in _UPSTREAM_LAYERS
    ):
        raise OfficialBridgeCaptureError("official dense-to-MoE boundary differs")
    return root


def _tensor_to_capture(value: object, label: str) -> CapturedTensor:
    import torch

    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise OfficialBridgeCaptureError(f"{label} is not a strided Torch tensor")
    dtype = {
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
        torch.int32: "int32",
    }.get(value.dtype)
    if dtype is None:
        raise OfficialBridgeCaptureError(f"{label} dtype is unsupported: {value.dtype}")
    contiguous = value.detach().contiguous().cpu()
    payload = contiguous.view(torch.uint8).numpy().tobytes(order="C")
    return CapturedTensor(
        dtype=dtype,
        shape=tuple(int(item) for item in contiguous.shape),
        element_strides=tuple(int(item) for item in contiguous.stride()),
        payload=payload,
    )


def _find_runner(layer: object) -> tuple[object, object, object]:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    mlp = getattr(layer, "mlp", None)
    gate = getattr(mlp, "gate", None)
    modules = getattr(layer, "modules", None)
    if mlp is None or gate is None or not callable(modules):
        raise OfficialBridgeCaptureError("official layer-3 MLP/Gate seam is absent")
    runners = [module for module in modules() if isinstance(module, MoERunner)]
    if len(runners) != 1 or getattr(mlp, "experts", None) is not runners[0]:
        raise OfficialBridgeCaptureError(
            f"expected one authoritative MoE runner, found {len(runners)}"
        )
    return mlp, gate, runners[0]


def _capture_native_operands(layer: object) -> dict[str, CapturedTensor]:
    import torch
    from verify_resident_operand_oracle import (
        _native_parameter_name,
        _physical_tensor_bytes,
    )

    parameters = dict(layer.named_parameters())
    native: dict[str, CapturedTensor] = {}
    for view_id in sorted(REQUIRED_RESIDENT_VIEW_IDS):
        name = _native_parameter_name(view_id).removeprefix("model.layers.3.")
        if name not in parameters:
            raise OfficialBridgeCaptureError(
                f"native Resident parameter is absent: {name}"
            )
        tensor = parameters[name]
        dtype = {
            torch.bfloat16: "bf16",
            torch.float32: "fp32",
            torch.int32: "int32",
            torch.float8_e4m3fn: "fp8_e4m3",
        }.get(tensor.dtype)
        if dtype is None:
            raise OfficialBridgeCaptureError(f"native Resident dtype differs: {name}")
        payload, shape, strides = _physical_tensor_bytes(tensor)
        native[view_id] = CapturedTensor(dtype, tuple(shape), tuple(strides), payload)
    return native


def _guard_memory(limit: int, label: str) -> None:
    import torch

    observed = max(
        int(torch.cuda.max_memory_allocated()),
        int(torch.cuda.max_memory_reserved()),
        int(load_support._rss_bytes()),
    )
    if observed > limit:
        raise OfficialBridgeCaptureError(
            f"{label} exceeded memory ceiling: {observed} > {limit}"
        )


def _capture_layer3(
    layer: object,
    carry: full_reference.Carry,
    topk_buffer: object,
    vllm_config: object,
) -> CapturePass:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = forward_support._allocate_caches(layer, vllm_config)
    metadata, slot_mapping = forward_support._decode_metadata(layer, layouts, _POSITION)
    if getattr(layer.self_attn, "indexer", None) is not None:
        raise OfficialBridgeCaptureError(
            "official layer 3 unexpectedly owns an indexer"
        )
    full_reference._topk_semantics(topk_buffer)
    mlp, gate, runner = _find_runner(layer)
    position = torch.tensor([_POSITION], dtype=torch.long, device="cuda")
    with BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner) as hook:
        with (
            torch.inference_mode(),
            set_forward_context(
                metadata,
                vllm_config,
                num_tokens=1,
                slot_mapping=slot_mapping,
                skip_compiled=True,
            ),
        ):
            hidden, residual = layer(position, carry.hidden, carry.residual)
        torch.cuda.synchronize()
        captured = hook.finish()
    expected_shape = (1, 6144)
    if (
        tuple(hidden.shape) != expected_shape
        or tuple(residual.shape) != expected_shape
        or not bool(torch.isfinite(hidden).all().item())
        or not bool(torch.isfinite(residual).all().item())
    ):
        raise OfficialBridgeCaptureError("layer-3 output carry differs")
    if not torch.equal(hidden, captured["combined_output"]):
        raise OfficialBridgeCaptureError(
            "captured combined output differs from MLP output"
        )
    validate_layer3_execution(
        forward_support._tensor_receipt(hidden)["sha256"],
        forward_support._tensor_receipt(residual)["sha256"],
    )
    main_name = layer.self_attn.layer_name
    main_receipt = forward_support._tensor_receipt(caches[main_name])
    if main_receipt["nonzero_count"] == 0:
        raise OfficialBridgeCaptureError("layer-3 MLA cache did not advance")
    return CapturePass(
        artifacts={
            name: _tensor_to_capture(value, name) for name, value in captured.items()
        },
        native_operands=_capture_native_operands(layer),
    )


def _capture_once(
    model_root: Path,
    vllm_config: object,
    text: dict[str, object],
    memory_ceiling_bytes: int,
) -> CapturePass:
    import torch

    torch.cuda.reset_peak_memory_stats()
    topk_buffer = torch.empty(
        _MAX_POSITIONS,
        load_support._positive_int(text.get("index_topk"), "index_topk"),
        dtype=torch.int32,
        device="cuda",
    )
    topk_buffer.fill_(-2)
    embedding = forward_support._read_tensor_row(
        model_root, "model.embed_tokens.weight", _TOKEN_ID
    ).to(device="cuda", dtype=vllm_config.model_config.dtype)
    carry = full_reference.Carry(embedding, None)
    for layer_id in _UPSTREAM_LAYERS:
        torch.cuda.reset_peak_memory_stats()
        with forward_support._loaded_layer(
            model_root, layer_id, vllm_config, topk_buffer
        ) as loaded:
            carry, execution = full_reference._execute_layer(
                loaded.module,
                carry,
                topk_buffer,
                vllm_config,
                text,
                layer_id,
            )
            validate_upstream_execution(layer_id, execution)
            _guard_memory(memory_ceiling_bytes, f"layer {layer_id}")
        del loaded
        gc.collect()
        torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    with forward_support._loaded_layer(
        model_root, _CAPTURE_LAYER, vllm_config, topk_buffer
    ) as loaded:
        result = _capture_layer3(loaded.module, carry, topk_buffer, vllm_config)
        _guard_memory(memory_ceiling_bytes, "layer 3 bridge")
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(
    *,
    model_root: Path,
    plan_path: Path,
    output_dir: Path,
    memory_ceiling_bytes: int,
    image_binding_path: Path = _DEFAULT_IMAGE_BINDING,
) -> dict[str, object]:
    if (
        type(memory_ceiling_bytes) is not int
        or not 0 < memory_ceiling_bytes <= _MAX_MEMORY_CEILING
    ):
        raise OfficialBridgeCaptureError("memory ceiling exceeds the 96 GiB gate")
    output = fixture_output_path(output_dir)
    root = _validate_model_root(model_root)
    if output.exists() or output.is_symlink():
        # Verification is cheap, but compilation below remains necessary on a
        # fresh run to bind the current Plan and exact source bytes.
        existing = verify_bridge_fixture(output)
    else:
        existing = None
    binding = verify_reference_installation(image_binding_path)
    resident_views, resident_payloads, plan_sha256 = compile_bridge_resident_evidence(
        root, plan_path
    )
    config = load_support._load_object(root / "config.json", "Target config")
    text = load_support._validate_target(config, _CAPTURE_LAYER)
    import torch
    from vllm.config import set_current_vllm_config

    if (
        torch.__version__ != binding["runtime"]["torch_version"]
        or version("vllm") != binding["runtime"]["vllm_version"]
        or torch.version.cuda != binding["runtime"]["torch_cuda_version"]
    ):
        raise OfficialBridgeCaptureError("installed reference runtime versions differ")

    torch.cuda.set_device(0)
    capability = list(torch.cuda.get_device_capability(0))
    if capability != [12, 1]:
        raise OfficialBridgeCaptureError(
            f"pinned bridge requires SM121, observed {capability}"
        )
    vllm_config = forward_support._make_vllm_config(root, _MAX_POSITIONS, _BLOCK_SIZE)
    target = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "source": f"hf://{MODEL_ID}@{MODEL_REVISION}",
        "config_sha256": CONFIG_SHA256,
        "index_sha256": INDEX_SHA256,
        "source_layout_sha256": SOURCE_LAYOUT_SHA256,
        "model_plan_sha256": plan_sha256,
    }
    reference = {
        "container_image": REFERENCE_IMAGE,
        "container_image_id": REFERENCE_IMAGE_ID,
        "image_binding_sha256": REFERENCE_BINDING_SHA256,
        "vllm_revision": VLLM_REVISION,
        "capture_runner_sha256": _file_sha256(Path(__file__).resolve()),
        "capture_hook_sha256": _file_sha256((_HERE / "capture_hook.py").resolve()),
        "full_model_reference_sha256": _file_sha256(
            Path(full_reference.__file__).resolve()
        ),
        "layer_forward_support_sha256": _file_sha256(
            Path(forward_support.__file__).resolve()
        ),
        "freezer_sha256": _file_sha256(_HERE / "freezer.py"),
        "resident_evidence_sha256": _file_sha256(_HERE / "resident_evidence.py"),
    }
    for field, module_name in (
        ("resident_adapter_sha256", "mirage.adapters.glm_moe_dsa_resident"),
        ("fp8_transform_sha256", "mirage.adapters.glm_moe_dsa_fp8"),
        ("source_reader_sha256", "mirage.source_reader"),
        ("native_operand_oracle_sha256", "verify_resident_operand_oracle"),
    ):
        reference[field] = _file_sha256(
            Path(import_module(module_name).__file__).resolve()
        )
    input_binding = {
        "execution_mode": "official-layer-streamed-single-rank",
        "token_id": _TOKEN_ID,
        "position": _POSITION,
        "upstream_layer_ids": list(_UPSTREAM_LAYERS),
        "capture_layer_id": _CAPTURE_LAYER,
        "max_positions": _MAX_POSITIONS,
        "block_size": _BLOCK_SIZE,
    }
    environment = {
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_capability": capability,
        "torch_version": torch.__version__,
        "vllm_version": version("vllm"),
    }
    if existing is not None:
        expected = {
            "target": target,
            "reference": reference,
            "input": input_binding,
            "environment": environment,
            "resident_views": resident_views,
        }
        if any(existing.get(key) != value for key, value in expected.items()):
            raise OfficialBridgeCaptureError(
                "published fixture differs from current Plan/source/reference"
            )
        return existing

    with (
        load_support._single_rank(vllm_config),
        set_current_vllm_config(vllm_config),
    ):
        return freeze_bridge_fixture(
            output,
            capture_once=lambda: _capture_once(
                root, vllm_config, text, memory_ceiling_bytes
            ),
            target=target,
            reference=reference,
            input_binding=input_binding,
            environment=environment,
            resident_views=resident_views,
            resident_payloads=resident_payloads,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, default=_DEFAULT_IMAGE_BINDING)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify published bytes without Torch, vLLM, Target, or GPU",
    )
    parser.add_argument(
        "--expected-receipt-sha256",
        help="externally trusted canonical receipt hash (verify-only)",
    )
    parser.add_argument("--memory-ceiling-bytes", type=int, default=_MAX_MEMORY_CEILING)
    args = parser.parse_args()
    if not args.verify_only and (args.model is None or args.plan is None):
        parser.error("--model and --plan are required for capture")
    if args.expected_receipt_sha256 is not None and not args.verify_only:
        parser.error("--expected-receipt-sha256 requires --verify-only")
    try:
        if args.verify_only:
            receipt = verify_bridge_fixture(args.output_dir)
            if (
                args.expected_receipt_sha256 is not None
                and canonical_sha256(receipt) != args.expected_receipt_sha256
            ):
                raise BridgeFixtureError("externally bound receipt hash differs")
        else:
            from mirage.errors import MirageError

            try:
                receipt = run(
                    model_root=args.model,
                    plan_path=args.plan,
                    output_dir=args.output_dir,
                    memory_ceiling_bytes=args.memory_ceiling_bytes,
                    image_binding_path=args.image_binding,
                )
            except MirageError as exc:
                parser.error(str(exc))
    except (
        BridgeFixtureError,
        OfficialBridgeCaptureError,
        BridgeCaptureHookError,
        ResidentEvidenceError,
        image_support.ImageBindingError,
        load_support.ReferenceProbeError,
        OSError,
        ImportError,
        PackageNotFoundError,
    ) as exc:
        parser.error(str(exc))
    print(
        "bridge_fixture=pass "
        f"receipt_sha256={canonical_sha256(receipt)} "
        f"model_plan_sha256={receipt['target']['model_plan_sha256']} "
        f"capture_sha256={receipt['first_capture_sha256']} "
        f"output={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
