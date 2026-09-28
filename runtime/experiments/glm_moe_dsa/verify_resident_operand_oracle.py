"""Compare compiled or published Resident operands with pinned native vLLM bytes.

The legacy CLI compiles one recipe; the Package API reads externally bound,
already-published views and never invokes that compiler. Both compare physical
storage byte-for-byte. The Package API loads/finalizes once under the pinned
Worker profile but executes no decoder forward and excludes global operands.
Mirage's online Runtime never imports this offline module.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import layer_load_probe as support

from mirage.adapters.glm_moe_dsa_resident import (
    _derive_recipes,
    _GlmMoeDsaResidentRecipeCompiler,
    _load_config,
    _plan_operands,
    _read_plan_for_adapter,
)
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity
from mirage.model_package import (
    _hash_reader_range,
    _parse_model_root,
    _parse_resident_index,
    _read_json,
    _safe_relative,
    describe_model_package_files,
    verify_model_package,
)
from mirage.resident_build import _source_identities
from mirage.source_reader import SourceTensorReader


class ResidentOperandOracleError(RuntimeError):
    """Raised when a compiled Resident operand differs from native finalization."""


_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_LAYER_VIEW = re.compile(r"^resident\.layer\.(?P<layer>[0-9]+)\.(?P<role>.+)$")
_MODEL_ID = "zai-org/GLM-5.3"
_REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
_CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
_INDEX_SHA256 = "e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf"
_LAYOUT_SHA256 = "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"
_REFERENCE_IMAGE = "ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3"
_REFERENCE_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
_VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
_MEMORY_CEILING_BYTES = 96 * 1024**3
_FINALIZER_FILE = "vllm/model_executor/model_loader/utils.py"
# New Package Oracle extension: Main independently checked pristine and image bytes.
_FINALIZER_SHA256 = "2ec57706b75e77b45ae664796f2963bcd222bb1b9df3752cab6fd8b1660d925c"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    reader = BufferedPreadReader(path)
    try:
        digest = _hash_reader_range(reader, 0, reader.identity.size, "Oracle file")
        reader.verify_unchanged()
        return digest
    finally:
        reader.close()


def _canonical_sha256(value: object) -> str:
    return _sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())


def _validate_oracle_binding(
    *,
    model_id: str,
    revision: str,
    config_sha256: str,
    index_sha256: str,
    layout_sha256: str,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int,
) -> None:
    if model_id != _MODEL_ID or revision != _REVISION:
        raise ResidentOperandOracleError(
            "Resident Oracle only accepts the pinned official Target"
        )
    if (
        config_sha256 != _CONFIG_SHA256
        or index_sha256 != _INDEX_SHA256
        or layout_sha256 != _LAYOUT_SHA256
    ):
        raise ResidentOperandOracleError("Resident Oracle Target hashes differ")
    if _IMAGE_ID.fullmatch(container_image_id) is None:
        raise ResidentOperandOracleError("container image ID must be immutable")
    if container_image != _REFERENCE_IMAGE or container_image_id != _REFERENCE_IMAGE_ID:
        raise ResidentOperandOracleError("Resident Oracle reference image differs")
    if not 0 < memory_ceiling_bytes <= _MEMORY_CEILING_BYTES:
        raise ResidentOperandOracleError(
            "Resident Oracle memory ceiling exceeds the 96 GiB execution gate"
        )


def _physical_tensor_bytes(value: object) -> tuple[bytes, list[int], list[int]]:
    import torch

    tensor = value.detach()
    shape = list(tensor.shape)
    strides = list(tensor.stride())
    if not shape or len(shape) != len(strides) or any(item <= 0 for item in strides):
        raise ResidentOperandOracleError("native operand has unsupported strides")
    span = 1 + sum((extent - 1) * stride for extent, stride in zip(shape, strides))
    physical = torch.as_strided(
        tensor,
        (span,),
        (1,),
        storage_offset=tensor.storage_offset(),
    )
    return physical.view(torch.uint8).cpu().numpy().tobytes(), shape, strides


def _logical_contiguous_tensor_bytes(
    value: object,
) -> tuple[bytes, list[int], list[int], int, list[int]]:
    """Materialize one native logical tensor into Mirage's contiguous layout."""

    import torch

    tensor = value.detach()
    shape = list(tensor.shape)
    native_strides = list(tensor.stride())
    if (
        not shape
        or len(shape) != len(native_strides)
        or any(item <= 0 for item in native_strides)
    ):
        raise ResidentOperandOracleError("native operand has unsupported strides")
    logical = tensor.contiguous()
    return (
        logical.view(torch.uint8).cpu().numpy().tobytes(),
        shape,
        native_strides,
        tensor.storage_offset(),
        list(logical.stride()),
    )


def _mla_native_layout(role: str, spec: Any) -> tuple[list[int], int]:
    head_width = spec.qk_nope_head_dim + spec.value_head_dim
    latent_stride = spec.attention_heads * head_width
    if role == "w_uk_t":
        return [head_width, 1, latent_stride], 0
    if role == "w_uv":
        return [head_width, latent_stride, 1], spec.qk_nope_head_dim
    raise ResidentOperandOracleError(f"unknown MLA factor role: {role}")


def _native_parameter_name(view_id: str) -> str:
    match = _LAYER_VIEW.fullmatch(view_id)
    if match is None:
        raise ResidentOperandOracleError("oracle supports decoder-layer views only")
    layer = int(match.group("layer"))
    role = match.group("role")
    prefix = f"model.layers.{layer}"
    identities = {
        "input_norm.gamma": f"{prefix}.input_layernorm.weight",
        "q_a_norm.gamma": f"{prefix}.self_attn.q_a_layernorm.weight",
        "kv_a_norm.gamma": f"{prefix}.self_attn.kv_a_layernorm.weight",
        "post_attention_norm.gamma": f"{prefix}.post_attention_layernorm.weight",
        "indexer.k_norm.weight": f"{prefix}.self_attn.indexer.k_norm.weight",
        "indexer.k_norm.bias": f"{prefix}.self_attn.indexer.k_norm.bias",
        "indexer.wk_weights": (f"{prefix}.self_attn.indexer.wk_weights_proj.weight"),
        "w_uk_t": f"{prefix}.self_attn.W_UK_T",
        "w_uv": f"{prefix}.self_attn.W_UV",
        "router.weight": f"{prefix}.mlp.gate.weight",
        "router.correction_bias": f"{prefix}.mlp.gate.e_score_correction_bias",
    }
    if role in identities:
        return identities[role]
    suffix = None
    for plan_prefix, native_prefix in (
        ("qkv_a", "self_attn.fused_qkv_a_proj"),
        ("q_b", "self_attn.q_b_proj"),
        ("indexer.q_b", "self_attn.indexer.wq_b"),
        ("attention_output", "self_attn.o_proj"),
        ("dense.gate_up", "mlp.gate_up_proj"),
        ("dense.down", "mlp.down_proj"),
        ("shared.gate_up", "mlp.shared_experts.gate_up_proj"),
        ("shared.down", "mlp.shared_experts.down_proj"),
    ):
        if role == f"{plan_prefix}.weight":
            suffix = f"{native_prefix}.weight"
            break
        if role == f"{plan_prefix}.inverse_scale":
            suffix = f"{native_prefix}.weight_scale_inv"
            break
    if suffix is None:
        raise ResidentOperandOracleError(
            f"requested view has no frozen native mapping: {view_id}"
        )
    return f"{prefix}.{suffix}"


def _compare_native_operand(
    native: object, operand: dict[str, object], expected_payload: bytes, spec: Any
) -> dict[str, object]:
    view_id = str(operand["view_id"])
    native_name = _native_parameter_name(view_id)
    dtype = {
        "bf16": "torch.bfloat16",
        "fp32": "torch.float32",
        "fp8_e4m3": "torch.float8_e4m3fn",
        "int32": "torch.int32",
    }.get(operand["dtype"])
    if (
        dtype is None
        or str(native.dtype) != dtype
        or native.device.type != "cuda"
        or native.element_size() != operand["element_bytes"]
    ):
        raise ResidentOperandOracleError(f"native dtype/device differs: {view_id}")
    role = _LAYER_VIEW.fullmatch(view_id).group("role")
    native_strides = native_offset = None
    comparison = "native-physical-storage"
    if role in {"w_uk_t", "w_uv"}:
        payload, shape, native_strides, native_offset, strides = (
            _logical_contiguous_tensor_bytes(native)
        )
        expected_strides, expected_offset = _mla_native_layout(role, spec)
        if native_strides != expected_strides or native_offset != expected_offset:
            raise ResidentOperandOracleError(
                f"native MLA view layout differs: {view_id}"
            )
        comparison = "native-logical-contiguous-materialization"
    else:
        payload, shape, strides = _physical_tensor_bytes(native)
    if (
        shape != operand["shape"]
        or strides != operand["element_strides"]
        or len(payload) != operand["bytes"]
        or payload != expected_payload
    ):
        raise ResidentOperandOracleError(f"Resident operand differs: {view_id}")
    return {
        "view_id": view_id,
        "native_parameter": native_name,
        "shape": shape,
        "element_strides": strides,
        "bytes": len(payload),
        "sha256": _sha256(payload),
        "byte_exact": True,
        "comparison": comparison,
        **(
            {
                "native_element_strides": native_strides,
                "native_storage_offset": native_offset,
            }
            if native_strides is not None
            else {}
        ),
    }


def _package_path(root: Path, relative: str) -> Path:
    """Static admission only; checking a path does not make later opens race-safe."""
    if root.is_symlink():
        raise ResidentOperandOracleError("Package root symlink is forbidden")
    path = root
    for component in _safe_relative(relative, "Oracle package path").parts:
        path /= component
        if path.is_symlink():
            raise ResidentOperandOracleError(
                f"Package symlink is forbidden: {relative}"
            )
    if not path.is_file():
        raise ResidentOperandOracleError(
            f"Package leaf is not a regular file: {relative}"
        )
    return path


@contextmanager
def _verified_package(package_root: Path, expected_model_root_sha256: str):
    """Read published physical views, without invoking any recipe compiler."""
    if (
        type(expected_model_root_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_model_root_sha256) is None
    ):
        raise ResidentOperandOracleError("invalid external Model root hash")
    try:
        if Path(package_root).is_symlink():
            raise ResidentOperandOracleError("Package root symlink is forbidden")
        root = Path(package_root).resolve(strict=True)
        root_payload, _root = _read_json(
            _package_path(root, "model.index.json"), "Oracle root"
        )
        if _sha256(root_payload) != expected_model_root_sha256:
            raise ResidentOperandOracleError("external Model root hash differs")
        # Check original manifest paths before the generic verifier resolves them
        # and before it reads any pack payload, including excluded Expert packs.
        _, _, plan_child, resident_child, experts = _parse_model_root(_root)
        for child in (plan_child, resident_child, *experts):
            path = _package_path(root, str(child["relative_path"]))
            _, index = _read_json(path, "Oracle child")
            if child is not plan_child:
                relative = _safe_relative(
                    index.get("pack_relative_path")
                    if child is resident_child
                    else "experts.pack",
                    "Oracle pack",
                )
                _package_path(root, str(path.parent.relative_to(root) / relative))
        verification = verify_model_package(root)
        files = {row.file_id: row for row in describe_model_package_files(root)}
        identities = {
            key: LocalFileIdentity.from_stat(
                _package_path(root, row.relative_path).stat()
            )
            for key, row in files.items()
        }
        plan_payload, plan = _read_json(
            root / files["plan"].relative_path, "Oracle Plan"
        )
        resident_payload, resident = _read_json(
            root / files["resident-index"].relative_path, "Oracle Resident index"
        )
        if (
            verification.model_index_sha256 != expected_model_root_sha256
            or files["model-index"].sha256 != expected_model_root_sha256
            or _sha256(plan_payload) != verification.plan_sha256
            or _sha256(resident_payload) != verification.resident_index_sha256
        ):
            raise ResidentOperandOracleError("published Package metadata changed")
        _identity, parsed = _parse_resident_index(resident)
        views = [parsed["views"][row["view_id"]] for row in plan["resident_operands"]]
        # Bound read ranges/hashes must not alias the caller's mutable metadata.
        by_id = {row["view_id"]: dict(row) for row in views}
        reader = BufferedPreadReader(root / files["resident-pack"].relative_path)
        try:

            def check_files() -> None:
                if (
                    reader.identity != identities["resident-pack"]
                    or reader.identity.size != files["resident-pack"].bytes
                    or _hash_reader_range(
                        reader, 0, reader.identity.size, "Oracle Resident pack"
                    )
                    != files["resident-pack"].sha256
                ):
                    raise ResidentOperandOracleError(
                        "retained Resident pack identity/hash differs"
                    )
                # Check metadata and file identities after the long retained-FD
                # hash, including mutations occurring while that read ran.
                for key, row in files.items():
                    path = _package_path(root, row.relative_path)
                    if LocalFileIdentity.from_stat(path.stat()) != identities[key]:
                        raise ResidentOperandOracleError(
                            f"Package file identity changed: {key}"
                        )
                    if (
                        row.role not in {"resident-pack", "expert-pack"}
                        and _file_sha256(path) != row.sha256
                    ):
                        raise ResidentOperandOracleError(
                            f"Package metadata hash changed: {key}"
                        )

            check_files()

            def read_view(
                view_id: str, *, offset: int = 0, length: int | None = None
            ) -> bytes:
                if view_id not in by_id:
                    raise ResidentOperandOracleError(
                        "view is outside published Package"
                    )
                view = by_id[view_id]
                if type(offset) is not int or offset < 0 or offset >= view["length"]:
                    raise ResidentOperandOracleError(
                        "view offset is outside physical extent"
                    )
                if length is None:
                    length = view["length"] - offset
                if (
                    type(length) is not int
                    or length <= 0
                    or offset + length > view["length"]
                ):
                    raise ResidentOperandOracleError(
                        "view length is outside physical extent"
                    )
                payload = reader.read_exact(view["offset"] + offset, length, view_id)
                if (
                    offset == 0
                    and length == view["length"]
                    and _sha256(payload) != view["sha256"]
                ):
                    raise ResidentOperandOracleError(
                        f"published view hash differs: {view_id}"
                    )
                return payload

            yield (
                {
                    "verification": verification.to_dict(),
                    "plan": plan,
                    "views": views,
                },
                read_view,
            )
            check_files()
        finally:
            reader.close()
    except (MirageError, OSError) as error:
        raise ResidentOperandOracleError(
            f"published Package verification failed: {error}"
        ) from error


@contextmanager
def _verified_package_layer(
    package_root: Path, expected_model_root_sha256: str, *, layer_id: int
):
    if type(layer_id) is not int or layer_id < 0:
        raise ResidentOperandOracleError("invalid layer ID")
    with _verified_package(package_root, expected_model_root_sha256) as (package, read):
        selected, global_views, other_layers = [], [], []
        for view in package["views"]:
            view_id = view["view_id"]
            match = _LAYER_VIEW.fullmatch(view_id)
            if match is None:
                if view_id not in {
                    "resident.embedding.weight",
                    "resident.final_norm.gamma",
                    "resident.lm_head.weight",
                    "resident.rope.cos_sin_cache",
                }:
                    raise ResidentOperandOracleError(
                        f"unrecognized non-layer view: {view_id}"
                    )
                global_views.append(view_id)
            elif int(match.group("layer")) == layer_id:
                _native_parameter_name(view_id)
                selected.append(view)
            else:
                other_layers.append(view_id)
        if not selected:
            raise ResidentOperandOracleError("requested layer has no Resident views")
        required = {row["view_id"] for row in selected}
        consumed = set()

        def read_view(view_id: str) -> bytes:
            if view_id not in required:
                raise ResidentOperandOracleError("view is outside requested layer")
            payload = read(view_id)
            consumed.add(view_id)
            return payload

        yield (
            {
                **package,
                "views": selected,
                "excludedGlobalViews": global_views,
                "excludedOtherLayerViews": other_layers,
            },
            read_view,
        )
        if consumed != required:
            raise ResidentOperandOracleError("not every requested layer view was read")


def _finalizer_source(
    vllm_source: Path, site_root: Path, function: object
) -> dict[str, object]:
    if (
        function.__module__ != "vllm.model_executor.model_loader.utils"
        or function.__qualname__ != "process_weights_after_loading"
        or Path(inspect.getsourcefile(function) or "").resolve(strict=True)
        != (site_root / _FINALIZER_FILE).resolve()
    ):
        raise ResidentOperandOracleError("actual finalizer callable differs")
    for root in (vllm_source, site_root):
        if _file_sha256(root / _FINALIZER_FILE) != _FINALIZER_SHA256:
            raise ResidentOperandOracleError("pinned finalizer source hash differs")
    return {
        "path": _FINALIZER_FILE,
        "upstream_sha256": _FINALIZER_SHA256,
        "installed_sha256": _FINALIZER_SHA256,
        "qualified_name": f"{function.__module__}.{function.__qualname__}",
        "function_source_sha256": _sha256(inspect.getsource(function).encode()),
    }


def _package_source_provenance(model_root: Path, inspection, views, layer_id: int):
    expected = {}
    for view in views:
        if not view["sources"]:
            raise ResidentOperandOracleError(
                f"layer view has no source provenance: {view['view_id']}"
            )
        for row in view["sources"]:
            name = row["name"]
            if not name.startswith(f"model.layers.{layer_id}.") or (
                name in expected and expected[name] != row
            ):
                raise ResidentOperandOracleError(
                    "layer source provenance is inconsistent"
                )
            expected[name] = row
    inventory = {row.name: row for row in inspection.tensor_records}
    if not set(expected) <= set(inventory):
        raise ResidentOperandOracleError(
            "published source is absent from fresh inventory"
        )
    records = tuple(inventory[name] for name in sorted(expected))
    result = []
    with SourceTensorReader(model_root, inspection.shard_file_bytes, records) as source:
        for record in records:
            actual = _source_identities((source.read(record),))[0]
            if actual != expected[record.name] or record.expert is not None:
                raise ResidentOperandOracleError(
                    f"published source identity differs: {record.name}"
                )
            result.append(
                {**actual, "dtype": record.dtype, "shape": list(record.shape)}
            )
    return result


def verify_resident_package_layer(
    *,
    package_root: Path,
    expected_model_root_sha256: str,
    model_root: Path,
    layer_id: int,
    vllm_source: Path,
    image_binding: Path,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int = _MEMORY_CEILING_BYTES,
) -> dict[str, object]:
    """Compare all published Resident views of one official layer, not its forward.

    API only. The Package root is externally pinned; no recipe is recompiled.
    Return only after native cleanup and retained-Pack post-verification succeed.
    """
    if type(memory_ceiling_bytes) is not int:
        raise ResidentOperandOracleError("memory ceiling must be an integer")
    _validate_oracle_binding(
        model_id=_MODEL_ID,
        revision=_REVISION,
        config_sha256=_CONFIG_SHA256,
        index_sha256=_INDEX_SHA256,
        layout_sha256=_LAYOUT_SHA256,
        container_image=container_image,
        container_image_id=container_image_id,
        memory_ceiling_bytes=memory_ceiling_bytes,
    )
    started = time.monotonic()
    with _verified_package_layer(
        package_root, expected_model_root_sha256, layer_id=layer_id
    ) as (package, read_view):
        identity = package["plan"]["identity"]
        if any(
            identity.get(key) != value
            for key, value in {
                "model_id": _MODEL_ID,
                "revision": _REVISION,
                "source_layout_sha256": _LAYOUT_SHA256,
                "target_sm": "sm_121",
                "checkpoint_storage_dtype": "fp8",
                "compute_dtype": "bf16",
                "accumulation_dtype": "fp32",
                "router_scoring_dtype": "fp32",
            }.items()
        ):
            raise ResidentOperandOracleError(
                "published Package Target identity differs"
            )
        model_root = Path(model_root).resolve(strict=True)
        for name, digest in (
            ("config.json", _CONFIG_SHA256),
            ("model.safetensors.index.json", _INDEX_SHA256),
        ):
            if _file_sha256(model_root / name) != digest:
                raise ResidentOperandOracleError(f"Target {name} hash differs")
        config = support._load_object(model_root / "config.json", "Target config")
        text = support._validate_target(config, layer_id)
        inspection = inspect_model(model_root, hash_router=False)
        if inspection.layout_sha256 != _LAYOUT_SHA256:
            raise ResidentOperandOracleError("fresh Target layout hash differs")
        source_files = {
            row["shard"] for view in package["views"] for row in view["sources"]
        } | {"config.json", "model.safetensors.index.json"}
        source_files = {
            name: LocalFileIdentity.from_stat((model_root / name).stat())
            for name in source_files
        }
        source_rows = _package_source_provenance(
            model_root, inspection, package["views"], layer_id
        )
        spec = _load_config(model_root)

        import layer_forward_probe as forward
        import torch
        import vllm
        from reference_profile import worker_reference_profile
        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        vllm_config = forward._make_vllm_config(model_root, 128, 64)
        results = []
        topk = loaded = native = None
        parameters = {}
        try:
            with (
                support._single_rank(vllm_config),
                worker_reference_profile(
                    vllm_config,
                    vllm_source=vllm_source,
                    image_binding=image_binding,
                    pdl_enabled=False,
                ) as profile,
                torch.inference_mode(),
            ):
                profile_identity = profile.identity
                finalizer = _finalizer_source(
                    vllm_source,
                    Path(vllm.__file__).resolve(strict=True).parent.parent,
                    process_weights_after_loading,
                )
                topk = torch.empty(
                    128, text["index_topk"], dtype=torch.int32, device="cuda"
                )
                with forward._loaded_layer(
                    model_root, layer_id, vllm_config, topk
                ) as loaded:
                    try:
                        parameters = {
                            f"model.layers.{layer_id}.{name}": value
                            for name, value in loaded.module.named_parameters()
                        }
                        load_receipt = loaded.load_receipt
                        for view in package["views"]:
                            native_name = _native_parameter_name(view["view_id"])
                            if native_name not in parameters:
                                raise ResidentOperandOracleError(
                                    f"native operand is missing: {native_name}"
                                )
                            native = parameters[native_name]
                            result = _compare_native_operand(
                                native, view, read_view(view["view_id"]), spec
                            )
                            results.append(
                                {
                                    **result,
                                    "dtype": view["dtype"],
                                    "native_dtype": str(native.dtype),
                                    "element_bytes": view["element_bytes"],
                                    "pack_offset": view["offset"],
                                    "sources": view["sources"],
                                    "source_set_sha256": view["source_set_sha256"],
                                }
                            )
                        torch.cuda.synchronize()
                        resources = {
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                            "rss_at_compare_bytes": support._rss_bytes(),
                        }
                        if max(resources.values()) > memory_ceiling_bytes:
                            raise ResidentOperandOracleError(
                                "native oracle exceeded memory ceiling"
                            )
                    finally:
                        parameters.clear()
                        native = loaded = None
                topk = None
        finally:
            parameters.clear()
            native = loaded = topk = None
            gc.collect()
            torch.cuda.empty_cache()
        for name, before in source_files.items():
            if LocalFileIdentity.from_stat((model_root / name).stat()) != before:
                raise ResidentOperandOracleError(
                    f"Target source changed during native load: {name}"
                )
        result = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-published-resident-layer-oracle",
            "status": "pass",
            "layer_id": layer_id,
            "scope": "published layer operands only; no decoder forward or global-operand comparison",
            "all_layer_views_compared": True,
            "excludedGlobalViews": package["excludedGlobalViews"],
            "excludedOtherLayerViews": package["excludedOtherLayerViews"],
            "target": {
                "model_id": _MODEL_ID,
                "revision": _REVISION,
                "config_sha256": _CONFIG_SHA256,
                "index_sha256": _INDEX_SHA256,
                "source_layout_sha256": _LAYOUT_SHA256,
            },
            "package": package["verification"],
            "implementation": {
                "container_image": container_image,
                "container_image_id": container_image_id,
                "worker_reference_profile": profile_identity,
                "norm_dispatch_observed": False,
                "finalizer_source_extension": finalizer,
                "helper_source_sha256": {
                    "oracle": _file_sha256(Path(__file__)),
                    "layer_forward_probe": _file_sha256(Path(forward.__file__)),
                    "layer_load_probe": _file_sha256(Path(support.__file__)),
                    **{
                        "mirage/" + name: _file_sha256(
                            Path(inspect.getfile(BufferedPreadReader)).parent / name
                        )
                        for name in ("io_reader.py", "model_package.py", "package.py")
                    },
                },
            },
            "source": {
                "tensors": source_rows,
                "source_set_sha256": _canonical_sha256(source_rows),
            },
            "native_load": load_receipt,
            "operands": results,
            "resources": {**resources, "memory_ceiling_bytes": memory_ceiling_bytes},
        }
    result["resources"]["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return result


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            written = stream.write(payload)
            if written != len(payload):
                raise ResidentOperandOracleError(
                    f"oracle report short write: {written} != {len(payload)}"
                )
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def verify_resident_recipe(
    *,
    model_root: Path,
    plan_path: Path,
    requested_view: str,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    expected_layout_sha256: str,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int,
) -> dict[str, object]:
    import torch
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.nvidia.model import (
        DeepseekV32DecoderLayer,
        DeepseekV32Model,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    _validate_oracle_binding(
        model_id=model_id,
        revision=revision,
        config_sha256=expected_config_sha256,
        index_sha256=expected_index_sha256,
        layout_sha256=expected_layout_sha256,
        container_image=container_image,
        container_image_id=container_image_id,
        memory_ceiling_bytes=memory_ceiling_bytes,
    )
    model_root = model_root.resolve(strict=True)
    plan_path = plan_path.resolve(strict=True)
    if _file_sha256(model_root / "config.json") != expected_config_sha256:
        raise ResidentOperandOracleError("Target config hash differs")
    if (
        _file_sha256(model_root / "model.safetensors.index.json")
        != expected_index_sha256
    ):
        raise ResidentOperandOracleError("Target checkpoint index hash differs")
    _plan_payload, plan = _read_plan_for_adapter(plan_path)
    identity = plan.get("identity")
    if (
        not isinstance(identity, dict)
        or identity.get("model_id") != model_id
        or identity.get("revision") != revision
        or identity.get("source_layout_sha256") != expected_layout_sha256
    ):
        raise ResidentOperandOracleError("Plan Target identity differs")
    match = _LAYER_VIEW.fullmatch(requested_view)
    if match is None:
        raise ResidentOperandOracleError("requested view must belong to a layer")
    layer_id = int(match.group("layer"))
    config = support._load_object(model_root / "config.json", "Target config")
    text = support._validate_target(config, layer_id)

    inspection = inspect_model(model_root, hash_router=False)
    if inspection.layout_sha256 != expected_layout_sha256:
        raise ResidentOperandOracleError("fresh inspection layout differs")
    spec = _load_config(model_root)
    recipes = _derive_recipes(plan, inspection, spec)
    matches = [recipe for recipe in recipes if requested_view in recipe.view_ids]
    if len(matches) != 1:
        raise ResidentOperandOracleError("requested view recipe closure differs")
    recipe = matches[0]
    with SourceTensorReader(
        model_root, inspection.shard_file_bytes, recipe.sources
    ) as source:
        loaded = tuple(source.read(record) for record in recipe.sources)
    compiler = _GlmMoeDsaResidentRecipeCompiler(_plan_operands(plan))
    compiled = compiler(recipe, loaded)
    if tuple(item.view_id for item in compiled) != recipe.view_ids:
        raise ResidentOperandOracleError(
            "compiled Resident recipe does not close all atomic views"
        )

    selection, by_shard = support._select_layer_sources(model_root, layer_id)
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    torch.cuda.set_device(0)
    capability = tuple(torch.cuda.get_device_capability(0))
    if capability != (12, 1):
        raise ResidentOperandOracleError(
            f"pinned Resident Oracle requires SM121, observed {capability}"
        )
    torch.cuda.reset_peak_memory_stats()
    vllm_config = support._make_vllm_config(model_root, 128)
    started = time.monotonic()
    shell = None
    layer = None
    try:
        with support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
            with (
                set_default_torch_dtype(vllm_config.model_config.dtype),
                torch.device("cuda"),
            ):
                topk = torch.empty(
                    128,
                    support._positive_int(text.get("index_topk"), "index_topk"),
                    dtype=torch.int32,
                    device="cuda",
                )
                layer = DeepseekV32DecoderLayer(
                    vllm_config=vllm_config,
                    prefix=f"model.layers.{layer_id}",
                    topk_indices_buffer=topk,
                )
                shell = torch.nn.Module()
                shell.config = vllm_config.model_config.hf_config
                shell.num_redundant_experts = 0
                shell.model = torch.nn.Module()
                shell.model.layers = torch.nn.ModuleDict({str(layer_id): layer})
            expected_parameters = {name for name, _value in shell.named_parameters()}
            loaded_parameters = DeepseekV32Model.load_weights(
                shell,
                support._iter_layer_weights(model_root, by_shard, accounting),
            )
            if (
                expected_parameters - loaded_parameters
                or accounting["source_tensors_yielded"] != selection.tensor_count
            ):
                raise ResidentOperandOracleError("native layer source closure differs")
            process_weights_after_loading(
                shell, vllm_config.model_config, torch.device("cuda")
            )
            torch.cuda.synchronize()
            parameters = dict(shell.named_parameters())
            operand_by_id = {
                str(item["view_id"]): item for item in _plan_operands(plan)
            }
            results: list[dict[str, object]] = []
            for result in compiled:
                native_name = _native_parameter_name(result.view_id)
                try:
                    native = parameters[native_name]
                except KeyError as exc:
                    raise ResidentOperandOracleError(
                        f"native operand is missing: {native_name}"
                    ) from exc
                results.append(
                    _compare_native_operand(
                        native, operand_by_id[result.view_id], result.payload, spec
                    )
                )
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            rss_bytes = support._rss_bytes()
            if max(peak_allocated, peak_reserved, rss_bytes) > memory_ceiling_bytes:
                raise ResidentOperandOracleError(
                    "native oracle exceeded memory ceiling"
                )
            source_identities = _source_identities(loaded)
            return {
                "schema_version": 1,
                "kind": "glm-moe-dsa-resident-operand-oracle",
                "status": "pass",
                "target": {
                    "model_id": model_id,
                    "revision": revision,
                    "source_layout_sha256": expected_layout_sha256,
                    "config_sha256": expected_config_sha256,
                    "index_sha256": expected_index_sha256,
                },
                "implementation": {
                    "container_image": container_image,
                    "container_image_id": container_image_id,
                    "vllm_revision": _VLLM_REVISION,
                    "runner_sha256": _file_sha256(Path(__file__).resolve()),
                    "cuda_device": torch.cuda.get_device_name(0),
                    "cuda_capability": list(capability),
                    "torch_version": torch.__version__,
                    "vllm_version": vllm.__version__,
                },
                "plan": {
                    "sha256": _file_sha256(plan_path),
                    "requested_view": requested_view,
                    "recipe_id": recipe.recipe_id,
                    "transform_id": recipe.transform_id,
                    "atomic_views": list(recipe.view_ids),
                },
                "source": {
                    "tensor_count": len(source_identities),
                    "source_set_sha256": _canonical_sha256(source_identities),
                    "tensors": source_identities,
                },
                "operands": results,
                "resources": {
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "peak_allocated_bytes": peak_allocated,
                    "peak_reserved_bytes": peak_reserved,
                    "rss_bytes": rss_bytes,
                    "memory_ceiling_bytes": memory_ceiling_bytes,
                },
            }
    finally:
        shell = None
        layer = None
        gc.collect()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--expected-layout-sha256", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.memory_ceiling_bytes <= 0:
        parser.error("memory ceiling must be positive")
    result = verify_resident_recipe(
        model_root=args.model,
        plan_path=args.plan,
        requested_view=args.view,
        model_id=args.model_id,
        revision=args.revision,
        expected_config_sha256=args.expected_config_sha256,
        expected_index_sha256=args.expected_index_sha256,
        expected_layout_sha256=args.expected_layout_sha256,
        container_image=args.container_image,
        container_image_id=args.container_image_id,
        memory_ceiling_bytes=args.memory_ceiling_bytes,
    )
    _atomic_json(args.output, result)
    print(
        f"view={args.view} operands={len(result['operands'])} "
        f"status={result['status']} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
