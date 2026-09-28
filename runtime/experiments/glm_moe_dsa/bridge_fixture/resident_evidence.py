"""Compile bounded Resident evidence required by the layer-3 bridge fixture."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from freezer import (
    CONFIG_SHA256,
    INDEX_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    REQUIRED_RESIDENT_VIEW_IDS,
    SOURCE_LAYOUT_SHA256,
    canonical_sha256,
    resident_payload_filename,
)


class ResidentEvidenceError(RuntimeError):
    """Raised if the bounded Resident recipe set cannot be proven exact."""


_ATOMIC_VIEW_GROUPS = (
    ("resident.layer.3.router.weight",),
    ("resident.layer.3.router.correction_bias",),
    (
        "resident.layer.3.shared.gate_up.weight",
        "resident.layer.3.shared.gate_up.inverse_scale",
    ),
    (
        "resident.layer.3.shared.down.weight",
        "resident.layer.3.shared.down.inverse_scale",
    ),
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def select_bridge_recipes(recipes: Iterable[object]) -> tuple[object, ...]:
    """Select the four exact atomic recipes without changing Plan order."""

    expected_groups = set(_ATOMIC_VIEW_GROUPS)
    selected: list[object] = []
    observed_groups: set[tuple[str, ...]] = set()
    observed_views: set[str] = set()
    for recipe in recipes:
        raw_view_ids = getattr(recipe, "view_ids", None)
        if not isinstance(raw_view_ids, tuple) or not all(
            isinstance(item, str) for item in raw_view_ids
        ):
            raise ResidentEvidenceError("Resident recipe view IDs are malformed")
        intersection = set(raw_view_ids) & REQUIRED_RESIDENT_VIEW_IDS
        if not intersection:
            continue
        if raw_view_ids not in expected_groups:
            raise ResidentEvidenceError(
                f"Resident recipe partially overlaps the bridge: {raw_view_ids}"
            )
        if raw_view_ids in observed_groups or observed_views & set(raw_view_ids):
            raise ResidentEvidenceError(
                f"Resident bridge recipe is duplicated: {raw_view_ids}"
            )
        selected.append(recipe)
        observed_groups.add(raw_view_ids)
        observed_views.update(raw_view_ids)
    if (
        observed_groups != expected_groups
        or observed_views != REQUIRED_RESIDENT_VIEW_IDS
    ):
        raise ResidentEvidenceError(
            "Resident bridge recipes do not close the six required views"
        )
    return tuple(selected)


def compile_bridge_resident_evidence(
    model_root: Path, plan_path: Path
) -> tuple[dict[str, dict[str, object]], dict[str, bytes], str]:
    """Compile only Router/correction/shared views into content-addressed evidence.

    Only four atomic recipes are compiled, one at a time. The six final payloads
    total 41,190,400 bytes; no routed Expert or complete Resident Core is built.
    The returned bytes and provenance are published only after the freezer has
    compared both independent upstream captures with every compiled operand.
    """

    from mirage.adapters.glm_moe_dsa_resident import (
        _derive_recipes,
        _GlmMoeDsaResidentRecipeCompiler,
        _load_config,
        _plan_operands,
        _read_plan_for_adapter,
    )
    from mirage.inspection import inspect_model
    from mirage.model_package import validate_model_plan
    from mirage.resident_build import _source_identities
    from mirage.source_reader import SourceTensorReader

    model_root = Path(model_root).expanduser().resolve(strict=True)
    plan_path = Path(plan_path).expanduser().resolve(strict=True)
    plan_payload, plan = _read_plan_for_adapter(plan_path)
    validate_model_plan(plan)
    plan_sha256 = hashlib.sha256(plan_payload).hexdigest()
    if _file_sha256(model_root / "config.json") != CONFIG_SHA256:
        raise ResidentEvidenceError("official Target config hash differs")
    if _file_sha256(model_root / "model.safetensors.index.json") != INDEX_SHA256:
        raise ResidentEvidenceError("official Target index hash differs")
    identity = plan.get("identity")
    if not isinstance(identity, dict) or any(
        identity.get(key) != expected
        for key, expected in {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "source_layout_sha256": SOURCE_LAYOUT_SHA256,
            "checkpoint_storage_dtype": "fp8",
            "target_sm": "sm_121",
        }.items()
    ):
        raise ResidentEvidenceError("Model Plan does not bind the pinned Target")

    inspection = inspect_model(model_root, hash_router=False)
    if (
        inspection.layout_sha256 != SOURCE_LAYOUT_SHA256
        or inspection.architectures != ("GlmMoeDsaForCausalLM",)
        or inspection.model_type != "glm_moe_dsa"
        or inspection.quant_method != "fp8"
    ):
        raise ResidentEvidenceError("fresh Target inventory differs")
    spec = _load_config(model_root)
    if (
        spec.hidden_layers <= 3
        or spec.hidden_size != 6144
        or spec.routed_experts != 256
        or spec.experts_per_token != 8
        or spec.mlp_layer_types[3] != "sparse"
        or spec.expert_intermediate_size * spec.shared_experts != 2048
    ):
        raise ResidentEvidenceError("official layer-3 bridge dimensions differ")

    operands = _plan_operands(plan)
    operand_by_id = {str(item["view_id"]): item for item in operands}
    if len(operand_by_id) != len(operands):
        raise ResidentEvidenceError("Model Plan has duplicate Resident views")
    recipes = select_bridge_recipes(_derive_recipes(plan, inspection, spec))
    compiler = _GlmMoeDsaResidentRecipeCompiler(operands)
    evidence: dict[str, dict[str, object]] = {}
    payloads: dict[str, bytes] = {}
    for raw_recipe in recipes:
        recipe = raw_recipe
        with SourceTensorReader(
            model_root, inspection.shard_file_bytes, recipe.sources
        ) as source:
            loaded = tuple(source.read(record) for record in recipe.sources)
        sources = _source_identities(loaded)
        source_set_sha256 = canonical_sha256(sources)
        compiled = compiler(recipe, loaded)
        if tuple(item.view_id for item in compiled) != recipe.view_ids:
            raise ResidentEvidenceError(
                f"Resident compiler did not close recipe: {recipe.recipe_id}"
            )
        for result in compiled:
            try:
                operand: dict[str, Any] = operand_by_id[result.view_id]
            except KeyError as exc:
                raise ResidentEvidenceError(
                    f"compiled view is absent from Plan: {result.view_id}"
                ) from exc
            expected_bytes = operand.get("bytes")
            if (
                isinstance(expected_bytes, bool)
                or not isinstance(expected_bytes, int)
                or len(result.payload) != expected_bytes
            ):
                raise ResidentEvidenceError(
                    f"compiled Resident length differs: {result.view_id}"
                )
            digest = hashlib.sha256(result.payload).hexdigest()
            payloads[result.view_id] = result.payload
            evidence[result.view_id] = {
                "view_id": result.view_id,
                "file": resident_payload_filename(result.view_id, digest),
                "transform_id": recipe.transform_id,
                "dtype": operand["dtype"],
                "element_bytes": operand["element_bytes"],
                "shape": list(operand["shape"]),
                "element_strides": list(operand["element_strides"]),
                "bytes": len(result.payload),
                "sha256": digest,
                "sources": sources,
                "source_set_sha256": source_set_sha256,
            }
        del loaded, compiled
    if set(evidence) != REQUIRED_RESIDENT_VIEW_IDS:
        raise ResidentEvidenceError("compiled Resident evidence is incomplete")
    return evidence, payloads, plan_sha256
