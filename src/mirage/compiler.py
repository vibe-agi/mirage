"""Generic Offline Compiler interface and model-Adapter registry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .errors import MirageError
from .inspection import ModelInspection
from .model import ExpertKey
from .package import ExecutionPackageManifest, RouterImageManifest
from .physical import PhysicalManifest


@dataclass(frozen=True)
class ExpertCompileRequest:
    manifest: PhysicalManifest
    source_root: Path
    output_dir: Path
    owner: str
    experts: tuple[ExpertKey, ...]
    target_sm: str
    alignment: int = 4096
    pack_gap_bytes: int = 0


@dataclass(frozen=True)
class RouterCompileRequest:
    inspection: ModelInspection
    source_root: Path
    output_dir: Path
    layer_id: int
    target_sm: str
    alignment: int = 4096


@dataclass(frozen=True)
class ModelPlanCompileRequest:
    graph: dict[str, object]
    graph_sha256: str
    model_id: str
    revision: str
    source_layout_sha256: str
    tokenizer_sha256: str
    checkpoint_storage_dtype: str
    target_sm: str
    max_sessions: int = 1
    max_positions: int = 128
    token_capacity: int = 1


@runtime_checkable
class ModelCompilerAdapter(Protocol):
    adapter_id: str

    def matches(self, config: dict[str, object]) -> bool: ...

    def compile_experts(
        self, request: ExpertCompileRequest
    ) -> ExecutionPackageManifest: ...

    def compile_router(self, request: RouterCompileRequest) -> RouterImageManifest: ...

    def compile_model_plan(
        self, request: ModelPlanCompileRequest
    ) -> dict[str, object]: ...


class CompilerRegistry:
    def __init__(self, adapters: tuple[ModelCompilerAdapter, ...]) -> None:
        if not adapters:
            raise MirageError("Compiler Registry requires at least one model Adapter")
        identifiers = tuple(adapter.adapter_id for adapter in adapters)
        if any(not identifier for identifier in identifiers):
            raise MirageError("model Adapter ID must not be empty")
        if len(set(identifiers)) != len(identifiers):
            raise MirageError("model Adapter IDs must be unique")
        self._adapters = adapters

    @property
    def adapter_ids(self) -> tuple[str, ...]:
        return tuple(adapter.adapter_id for adapter in self._adapters)

    def resolve(
        self, source_root: Path, *, requested: str = "auto"
    ) -> ModelCompilerAdapter:
        source_root = source_root.expanduser().resolve()

        def reject_duplicate_fields(
            pairs: list[tuple[str, object]],
        ) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in pairs:
                if key in result:
                    raise MirageError(f"model config contains duplicate field: {key}")
                result[key] = value
            return result

        try:
            config = json.loads(
                (source_root / "config.json").read_bytes(),
                object_pairs_hook=reject_duplicate_fields,
            )
        except FileNotFoundError as exc:
            raise MirageError(f"model config is missing: {source_root}") from exc
        except json.JSONDecodeError as exc:
            raise MirageError(f"invalid model config: {exc.msg}") from exc
        if not isinstance(config, dict):
            raise MirageError("model config must be an object")
        if requested != "auto":
            for adapter in self._adapters:
                if adapter.adapter_id == requested:
                    if not adapter.matches(config):
                        raise MirageError(
                            f"model does not match requested Adapter: {requested}"
                        )
                    return adapter
            raise MirageError(f"unknown model Adapter: {requested}")
        matches = tuple(
            adapter for adapter in self._adapters if adapter.matches(config)
        )
        if len(matches) != 1:
            detected = (
                "none" if not matches else ", ".join(a.adapter_id for a in matches)
            )
            raise MirageError(
                f"model Adapter detection must be unique; detected {detected}"
            )
        return matches[0]


def default_compiler_registry() -> CompilerRegistry:
    from .adapters.glm5_next import Glm5NextCompilerAdapter
    from .adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter

    return CompilerRegistry((Glm5NextCompilerAdapter(), GlmMoeDsaCompilerAdapter()))
