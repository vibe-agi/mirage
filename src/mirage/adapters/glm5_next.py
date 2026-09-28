"""GLM5Next checkpoint and numerical contracts for Mirage compilation."""

from __future__ import annotations

from ..compiler import (
    ExpertCompileRequest,
    ModelPlanCompileRequest,
    RouterCompileRequest,
)
from ..errors import MirageError
from ..package import ExecutionPackageManifest, RouterImageManifest
from .glm5_next_compiler import (
    compile_glm_fp8_expert_package,
    compile_glm_router_image,
)


class Glm5NextCompilerAdapter:
    adapter_id = "glm5-next"

    def matches(self, config: dict[str, object]) -> bool:
        architectures = config.get("architectures")
        text = config.get("text_config")
        return (
            isinstance(architectures, list)
            and "Glm5NextForConditionalGeneration" in architectures
        ) or (isinstance(text, dict) and text.get("model_type") == "glm5_next_text")

    def compile_experts(
        self, request: ExpertCompileRequest
    ) -> ExecutionPackageManifest:
        return compile_glm_fp8_expert_package(
            request.manifest,
            request.source_root,
            request.output_dir,
            owner=request.owner,
            experts=request.experts,
            target_sm=request.target_sm,
            kernel_abi="glm5-next-fp8-block128-swiglu-w8a8-pilot-v1",
            alignment=request.alignment,
            pack_gap_bytes=request.pack_gap_bytes,
        )

    def compile_router(self, request: RouterCompileRequest) -> RouterImageManifest:
        return compile_glm_router_image(
            request.inspection,
            request.source_root,
            request.output_dir,
            layer_id=request.layer_id,
            target_sm=request.target_sm,
            kernel_abi="auto",
            alignment=request.alignment,
        )

    def compile_model_plan(self, request: ModelPlanCompileRequest) -> dict[str, object]:
        raise MirageError(
            "the historical GLM5Next fixture has no complete Model Plan compiler"
        )
