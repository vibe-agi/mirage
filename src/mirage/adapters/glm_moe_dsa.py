"""Official GLM MoE-DSA checkpoint compiler Adapter."""

from __future__ import annotations

from ..compiler import (
    ExpertCompileRequest,
    ModelPlanCompileRequest,
    RouterCompileRequest,
)
from ..package import ExecutionPackageManifest, RouterImageManifest
from .glm5_next_compiler import compile_glm_router_image
from .glm_moe_dsa_compiler import compile_glm_moe_dsa_fp8_expert_package
from .glm_moe_dsa_plan import compile_glm_moe_dsa_model_plan


class GlmMoeDsaCompilerAdapter:
    """Keep GLM MoE-DSA tensor semantics outside the generic compiler."""

    adapter_id = "glm-moe-dsa"

    def matches(self, config: dict[str, object]) -> bool:
        architectures = config.get("architectures")
        return (
            isinstance(architectures, list)
            and "GlmMoeDsaForCausalLM" in architectures
            and config.get("model_type") == "glm_moe_dsa"
        )

    def compile_experts(
        self, request: ExpertCompileRequest
    ) -> ExecutionPackageManifest:
        return compile_glm_moe_dsa_fp8_expert_package(
            request.manifest,
            request.source_root,
            request.output_dir,
            owner=request.owner,
            experts=request.experts,
            target_sm=request.target_sm,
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
        return compile_glm_moe_dsa_model_plan(request)
