"""Model-Adapter plan compiler for the official GLM MoE-DSA graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..compiler import ModelPlanCompileRequest
from ..errors import MirageError
from ..model_package import MODEL_PLAN_KIND_V1, validate_model_plan
from .glm_moe_dsa_semantics import require_native_execution_semantics

_DTYPE_BYTES = {
    "bf16": 2,
    "fp32": 4,
    "fp8_e4m3": 1,
    "int32": 4,
    "int64": 8,
    "uint8": 1,
}
_ROUTED_FP8_KERNEL = "glm_moe_dsa.fp8_routed_expert.v1"
_ROUTED_BF16_KERNEL = "glm_moe_dsa.bf16_routed_expert.v1"
_ROUTED_FP8_QUANTIZATION = "glm-moe-dsa-fp8-block128-e8m0-v1"
_ROUTED_BF16_QUANTIZATION = "glm-moe-dsa-bf16-v1"
_NATIVE_CACHE_BLOCK_POSITIONS = 64
_NATIVE_ROUTER_SEMANTICS = {
    "correction_bias_affects_selection_only": True,
    "groups": 1,
    "normalize_selected_weights": True,
    "routed_scaling_factor": 2.5,
    "scoring_dtype": "float32",
    "scoring_function": "sigmoid",
    "selected_groups": 1,
    "selection_method": "noaux_tc",
}


def _contiguous_strides(shape: list[int]) -> list[int]:
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return result


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MirageError(f"GLM MoE-DSA graph {label} must be an object")
    return value


def _array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise MirageError(f"GLM MoE-DSA graph {label} must be an array")
    return value


def _integer(value: object, label: str, *, positive: bool = True) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
    ):
        raise MirageError(f"GLM MoE-DSA graph {label} must be an integer")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MirageError(f"GLM MoE-DSA graph {label} must be a string")
    return value


def _kernel(base: str, storage: str) -> str:
    if storage == "fp8":
        return f"glm_moe_dsa.{base}.v1"
    if storage == "bf16":
        return f"glm_moe_dsa.{base.replace('fp8_', 'bf16_')}.v1"
    raise MirageError(f"unsupported GLM MoE-DSA checkpoint dtype: {storage}")


def _shared_fp8_workspace(hidden: int, intermediate: int) -> int:
    """Size the selected native M=1 shared-Expert scratch, not source weights."""

    # BF16 hidden -> FP8 + packed UE8M0; BF16 gate/up -> FP8 activation
    # + packed UE8M0. Each scale pack needs four complete TMA rows. Match
    # SharedExpertWorkspaceLayout, including its reserved 256-byte tail.
    def scales(width: int) -> int:
        return ((width + 511) // 512) * 4 * 4

    end = 0
    for size in (
        hidden,
        scales(hidden),
        4 * intermediate,
        intermediate,
        scales(intermediate),
    ):
        end = ((end + 15) // 16) * 16 + size
    return ((end + 255) // 256) * 256 + 256


def _dense_fp8_workspace(hidden: int, intermediate: int) -> int:
    """Measured five-launch dense path, with a distinct BF16 activation."""
    if (hidden, intermediate) != (6144, 12288):
        raise MirageError("GLM MoE-DSA dense FFN dimensions have no selected native ABI")
    end = 0
    for size in (
        hidden,
        ((hidden + 511) // 512) * 16,
        intermediate * 4,
        intermediate * 2,
        intermediate,
        ((intermediate + 511) // 512) * 16,
    ):
        end = ((end + 255) // 256) * 256 + size
    return ((end + 255) // 256) * 256


def _qkv_fp8_workspace(
    hidden: int, q_lora: int, kv_lora: int, rope: int, token_capacity: int
) -> int:
    """Scratch for the selected normal-NT M=1/M=2 AOT kernels."""
    if (hidden, q_lora, kv_lora, rope) != (6144, 2048, 512, 64):
        raise MirageError("GLM MoE-DSA QKV dimensions have no selected native ABI")
    if token_capacity == 1:
        return 32768
    if token_capacity == 2:
        return 65024
    raise MirageError("GLM MoE-DSA QKV token capacity has no selected native ABI")


def _kw_workspace(
    hidden: int, index_head: int, index_heads: int, token_capacity: int
) -> int:
    """Caller-owned workspace for the measured BF16 public cuBLAS call."""
    if (hidden, index_head, index_heads) != (6144, 128, 32):
        raise MirageError("GLM MoE-DSA KW dimensions have no selected native ABI")
    if token_capacity not in (1, 2):
        raise MirageError("GLM MoE-DSA KW token capacity has no selected native ABI")
    # Preserve the reference's 32 MiB public API budget, not the 5136-byte
    # internal algorithm scratch seen in a failed logger diagnostic. The final
    # aligned BF16 combined rows are split into the two Plan output buffers.
    output_bytes = token_capacity * (index_head + index_heads) * 2
    return 32 * 1024**2 + ((output_bytes + 255) // 256) * 256


def _indexer_workspace(
    heads: int, width: int, top_k: int, positions: int, token_capacity: int
) -> int:
    """Complete scratch for the admitted C1/2-page and C2/33-page selectors."""
    if (heads, width, top_k) != (32, 128, 2048):
        raise MirageError("GLM MoE-DSA indexer dimensions have no selected native ABI")
    pages = (positions + 63) // 64
    if (token_capacity, pages) == (2, 33):
        # Actual native C2 gate, including the pitched logits and both rows.
        end = 2 * 2304 * 4 + 2 * 3088 + 392 + 2 * 4 + 33 * 4
        return ((end + 255) // 256) * 256
    if (token_capacity, pages) != (1, 2):
        # Structural Plans may still express other capacities, but this native
        # Plugin rejects their cache shape/zero budget before activation. Do not
        # invent a measured workspace for a different shape or 1M execution.
        return 0
    # Full logits backing, row state, schedule, length, linear two-page table.
    end = 1024 + 3088 + 392 + 4 + 8
    return ((end + 255) // 256) * 256


def _lm_head_workspace(hidden: int, vocab: int) -> int:
    """Original supplied cuBLAS budget, not the kernel's minimum workspace."""
    if (hidden, vocab) != (6144, 154880):
        raise MirageError("GLM MoE-DSA head dimensions have no selected native ABI")
    return 32 * 1024**2


@dataclass
class _PlanBuilder:
    identity: dict[str, object]
    max_sessions: int
    max_positions: int
    vocab_size: int

    def __post_init__(self) -> None:
        self.buffers: list[dict[str, object]] = []
        self.buffer_ids: set[str] = set()
        self.views: list[dict[str, object]] = []
        self.view_ids: set[str] = set()
        self.nodes: list[dict[str, object]] = []
        self.node_ids: set[str] = set()
        self.domains: list[dict[str, object]] = []
        self.previous_node: str | None = None

    def add_buffer(
        self,
        buffer_id: str,
        dtype: str,
        shape: list[int],
        *,
        storage: str = "scratch",
    ) -> str:
        if buffer_id in self.buffer_ids:
            raise MirageError(f"GLM MoE-DSA Adapter duplicate buffer: {buffer_id}")
        if dtype not in _DTYPE_BYTES or not shape or any(item <= 0 for item in shape):
            raise MirageError(f"GLM MoE-DSA Adapter invalid buffer: {buffer_id}")
        elements = 1
        for extent in shape:
            elements *= extent
        element_strides = [1] * len(shape)
        for index in range(len(shape) - 2, -1, -1):
            element_strides[index] = element_strides[index + 1] * shape[index + 1]
        self.buffers.append(
            {
                "buffer_id": buffer_id,
                "storage": storage,
                "dtype": dtype,
                "element_bytes": _DTYPE_BYTES[dtype],
                "shape": shape,
                "element_strides": element_strides,
                "bytes": elements * _DTYPE_BYTES[dtype],
                "alignment": 256,
                "initialization": {
                    "input": "caller",
                    "session-state": "zero",
                    "scratch": "undefined",
                    "output": "undefined",
                }[storage],
                "live_from": 0,
                "live_through": 0,
            }
        )
        self.buffer_ids.add(buffer_id)
        return buffer_id

    def add_view(
        self,
        view_id: str,
        dtype: str,
        shape: list[int],
        *,
        element_strides: list[int] | None = None,
    ) -> str:
        if view_id in self.view_ids:
            raise MirageError(f"GLM MoE-DSA Adapter duplicate view: {view_id}")
        if dtype not in _DTYPE_BYTES or not shape or any(item <= 0 for item in shape):
            raise MirageError(f"GLM MoE-DSA Adapter invalid view: {view_id}")
        elements = 1
        for extent in shape:
            elements *= extent
        strides = (
            _contiguous_strides(shape)
            if element_strides is None
            else list(element_strides)
        )
        if len(strides) != len(shape) or any(item <= 0 for item in strides):
            raise MirageError(f"GLM MoE-DSA Adapter invalid strides: {view_id}")
        self.views.append(
            {
                "view_id": view_id,
                "dtype": dtype,
                "element_bytes": _DTYPE_BYTES[dtype],
                "shape": shape,
                "element_strides": strides,
                "bytes": elements * _DTYPE_BYTES[dtype],
            }
        )
        self.view_ids.add(view_id)
        return view_id

    def add_weight_views(
        self,
        prefix: str,
        storage: str,
        output_features: int,
        input_features: int,
    ) -> list[str]:
        if storage == "fp8":
            return [
                self.add_view(
                    f"{prefix}.weight",
                    "fp8_e4m3",
                    [output_features, input_features],
                ),
                self.add_view(
                    f"{prefix}.inverse_scale",
                    "int32",
                    [output_features, (input_features + 511) // 512],
                    element_strides=[1, output_features],
                ),
            ]
        if storage == "bf16":
            return [
                self.add_view(
                    f"{prefix}.weight", "bf16", [output_features, input_features]
                )
            ]
        raise MirageError(f"unsupported GLM MoE-DSA checkpoint dtype: {storage}")

    def add_node(
        self,
        node_id: str,
        kernel_id: str,
        inputs: list[str],
        outputs: list[str],
        *,
        node_kind: str = "resident",
        mutable_state: list[str] | None = None,
        resident_views: list[str] | None = None,
        workspace_bytes: int = 0,
    ) -> str:
        if node_id in self.node_ids:
            raise MirageError(f"GLM MoE-DSA Adapter duplicate node: {node_id}")
        node = {
            "node_id": node_id,
            "node_kind": node_kind,
            "operation_id": node_id,
            "kernel_id": kernel_id,
            "kernel_plugin_abi": 1,
            "dependencies": [self.previous_node] if self.previous_node else [],
            "inputs": inputs,
            "outputs": outputs,
            "mutable_state": mutable_state or [],
            "resident_views": resident_views or [],
            "workspace_bytes": workspace_bytes,
            "workspace_alignment": 256,
        }
        self.nodes.append(node)
        self.node_ids.add(node_id)
        self.previous_node = node_id
        return node_id

    def add_domain(
        self,
        *,
        layer_id: int,
        router_node_id: str,
        expert_node_id: str,
        route_ids_buffer: str,
        route_weights_buffer: str,
        experts: int,
        top_k: int,
        storage: str,
    ) -> None:
        self.domains.append(
            {
                "domain_id": f"layer.{layer_id}.routed",
                "layer_id": layer_id,
                "router_node_id": router_node_id,
                "expert_node_id": expert_node_id,
                "route_ids_buffer": route_ids_buffer,
                "route_weights_buffer": route_weights_buffer,
                "expert_id_start": 0,
                "expert_count": experts,
                "top_k": top_k,
                "expert_kernel_id": (
                    _ROUTED_FP8_KERNEL if storage == "fp8" else _ROUTED_BF16_KERNEL
                ),
                "expert_kernel_plugin_abi": 1,
                "quantization_id": (
                    _ROUTED_FP8_QUANTIZATION
                    if storage == "fp8"
                    else _ROUTED_BF16_QUANTIZATION
                ),
            }
        )

    def finish(
        self,
        *,
        final_hidden: str,
        logits: str,
        greedy: str,
    ) -> dict[str, object]:
        ordinals = {
            str(node["node_id"]): index for index, node in enumerate(self.nodes)
        }
        producers: dict[str, int] = {}
        consumers: dict[str, list[int]] = {
            str(buffer["buffer_id"]): [] for buffer in self.buffers
        }
        for index, node in enumerate(self.nodes):
            for buffer_id in node["outputs"]:
                producers[str(buffer_id)] = index
            for field in ("inputs", "mutable_state"):
                for buffer_id in node[field]:
                    consumers[str(buffer_id)].append(index)
        for output in (final_hidden, logits, greedy):
            consumers[output].append(len(self.nodes))
        for buffer in self.buffers:
            buffer_id = str(buffer["buffer_id"])
            initialized = buffer["storage"] in {"input", "session-state"}
            start = 0 if initialized else producers[buffer_id]
            uses = consumers[buffer_id]
            if not uses:
                raise MirageError(
                    f"GLM MoE-DSA Adapter buffer is not consumed: {buffer_id}"
                )
            buffer["live_from"] = start
            buffer["live_through"] = max([start, *uses])
        if len(ordinals) != len(self.nodes):
            raise MirageError("GLM MoE-DSA Adapter node IDs are not unique")
        plan = {
            "schema_version": 1,
            "plan_kind": MODEL_PLAN_KIND_V1,
            "identity": self.identity,
            "limits": {
                "max_sessions": self.max_sessions,
                "max_positions": self.max_positions,
                "vocab_size": self.vocab_size,
            },
            "buffers": self.buffers,
            "resident_operands": self.views,
            "nodes": self.nodes,
            "routed_domains": self.domains,
            "outputs": {
                "final_hidden_buffer": final_hidden,
                "logits_buffer": logits,
                "greedy_token_buffer": greedy,
            },
        }
        validate_model_plan(plan)
        return plan


def compile_glm_moe_dsa_model_plan(
    request: ModelPlanCompileRequest,
) -> dict[str, object]:
    """Compile the complete ordered base-text graph into Model Plan v1."""
    graph = _object(request.graph, "root")
    require_native_execution_semantics(graph.get("execution_semantics"))
    # These opaque Kernel IDs implement one precise routing policy. A valid
    # graph with different semantics must not silently select the same kernels.
    router = _object(graph.get("router"), "router")
    if router.keys() != _NATIVE_ROUTER_SEMANTICS.keys() or any(
        type(router[key]) is not type(expected) or router[key] != expected
        for key, expected in _NATIVE_ROUTER_SEMANTICS.items()
    ):
        raise MirageError("GLM MoE-DSA router semantics have no selected native ABI")
    topology = _object(graph.get("topology"), "topology")
    dimensions = _object(graph.get("dimensions"), "dimensions")
    layers = _array(graph.get("layers"), "layers")
    hidden_layers = _integer(topology.get("hidden_layers"), "hidden_layers")
    hidden = _integer(topology.get("hidden_size"), "hidden_size")
    experts = _integer(
        topology.get("routed_experts_per_layer"), "routed_experts_per_layer"
    )
    top_k = _integer(
        topology.get("selected_experts_per_token"), "selected_experts_per_token"
    )
    if len(layers) != hidden_layers or top_k > experts:
        raise MirageError("GLM MoE-DSA layer/Expert topology is inconsistent")
    maximum_positions = _integer(
        dimensions.get("maximum_positions"), "maximum_positions"
    )
    if request.max_positions > maximum_positions:
        raise MirageError("requested positions exceed GLM MoE-DSA graph")
    token_capacity = request.token_capacity
    if (
        isinstance(token_capacity, bool)
        or not isinstance(token_capacity, int)
        or token_capacity not in (1, 2)
    ):
        raise MirageError("GLM MoE-DSA token capacity has no selected native ABI")
    storage = request.checkpoint_storage_dtype
    if storage not in {"fp8", "bf16"}:
        raise MirageError(f"unsupported GLM MoE-DSA checkpoint dtype: {storage}")
    vocab = _integer(dimensions.get("vocab_size"), "vocab_size")
    heads = _integer(dimensions.get("attention_heads"), "attention_heads")
    q_lora = _integer(dimensions.get("q_lora_rank"), "q_lora_rank")
    kv_lora = _integer(dimensions.get("kv_lora_rank"), "kv_lora_rank")
    qk_head = _integer(dimensions.get("qk_head_dim"), "qk_head_dim")
    qk_nope = _integer(dimensions.get("qk_nope_head_dim"), "qk_nope_head_dim")
    qk_rope = _integer(dimensions.get("qk_rope_head_dim"), "qk_rope_head_dim")
    value_head = _integer(dimensions.get("value_head_dim"), "value_head_dim")
    index_heads = _integer(dimensions.get("indexer_heads"), "indexer_heads")
    index_head = _integer(dimensions.get("indexer_head_dim"), "indexer_head_dim")
    index_top_k = _integer(dimensions.get("indexer_top_k"), "indexer_top_k")
    dense_intermediate = _integer(
        dimensions.get("dense_intermediate_size"), "dense_intermediate_size"
    )
    expert_intermediate = _integer(
        dimensions.get("expert_intermediate_size"), "expert_intermediate_size"
    )
    if qk_nope + qk_rope != qk_head:
        raise MirageError("GLM MoE-DSA QK dimensions do not close")
    if (heads, qk_head, qk_nope, value_head) != (64, 256, 192, 256):
        raise MirageError("GLM MoE-DSA latent BMM dimensions have no selected native call")

    # The graph's early BF16 capacity estimate is NOT a native cache layout.
    # These selected cache/attention Kernel IDs consume fp8_ds_mla and the
    # tiled indexer cache, independently of checkpoint weight precision.
    # Pinned native implementations require these dimensions and a 64-position
    # storage tile. Reject another layout rather than silently compiling it.
    if kv_lora != 512 or qk_rope != 64 or index_head != 128:
        raise MirageError("GLM MoE-DSA dimensions have no selected native cache ABI")
    mla_layer_bytes = kv_lora + (kv_lora // 128) * 4 + qk_rope * 2
    index_layer_bytes = index_head + 4
    cache_blocks = (
        request.max_positions + _NATIVE_CACHE_BLOCK_POSITIONS - 1
    ) // _NATIVE_CACHE_BLOCK_POSITIONS
    full_indexer_count = sum(
        _object(layer, f"layers[{index}]").get("indexer") == "full"
        for index, layer in enumerate(layers)
    )
    if full_indexer_count == 0:
        raise MirageError("GLM MoE-DSA graph has no full indexer layer")

    identity = {
        "model_id": request.model_id,
        "revision": request.revision,
        "source_layout_sha256": request.source_layout_sha256,
        "graph_sha256": request.graph_sha256,
        "graph_variant": _string(graph.get("graph_variant"), "graph_variant"),
        "target_sm": request.target_sm,
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": storage,
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "router_scoring_dtype": "fp32",
        "tokenizer_sha256": request.tokenizer_sha256,
    }
    builder = _PlanBuilder(
        identity=identity,
        max_sessions=request.max_sessions,
        max_positions=request.max_positions,
        vocab_size=vocab,
    )
    token_ids = builder.add_buffer(
        "input.token_ids", "int64", [token_capacity], storage="input"
    )
    positions = builder.add_buffer(
        "input.positions", "int64", [token_capacity], storage="input"
    )
    residual = builder.add_buffer(
        "state.residual", "bf16", [token_capacity, hidden], storage="session-state"
    )
    embedding = builder.add_view("resident.embedding.weight", "bf16", [vocab, hidden])
    rope_table = builder.add_view(
        "resident.rope.cos_sin_cache", "bf16", [request.max_positions, qk_rope]
    )
    layer_input = builder.add_buffer(
        "activation.embedding", "bf16", [token_capacity, hidden]
    )
    builder.add_node(
        "model.embedding",
        "glm_moe_dsa.embedding.v1",
        [token_ids],
        [layer_input],
        resident_views=[embedding],
    )

    current_index_positions: str | None = None
    for layer_id, raw_layer in enumerate(layers):
        layer = _object(raw_layer, f"layers[{layer_id}]")
        if (
            _integer(
                layer.get("layer_id"), f"layers[{layer_id}].layer_id", positive=False
            )
            != layer_id
        ):
            raise MirageError("GLM MoE-DSA layer IDs are not contiguous")
        full_indexer = layer.get("indexer") == "full"
        if layer.get("indexer") not in {"full", "shared"}:
            raise MirageError("GLM MoE-DSA indexer mode is unsupported")
        ffn = layer.get("ffn")
        if ffn not in {"dense", "sparse"}:
            raise MirageError("GLM MoE-DSA FFN mode is unsupported")
        prefix = f"layer.{layer_id}"
        mla_cache = builder.add_buffer(
            f"state.{prefix}.mla_cache",
            "uint8",
            [cache_blocks, _NATIVE_CACHE_BLOCK_POSITIONS, mla_layer_bytes],
            storage="session-state",
        )
        indexer_cache = None
        if full_indexer:
            indexer_cache = builder.add_buffer(
                f"state.{prefix}.indexer_cache",
                "uint8",
                [cache_blocks, _NATIVE_CACHE_BLOCK_POSITIONS, index_layer_bytes],
                storage="session-state",
            )
        norm_view = builder.add_view(
            f"resident.{prefix}.input_norm.gamma", "bf16", [hidden]
        )
        attention_input = builder.add_buffer(
            f"activation.{prefix}.attention_input", "bf16", [token_capacity, hidden]
        )
        builder.add_node(
            f"{prefix}.input_residual_rmsnorm",
            (
                "glm_moe_dsa.initialize_residual_rmsnorm.v1"
                if layer_id == 0
                else "glm_moe_dsa.input_residual_rmsnorm.v1"
            ),
            [layer_input],
            [attention_input],
            mutable_state=[residual],
            resident_views=[norm_view],
        )

        q_c = builder.add_buffer(
            f"activation.{prefix}.q_c", "bf16", [token_capacity, q_lora]
        )
        kv_c = builder.add_buffer(
            f"activation.{prefix}.kv_c", "bf16", [token_capacity, kv_lora]
        )
        k_pe = builder.add_buffer(
            f"activation.{prefix}.k_pe", "bf16", [token_capacity, qk_rope]
        )
        qkv_views = builder.add_weight_views(
            f"resident.{prefix}.qkv_a", storage, q_lora + kv_lora + qk_rope, hidden
        )
        builder.add_node(
            f"{prefix}.qkv_a",
            _kernel("fp8_qkv_a", storage),
            [attention_input],
            [q_c, kv_c, k_pe],
            resident_views=qkv_views,
            workspace_bytes=(
                _qkv_fp8_workspace(
                    hidden, q_lora, kv_lora, qk_rope, token_capacity
                )
                if storage == "fp8"
                else 0
            ),
        )

        index_k = None
        index_weights = None
        if full_indexer:
            index_k = builder.add_buffer(
                f"activation.{prefix}.index_k", "bf16", [token_capacity, index_head]
            )
            index_weights = builder.add_buffer(
                f"activation.{prefix}.index_weights",
                "bf16",
                [token_capacity, index_heads],
            )
            indexer_views = [
                builder.add_view(
                    f"resident.{prefix}.indexer.wk_weights",
                    "bf16",
                    [index_head + index_heads, hidden],
                ),
            ]
            builder.add_node(
                f"{prefix}.full_indexer_kw",
                "glm_moe_dsa.full_indexer_kw.v1",
                [attention_input],
                [index_k, index_weights],
                resident_views=indexer_views,
                workspace_bytes=_kw_workspace(
                    hidden, index_head, index_heads, token_capacity
                ),
            )

        normalized_q_c = builder.add_buffer(
            f"activation.{prefix}.normalized_q_c", "bf16", [token_capacity, q_lora]
        )
        fused_inputs = [q_c, kv_c, k_pe, positions]
        mutable_cache = [mla_cache]
        if index_k is not None and indexer_cache is not None:
            fused_inputs.append(index_k)
            mutable_cache.append(indexer_cache)
        fused_views = [
            rope_table,
            builder.add_view(f"resident.{prefix}.q_a_norm.gamma", "bf16", [q_lora]),
            builder.add_view(f"resident.{prefix}.kv_a_norm.gamma", "bf16", [kv_lora]),
        ]
        if full_indexer:
            # Native K LayerNorm and RoPE stay FP32 until cache quantization;
            # assigning norm to KW would insert an extra BF16 rounding point.
            fused_views.extend(
                builder.add_view(
                    f"resident.{prefix}.indexer.k_norm.{name}", "fp32", [index_head]
                )
                for name in ("weight", "bias")
            )
        builder.add_node(
            f"{prefix}.norm_rope_cache",
            "glm_moe_dsa.fused_norm_rope_cache.v1",
            fused_inputs,
            [normalized_q_c],
            mutable_state=mutable_cache,
            resident_views=fused_views,
        )

        q = builder.add_buffer(
            f"activation.{prefix}.q", "bf16", [token_capacity, heads, qk_head]
        )
        q_b_views = builder.add_weight_views(
            f"resident.{prefix}.q_b", storage, heads * qk_head, q_lora
        )
        builder.add_node(
            f"{prefix}.q_b",
            _kernel("fp8_q_b", storage),
            [normalized_q_c],
            [q],
            resident_views=q_b_views,
            # Measured M1/M2 F=1: FP8 rows plus the full four-row TMA scale tile.
            workspace_bytes=token_capacity * q_lora + 64 if storage == "fp8" else 0,
        )
        q_latent = builder.add_buffer(
            f"activation.{prefix}.q_latent", "bf16", [token_capacity, heads, kv_lora]
        )
        q_latent_view = builder.add_view(
            f"resident.{prefix}.w_uk_t", "bf16", [heads, qk_nope, kv_lora]
        )
        builder.add_node(
            f"{prefix}.q_latent",
            "glm_moe_dsa.q_latent_bmm.v1",
            [q],
            [q_latent],
            resident_views=[q_latent_view],
            # Measured M1/M2 cuBLAS binding, not the algorithm's minimum scratch.
            workspace_bytes=33554432,
        )

        raw_index_query = None
        if full_indexer:
            raw_index_query = builder.add_buffer(
                f"activation.{prefix}.raw_index_query",
                "bf16",
                [token_capacity, index_heads, index_head],
            )
            index_q_views = builder.add_weight_views(
                f"resident.{prefix}.indexer.q_b",
                storage,
                index_heads * index_head,
                q_lora,
            )
            builder.add_node(
                f"{prefix}.indexer_q_b",
                _kernel("fp8_indexer_q_b", storage),
                [normalized_q_c],
                [raw_index_query],
                resident_views=index_q_views,
                # Same measured K=2048 quantizer and full 64-byte TMA scale as q_b.
                workspace_bytes=token_capacity * q_lora + 64 if storage == "fp8" else 0,
            )

        query = builder.add_buffer(
            f"activation.{prefix}.mla_query",
            "bf16",
            [token_capacity, heads, kv_lora + qk_rope],
        )
        query_outputs = [query]
        query_inputs = [q, q_latent, positions]
        quantized_index_query = None
        quantized_index_scale = None
        if raw_index_query is not None and index_weights is not None:
            quantized_index_query = builder.add_buffer(
                f"activation.{prefix}.index_query_fp8",
                "fp8_e4m3",
                [token_capacity, index_heads, index_head],
            )
            quantized_index_scale = builder.add_buffer(
                # Native output includes q_scale and both attention scales.
                f"activation.{prefix}.index_query_weight",
                "fp32",
                [token_capacity, index_heads],
            )
            query_inputs.extend((raw_index_query, index_weights))
            query_outputs.extend((quantized_index_query, quantized_index_scale))
        builder.add_node(
            f"{prefix}.query_rope_quant",
            "glm_moe_dsa.fused_query_rope_quant.v1",
            query_inputs,
            query_outputs,
            resident_views=[rope_table],
        )

        if full_indexer:
            assert quantized_index_query is not None
            assert quantized_index_scale is not None
            assert indexer_cache is not None
            current_index_positions = builder.add_buffer(
                f"activation.{prefix}.selected_positions",
                "int32",
                [token_capacity, index_top_k],
            )
            builder.add_node(
                f"{prefix}.indexer_topk",
                "glm_moe_dsa.sparse_indexer_topk.v1",
                [quantized_index_query, quantized_index_scale, indexer_cache],
                [current_index_positions],
                workspace_bytes=_indexer_workspace(
                    index_heads, index_head, index_top_k, request.max_positions, token_capacity
                ),
            )
        if current_index_positions is None:
            raise MirageError(
                "GLM MoE-DSA shared indexer has no preceding full indexer"
            )

        latent_attention = builder.add_buffer(
            f"activation.{prefix}.latent_attention",
            "bf16",
            [token_capacity, heads, kv_lora],
        )
        builder.add_node(
            f"{prefix}.sparse_attention",
            "glm_moe_dsa.sparse_mla_attention.v1",
            [query, mla_cache, current_index_positions],
            [latent_attention],
            # Native 32-plane mid-out/LSE, output LSE, GPU length metadata;
            # rounded to the Plugin's 256-byte workspace boundary. This is
            # independent of the larger scratch reserved by adjacent BLAS nodes.
            workspace_bytes=token_capacity * (2097152 + 8192 + 256) + 256,
        )
        attention_value = builder.add_buffer(
            f"activation.{prefix}.attention_value",
            "bf16",
            [token_capacity, heads, value_head],
        )
        value_view = builder.add_view(
            f"resident.{prefix}.w_uv", "bf16", [heads, kv_lora, value_head]
        )
        builder.add_node(
            f"{prefix}.value_latent",
            "glm_moe_dsa.value_latent_bmm.v1",
            [latent_attention],
            [attention_value],
            resident_views=[value_view],
            workspace_bytes=33554432,
        )
        attention_output = builder.add_buffer(
            f"activation.{prefix}.attention_output", "bf16", [token_capacity, hidden]
        )
        output_views = builder.add_weight_views(
            f"resident.{prefix}.attention_output",
            storage,
            hidden,
            heads * value_head,
        )
        builder.add_node(
            f"{prefix}.attention_output",
            _kernel("fp8_attention_output", storage),
            [attention_value],
            [attention_output],
            resident_views=output_views,
            # Measured F1 o-projection: 16384 FP8 activation bytes and the full
            # 512-byte packed TMA scale footprint; no FP32 split-K scratch.
            workspace_bytes=16896 if storage == "fp8" else 0,
        )
        post_norm = builder.add_buffer(
            f"activation.{prefix}.ffn_input", "bf16", [token_capacity, hidden]
        )
        post_norm_view = builder.add_view(
            f"resident.{prefix}.post_attention_norm.gamma", "bf16", [hidden]
        )
        builder.add_node(
            f"{prefix}.post_attention_residual_rmsnorm",
            "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
            [attention_output],
            [post_norm],
            mutable_state=[residual],
            resident_views=[post_norm_view],
        )

        layer_output = builder.add_buffer(
            f"activation.{prefix}.ffn_output", "bf16", [token_capacity, hidden]
        )
        if ffn == "dense":
            dense_views = builder.add_weight_views(
                f"resident.{prefix}.dense.gate_up",
                storage,
                dense_intermediate * 2,
                hidden,
            )
            dense_views.extend(
                builder.add_weight_views(
                    f"resident.{prefix}.dense.down",
                    storage,
                    hidden,
                    dense_intermediate,
                )
            )
            builder.add_node(
                f"{prefix}.dense_swiglu",
                _kernel("fp8_dense_swiglu", storage),
                [post_norm],
                [layer_output],
                resident_views=dense_views,
                workspace_bytes=(
                    _dense_fp8_workspace(hidden, dense_intermediate)
                    if storage == "fp8" else 0
                ),
            )
        else:
            router_logits = builder.add_buffer(
                f"activation.{prefix}.router_logits", "fp32", [token_capacity, experts]
            )
            gate_view = builder.add_view(
                f"resident.{prefix}.router.weight", "bf16", [experts, hidden]
            )
            builder.add_node(
                f"{prefix}.router_gate",
                "glm_moe_dsa.router_gate_fp32.v1",
                [post_norm],
                [router_logits],
                resident_views=[gate_view],
            )
            route_ids = builder.add_buffer(
                f"activation.{prefix}.route_ids", "int32", [token_capacity, top_k]
            )
            route_weights = builder.add_buffer(
                f"activation.{prefix}.route_weights", "fp32", [token_capacity, top_k]
            )
            correction = builder.add_view(
                f"resident.{prefix}.router.correction_bias", "fp32", [experts]
            )
            router_node = builder.add_node(
                f"{prefix}.router_topk",
                "glm_moe_dsa.router_sigmoid_noaux_topk.v1",
                [router_logits],
                [route_ids, route_weights],
                node_kind="router",
                resident_views=[correction],
            )
            routed_output = builder.add_buffer(
                f"activation.{prefix}.routed_output", "bf16", [token_capacity, hidden]
            )
            routed_kernel = (
                _ROUTED_FP8_KERNEL if storage == "fp8" else _ROUTED_BF16_KERNEL
            )
            expert_node = builder.add_node(
                f"{prefix}.routed_expert",
                routed_kernel,
                [post_norm, route_ids, route_weights],
                [routed_output],
                node_kind="routed-expert",
                workspace_bytes=12_582_912,
            )
            shared_views = builder.add_weight_views(
                f"resident.{prefix}.shared.gate_up",
                storage,
                expert_intermediate * 2,
                hidden,
            )
            shared_views.extend(
                builder.add_weight_views(
                    f"resident.{prefix}.shared.down",
                    storage,
                    hidden,
                    expert_intermediate,
                )
            )
            builder.add_node(
                f"{prefix}.shared_expert",
                _kernel("fp8_shared_expert", storage),
                [post_norm, routed_output],
                [layer_output],
                resident_views=shared_views,
                workspace_bytes=(
                    _shared_fp8_workspace(hidden, expert_intermediate)
                    if storage == "fp8"
                    else 0
                ),
            )
            builder.add_domain(
                layer_id=layer_id,
                router_node_id=router_node,
                expert_node_id=expert_node,
                route_ids_buffer=route_ids,
                route_weights_buffer=route_weights,
                experts=experts,
                top_k=top_k,
                storage=storage,
            )
        layer_input = layer_output

    final_hidden = builder.add_buffer(
        "output.final_hidden", "bf16", [token_capacity, hidden], storage="output"
    )
    final_norm = builder.add_view("resident.final_norm.gamma", "bf16", [hidden])
    builder.add_node(
        "model.final_rmsnorm",
        "glm_moe_dsa.final_rmsnorm.v1",
        [layer_input, residual],
        [final_hidden],
        resident_views=[final_norm],
    )
    logits = builder.add_buffer(
        "output.logits", "bf16", [token_capacity, vocab], storage="output"
    )
    lm_head = builder.add_view("resident.lm_head.weight", "bf16", [vocab, hidden])
    builder.add_node(
        "model.lm_head",
        "glm_moe_dsa.lm_head_logits.v1",
        [final_hidden],
        [logits],
        resident_views=[lm_head],
        workspace_bytes=_lm_head_workspace(hidden, vocab),
    )
    greedy = builder.add_buffer(
        "output.greedy_token", "int64", [token_capacity], storage="output"
    )
    builder.add_node(
        "model.greedy_argmax",
        "glm_moe_dsa.greedy_argmax.v1",
        [logits],
        [greedy],
    )
    return builder.finish(final_hidden=final_hidden, logits=logits, greedy=greedy)
