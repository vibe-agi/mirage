import hashlib
import math
import os
from dataclasses import replace

import pytest

from mirage.adapters.deepseek_v4 import (DeepseekV4SourceTensor,
                                         DeepseekV4TextContract)
from mirage.adapters.deepseek_v4_fp4 import DeepseekV4Fp4ExpertContract
from mirage.adapters.deepseek_v4_layer0_ffn import (
    DeepseekV4ResidentCompiler,
    compile_deepseek_v4_hash_ffn_plan,
    compile_deepseek_v4_hash_prefix3_plan,
    compile_deepseek_v4_prefix4_plan,
    compile_deepseek_v4_ratio4_layer_plan,
    compile_deepseek_v4_ratio128_layer_plan,
    compile_deepseek_v4_text_plan,
    compile_deepseek_v4_window_layer_plan,
    compile_deepseek_v4_window_prefix2_plan,
    specialize_deepseek_v4_tp2_shared,
    specialize_deepseek_v4_bf16_projections,
    specialize_deepseek_v4_fp8_woa_tp2,
)
from mirage.inspection import TensorRecord
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan
from mirage.package import SourceTensorIdentity
from mirage.source_reader import SourceTensorPayload
from runtime.experiments.deepseek_v4.build_layer0_ffn_model import (
    _copy_execution_package,
)


def test_reused_expert_copy_is_atomic_private_and_recovers_known_partial(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "experts.pack").write_bytes(b"expert payload")
    (source / "index.json").write_bytes(b"{}\n")
    destination = tmp_path / "experts"
    partial = tmp_path / "experts.reuse.partial"
    partial.mkdir()
    (partial / "experts.pack").write_bytes(b"torn")

    _copy_execution_package(source, destination)

    assert not partial.exists()
    for name in ("experts.pack", "index.json"):
        assert (destination / name).read_bytes() == (source / name).read_bytes()
        assert (destination / name).stat().st_ino != (source / name).stat().st_ino
        assert os.stat(destination / name).st_mode & 0o777 == 0o600

    unsafe = tmp_path / "unsafe.reuse.partial"
    unsafe.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe reused Expert staging"):
        _copy_execution_package(source, tmp_path / "unsafe")


def test_v4_layer0_ffn_plan_closes_qualified_plugin_seams():
    widths = {"BF16": 2, "F32": 4, "F8_E4M3": 1,
              "F8_E8M0": 1, "I64": 8}
    rows = (
        ("hc.attn.fn", "layers.0.hc_attn_fn", "F32", (24, 16384), "other"),
        ("hc.attn.scale", "layers.0.hc_attn_scale", "F32", (3,), "other"),
        ("hc.attn.base", "layers.0.hc_attn_base", "F32", (24,), "other"),
        ("attn_norm", "layers.0.attn_norm.weight", "BF16", (4096,), "other"),
        ("attention.wq_a.weight", "layers.0.attn.wq_a.weight", "F8_E4M3", (1024, 4096), "other"),
        ("attention.wq_a.scale", "layers.0.attn.wq_a.scale", "F8_E8M0", (8, 32), "other"),
        ("attention.q_norm", "layers.0.attn.q_norm.weight", "BF16", (1024,), "other"),
        ("attention.wq_b.weight", "layers.0.attn.wq_b.weight", "F8_E4M3", (32768, 1024), "other"),
        ("attention.wq_b.scale", "layers.0.attn.wq_b.scale", "F8_E8M0", (256, 8), "other"),
        ("attention.wkv.weight", "layers.0.attn.wkv.weight", "F8_E4M3", (512, 4096), "other"),
        ("attention.wkv.scale", "layers.0.attn.wkv.scale", "F8_E8M0", (4, 32), "other"),
        ("attention.kv_norm", "layers.0.attn.kv_norm.weight", "BF16", (512,), "other"),
        ("attention.sink", "layers.0.attn.attn_sink", "F32", (64,), "other"),
        ("attention.wo_a.weight", "layers.0.attn.wo_a.weight", "F8_E4M3", (8192, 4096), "other"),
        ("attention.wo_a.scale", "layers.0.attn.wo_a.scale", "F8_E8M0", (64, 32), "other"),
        ("attention.wo_b.weight", "layers.0.attn.wo_b.weight", "F8_E4M3", (4096, 8192), "other"),
        ("attention.wo_b.scale", "layers.0.attn.wo_b.scale", "F8_E8M0", (32, 64), "other"),
        ("hc.ffn.fn", "layers.0.hc_ffn_fn", "F32", (24, 16384), "other"),
        ("hc.ffn.scale", "layers.0.hc_ffn_scale", "F32", (3,), "other"),
        ("hc.ffn.base", "layers.0.hc_ffn_base", "F32", (24,), "other"),
        ("ffn_norm", "layers.0.ffn_norm.weight", "BF16", (4096,), "other"),
        ("router.weight", "layers.0.ffn.gate.weight", "BF16", (256, 4096), "router"),
        ("router.tid2eid", "layers.0.ffn.gate.tid2eid", "I64", (129280, 6), "router"),
        ("shared.w1.weight", "layers.0.ffn.shared_experts.w1.weight",
         "F8_E4M3", (2048, 4096), "shared_expert"),
        ("shared.w1.scale", "layers.0.ffn.shared_experts.w1.scale",
         "F8_E8M0", (16, 32), "shared_expert"),
        ("shared.w2.weight", "layers.0.ffn.shared_experts.w2.weight",
         "F8_E4M3", (4096, 2048), "shared_expert"),
        ("shared.w2.scale", "layers.0.ffn.shared_experts.w2.scale",
         "F8_E8M0", (32, 16), "shared_expert"),
        ("shared.w3.weight", "layers.0.ffn.shared_experts.w3.weight",
         "F8_E4M3", (2048, 4096), "shared_expert"),
        ("shared.w3.scale", "layers.0.ffn.shared_experts.w3.scale",
         "F8_E8M0", (16, 32), "shared_expert"),
    )
    sources = tuple(DeepseekV4SourceTensor(
        role, layer, None,
        TensorRecord(name.replace("layers.0", f"layers.{layer}"),
                     "fixture.safetensors", (layer * len(rows) + index) * 4096,
                     math.prod(shape) * widths[dtype], dtype, shape, category, None))
        for layer in range(2)
        for index, (role, name, dtype, shape, category) in enumerate(rows))
    global_rows = (
        ("embedding.weight", "embed.weight", "BF16", (129280, 4096)),
        ("final_norm.weight", "norm.weight", "BF16", (4096,)),
        ("lm_head.weight", "head.weight", "BF16", (129280, 4096)),
        ("hc_head.fn", "hc_head_fn", "F32", (4, 16384)),
        ("hc_head.base", "hc_head_base", "F32", (4,)),
        ("hc_head.scale", "hc_head_scale", "F32", (1,)),
    )
    sources += tuple(DeepseekV4SourceTensor(
        role, None, None,
        TensorRecord(name, "fixture.safetensors", (10_000 + index) * 4096,
                     math.prod(shape) * widths[dtype], dtype, shape,
                     "other", None))
        for index, (role, name, dtype, shape) in enumerate(global_rows))
    ratio4_rows = (
        ("compressor.ape", "layers.2.attn.compressor.ape", "F32", (4, 1024), "other"),
        ("compressor.norm", "layers.2.attn.compressor.norm.weight", "BF16", (512,), "other"),
        ("compressor.wkv", "layers.2.attn.compressor.wkv.weight", "BF16", (1024, 4096), "other"),
        ("compressor.wgate", "layers.2.attn.compressor.wgate.weight", "BF16", (1024, 4096), "other"),
        ("indexer.compressor.ape", "layers.2.attn.indexer.compressor.ape", "F32", (4, 256), "other"),
        ("indexer.compressor.norm", "layers.2.attn.indexer.compressor.norm.weight", "BF16", (128,), "other"),
        ("indexer.compressor.wkv", "layers.2.attn.indexer.compressor.wkv.weight", "BF16", (256, 4096), "other"),
        ("indexer.compressor.wgate", "layers.2.attn.indexer.compressor.wgate.weight", "BF16", (256, 4096), "other"),
        ("indexer.wq_b.weight", "layers.2.attn.indexer.wq_b.weight", "F8_E4M3", (8192, 1024), "other"),
        ("indexer.wq_b.scale", "layers.2.attn.indexer.wq_b.scale", "F8_E8M0", (64, 8), "other"),
        ("indexer.weights_proj", "layers.2.attn.indexer.weights_proj.weight", "BF16", (64, 4096), "other"),
    )
    layer2_rows = tuple(
        (role, name.replace("layers.0", "layers.2"), dtype, shape, category)
        for role, name, dtype, shape, category in rows) + ratio4_rows
    sources += tuple(DeepseekV4SourceTensor(
        role, 2, None,
        TensorRecord(name, "fixture.safetensors",
                     (2 * len(rows) + index) * 4096,
                     math.prod(shape) * widths[dtype], dtype, shape, category, None))
        for index, (role, name, dtype, shape, category) in enumerate(layer2_rows))
    ratio128_rows = (
        ("compressor.ape", "layers.3.attn.compressor.ape", "F32", (128, 512), "other"),
        ("compressor.norm", "layers.3.attn.compressor.norm.weight", "BF16", (512,), "other"),
        ("compressor.wkv", "layers.3.attn.compressor.wkv.weight", "BF16", (512, 4096), "other"),
        ("compressor.wgate", "layers.3.attn.compressor.wgate.weight", "BF16", (512, 4096), "other"),
    )
    layer3_rows = tuple(
        ("router.bias", "layers.3.ffn.gate.bias", "F32", (256,), "router")
        if role == "router.tid2eid" else
        (role, name.replace("layers.0", "layers.3"), dtype, shape, category)
        for role, name, dtype, shape, category in rows) + ratio128_rows
    sources += tuple(DeepseekV4SourceTensor(
        role, 3, None,
        TensorRecord(name, "fixture.safetensors",
                     (3 * len(rows) + len(ratio4_rows) + index) * 4096,
                     math.prod(shape) * widths[dtype], dtype, shape, category, None))
        for index, (role, name, dtype, shape, category) in enumerate(layer3_rows))
    ratios = (0, 0) + tuple(4 if layer % 2 == 0 else 128
                            for layer in range(2, 43))
    for layer in range(4, 43):
        base = tuple(
            ("router.bias", f"layers.{layer}.ffn.gate.bias", "F32", (256,), "router")
            if role == "router.tid2eid" else
            (role, name.replace("layers.0", f"layers.{layer}"), dtype, shape,
             category)
            for role, name, dtype, shape, category in rows)
        extra = (tuple((role, name.replace("layers.2", f"layers.{layer}"),
                        dtype, shape, category)
                       for role, name, dtype, shape, category in ratio4_rows)
                 if ratios[layer] == 4 else
                 tuple((role, name.replace("layers.3", f"layers.{layer}"),
                        dtype, shape, category)
                       for role, name, dtype, shape, category in ratio128_rows))
        sources += tuple(DeepseekV4SourceTensor(
            role, layer, None,
            TensorRecord(name, "fixture.safetensors",
                         (layer * 64 + index) * 4096,
                         math.prod(shape) * widths[dtype], dtype, shape,
                         category, None))
            for index, (role, name, dtype, shape, category)
            in enumerate(base + extra))
    expert = DeepseekV4Fp4ExpertContract(
        4096, 2048, 43, 256, 6, 10.0, (), "a" * 64, "b" * 64)
    contract = DeepseekV4TextContract(
        hidden_size=4096, intermediate_size=2048, num_hidden_layers=43,
        num_experts=256, top_k=6, num_attention_heads=64, head_dim=512,
        rope_head_dim=64, q_lora_rank=1024, o_lora_rank=1024, o_groups=8,
        vocab_size=129280, max_positions=1_048_576, sliding_window=128,
        compress_ratios=ratios, hash_layers=3, index_heads=64,
        index_dim=128, index_topk=512, hc_mult=4, hc_iters=20,
        hc_eps=1e-6, rms_eps=1e-6, expert=expert,
        source_tensors=sources, excluded_draft_tensors=(),
        config_canonical_sha256="a" * 64, source_layout_sha256="b" * 64)
    plan, recipes = compile_deepseek_v4_hash_ffn_plan(contract)
    validation = validate_model_plan(plan)
    assert (validation.node_count, validation.routed_domain_count,
            validation.resident_operand_count) == (4, 1, 8)
    assert [node["kernel_id"] for node in plan["nodes"]] == [
        "deepseek_v4.hash_router.v1", "deepseek_v4.fp4_routed_expert.v1",
        "deepseek_v4.fp8_shared_expert.v1", "deepseek_v4.ffn_combine.v1"]
    assert [recipe.transform_id for recipe in recipes] == [
        "bf16-to-fp32", "identity", "identity", "identity",
        "identity", "identity", "identity", "identity"]
    assert plan["limits"] == {"max_sessions": 1, "max_positions": 1,
                              "vocab_size": 129280}

    tp2, tp2_recipes = specialize_deepseek_v4_tp2_shared(
        contract, plan, recipes)
    tp2_shared = next(node for node in tp2["nodes"]
                      if node["operation_id"] == "layer.0.shared")
    assert tp2_shared["kernel_id"] == "deepseek_v4.fp8_shared_expert_tp2.v1"
    assert next(node for node in tp2["nodes"]
                if node["operation_id"] == "layer.0.ffn_combine")["kernel_id"] == (
                    "deepseek_v4.ffn_combine_tp2.v1")
    assert tp2["identity"]["graph_variant"].endswith(
        "-tp2-local-ffn-reduce")
    assert next(item for item in tp2["resident_operands"]
                if item["view_id"].endswith("shared_experts.w2.weight"))["shape"] == [2, 4096, 1024]
    assert next(item for item in tp2["resident_operands"]
                if item["view_id"].endswith("shared_experts.w2.scale"))["shape"] == [2, 32, 8]
    assert next(node for node in plan["nodes"]
                if node["operation_id"] == "layer.0.shared")["kernel_id"] == "deepseek_v4.fp8_shared_expert.v1"
    scale_recipe = next(item for item in tp2_recipes
                        if item.recipe_id.endswith("shared_experts.w2.scale"))
    assert scale_recipe.transform_id == "tp2-column-shards"
    payload = bytes(range(256)) * 2
    source = scale_recipe.sources[0]
    compiled = DeepseekV4ResidentCompiler(
        {item.recipe_id: item for item in tp2_recipes})(
            scale_recipe, (SourceTensorPayload(payload, SourceTensorIdentity(
                source.name, source.shard, source.offset, len(payload),
                hashlib.sha256(payload).hexdigest())),))
    expected = (b"".join(payload[row * 16:row * 16 + 8] for row in range(32)) +
                b"".join(payload[row * 16 + 8:row * 16 + 16] for row in range(32)))
    assert compiled[0].payload == expected
    full, full_recipes = compile_deepseek_v4_window_layer_plan(contract)
    full_validation = validate_model_plan(full)
    assert (full_validation.node_count, full_validation.routed_domain_count,
            full_validation.resident_operand_count) == (6, 1, 28)
    assert full["nodes"][0]["kernel_id"] == "deepseek_v4.window_prepare_c1.v1"
    assert full["nodes"][0]["workspace_bytes"] == 4_451_840
    assert full["nodes"][-1]["kernel_id"] == "deepseek_v4.window_finish_c1.v1"
    assert full["limits"]["max_positions"] == 16
    assert len(full_recipes) == 28
    assert sum(recipe.transform_id == "wo-a-dequant-bf16"
               for recipe in full_recipes) == 1
    with pytest.raises(MirageError, match="TP2"):
        specialize_deepseek_v4_fp8_woa_tp2(full, full_recipes)
    woa_parent, woa_recipes = specialize_deepseek_v4_tp2_shared(contract, full, full_recipes)
    woa, woa_recipes = specialize_deepseek_v4_fp8_woa_tp2(woa_parent, woa_recipes)
    assert woa_parent["nodes"][0]["kernel_id"] == "deepseek_v4.window_prepare_c1.v1"
    assert woa["nodes"][0]["kernel_id"] == "deepseek_v4.window_prepare_c1_fp8_woa_tp2.v1"
    assert len(woa["nodes"][0]["resident_views"]) == 22
    assert woa["nodes"][0]["workspace_bytes"] == full["nodes"][0]["workspace_bytes"]
    assert validate_model_plan(woa).resident_operand_count == 30
    assert [r.view_ids[0] for r in woa_recipes] == [v["view_id"] for v in woa["resident_operands"]]
    with pytest.raises(MirageError, match="already selected"):
        specialize_deepseek_v4_fp8_woa_tp2(woa, woa_recipes)
    scale_recipe = next(r for r in woa_recipes if r.transform_id == "wo-a-scale-deepgemm")
    source = scale_recipe.sources[0]
    raw_scale = bytes(range(256)) * 8
    packed = DeepseekV4ResidentCompiler({r.recipe_id: r for r in woa_recipes})(
        scale_recipe, (SourceTensorPayload(raw_scale, SourceTensorIdentity(
            source.name, source.shard, source.offset, len(raw_scale),
            hashlib.sha256(raw_scale).hexdigest())),))[0].payload
    assert len(packed) == 262144
    for g in range(8):
        for row in (0, 127, 128, 1023):
            for k in range(8):
                offset = (g * 8192 + k * 1024 + row) * 4
                original = (g * 8 + row // 128) * 32 + k * 4
                assert packed[offset:offset + 4] == raw_scale[original:original + 4]

    wo_parent, wo_recipes = specialize_deepseek_v4_tp2_shared(contract, full, full_recipes)
    wo, wo_recipes = specialize_deepseek_v4_fp8_woa_tp2(
        wo_parent, wo_recipes, row_parallel_wob=True)
    assert wo["nodes"][0]["kernel_id"] == "deepseek_v4.window_prepare_c1_fp8_wo_tp2.v1"
    assert wo["nodes"][0]["workspace_bytes"] == full["nodes"][0]["workspace_bytes"]
    assert [r.view_ids[0] for r in wo_recipes] == [v["view_id"] for v in wo["resident_operands"]]
    assert validate_model_plan(wo).resident_operand_count == 30
    assert wo["identity"]["graph_sha256"] != woa["identity"]["graph_sha256"]
    recipe = next(r for r in wo_recipes if r.transform_id == "wo-b-scale-deepgemm-tp2")
    source = recipe.sources[0]
    packed = DeepseekV4ResidentCompiler({r.recipe_id:r for r in wo_recipes})(
        recipe, (SourceTensorPayload(raw_scale, SourceTensorIdentity(
            source.name, source.shard, source.offset, len(raw_scale),
            hashlib.sha256(raw_scale).hexdigest())),))[0].payload
    assert len(packed) == 262144
    for rank in (0,1):
        for row in (0,127,128,4095):
            for k in range(8):
                offset = (rank*32768 + k*4096 + row)*4
                original = row//128*64 + rank*32 + k*4
                assert packed[offset:offset+4] == raw_scale[original:original+4]

    layer1, layer1_recipes = compile_deepseek_v4_window_layer_plan(
        contract, layer_id=1)
    assert layer1["routed_domains"][0]["layer_id"] == 1
    assert [node["node_id"] for node in layer1["nodes"]] == [
        "layer.1.prepare", "layer.1.router", "layer.1.experts",
        "layer.1.shared", "layer.1.ffn_combine", "layer.1.finish"]
    assert layer1["identity"]["graph_variant"] == (
        "deepseek-v4-layer1-ratio0-c1-p16-exact")
    assert len(layer1_recipes) == 28

    with pytest.raises(MirageError, match="compression family"):
        compile_deepseek_v4_window_layer_plan(contract, layer_id=2)

    ratio4, ratio4_recipes = compile_deepseek_v4_ratio4_layer_plan(contract)
    ratio4_validation = validate_model_plan(ratio4)
    assert (ratio4_validation.node_count,
            ratio4_validation.routed_domain_count,
            ratio4_validation.resident_operand_count) == (6, 1, 40)
    assert ratio4["limits"]["max_positions"] == 16
    assert ratio4["nodes"][0]["kernel_id"] == "deepseek_v4.ratio4_prepare_c1.v1"
    assert ratio4["nodes"][0]["workspace_bytes"] == 5_743_360
    assert len(ratio4["nodes"][0]["mutable_state"]) == 7
    ratio4_buffers = {item["buffer_id"]: item for item in ratio4["buffers"]}
    assert ratio4_buffers["state.compressed_kv"]["shape"] == [4, 512]
    assert ratio4_buffers["state.indexer_kv"]["shape"] == [4, 128]
    assert len(ratio4_recipes) == 40

    ratio128, ratio128_recipes = compile_deepseek_v4_ratio128_layer_plan(contract)
    ratio128_validation = validate_model_plan(ratio128)
    assert (ratio128_validation.node_count,
            ratio128_validation.routed_domain_count,
            ratio128_validation.resident_operand_count) == (6, 1, 33)
    assert ratio128["limits"]["max_positions"] == 128
    assert ratio128["nodes"][0]["kernel_id"] == (
        "deepseek_v4.ratio128_prepare_c1.v1")
    assert ratio128["nodes"][1]["kernel_id"] == (
        "deepseek_v4.learned_router.v1")
    assert ratio128["nodes"][1]["workspace_bytes"] == 4_213_760
    assert len(ratio128["nodes"][0]["mutable_state"]) == 4
    ratio128_buffers = {item["buffer_id"]: item for item in ratio128["buffers"]}
    assert ratio128_buffers["state.compressor_kv_tail"]["shape"] == [128, 512]
    assert ratio128_buffers["state.compressor_score_tail"]["shape"] == [128, 512]
    assert len(ratio128_recipes) == 33

    prefix, prefix_recipes = compile_deepseek_v4_window_prefix2_plan(contract)
    prefix_validation = validate_model_plan(prefix)
    assert (prefix_validation.node_count,
            prefix_validation.routed_domain_count,
            prefix_validation.resident_operand_count) == (12, 2, 56)
    assert [domain["layer_id"] for domain in prefix["routed_domains"]] == [0, 1]
    assert prefix["nodes"][6]["node_id"] == "layer.1.prepare"
    assert prefix["nodes"][6]["dependencies"] == ["layer.0.finish"]
    assert next(item for item in prefix["buffers"]
                if item["buffer_id"] == "activation.layers.0.output")["storage"] == "scratch"
    assert prefix["outputs"] == {
        "final_hidden_buffer": "output.layer",
        "logits_buffer": "output.routed",
        "greedy_token_buffer": "output.route_ids"}
    assert len(prefix_recipes) == 56

    prefix3, prefix3_recipes = compile_deepseek_v4_hash_prefix3_plan(contract)
    prefix3_validation = validate_model_plan(prefix3)
    assert (prefix3_validation.node_count,
            prefix3_validation.routed_domain_count,
            prefix3_validation.resident_operand_count) == (18, 3, 96)
    assert prefix3["limits"]["max_positions"] == 16
    assert prefix3["nodes"][12]["node_id"] == "layer.2.prepare"
    assert prefix3["nodes"][12]["dependencies"] == ["layer.1.finish"]
    assert prefix3["identity"]["graph_variant"] == (
        "deepseek-v4-hash-prefix3-c1-p16-exact")
    assert len(prefix3_recipes) == 96

    prefix4, prefix4_recipes = compile_deepseek_v4_prefix4_plan(contract)
    prefix4_validation = validate_model_plan(prefix4)
    assert (prefix4_validation.node_count,
            prefix4_validation.routed_domain_count,
            prefix4_validation.resident_operand_count) == (24, 4, 129)
    assert prefix4["nodes"][18]["node_id"] == "layer.3.prepare"
    assert prefix4["nodes"][18]["dependencies"] == ["layer.2.finish"]
    assert prefix4["nodes"][19]["kernel_id"] == (
        "deepseek_v4.learned_router.v1")
    assert prefix4["identity"]["graph_variant"] == (
        "deepseek-v4-prefix4-c1-p16-exact")
    assert prefix4["limits"]["max_positions"] == 16
    assert len(prefix4_recipes) == 129

    text, text_recipes = compile_deepseek_v4_text_plan(contract)
    text_validation = validate_model_plan(text)
    assert (text_validation.node_count, text_validation.routed_domain_count,
            text_validation.resident_operand_count) == (262, 43, 1523)
    assert text["nodes"][0]["kernel_id"] == "deepseek_v4.embedding_expand.v1"
    assert text["nodes"][1]["dependencies"] == ["embedding"]
    assert text["nodes"][-9]["node_id"] == "layer.42.prepare"
    assert text["nodes"][-9]["dependencies"] == ["layer.41.finish"]
    assert [node["kernel_id"] for node in text["nodes"][-3:]] == [
        "deepseek_v4.final_norm.v1", "deepseek_v4.lm_head.v1",
        "deepseek_v4.greedy_argmax.v1"]
    assert [item["buffer_id"] for item in text["buffers"]
            if item["storage"] == "input"] == ["input.token_id"]
    assert text["outputs"] == {
        "final_hidden_buffer": "output.final_hidden",
        "logits_buffer": "output.logits",
        "greedy_token_buffer": "output.greedy_token"}
    assert text["identity"]["graph_variant"] == (
        "deepseek-v4-text-c1-p16-exact")
    assert text["limits"]["max_positions"] == 16
    assert len(text_recipes) == 1523

    compact, compact_recipes = specialize_deepseek_v4_bf16_projections(text, text_recipes)
    old_views = {item["view_id"]: item for item in text["resident_operands"]}
    narrowed = [item for item in compact["resident_operands"]
                if item["view_id"] not in old_views]
    assert len(narrowed) == 125
    for view in narrowed:
        old = old_views[view["view_id"] + "_fp32"]
        assert old["dtype"] == "fp32" and view["dtype"] == "bf16"
        assert view["bytes"] * 2 == old["bytes"]
        assert view["shape"] == old["shape"]
        assert view["element_strides"] == old["element_strides"]
        recipe = next(row for row in compact_recipes if row.recipe_id == view["view_id"])
        assert recipe.transform_id == "identity" and recipe.sources[0].dtype == "BF16"
    for view in compact["resident_operands"]:
        if "ffn.gate" in view["view_id"] or "hc_" in view["view_id"]:
            assert view == old_views[view["view_id"]]
    assert compact["identity"]["graph_sha256"] != text["identity"]["graph_sha256"]
    assert validate_model_plan(compact).resident_operand_count == 1523
    with pytest.raises(MirageError, match="no promoted projection"):
        specialize_deepseek_v4_bf16_projections(compact, compact_recipes)
    invalid_recipes = tuple(replace(row, transform_id="identity")
                            if row.recipe_id == "resident.head.weight_fp32" else row
                            for row in text_recipes)
    with pytest.raises(MirageError, match="source/operand closure"):
        specialize_deepseek_v4_bf16_projections(text, invalid_recipes)

    for unsupported in (replace(contract, hc_iters=19),
                        replace(contract, rms_eps=1e-5),
                        replace(contract, num_attention_heads=32)):
        with pytest.raises(MirageError, match="semantics/dimensions"):
            compile_deepseek_v4_ratio128_layer_plan(unsupported)
