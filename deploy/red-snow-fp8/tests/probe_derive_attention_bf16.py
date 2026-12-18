"""Tiny end-to-end fixture for the selective BF16 derivation."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parents[1]))
from derive_attention_bf16 import DERIVED_NAME, derive_model  # noqa: E402


with tempfile.TemporaryDirectory() as tmp:
    source = Path(tmp) / "source"
    dest = Path(tmp) / "derived"
    source.mkdir()

    attn_name = "model.language_model.layers.0.self_attn.q_proj.weight"
    attn_scale = attn_name.removesuffix(".weight") + ".weight_scale"
    mlp_name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
    untouched = source / "model-00002-of-00002.safetensors"
    save_file({"norm.weight": torch.ones(2)}, untouched)
    attn_fp8 = torch.tensor([[1.0, -2.0], [3.0, -4.0]]).to(torch.float8_e4m3fn)
    mlp_fp8 = torch.tensor([[5.0, 6.0]]).to(torch.float8_e4m3fn)
    shard = source / "model-00001-of-00002.safetensors"
    save_file(
        {
            attn_name: attn_fp8,
            attn_scale: torch.tensor(0.25),
            mlp_name: mlp_fp8,
        },
        shard,
    )
    (source / "config.json").write_text(
        json.dumps({"quantization_config": {"ignore": []}})
    )
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": attn_fp8.numel() + mlp_fp8.numel() + 4 + 8
                },
                "weight_map": {
                    attn_name: shard.name,
                    attn_scale: shard.name,
                    mlp_name: shard.name,
                    "norm.weight": untouched.name,
                },
            }
        )
    )

    result = derive_model(source, dest, convert=True)
    assert result["selected_tensors"] == 1
    assert os.path.samefile(untouched, dest / untouched.name)
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    assert index["weight_map"][attn_name] == DERIVED_NAME
    assert index["weight_map"][mlp_name] == shard.name
    config = json.loads((dest / "config.json").read_text())
    assert "model.layers.*.self_attn.*" in config["quantization_config"]["ignore"]
    with safe_open(dest / DERIVED_NAME, framework="pt", device="cpu") as handle:
        actual = handle.get_tensor(attn_name)
    expected = (attn_fp8.float() * 0.25).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # SGLang filters files by index, then loads every key in each file.
    for reverse in (True, False):
        loaded = {}
        files = sorted(set(index["weight_map"].values()), reverse=reverse)
        for filename in files:
            with safe_open(dest / filename, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    assert key not in loaded and index["weight_map"][key] == filename
                    loaded[key] = handle.get_tensor(key)
        torch.testing.assert_close(loaded[attn_name], expected, rtol=0, atol=0)
        assert set(loaded) == set(index["weight_map"])
        torch.testing.assert_close(loaded[mlp_name].float(), mlp_fp8.float())
        assert sum(t.numel() * t.element_size() for t in loaded.values()) == index["metadata"]["total_size"]
    with safe_open(shard, framework="pt", device="cpu") as original:
        torch.testing.assert_close(original.get_tensor(attn_name).float(), attn_fp8.float())

    # Older snapshots physically contain both copies. Check the values that
    # actually reach the model, including when FP8 is visited last.
    sys.path.insert(0, str(Path(__file__).parents[1] / "hook"))
    import red_snow_loader

    registry = {}
    hooks = SimpleNamespace(HookType=SimpleNamespace(BEFORE="before", AROUND="around"),
                            HookRegistry=SimpleNamespace(register=lambda key, fn, kind: registry.update({kind: fn})))
    with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": hooks}):
        red_snow_loader.install()
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path=str(dest)))
    for values in ([actual, attn_fp8], [attn_fp8, actual]):
        rows = [(attn_name, v) for v in values] + [(mlp_name, mlp_fp8)]
        received = registry["around"](lambda model, weights: list(weights), model, iter(rows))
        assert [name for name, _ in received].count(attn_name) == 1
        torch.testing.assert_close(dict(received)[attn_name], expected, rtol=0, atol=0)
        assert dict(received)[mlp_name] is mlp_fp8

print("PASS selective attention BF16 derivation")
