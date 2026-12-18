from __future__ import annotations

import os
import runpy
import subprocess
import sys
from types import ModuleType
from pathlib import Path
from unittest.mock import patch


HOOK = Path(__file__).parents[1] / "hook"
sys.path.insert(0, str(HOOK))

from red_snow_loader import (  # noqa: E402
    ensure_kda_forget_gate_is_unquantized,
    normalize_fused_qkv_a_scales,
)


class FakeTensor:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.reshape_calls: list[tuple[int, ...]] = []

    def dim(self) -> int:
        return self.dimensions

    def reshape(self, *shape: int) -> "FakeTensor":
        self.reshape_calls.append(shape)
        return self


def test_only_scalar_q_and_kv_a_scales_become_singleton_arrays() -> None:
    q_scale = FakeTensor(0)
    kv_scale = FakeTensor(0)
    q_weight = FakeTensor(2)
    unrelated_scale = FakeTensor(0)
    weights = [
        ("model.layers.3.self_attn.q_a_proj.input_scale", q_scale),
        ("model.layers.3.self_attn.kv_a_proj_with_mqa.weight_scale", kv_scale),
        ("model.layers.3.self_attn.q_a_proj.weight", q_weight),
        ("model.layers.3.mlp.experts.0.input_scale", unrelated_scale),
    ]

    actual = list(normalize_fused_qkv_a_scales(weights))

    assert actual == weights
    assert q_scale.reshape_calls == [(1,)]
    assert kv_scale.reshape_calls == [(1,)]
    assert q_weight.reshape_calls == []
    assert unrelated_scale.reshape_calls == []


class FakeQuantConfig:
    def __init__(self, name: str, excluded: list[str]) -> None:
        self.name = name
        self.exclude_modules = excluded

    def get_name(self) -> str:
        return self.name


def test_modelopt_keeps_only_kda_forget_gate_projections_unquantized() -> None:
    config = FakeQuantConfig("modelopt_fp8", ["lm_head"])

    ensure_kda_forget_gate_is_unquantized(config)
    ensure_kda_forget_gate_is_unquantized(config)

    assert config.exclude_modules == [
        "lm_head",
        "model.layers.*.self_attn.f_a_proj",
        "model.layers.*.self_attn.f_b_proj",
    ]


def test_non_modelopt_quantization_is_unchanged() -> None:
    config = FakeQuantConfig("fp8", ["lm_head"])

    ensure_kda_forget_gate_is_unquantized(config)

    assert config.exclude_modules == ["lm_head"]


def test_baked_runtime_skips_legacy_source_patches(monkeypatch) -> None:
    calls: list[str] = []
    patch_module = ModuleType("patch_sglang")
    patch_module.install = lambda: calls.append("source-patches")
    loader_module = ModuleType("red_snow_loader")
    loader_module.install = lambda: calls.append("model-loader")
    monkeypatch.setenv("RED_SNOW_SGLANG_PATCHES_BAKED", "1")

    with patch.dict(
        sys.modules,
        {"patch_sglang": patch_module, "red_snow_loader": loader_module},
    ):
        runpy.run_path(str(HOOK / "sitecustomize.py"))

    assert calls == ["model-loader"]


def test_required_patch_failure_prevents_entrypoint(tmp_path):
    target = tmp_path / "unknown.py"
    target.write_text("unexpected source")
    env = dict(os.environ, PYTHONPATH=str(HOOK), RED_SNOW_SGLANG_PATCHES_BAKED="0",
               RED_SNOW_TRITON_DSA_PATH=str(target))
    run = subprocess.run([sys.executable, "-c", "print('entrypoint executed')"], cwd=tmp_path,
                         env=env, capture_output=True, text=True)
    assert "refusing to patch unexpected SGLang source" in run.stderr
    assert run.returncode != 0 and "entrypoint executed" not in run.stdout
