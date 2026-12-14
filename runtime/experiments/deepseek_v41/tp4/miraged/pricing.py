"""Official API Reference Pricing & Logical Model Alias Defaults (`miraged.pricing`).

Provides:
- Verified official API rates (USD per 1M tokens: uncached input, cached input, output)
  for Amazon Ergo (Bedrock), Z.ai GLM-5.3, DeepSeek-V4.1-Flash, plus Anthropic Claude
  Sonnet 5.5 & Opus 5.5 reference benchmarks so self-hosted DGX Spark savings are clear.
- Exact per-model cost & savings calculators (handling cached vs uncached input tokens).
- Logical base model alias auto-seeding (`ergo`, `glm-5.3-flash`, `deepseek-v4.1-flash`)
  so clients configure only the canonical upstream mother-model name while operators
  switch backend derivatives/quantizations in Mirage Studio.
"""
from __future__ import annotations

import math
import re
from typing import Any

DEFAULT_CNY_PER_USD = 7.25

# Official USD per 1,000,000 tokens (2026 published provider rates).
# Keys match recipe_id, model_family, or logical model prefix.
DEFAULT_MODEL_PRICING: dict[str, dict[str, Any]] = {
    "ergo": {
        "label": "Amazon Ergo (Bedrock Official)",
        "provider": "Amazon Bedrock",
        "source": "Amazon Bedrock on-demand pricing (2026)",
        "input_usd_per_m": 1.00,
        "cached_input_usd_per_m": 0.03,
        "output_usd_per_m": 3.00,
    },
    "glm-5.3-flash": {
        "label": "Z.ai GLM-5.3-Flash (Official API)",
        "provider": "Z.ai / BigModel",
        "source": "Z.ai official API pricing (2026)",
        "input_usd_per_m": 0.15,
        "cached_input_usd_per_m": 0.03,
        "output_usd_per_m": 0.50,
    },
    "glm-5.3": {
        "label": "Z.ai GLM-5.3 Flagship (Official API)",
        "provider": "Z.ai / BigModel",
        "source": "Z.ai official API pricing (2026)",
        "input_usd_per_m": 1.40,
        "cached_input_usd_per_m": 0.26,
        "output_usd_per_m": 4.40,
    },
    "deepseek-v4.1-flash": {
        "label": "DeepSeek-V4.1-Flash (Official Peak API)",
        "provider": "DeepSeek",
        "source": "DeepSeek official API peak pricing (2026)",
        "input_usd_per_m": 0.30,
        "cached_input_usd_per_m": 0.006,
        "output_usd_per_m": 1.20,
    },
    "kimi-k3.1-pro": {
        "label": "Moonshot Kimi K3.1 Pro (Official API)",
        "provider": "Moonshot AI",
        "source": "Moonshot official API pricing (2026)",
        "input_usd_per_m": 2.00,
        "cached_input_usd_per_m": 0.20,
        "output_usd_per_m": 10.00,
    },
    "claude-sonnet": {
        "label": "Claude Sonnet 5.5 (Anthropic Official)",
        "provider": "Anthropic",
        "source": "Anthropic official API pricing (2026)",
        "input_usd_per_m": 2.00,
        "cached_input_usd_per_m": 0.10,
        "output_usd_per_m": 10.00,
    },
    "claude-opus": {
        "label": "Claude Opus 5.5 (Anthropic Official)",
        "provider": "Anthropic",
        "source": "Anthropic official API pricing (2026)",
        "input_usd_per_m": 4.00,
        "cached_input_usd_per_m": 0.20,
        "output_usd_per_m": 20.00,
    },
    "generic": {
        "label": "Default Frontier API",
        "provider": "Reference",
        "source": "Default fallback reference rate",
        "input_usd_per_m": 1.00,
        "cached_input_usd_per_m": 0.10,
        "output_usd_per_m": 3.00,
    },
}

ALIAS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def normalize_pricing_map(overrides: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Merge user-saved pricing overrides cleanly onto official defaults."""
    merged: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_MODEL_PRICING.items()}
    if isinstance(overrides, dict):
        for k, raw in overrides.items():
            if not isinstance(raw, dict):
                continue
            key = str(k).strip()
            if not key:
                continue
            base = dict(merged.get(key) or DEFAULT_MODEL_PRICING["generic"])
            for fld in ("input_usd_per_m", "cached_input_usd_per_m", "output_usd_per_m"):
                if fld in raw and raw[fld] is not None:
                    val = float(raw[fld])
                    if not math.isfinite(val) or val < 0:
                        raise ValueError(f"{fld} must be a finite number >= 0")
                    base[fld] = round(val, 6)
            for fld in ("label", "provider", "source"):
                if raw.get(fld):
                    base[fld] = str(raw[fld]).strip()
            merged[key] = base
    return merged


def resolve_price_entry(
    *,
    recipe_id: str = "",
    model: str = "",
    model_family: str = "",
    pricing_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve the best matching `(pricing_key, entry)` for a recipe/model."""
    pm = pricing_map if pricing_map is not None else DEFAULT_MODEL_PRICING
    candidates = [
        str(recipe_id or "").strip(),
        str(model or "").strip(),
        str(model_family or "").strip(),
    ]
    for c in candidates:
        if c and c in pm:
            return c, pm[c]
    lower_map = {k.lower(): k for k in pm}
    for c in candidates:
        cl = c.lower()
        if cl and cl in lower_map:
            rk = lower_map[cl]
            return rk, pm[rk]

    joined = " ".join(c.lower() for c in candidates if c)
    if any(k in joined for k in ("kimi-k3.1-pro", "kimi_k31", "kimi-k31-jangt")):
        for key in ("kimi-k3.1-pro", "kimi_k31"):
            if key in pm:
                return key, pm[key]
    if "ergo" in joined and "ergo" in pm:
        return "ergo", pm["ergo"]
    if (
        "glm53_flash" in joined
        or "5.3-flash" in joined
        or "red-snow-5.3-flash" in joined
        or "glm53-fp8" in joined
        or "glm53-nvfp4" in joined
        or "glm53-lc" in joined
        or ("glm" in joined and "flash" in joined)
    ) and "glm-5.3-flash" in pm:
        return "glm-5.3-flash", pm["glm-5.3-flash"]
    if ("glm53" in joined or "glm-5" in joined or "glm5" in joined or "glm" in joined) and "glm-5.3" in pm:
        return "glm-5.3", pm["glm-5.3"]
    if ("deepseek" in joined or "dsv41" in joined or "dsv4" in joined) and "deepseek-v4.1-flash" in pm:
        return "deepseek-v4.1-flash", pm["deepseek-v4.1-flash"]
    if "opus" in joined and "claude-opus" in pm:
        return "claude-opus", pm["claude-opus"]
    if "sonnet" in joined and "claude-sonnet" in pm:
        return "claude-sonnet", pm["claude-sonnet"]
    return "generic", pm.get("generic") or DEFAULT_MODEL_PRICING["generic"]


def compute_cost_usd(
    prompt_tokens: int,
    cached_tokens: int,
    generated_tokens: int,
    price_entry: dict[str, Any],
    *,
    cny_rate: float = DEFAULT_CNY_PER_USD,
    pricing_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Calculate exact official API equivalent spend (USD & CNY) + Claude benchmark savings."""
    pt = max(0, int(prompt_tokens or 0))
    ct = max(0, min(pt, int(cached_tokens or 0)))
    uncached = max(0, pt - ct)
    gt = max(0, int(generated_tokens or 0))

    in_rate = float(price_entry.get("input_usd_per_m") or 0.0)
    ca_rate = float(price_entry.get("cached_input_usd_per_m") or 0.0)
    out_rate = float(price_entry.get("output_usd_per_m") or 0.0)
    if not math.isfinite(in_rate) or in_rate < 0:
        in_rate = 0.0
    if not math.isfinite(ca_rate) or ca_rate < 0:
        ca_rate = 0.0
    if not math.isfinite(out_rate) or out_rate < 0:
        out_rate = 0.0

    input_usd = (uncached * in_rate) / 1_000_000.0
    cached_usd = (ct * ca_rate) / 1_000_000.0
    output_usd = (gt * out_rate) / 1_000_000.0
    saved_usd = input_usd + cached_usd + output_usd
    cache_saved_usd = (ct * max(0.0, in_rate - ca_rate)) / 1_000_000.0

    pm = pricing_map if pricing_map is not None else DEFAULT_MODEL_PRICING
    sonnet = pm.get("claude-sonnet") or DEFAULT_MODEL_PRICING["claude-sonnet"]
    opus = pm.get("claude-opus") or DEFAULT_MODEL_PRICING["claude-opus"]

    equiv_sonnet = (
        uncached * float(sonnet["input_usd_per_m"])
        + ct * float(sonnet["cached_input_usd_per_m"])
        + gt * float(sonnet["output_usd_per_m"])
    ) / 1_000_000.0
    equiv_opus = (
        uncached * float(opus["input_usd_per_m"])
        + ct * float(opus["cached_input_usd_per_m"])
        + gt * float(opus["output_usd_per_m"])
    ) / 1_000_000.0

    rate = float(cny_rate or DEFAULT_CNY_PER_USD)
    if not math.isfinite(rate) or rate <= 0:
        rate = DEFAULT_CNY_PER_USD
    return {
        "input_usd": round(input_usd, 6),
        "cached_usd": round(cached_usd, 6),
        "output_usd": round(output_usd, 6),
        "saved_usd": round(saved_usd, 6),
        "saved_cny": round(saved_usd * rate, 4),
        "cache_saved_usd": round(cache_saved_usd, 6),
        "equiv_claude_sonnet_usd": round(equiv_sonnet, 6),
        "equiv_claude_opus_usd": round(equiv_opus, 6),
    }


def seed_default_aliases(recipes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Derive canonical official base-model aliases from installed recipes.

    Clients only ever configure the canonical upstream/official base name
    (`ergo`, `glm-5.3-flash`, `deepseek-v4.1-flash`); the exact backend
    variant / quantization / derivative is routed in Mirage Studio.
    """
    seeded: dict[str, dict[str, Any]] = {}
    by_id = {str(r.get("recipe_id") or ""): r for r in recipes}

    def _available(rid: str) -> bool:
        r = by_id.get(rid)
        return r is not None and r.get("status") != "archived"

    def _pick(pred: Any) -> str | None:
        for r in recipes:
            if r.get("status") == "archived":
                continue
            if pred(r):
                return str(r["recipe_id"])
        return None

    # 1. ergo -> prefer uncensored Ergo 3.08bpw if present, else any Ergo recipe
    ergo_target = (
        "ergo-uncensored-308"
        if _available("ergo-uncensored-308")
        else (
            "ergo-exl3-308"
            if _available("ergo-exl3-308")
            else _pick(lambda r: str(r.get("model_family", "")).lower() == "ergo" or "ergo" in str(r.get("recipe_id", "")).lower())
        )
    )
    if ergo_target:
        seeded["ergo"] = {
            "alias": "ergo",
            "recipe_id": ergo_target,
            "description": "Amazon Ergo (official base name — route to Uncensored/Stock/EXL3 variant in Studio)",
        }

    # 2. glm-5.3-flash -> prefer active glm53-fp8 or any glm53_flash recipe
    glm_target = (
        "glm53-fp8"
        if _available("glm53-fp8")
        else _pick(
            lambda r: "glm" in str(r.get("model_family", "")).lower()
            or "glm53" in str(r.get("recipe_id", "")).lower()
            or "red-snow-5.3" in str(r.get("served_model", "")).lower()
        )
    )
    if glm_target:
        seeded["glm-5.3-flash"] = {
            "alias": "glm-5.3-flash",
            "recipe_id": glm_target,
            "description": "Z.ai GLM-5.3-Flash (official base name — route to FP8/NVFP4/Red-Snow variant in Studio)",
        }

    # 3. deepseek-v4.1-flash -> prefer dsv41-1214-uncensored first, then fallback to other dsv41 recipes
    dsv_target = next(
        (
            rid
            for rid in ("dsv41-1214-uncensored", "deepseek-v41-1017", "dsv41-mxfp4-uncensored", "dsv41-exl3-35")
            if _available(rid)
        ),
        None,
    ) or _pick(lambda r: "deepseek" in str(r.get("model_family", "")).lower() or "dsv41" in str(r.get("recipe_id", "")).lower())
    if dsv_target:
        seeded["deepseek-v4.1-flash"] = {
            "alias": "deepseek-v4.1-flash",
            "recipe_id": dsv_target,
            "description": "DeepSeek-V4.1-Flash (official base name — route to 1214 Uncensored/MXFP4/FP8 variant in Studio)",
        }

    # 4. kimi-k3.1-pro -> prefer unified 1M V2 TP4+EP4+DCP4, then legacy TP4 / Tensor / FP32
    kimi_target = next(
        (
            rid
            for rid in ("kimi-k31-v2", "kimi-k31-jangt-tp4", "kimi-k31-jangt-tensor", "kimi-k31-jangt")
            if _available(rid)
        ),
        None,
    ) or _pick(lambda r: str(r.get("model_family", "")).lower() == "kimi_k31" or "kimi-k31" in str(r.get("recipe_id", "")).lower())
    if kimi_target:
        seeded["kimi-k3.1-pro"] = {
            "alias": "kimi-k3.1-pro",
            "recipe_id": kimi_target,
            "description": "Moonshot Kimi K3.1 Pro (official base name — route to V2 1M/TP4/PP4 variant in Studio)",
        }

    return seeded
