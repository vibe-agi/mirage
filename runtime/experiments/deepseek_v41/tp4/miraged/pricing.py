"""Official API Reference Pricing & Logical Model Alias Defaults (`miraged.pricing`).

Provides:
- Verified official API rates (USD per 1M tokens: uncached input, cached input, output)
  for Amazon Ergo (Bedrock), Z.ai GLM-5.3, DeepSeek-V4.1-Flash, plus Anthropic Claude
  Sonnet 5.5 & Opus 5.5 reference benchmarks so self-hosted DGX Spark savings are clear.
- Exact per-model cost & savings calculators (handling cached vs uncached input tokens).
- Logical base model alias auto-seeding (`ergo-uncensored`, `ergo`, `deepseek-v4.1`, `glm-5.3`)
  so clients configure a stable base model name while operators switch backend quants in UI.
"""
from __future__ import annotations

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
    "glm53": {
        "label": "Z.ai GLM-5.3 (Official API)",
        "provider": "Z.ai / BigModel",
        "source": "Z.ai official API pricing (2026)",
        "input_usd_per_m": 1.40,
        "cached_input_usd_per_m": 0.26,
        "output_usd_per_m": 4.40,
    },
    "deepseek_v41": {
        "label": "DeepSeek-V4.1-Flash (Official Peak API)",
        "provider": "DeepSeek",
        "source": "DeepSeek official API peak pricing (2026)",
        "input_usd_per_m": 0.30,
        "cached_input_usd_per_m": 0.006,
        "output_usd_per_m": 1.20,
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
                    if val < 0:
                        raise ValueError(f"{fld} must be >= 0")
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
    if "ergo" in joined and "ergo" in pm:
        return "ergo", pm["ergo"]
    if ("glm53" in joined or "glm-5" in joined or "glm5" in joined or "glm" in joined) and "glm53" in pm:
        return "glm53", pm["glm53"]
    if ("deepseek" in joined or "dsv41" in joined or "dsv4" in joined) and "deepseek_v41" in pm:
        return "deepseek_v41", pm["deepseek_v41"]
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
    """Derive sensible logical base-model aliases from installed recipes."""
    seeded: dict[str, dict[str, Any]] = {}
    by_id = {str(r.get("recipe_id") or ""): r for r in recipes}

    def _pick(pred: Any) -> str | None:
        for r in recipes:
            if r.get("status") == "archived":
                continue
            if pred(r):
                return str(r["recipe_id"])
        return None

    # 1. ergo-uncensored -> prefer uncensored Ergo recipe
    unc = "ergo-uncensored-308" if "ergo-uncensored-308" in by_id else _pick(
        lambda r: "ergo" in str(r.get("recipe_id", "")).lower() and "uncensored" in str(r.get("recipe_id", "")).lower()
    )
    if unc:
        seeded["ergo-uncensored"] = {
            "alias": "ergo-uncensored",
            "recipe_id": unc,
            "description": "Ergo 1.1T Uncensored base alias (map to any EXL3 quant in Studio)",
        }

    # 2. ergo -> prefer stock Ergo recipe (or uncensored if stock missing)
    stock = "ergo-exl3-308" if "ergo-exl3-308" in by_id else _pick(
        lambda r: r.get("model_family") == "ergo" and "uncensored" not in str(r.get("recipe_id", "")).lower()
    )
    if stock or unc:
        seeded["ergo"] = {
            "alias": "ergo",
            "recipe_id": stock or unc,
            "description": "Amazon Ergo 1.1T base alias",
        }

    # 3. deepseek-v4.1 -> DeepSeek-V4.1-Flash recipe
    dsv = "dsv41-exl3-35" if "dsv41-exl3-35" in by_id else _pick(
        lambda r: "deepseek" in str(r.get("model_family", "")).lower() or "dsv41" in str(r.get("recipe_id", "")).lower()
    )
    if dsv:
        seeded["deepseek-v4.1"] = {
            "alias": "deepseek-v4.1",
            "recipe_id": dsv,
            "description": "DeepSeek-V4.1-Flash base alias",
        }

    # 4. glm-5.3 -> GLM-5.3 recipe
    glm = _pick(
        lambda r: "glm" in str(r.get("model_family", "")).lower() or "glm53" in str(r.get("recipe_id", "")).lower()
    )
    if glm:
        seeded["glm-5.3"] = {
            "alias": "glm-5.3",
            "recipe_id": glm,
            "description": "Z.ai GLM-5.3 base alias",
        }

    return seeded
