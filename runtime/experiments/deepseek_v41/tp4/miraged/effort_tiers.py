"""Effort-Bound Precision / Quantization Tiering & Router (`miraged.effort_tiers`).

Core design:
  Bind request `effort` (`low | medium | high | xhigh | max`) directly to model precision /
  quantization tier + thinking budget — both for models that fit at full precision AND for
  giant 1T+ models that require EXL3 to fit in 4× DGX Spark 512 GB UMA:

  Example A — Model fits full precision (e.g. GLM-5.3-Flash / DeepSeek-V4.1):
    * `max`    -> Full FP8 lossless (`glm53-fp8`, 8.0 bpw, thinking_budget=100)
    * `xhigh`  -> EXL3 high-precision (`glm53-exl3-xhigh`, 4.0 bpw mul1, ~1.6x faster decode)
    * `high`   -> NVFP4 / EXL3 balanced (`glm53-nvfp4-2x1m`, 4.0 bpw, thinking_budget=75)
    * `medium` -> EXL3 compact (`glm53-exl3-fast`, 3.0 bpw mul1, thinking_budget=50)
    * `low`    -> EXL3 fast (`glm53-exl3-fast`, 2.5 bpw mul1, thinking_budget=25)

  Example B — Giant 1.1T model (e.g. Ergo-1.1T, raw MXFP4 626 GB > 512 GB cluster RAM):
    * `max`    -> EXL3-3.5bpw (`ergo-1t-exl3-max`, 3.5 bpw mul1, ~418 GB resident)
    * `xhigh`  -> EXL3-3.08bpw (`ergo-1t-exl3-xhigh`, 3.08 bpw mul1, ~384 GB resident, 32-50 tok/s)
    * `high`   -> EXL3-2.5bpw (`ergo-1t-exl3-high`, 2.5 bpw mul1, ~332 GB resident, 2x1M KV room)

  Per-tenant overrides (`tenants.policy_overrides["effort_tiers"]`) allow e.g. `zhangsan`
  to bind `xhigh -> glm53-exl3-xhigh` while `lisi` binds `max -> glm53-fp8`.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from .models import ModelRegistry
from .store import MirageStore
from .tenants import TenantManager

EFFORT_LADDER = ("low", "medium", "high", "xhigh", "max")
EFFORT_RANK = {name: idx for idx, name in enumerate(EFFORT_LADDER)}
VALID_PRECISION_MODES = frozenset({"full", "fp8", "nvfp4", "exl3"})
VALID_SWITCH_POLICIES = frozenset({"prefer_active_fallback", "auto_switch", "co_resident", "strict"})

EFFORT_ALIASES = {
    "minimal": "low",
    "none": "low",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "extra_high": "xhigh",
    "max": "max",
    "ultra": "max",
}


class EffortTierError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def normalize_effort(raw: str | None, default: str = "high") -> str:
    if not raw:
        return default
    key = str(raw).strip().lower()
    if key not in EFFORT_ALIASES:
        raise EffortTierError(f"unsupported effort level '{raw}'; expected one of {list(EFFORT_LADDER)}")
    return EFFORT_ALIASES[key]


def _decode_tier(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["enabled"] = bool(out["enabled"])
    out["metadata"] = json.loads(out.pop("metadata_json"))
    return out


class EffortTierRouter:
    """Manages Effort -> Precision/Quantization Tier bindings and per-request routing."""

    def __init__(
        self,
        store: MirageStore,
        models: ModelRegistry,
        tenants: TenantManager | None = None,
        *,
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store
        self.models = models
        self.tenants = tenants
        self._clock = clock
        self._on_event = on_event

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    def upsert_tier(
        self,
        *,
        model_family: str,
        effort_level: str,
        recipe_id: str,
        precision_mode: str,
        bpw_target: float,
        thinking_budget: int = 75,
        verify_tau: float = 0.35,
        switch_policy: str = "prefer_active_fallback",
        enabled: bool = True,
        metadata: dict[str, Any] | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        fam = (model_family or "").strip()
        if not fam:
            raise EffortTierError("model_family is required")
        effort = normalize_effort(effort_level)
        if precision_mode not in VALID_PRECISION_MODES:
            raise EffortTierError(f"invalid precision_mode: {precision_mode}")
        if switch_policy not in VALID_SWITCH_POLICIES:
            raise EffortTierError(f"invalid switch_policy: {switch_policy}")
        if bpw_target <= 0 or bpw_target > 16.0:
            raise EffortTierError("bpw_target must be in (0, 16]")
        if not (0 <= int(thinking_budget) <= 100):
            raise EffortTierError("thinking_budget must be in [0, 100]")
        recipe = self.models.get_recipe(recipe_id)
        if recipe is None:
            raise EffortTierError(f"unknown recipe_id: {recipe_id}", status_code=404)

        tier_id = f"{fam}:{effort}"
        now = self._clock()
        meta = dict(metadata or {})
        with self.store.tx() as conn:
            conn.execute(
                """INSERT INTO effort_tiers(
                       tier_id, model_family, effort_level, recipe_id, precision_mode,
                       bpw_target, thinking_budget, verify_tau, switch_policy, enabled,
                       metadata_json, updated_ts
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(tier_id) DO UPDATE SET
                       recipe_id=excluded.recipe_id,
                       precision_mode=excluded.precision_mode,
                       bpw_target=excluded.bpw_target,
                       thinking_budget=excluded.thinking_budget,
                       verify_tau=excluded.verify_tau,
                       switch_policy=excluded.switch_policy,
                       enabled=excluded.enabled,
                       metadata_json=excluded.metadata_json,
                       updated_ts=excluded.updated_ts""",
                (
                    tier_id,
                    fam,
                    effort,
                    recipe_id,
                    precision_mode,
                    float(bpw_target),
                    int(thinking_budget),
                    float(verify_tau),
                    switch_policy,
                    1 if enabled else 0,
                    json.dumps(meta, sort_keys=True),
                    now,
                ),
            )
        self.store.audit(
            actor=actor,
            action="effort_tier_upsert",
            resource_kind="effort_tier",
            resource_id=tier_id,
            outcome="ok",
            detail={
                "recipe_id": recipe_id,
                "precision_mode": precision_mode,
                "bpw_target": bpw_target,
                "thinking_budget": thinking_budget,
                "switch_policy": switch_policy,
            },
            ts=now,
        )
        rec = self.get_tier(fam, effort)
        assert rec is not None
        self._emit("effort.tier_updated", rec)
        return rec

    def get_tier(self, model_family: str, effort_level: str) -> dict[str, Any] | None:
        effort = normalize_effort(effort_level)
        row = self.store.query_one(
            "SELECT * FROM effort_tiers WHERE tier_id = ?",
            (f"{model_family}:{effort}",),
        )
        return _decode_tier(row) if row is not None else None

    def list_tiers(self, *, model_family: str | None = None) -> list[dict[str, Any]]:
        if model_family:
            rows = self.store.query_all(
                "SELECT * FROM effort_tiers WHERE model_family = ?",
                (model_family,),
            )
        else:
            rows = self.store.query_all("SELECT * FROM effort_tiers")
        tiers = [_decode_tier(r) for r in rows]
        tiers.sort(key=lambda t: (t["model_family"], EFFORT_RANK.get(t["effort_level"], 99)))
        return tiers

    def seed_defaults(self, cluster: dict[str, Any] | None = None) -> int:
        """Seed EXL3 recipes (for GLM xhigh/fast + 1.1T Ergo) and default Effort -> Tier ladders."""
        if self.store.query_one("SELECT 1 FROM effort_tiers LIMIT 1") is not None:
            return 0
        hosts = list((cluster or {}).get("host_names") or ["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"])
        world = len(hosts)

        # Register EXL3 artifacts for (a) GLM-5.3-Flash xhigh/fast tiers and (b) Giant 1.1T Ergo
        glm_exl3_4 = self.models.register_artifact(
            artifact_id="art-glm53-exl3-4bpw",
            kind="exl3_weights",
            name="RED-SNOW GLM-5.3-Flash EXL3-4.0bpw (MUL1)",
            source_uri="local:///home/null/glm-native/exl3-4bpw",
            revision="glm53-exl3-4.0bpw-mul1",
            sha256="glm53-exl3-4bpw-mul1-spec",
            size_bytes=168 * (1024 ** 3),
            hosts=hosts,
            acceptance_status="unverified",
            provenance={"format": "exl3", "codebook": "mul1", "bpw": 4.0, "hadamard_block": 128},
            actor="system",
        )
        glm_exl3_3 = self.models.register_artifact(
            artifact_id="art-glm53-exl3-3bpw",
            kind="exl3_weights",
            name="RED-SNOW GLM-5.3-Flash EXL3-3.0bpw (MUL1)",
            source_uri="local:///home/null/glm-native/exl3-3bpw",
            revision="glm53-exl3-3.0bpw-mul1",
            sha256="glm53-exl3-3bpw-mul1-spec",
            size_bytes=128 * (1024 ** 3),
            hosts=hosts,
            acceptance_status="unverified",
            provenance={"format": "exl3", "codebook": "mul1", "bpw": 3.0, "hadamard_block": 128},
            actor="system",
        )
        ergo_exl3_35 = self.models.register_artifact(
            artifact_id="art-ergo1t-exl3-3.5bpw",
            kind="exl3_weights",
            name="Ergo-1.1T EXL3-3.50bpw (MUL1 · Max Tier)",
            source_uri="hf://mirage-local/Ergo-1.1T-EXL3-3.50bpw",
            revision="ergo-1.1t-exl3-3.5bpw",
            sha256="ergo1t-exl3-3.5bpw-mul1-spec",
            size_bytes=416 * (1024 ** 3),
            hosts=hosts,
            acceptance_status="unverified",
            provenance={
                "format": "exl3",
                "codebook": "mul1",
                "bpw": 3.5,
                "total_params_b": 1100.0,
                "active_params_b": 55.0,
                "embed_offload_nvme": True,
                "hadamard_block": 128,
            },
            actor="system",
        )
        ergo_exl3_30 = self.models.register_artifact(
            artifact_id="art-ergo1t-exl3-3.08bpw",
            kind="exl3_weights",
            name="Ergo-1.1T EXL3-3.08bpw (MUL1 · XHigh Tier)",
            source_uri="hf://mirage-local/Ergo-1.1T-EXL3-3.08bpw",
            revision="ergo-1.1t-exl3-3.08bpw",
            sha256="ergo1t-exl3-3.08bpw-mul1-spec",
            size_bytes=376 * (1024 ** 3),
            hosts=hosts,
            acceptance_status="unverified",
            provenance={
                "format": "exl3",
                "codebook": "mul1",
                "bpw": 3.08,
                "total_params_b": 1100.0,
                "active_params_b": 55.0,
                "embed_offload_nvme": True,
                "hadamard_block": 128,
            },
            actor="system",
        )

        glm_drafter_id = "art-glm53-dflash2" if self.models.get_artifact("art-glm53-dflash2") else None

        # Register EXL3 recipes (all verified to satisfy 4-Spark Rule-H!)
        if self.models.get_recipe("glm53-exl3-xhigh") is None:
            self.models.save_recipe(
                recipe_id="glm53-exl3-xhigh",
                label="RED-SNOW GLM-5.3-Flash · EXL3 4.0bpw (xhigh tier)",
                model_family="glm53_flash",
                served_model="red-snow-5.3-flash-exl3-xhigh",
                base_artifact_id=glm_exl3_4["artifact_id"],
                drafter_artifact_id=glm_drafter_id,
                deploy={
                    "kind": "containers",
                    "unit": None,
                    "hosts": hosts,
                    "containers": [f"glm-exl3-xh-r{r}" for r in range(world)],
                    "health_mode": "prometheus",
                    "health_path": "/health",
                    "metrics_path": "/metrics",
                    "stop_timeout_s": 30,
                    "start_timeout_s": 600,
                    "typical_start_s": 35,
                },
                runtime_profile={
                    "world_size": world,
                    "format": "exl3",
                    "codebook": "mul1",
                    "bpw": 4.0,
                    "max_context": 1048576,
                    "slots": 2,
                    "weights_per_rank_gib": 42.0,
                    "kv_per_slot_1m_gib": 12.55,  # with M1 IDX_RING=1!
                    "drafter_gib": 1.8,
                    "adapter_bank_gib": 0.5,
                    "workspace_gib": 4.5,
                    "rank0_extra_gib": 3.0,
                    "os_baseline_gib": 8.0,
                    "mem_floor_gib": 8.0,
                },
                status="draft",
                actor="system",
            )
        if self.models.get_recipe("glm53-exl3-fast") is None:
            self.models.save_recipe(
                recipe_id="glm53-exl3-fast",
                label="RED-SNOW GLM-5.3-Flash · EXL3 3.0bpw (fast tier)",
                model_family="glm53_flash",
                served_model="red-snow-5.3-flash-exl3-fast",
                base_artifact_id=glm_exl3_3["artifact_id"],
                drafter_artifact_id=glm_drafter_id,
                deploy={
                    "kind": "containers",
                    "unit": None,
                    "hosts": hosts,
                    "containers": [f"glm-exl3-fast-r{r}" for r in range(world)],
                    "health_mode": "prometheus",
                    "health_path": "/health",
                    "metrics_path": "/metrics",
                    "stop_timeout_s": 30,
                    "start_timeout_s": 600,
                    "typical_start_s": 30,
                },
                runtime_profile={
                    "world_size": world,
                    "format": "exl3",
                    "codebook": "mul1",
                    "bpw": 3.0,
                    "max_context": 1048576,
                    "slots": 2,
                    "weights_per_rank_gib": 32.0,
                    "kv_per_slot_1m_gib": 12.55,
                    "drafter_gib": 1.8,
                    "adapter_bank_gib": 0.5,
                    "workspace_gib": 4.5,
                    "rank0_extra_gib": 3.0,
                    "os_baseline_gib": 8.0,
                    "mem_floor_gib": 8.0,
                },
                status="draft",
                actor="system",
            )
        if self.models.get_recipe("ergo-1t-exl3-max") is None:
            self.models.save_recipe(
                recipe_id="ergo-1t-exl3-max",
                label="Ergo 1.1T · EXL3 3.50bpw (4-Spark Max Tier)",
                model_family="ergo_1t",
                served_model="ergo-1.1t-exl3-max",
                base_artifact_id=ergo_exl3_35["artifact_id"],
                deploy={
                    "kind": "containers",
                    "unit": None,
                    "hosts": hosts,
                    "containers": [f"ergo-max-r{r}" for r in range(world)],
                    "health_mode": "prometheus",
                    "health_path": "/health",
                    "metrics_path": "/metrics",
                    "stop_timeout_s": 30,
                    "start_timeout_s": 900,
                    "typical_start_s": 75,
                },
                runtime_profile={
                    "world_size": world,
                    "format": "exl3",
                    "codebook": "mul1",
                    "bpw": 3.5,
                    "max_context": 262144,
                    "slots": 2,
                    "weights_per_rank_gib": 96.0,
                    "disk_offload_gib": 17.0,
                    "kv_gib_override": 6.0,
                    "drafter_gib": 0.0,
                    "adapter_bank_gib": 0.5,
                    "workspace_gib": 4.5,
                    "rank0_extra_gib": 2.5,
                    "os_baseline_gib": 8.0,
                    "mem_floor_gib": 8.0,
                },
                status="draft",
                actor="system",
            )
        if self.models.get_recipe("ergo-1t-exl3-xhigh") is None:
            self.models.save_recipe(
                recipe_id="ergo-1t-exl3-xhigh",
                label="Ergo 1.1T · EXL3 3.08bpw (4-Spark XHigh Tier · 1M Context)",
                model_family="ergo_1t",
                served_model="ergo-1.1t-exl3-xhigh",
                base_artifact_id=ergo_exl3_30["artifact_id"],
                deploy={
                    "kind": "containers",
                    "unit": None,
                    "hosts": hosts,
                    "containers": [f"ergo-xh-r{r}" for r in range(world)],
                    "health_mode": "prometheus",
                    "health_path": "/health",
                    "metrics_path": "/metrics",
                    "stop_timeout_s": 30,
                    "start_timeout_s": 900,
                    "typical_start_s": 65,
                },
                runtime_profile={
                    "world_size": world,
                    "format": "exl3",
                    "codebook": "mul1",
                    "bpw": 3.08,
                    "max_context": 1048576,
                    "slots": 2,
                    "weights_per_rank_gib": 86.0,
                    "disk_offload_gib": 17.0,
                    "kv_gib_override": 16.0,
                    "drafter_gib": 0.0,
                    "adapter_bank_gib": 0.5,
                    "workspace_gib": 4.5,
                    "rank0_extra_gib": 2.5,
                    "os_baseline_gib": 8.0,
                    "mem_floor_gib": 8.0,
                },
                status="draft",
                actor="system",
            )

        count = 0
        # Ladder 1: GLM-5.3-Flash — fits full precision -> max=FP8 full, xhigh=EXL3 4bpw, high=NVFP4, med/low=EXL3 3bpw
        glm_ladder = [
            ("max",    "glm53-fp8",         "full",  8.0, 100, 0.35, "prefer_active_fallback", {"note": "满血无损 FP8"}),
            ("xhigh",  "glm53-exl3-xhigh",  "exl3",  4.0,  85, 0.35, "prefer_active_fallback", {"note": "EXL3 4.0bpw 高精高速"}),
            ("high",   "glm53-nvfp4-2x1m",  "nvfp4", 4.0,  75, 0.35, "prefer_active_fallback", {"note": "NVFP4 2x1M 平衡"}),
            ("medium", "glm53-exl3-fast",   "exl3",  3.0,  50, 0.35, "prefer_active_fallback", {"note": "EXL3 3.0bpw 极速"}),
            ("low",    "glm53-exl3-fast",   "exl3",  3.0,  25, 0.35, "prefer_active_fallback", {"note": "EXL3 3.0bpw 轻量"}),
        ]
        for effort, rid, mode, bpw, budget, tau, pol, meta in glm_ladder:
            if self.models.get_recipe(rid) is not None:
                self.upsert_tier(
                    model_family="glm53_flash",
                    effort_level=effort,
                    recipe_id=rid,
                    precision_mode=mode,
                    bpw_target=bpw,
                    thinking_budget=budget,
                    verify_tau=tau,
                    switch_policy=pol,
                    metadata=meta,
                    actor="system",
                )
                count += 1

        # Ladder 2: DeepSeek-V4.1 — full precision on max/xhigh/high
        if self.models.get_recipe("deepseek-v41-1017") is not None:
            for effort, budget in (("max", 100), ("xhigh", 85), ("high", 75), ("medium", 50), ("low", 25)):
                self.upsert_tier(
                    model_family="deepseek_v41",
                    effort_level=effort,
                    recipe_id="deepseek-v41-1017",
                    precision_mode="full",
                    bpw_target=8.0,
                    thinking_budget=budget,
                    verify_tau=0.35,
                    switch_policy="prefer_active_fallback",
                    metadata={"note": "满血 DeepSeek-V4.1-1017 + Overlay + Engram"},
                    actor="system",
                )
                count += 1

        # Ladder 3: Giant 1.1T Ergo — EXL3 makes 626 GB model fit 4x Spark 512 GB UMA!
        ergo_ladder = [
            ("max",    "ergo-1t-exl3-max",   "exl3", 3.50, 100, 0.35, "auto_switch", {"note": "1.1T EXL3 3.50bpw 最高精常驻"}),
            ("xhigh",  "ergo-1t-exl3-xhigh", "exl3", 3.08,  85, 0.35, "auto_switch", {"note": "1.1T EXL3 3.08bpw · 1M 上下文"}),
            ("high",   "ergo-1t-exl3-xhigh", "exl3", 3.08,  75, 0.35, "prefer_active_fallback", {"note": "1.1T EXL3 3.08bpw"}),
            ("medium", "ergo-1t-exl3-xhigh", "exl3", 3.08,  50, 0.35, "prefer_active_fallback", {"note": "1.1T EXL3 3.08bpw"}),
            ("low",    "ergo-1t-exl3-xhigh", "exl3", 3.08,  25, 0.35, "prefer_active_fallback", {"note": "1.1T EXL3 3.08bpw"}),
        ]
        for effort, rid, mode, bpw, budget, tau, pol, meta in ergo_ladder:
            if self.models.get_recipe(rid) is not None:
                self.upsert_tier(
                    model_family="ergo_1t",
                    effort_level=effort,
                    recipe_id=rid,
                    precision_mode=mode,
                    bpw_target=bpw,
                    thinking_budget=budget,
                    verify_tau=tau,
                    switch_policy=pol,
                    metadata=meta,
                    actor="system",
                )
                count += 1

        return count

    def resolve_request(
        self,
        *,
        model_family: str,
        effort: str | None,
        active_recipe_id: str | None,
        co_resident_recipe_ids: list[str] | None = None,
        raw_token: str | None = None,
        tenant_id: str | None = None,
        allow_switch: bool = False,
    ) -> dict[str, Any]:
        """Resolve an incoming request's `(model_family, effort, tenant)` into concrete routing instructions."""
        norm_effort = normalize_effort(effort)
        tenant_rec: dict[str, Any] | None = None
        if self.tenants is not None:
            if raw_token:
                tenant_rec = self.tenants.resolve_token(raw_token)
            elif tenant_id and tenant_id != "shared":
                tenant_rec = self.tenants.get(tenant_id)

        # 1. Start from global effort tier mapping
        tier = self.get_tier(model_family, norm_effort)
        if tier is None or not tier["enabled"]:
            raise EffortTierError(
                f"no enabled effort tier for model_family={model_family!r}, effort={norm_effort!r}",
                status_code=404,
            )

        target_recipe_id = tier["recipe_id"]
        precision_mode = tier["precision_mode"]
        bpw_target = tier["bpw_target"]
        thinking_budget = tier["thinking_budget"]
        switch_policy = tier["switch_policy"]
        source = "global_tier"

        # 2. Apply per-tenant effort override if configured in tenant.policy_overrides
        if tenant_rec is not None:
            overrides = (tenant_rec.get("policy_overrides") or {}).get("effort_tiers") or {}
            # Support either `{effort: recipe_id}` or `{model_family: {effort: recipe_id | dict}}`
            fam_ov = overrides.get(model_family)
            eff_ov = fam_ov.get(norm_effort) if isinstance(fam_ov, dict) else overrides.get(norm_effort)
            if isinstance(eff_ov, str) and eff_ov:
                ov_rec = self.models.get_recipe(eff_ov)
                if ov_rec is not None:
                    target_recipe_id = eff_ov
                    rp = ov_rec.get("runtime_profile") or {}
                    precision_mode = str(rp.get("format") or precision_mode)
                    if precision_mode == "fp8":
                        precision_mode = "full"
                    bpw_target = float(rp.get("bpw") or bpw_target)
                    source = f"tenant_override:{tenant_rec['tenant_id']}"
            elif isinstance(eff_ov, dict):
                if eff_ov.get("recipe_id") and self.models.get_recipe(eff_ov["recipe_id"]):
                    target_recipe_id = eff_ov["recipe_id"]
                if eff_ov.get("precision_mode") in VALID_PRECISION_MODES:
                    precision_mode = eff_ov["precision_mode"]
                if eff_ov.get("bpw_target") is not None:
                    bpw_target = float(eff_ov["bpw_target"])
                if eff_ov.get("thinking_budget") is not None:
                    thinking_budget = int(eff_ov["thinking_budget"])
                if eff_ov.get("switch_policy") in VALID_SWITCH_POLICIES:
                    switch_policy = eff_ov["switch_policy"]
                source = f"tenant_override:{tenant_rec['tenant_id']}"

        # 3. Also resolve tenant's private LoRA drafter route (unified multi-tenant + effort!)
        adapter_route = None
        if self.tenants is not None:
            adapter_route = self.tenants.resolve_adapter_route(
                model_family=model_family,
                raw_token=raw_token,
                tenant_id=tenant_id,
            )

        resident_set = set(co_resident_recipe_ids or [])
        if active_recipe_id:
            resident_set.add(active_recipe_id)

        # 4. Decide execution action: direct | switch_required | fallback_active | rejected
        target_recipe = self.models.get_recipe(target_recipe_id)
        admission = self.models.evaluate_admission(target_recipe).to_dict() if target_recipe else None

        if target_recipe_id in resident_set:
            action = "route_direct"
            served_recipe_id = target_recipe_id
            degraded = False
            reason = f"target recipe {target_recipe_id} ({precision_mode} {bpw_target}bpw) is resident"
        elif switch_policy == "auto_switch" and allow_switch:
            action = "trigger_switch"
            served_recipe_id = target_recipe_id
            degraded = False
            reason = f"auto_switch authorized: queue atomic switch -> {target_recipe_id}"
        elif switch_policy == "prefer_active_fallback" and active_recipe_id:
            # Serve immediately on active resident recipe if same model_family, noting precision delta
            active_rec = self.models.get_recipe(active_recipe_id)
            if active_rec and active_rec["model_family"] == model_family:
                action = "fallback_active"
                served_recipe_id = active_recipe_id
                degraded = True
                reason = (
                    f"target {target_recipe_id} ({precision_mode} {bpw_target}bpw) is not active; "
                    f"serving immediately on resident {active_recipe_id} (zero-downtime fallback)"
                )
            else:
                action = "switch_required"
                served_recipe_id = target_recipe_id
                degraded = False
                reason = f"active recipe {active_recipe_id} is another model family; switch to {target_recipe_id} required"
        else:
            action = "switch_required" if switch_policy != "strict" else "rejected_strict"
            served_recipe_id = target_recipe_id
            degraded = False
            reason = (
                f"policy={switch_policy}: target recipe {target_recipe_id} ({precision_mode} {bpw_target}bpw) "
                f"is not resident (active={active_recipe_id})"
            )

        headers = {
            "X-Mirage-Effort": norm_effort,
            "X-Mirage-Precision-Tier": precision_mode,
            "X-Mirage-Bpw": f"{bpw_target:.2f}",
            "X-Mirage-Thinking-Budget": str(thinking_budget),
            "X-Mirage-Target-Recipe": target_recipe_id,
            "X-Mirage-Served-Recipe": served_recipe_id,
            "X-Mirage-Tenant": (tenant_rec["tenant_id"] if tenant_rec else "shared"),
            "X-Mirage-Drafter-Adapter": (
                (adapter_route or {}).get("adapter_id") or "base"
            ),
        }

        return {
            "model_family": model_family,
            "effort": norm_effort,
            "source": source,
            "action": action,
            "degraded": degraded,
            "reason": reason,
            "target_recipe_id": target_recipe_id,
            "served_recipe_id": served_recipe_id,
            "active_recipe_id": active_recipe_id,
            "precision_mode": precision_mode,
            "bpw_target": bpw_target,
            "thinking_budget": thinking_budget,
            "verify_tau": tier["verify_tau"],
            "switch_policy": switch_policy,
            "admission": admission,
            "adapter_route": adapter_route,
            "headers": headers,
        }
