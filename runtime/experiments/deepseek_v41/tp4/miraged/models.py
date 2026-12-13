"""Content-addressed Artifact Registry, Composable Serving Recipes, and Rule-H Admission.

Single source of truth for everything loadable on the 4× DGX Spark cluster:
- Immutable artifacts (`base_weights`, `overlay`, `drafter`, `rank_package`, `engine_release`, `front_release`)
- Incremental SHA256 acceptance reuse (`AGENTS.md`): unchanged bytes keep verified status across runtime edits
- Self-contained composable Recipes (`base + overlay + drafter + engine + front + deploy + runtime_profile`)
- Static 4-Spark Rule-H memory admission evaluated BEFORE stopping or starting any containers
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from typing import Any, Callable

from .store import MirageStore, new_id

VALID_ARTIFACT_KINDS = frozenset({
    "base_weights",
    "exl3_weights",
    "overlay",
    "drafter",
    "drafter_adapter",
    "rank_package",
    "engine_release",
    "front_release",
})
VALID_ACCEPTANCE = frozenset({"unverified", "verified", "invalidated"})
VALID_RECIPE_STATUS = frozenset({"draft", "staging", "active", "archived"})
DEFAULT_HOST_RAM_GIB = 128.0


class ModelRegistryError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclasses.dataclass(frozen=True)
class AdmissionResult:
    admitted: bool
    reason: str
    per_rank_gib: list[dict[str, float]]
    min_headroom_gib: float
    floor_gib: float
    total_cluster_gib: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _decode_artifact(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["hosts"] = json.loads(out.pop("hosts_json"))
    out["provenance"] = json.loads(out.pop("provenance_json"))
    return out


def _decode_recipe(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["deploy"] = json.loads(out.pop("deploy_json"))
    out["runtime_profile"] = json.loads(out.pop("runtime_profile_json"))
    return out


class ModelRegistry:
    """Manages immutable artifacts, composable serving Recipes, and Rule-H admission."""

    def __init__(
        self,
        store: MirageStore,
        *,
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store
        self._clock = clock
        self._on_event = on_event

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                pass

    # --- Artifacts & Incremental Acceptance ---

    def register_artifact(
        self,
        *,
        kind: str,
        name: str,
        source_uri: str,
        revision: str,
        sha256: str,
        size_bytes: int,
        owner_tenant_id: str | None = None,
        hosts: list[str] | None = None,
        acceptance_status: str = "unverified",
        provenance: dict[str, Any] | None = None,
        artifact_id: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        if kind not in VALID_ARTIFACT_KINDS:
            raise ModelRegistryError(f"invalid artifact kind: {kind}")
        if acceptance_status not in VALID_ACCEPTANCE:
            raise ModelRegistryError(f"invalid acceptance_status: {acceptance_status}")
        if not name or not source_uri or not sha256:
            raise ModelRegistryError("name, source_uri, and sha256 are required")
        if size_bytes < 0:
            raise ModelRegistryError("size_bytes must be >= 0")

        now = self._clock()
        host_list = sorted(set(hosts or []))
        prov = dict(provenance or {})

        # Reuse valid acceptance when same (kind, sha256) was already verified
        existing_verified = self.store.query_one(
            "SELECT * FROM artifacts WHERE kind = ? AND sha256 = ? AND acceptance_status = 'verified' "
            "ORDER BY verified_at DESC LIMIT 1",
            (kind, sha256),
        )
        aid = artifact_id or new_id("art")
        existing_id = self.get_artifact(aid) if artifact_id else None

        reused_from: str | None = None
        verified_at: float | None = now if acceptance_status == "verified" else None
        if acceptance_status == "unverified" and existing_verified is not None:
            acceptance_status = "verified"
            verified_at = existing_verified["verified_at"]
            reused_from = existing_verified["artifact_id"]
            prov["reused_acceptance_from"] = reused_from
            if not host_list:
                host_list = json.loads(existing_verified["hosts_json"])

        if existing_id is not None and existing_id["sha256"] != sha256 and acceptance_status != "verified":
            acceptance_status = "invalidated"
            verified_at = None
            prov["invalidated_prior_sha256"] = existing_id["sha256"]

        with self.store.tx() as conn:
            if existing_id is None:
                conn.execute(
                    """INSERT INTO artifacts(
                           artifact_id, kind, name, source_uri, revision, sha256, size_bytes,
                           owner_tenant_id, hosts_json, acceptance_status, verified_at, provenance_json, created_ts, updated_ts
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        aid, kind, name, source_uri, revision, sha256, int(size_bytes),
                        owner_tenant_id, json.dumps(host_list), acceptance_status, verified_at,
                        json.dumps(prov, sort_keys=True), now, now,
                    ),
                )
            else:
                conn.execute(
                    """UPDATE artifacts SET
                           kind=?, name=?, source_uri=?, revision=?, sha256=?, size_bytes=?,
                           owner_tenant_id=?, hosts_json=?, acceptance_status=?, verified_at=?, provenance_json=?, updated_ts=?
                       WHERE artifact_id=?""",
                    (
                        kind, name, source_uri, revision, sha256, int(size_bytes),
                        owner_tenant_id, json.dumps(host_list), acceptance_status, verified_at,
                        json.dumps(prov, sort_keys=True), now, aid,
                    ),
                )
        art = self.get_artifact(aid)
        assert art is not None
        self.store.audit(
            actor=actor,
            action="artifact_register",
            resource_kind="artifact",
            resource_id=aid,
            outcome=acceptance_status,
            detail={"kind": kind, "sha256": sha256[:16], "reused_from": reused_from},
            ts=now,
        )
        self._emit("artifact.updated", {"artifact": art})
        return art

    def verify_artifact(
        self,
        artifact_id: str,
        *,
        observed_sha256: str,
        hosts: list[str],
        actor: str = "verifier",
        note: str = "",
    ) -> dict[str, Any]:
        art = self.get_artifact(artifact_id)
        if art is None:
            raise ModelRegistryError(f"artifact not found: {artifact_id}", status_code=404)
        now = self._clock()
        matches = observed_sha256 == art["sha256"]
        status = "verified" if matches else "invalidated"
        prov = dict(art["provenance"])
        prov["last_verification"] = {
            "ts": now,
            "actor": actor,
            "observed_sha256": observed_sha256,
            "matched": matches,
            "note": note,
        }
        host_list = sorted(set(art["hosts"]) | set(hosts)) if matches else art["hosts"]
        with self.store.tx() as conn:
            conn.execute(
                """UPDATE artifacts
                   SET acceptance_status=?, verified_at=?, hosts_json=?, provenance_json=?, updated_ts=?
                   WHERE artifact_id=?""",
                (status, now if matches else None, json.dumps(host_list), json.dumps(prov, sort_keys=True), now, artifact_id),
            )
        updated = self.get_artifact(artifact_id)
        assert updated is not None
        self.store.audit(
            actor=actor,
            action="artifact_verify",
            resource_kind="artifact",
            resource_id=artifact_id,
            outcome=status,
            detail={"matched": matches, "hosts": host_list},
            ts=now,
        )
        self._emit("artifact.updated", {"artifact": updated})
        return updated

    def invalidate_artifact(self, artifact_id: str, *, reason: str, actor: str = "system") -> dict[str, Any]:
        art = self.get_artifact(artifact_id)
        if art is None:
            raise ModelRegistryError(f"artifact not found: {artifact_id}", status_code=404)
        now = self._clock()
        prov = dict(art["provenance"])
        prov["invalidated_reason"] = reason
        prov["invalidated_ts"] = now
        with self.store.tx() as conn:
            conn.execute(
                "UPDATE artifacts SET acceptance_status='invalidated', provenance_json=?, updated_ts=? WHERE artifact_id=?",
                (json.dumps(prov, sort_keys=True), now, artifact_id),
            )
        updated = self.get_artifact(artifact_id)
        assert updated is not None
        self.store.audit(
            actor=actor,
            action="artifact_invalidate",
            resource_kind="artifact",
            resource_id=artifact_id,
            outcome="invalidated",
            detail={"reason": reason},
            ts=now,
        )
        self._emit("artifact.updated", {"artifact": updated})
        return updated

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,))
        return _decode_artifact(row) if row is not None else None

    def list_artifacts(self, *, kind: str | None = None, owner_tenant_id: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if owner_tenant_id is not None:
            clauses.append("owner_tenant_id = ?")
            params.append(owner_tenant_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.store.query_all(f"SELECT * FROM artifacts{where} ORDER BY updated_ts DESC", tuple(params))
        return [_decode_artifact(r) for r in rows]

    # --- Composable Serving Recipes ---

    def save_recipe(
        self,
        *,
        label: str,
        model_family: str,
        served_model: str,
        base_artifact_id: str,
        deploy: dict[str, Any],
        runtime_profile: dict[str, Any],
        overlay_artifact_id: str | None = None,
        drafter_artifact_id: str | None = None,
        engine_artifact_id: str | None = None,
        front_artifact_id: str | None = None,
        status: str = "draft",
        recipe_id: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        if status not in VALID_RECIPE_STATUS:
            raise ModelRegistryError(f"invalid recipe status: {status}")
        if not label or not model_family or not served_model:
            raise ModelRegistryError("label, model_family, and served_model are required")

        refs = [
            (base_artifact_id, {"base_weights", "exl3_weights", "rank_package"}, "base_artifact_id"),
            (overlay_artifact_id, {"overlay"}, "overlay_artifact_id"),
            (drafter_artifact_id, {"drafter"}, "drafter_artifact_id"),
            (engine_artifact_id, {"engine_release"}, "engine_artifact_id"),
            (front_artifact_id, {"front_release"}, "front_artifact_id"),
        ]
        for ref_id, allowed_kinds, field in refs:
            if ref_id is None:
                continue
            art = self.get_artifact(ref_id)
            if art is None:
                raise ModelRegistryError(f"{field} references missing artifact: {ref_id}", status_code=404)
            if art["kind"] not in allowed_kinds:
                raise ModelRegistryError(f"{field} expects kind in {sorted(allowed_kinds)}, got {art['kind']}")

        if "rank_memory_gib" in (runtime_profile or {}):
            self.evaluate_admission({"runtime_profile": runtime_profile, "base_artifact_id": base_artifact_id,
                                     "model_family": model_family, "drafter_artifact_id": drafter_artifact_id})
        now = self._clock()
        rid = recipe_id or new_id("rcp")
        existing = self.get_recipe(rid) if recipe_id else None
        deploy_json = json.dumps(deploy or {}, sort_keys=True)
        profile_json = json.dumps(runtime_profile or {}, sort_keys=True)
        with self.store.tx() as conn:
            if existing is None:
                conn.execute(
                    """INSERT INTO recipes(
                           recipe_id, label, model_family, served_model,
                           base_artifact_id, overlay_artifact_id, drafter_artifact_id,
                           engine_artifact_id, front_artifact_id, deploy_json,
                           runtime_profile_json, status, created_ts, updated_ts
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        rid, label, model_family, served_model,
                        base_artifact_id, overlay_artifact_id, drafter_artifact_id,
                        engine_artifact_id, front_artifact_id, deploy_json,
                        profile_json, status, now, now,
                    ),
                )
            else:
                conn.execute(
                    """UPDATE recipes SET
                           label=?, model_family=?, served_model=?,
                           base_artifact_id=?, overlay_artifact_id=?, drafter_artifact_id=?,
                           engine_artifact_id=?, front_artifact_id=?, deploy_json=?,
                           runtime_profile_json=?, status=?, updated_ts=?
                       WHERE recipe_id=?""",
                    (
                        label, model_family, served_model,
                        base_artifact_id, overlay_artifact_id, drafter_artifact_id,
                        engine_artifact_id, front_artifact_id, deploy_json,
                        profile_json, status, now, rid,
                    ),
                )
        rcp = self.get_recipe(rid)
        assert rcp is not None
        self.store.audit(
            actor=actor,
            action="recipe_save",
            resource_kind="recipe",
            resource_id=rid,
            outcome=status,
            detail={"overlay": overlay_artifact_id, "drafter": drafter_artifact_id},
            ts=now,
        )
        self._emit("recipe.updated", {"recipe": rcp})
        return rcp

    def update_recipe_component(
        self,
        recipe_id: str,
        *,
        overlay_artifact_id: str | None = ...,  # type: ignore[assignment]
        drafter_artifact_id: str | None = ...,  # type: ignore[assignment]
        engine_artifact_id: str | None = ...,  # type: ignore[assignment]
        front_artifact_id: str | None = ...,  # type: ignore[assignment]
        runtime_profile_patch: dict[str, Any] | None = None,
        deploy_patch: dict[str, Any] | None = None,
        status: str | None = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        rcp = self.get_recipe(recipe_id)
        if rcp is None:
            raise ModelRegistryError(f"recipe not found: {recipe_id}", status_code=404)
        profile = dict(rcp["runtime_profile"])
        if runtime_profile_patch:
            profile.update(runtime_profile_patch)
        deploy = dict(rcp["deploy"])
        if deploy_patch:
            deploy.update(deploy_patch)
        return self.save_recipe(
            recipe_id=recipe_id,
            label=rcp["label"],
            model_family=rcp["model_family"],
            served_model=rcp["served_model"],
            base_artifact_id=rcp["base_artifact_id"],
            overlay_artifact_id=rcp["overlay_artifact_id"] if overlay_artifact_id is ... else overlay_artifact_id,
            drafter_artifact_id=rcp["drafter_artifact_id"] if drafter_artifact_id is ... else drafter_artifact_id,
            engine_artifact_id=rcp["engine_artifact_id"] if engine_artifact_id is ... else engine_artifact_id,
            front_artifact_id=rcp["front_artifact_id"] if front_artifact_id is ... else front_artifact_id,
            deploy=deploy,
            runtime_profile=profile,
            status=status or rcp["status"],
            actor=actor,
        )

    def get_recipe(self, recipe_id: str) -> dict[str, Any] | None:
        row = self.store.query_one("SELECT * FROM recipes WHERE recipe_id = ?", (recipe_id,))
        if row is None:
            return None
        rcp = _decode_recipe(row)
        rcp["admission"] = self.evaluate_admission(rcp).to_dict()
        return rcp

    def list_recipes(self) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM recipes ORDER BY status ASC, updated_ts DESC")
        out: list[dict[str, Any]] = []
        for r in rows:
            rcp = _decode_recipe(r)
            rcp["admission"] = self.evaluate_admission(rcp).to_dict()
            out.append(rcp)
        return out

    # --- Static Rule-H 4-Spark Memory Admission ---

    def evaluate_admission(
        self,
        recipe: dict[str, Any],
        *,
        host_ram_gib: list[float] | None = None,
    ) -> AdmissionResult:
        prof = recipe.get("runtime_profile") or {}
        world = int(prof.get("world_size", 4))
        ram_list = list(host_ram_gib) if host_ram_gib else [DEFAULT_HOST_RAM_GIB] * world
        if len(ram_list) < world:
            ram_list.extend([DEFAULT_HOST_RAM_GIB] * (world - len(ram_list)))

        floor_gib = float(prof.get("mem_floor_gib", 16.0 if recipe.get("model_family") == "deepseek_v41" else 8.0))
        weights_per_rank = float(prof.get("weights_per_rank_gib", 0.0))
        if weights_per_rank <= 0.0:
            base = self.get_artifact(recipe["base_artifact_id"])
            if base is not None and base["size_bytes"] > 0:
                disk_offload_gib = float(prof.get("disk_offload_gib", 0.0))
                total_in_ram_gib = max(0.0, base["size_bytes"] / (1024 ** 3) - disk_offload_gib)
                weights_per_rank = total_in_ram_gib / max(1, world)

        slots = max(1, int(prof.get("slots", 1)))
        ctx_tokens = int(prof.get("max_context", 131072))
        kv_per_slot_1m = float(prof.get("kv_per_slot_1m_gib", 18.48))
        kv_gib = slots * kv_per_slot_1m * (ctx_tokens / 1048576.0)
        if prof.get("kv_gib_override") is not None:
            kv_gib = float(prof["kv_gib_override"])

        drafter_gib = float(prof.get("drafter_gib", 2.5 if recipe.get("drafter_artifact_id") else 0.0))
        adapter_bank_gib = float(prof.get("adapter_bank_gib", 0.5 if recipe.get("drafter_artifact_id") else 0.0))
        workspace_gib = float(prof.get("workspace_gib", 5.5))
        rank0_extra_gib = float(prof.get("rank0_extra_gib", 4.0))
        os_baseline_gib = float(prof.get("os_baseline_gib", 8.0))

        partitions = prof.get("rank_memory_gib")
        if partitions is not None and (not isinstance(partitions, list) or len(partitions) != world):
            raise ModelRegistryError("rank_memory_gib must describe every rank")
        per_rank: list[dict[str, float]] = []
        min_headroom = 1e9
        total_cluster = 0.0
        for r in range(world):
            parts = partitions[r] if partitions is not None else {}
            if not isinstance(parts, dict):
                raise ModelRegistryError("invalid rank memory specification")
            weights = float(parts.get("weights", weights_per_rank))
            drafter = float(parts.get("drafter", drafter_gib))
            extra = rank0_extra_gib if r == 0 else 0.0
            if not all(math.isfinite(v) and v >= 0 for v in (weights, drafter)):
                raise ModelRegistryError("invalid rank memory sizes")
            used = weights + kv_gib + drafter + adapter_bank_gib + workspace_gib + os_baseline_gib + extra
            headroom = ram_list[r] - used
            min_headroom = min(min_headroom, headroom)
            total_cluster += used
            per_rank.append({
                "rank": float(r),
                "host_ram_gib": round(ram_list[r], 2),
                "weights_gib": round(weights, 2),
                "kv_gib": round(kv_gib, 2),
                "drafter_gib": round(drafter, 2),
                "adapter_bank_gib": round(adapter_bank_gib, 2),
                "workspace_gib": round(workspace_gib, 2),
                "rank0_extra_gib": round(extra, 2),
                "os_baseline_gib": round(os_baseline_gib, 2),
                "used_gib": round(used, 2),
                "headroom_gib": round(headroom, 2),
            })
        worst = min(per_rank, key=lambda row: row["headroom_gib"])
        admitted = min_headroom >= floor_gib
        reason = (
            f"Rule-H PASS: min headroom {min_headroom:.2f} GiB >= floor {floor_gib:.2f} GiB"
            if admitted
            else f"Rule-H REFUSED: min headroom {min_headroom:.2f} GiB < floor {floor_gib:.2f} GiB (rank {int(worst['rank'])} uses {worst['used_gib']:.2f} / {worst['host_ram_gib']:.2f} GiB)"
        )
        return AdmissionResult(
            admitted=admitted,
            reason=reason,
            per_rank_gib=per_rank,
            min_headroom_gib=round(min_headroom, 2),
            floor_gib=round(floor_gib, 2),
            total_cluster_gib=round(total_cluster, 2),
        )

    # --- Seed Real 4-Spark Production Catalog ---

    def seed_defaults(self, cluster: dict[str, Any]) -> int:
        """Idempotently populate Mirage's real 4-Spark artifacts & Recipes on first boot."""
        ds_unit = cluster.get("unit") or "mirage-tp4-20261022-v1.service"
        if self.store.query_one("SELECT 1 FROM recipes LIMIT 1") is not None:
            # Older seeds prepended tp4- to the name already used by mirage_cluster.py.
            native = self.get_recipe("deepseek-v41-1017")
            old_unit = f"mirage-tp4-{cluster.get('name')}.service"
            if native and native["deploy"].get("unit") == old_unit and ds_unit != old_unit:
                self.update_recipe_component("deepseek-v41-1017", deploy_patch={"unit": ds_unit}, actor="system")
            return 0
        hosts = list(cluster.get("host_names") or ["node-0", "node-1", "node-2", "node-3"])
        work_root = ((cluster.get("paths") or {}).get("work_root") or "/srv/mirage").rstrip("/")
        world = len(hosts)
        overlay_sha = ((cluster.get("overlay") or {}).get("sha256")) or "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864"
        ds_prefix = cluster.get("container_prefix") or "mirage-tp4-20261022-v1-r"

        ds_base = self.register_artifact(
            artifact_id="art-deepseek-v41-1017-base",
            kind="base_weights",
            name="DeepSeek-V4.1-Flash-1017 (FP8+MXFP4 + NVMe Engram)",
            source_uri="hf://deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            sha256="b3d1c275eca63f52afb3c0dbf2088ada3cd9740ca3f896a42df69757a2e83696",
            size_bytes=510_311_045_295,
            hosts=hosts,
            acceptance_status="verified",
            provenance={"format": "fp8-fp4-mixed", "engram_nvme_gib": 197.0},
            actor="system",
        )
        ds_overlay = self.register_artifact(
            artifact_id="art-deepseek-1017-overlay-drowzeys",
            kind="overlay",
            name="drowzeys wo_b L10-35 Abliterated Overlay",
            source_uri="hf://drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated/wo_b_l10_35_1017.safetensors",
            revision="1aa2ab915d75d7686ce28274877e764769552662",
            sha256=overlay_sha,
            size_bytes=272_896_000 * world,
            hosts=hosts,
            acceptance_status="verified",
            provenance={"layers": "10..35", "tensor": "attn.wo_b"},
            actor="system",
        )
        ds_drafter = self.register_artifact(
            artifact_id="art-deepseek-dspark-h8",
            kind="drafter",
            name="DSpark H8 (FP8 Head + MXFP4 Experts)",
            source_uri=f"local://{work_root}/tp4-dspark-h8",
            revision="tp4-dspark-h8",
            sha256="dspark-h8-tp4-20261027",
            size_bytes=2_649_623_144 * world,
            hosts=hosts,
            acceptance_status="verified",
            provenance={"head_numerics": "fp8", "reserve_bytes": 2_649_623_144},
            actor="system",
        )
        glm_fp8 = self.register_artifact(
            artifact_id="art-glm53-fp8-base",
            kind="base_weights",
            name="RED-SNOW GLM-5.3-Flash FP8",
            source_uri=f"local://{work_root}/glm-native/shards",
            revision="red-snow-5.3-flash-fp8",
            sha256="glm53-fp8-verified-native",
            size_bytes=320 * (1024 ** 3),
            hosts=hosts,
            acceptance_status="verified",
            provenance={"format": "fp8"},
            actor="system",
        )
        glm_nvfp4 = self.register_artifact(
            artifact_id="art-glm53-nvfp4-base",
            kind="base_weights",
            name="RED-SNOW GLM-5.3-Flash NVFP4",
            source_uri=f"local://{work_root}/glm-native/shards-nvfp4",
            revision="red-snow-5.3-flash-nvfp4",
            sha256="glm53-nvfp4-verified-native",
            size_bytes=192 * (1024 ** 3),
            hosts=hosts,
            acceptance_status="verified",
            provenance={"format": "nvfp4"},
            actor="system",
        )
        glm_drafter = self.register_artifact(
            artifact_id="art-glm53-dflash2",
            kind="drafter",
            name="GLM-5.3 DFlash2 Block-8 W4A16 Drafter",
            source_uri=f"local://{work_root}/glm-native/draft",
            revision="dflash2-block8",
            sha256="glm53-dflash2-w4a16",
            size_bytes=2 * (1024 ** 3) * world,
            hosts=hosts,
            acceptance_status="verified",
            provenance={"block_size": 8},
            actor="system",
        )

        self.save_recipe(
            recipe_id="deepseek-v41-1017",
            label="DeepSeek V4.1 Flash (1017 + Overlay + DSpark H8)",
            model_family="deepseek_v41",
            served_model="deepseek-v4.1-flash",
            base_artifact_id=ds_base["artifact_id"],
            overlay_artifact_id=ds_overlay["artifact_id"],
            drafter_artifact_id=ds_drafter["artifact_id"],
            deploy={
                "kind": "systemd_containers",
                "unit": ds_unit,
                "hosts": hosts,
                "containers": [f"{ds_prefix}{r}" for r in range(world)],
                "health_mode": "json",
                "health_path": "/healthz",
                "metrics_path": None,
                "stop_timeout_s": 30,
                "start_timeout_s": 900,
                "typical_start_s": 90,
            },
            runtime_profile={
                "world_size": world,
                "format": "fp8-mxfp4-mixed",
                "max_context": 1048576,
                "slots": 3,
                "weights_per_rank_gib": 77.6,
                "disk_offload_gib": 197.0,
                "kv_gib_override": 9.5,
                "drafter_gib": 2.47,
                "workspace_gib": 5.5,
                "rank0_extra_gib": 2.0,
                "os_baseline_gib": 10.8,
                "mem_floor_gib": 16.0,
            },
            status="active",
            actor="system",
        )
        self.save_recipe(
            recipe_id="glm53-fp8",
            label="RED-SNOW GLM-5.3-Flash · FP8 (2x1M)",
            model_family="glm53_flash",
            served_model="red-snow-5.3-flash-fp8",
            base_artifact_id=glm_fp8["artifact_id"],
            drafter_artifact_id=glm_drafter["artifact_id"],
            deploy={
                "kind": "containers",
                "unit": None,
                "hosts": hosts,
                "containers": [f"glm-srv-r{r}" for r in range(world)],
                "health_mode": "prometheus",
                "health_path": "/health",
                "metrics_path": "/metrics",
                "stop_timeout_s": 30,
                "start_timeout_s": 600,
                "typical_start_s": 45,
            },
            runtime_profile={
                "world_size": world,
                "format": "fp8",
                "max_context": 1048576,
                "slots": 2,
                "weights_per_rank_gib": 72.0,
                "kv_per_slot_1m_gib": 12.57,
                "drafter_gib": 1.8,
                "workspace_gib": 4.5,
                "rank0_extra_gib": 4.0,
                "os_baseline_gib": 8.0,
                "mem_floor_gib": 8.0,
                "f2_slot_protect": True,
                "idx_ring": True,
                "idx_owner": True,
                "mhc_tree": True,
                "coolidle": True,
            },
            status="active",
            actor="system",
        )
        self.save_recipe(
            recipe_id="glm53-nvfp4-2x1m",
            label="RED-SNOW GLM-5.3-Flash · NVFP4 (2x1M)",
            model_family="glm53_flash",
            served_model="red-snow-5.3-flash-fp8",
            base_artifact_id=glm_nvfp4["artifact_id"],
            drafter_artifact_id=glm_drafter["artifact_id"],
            deploy={
                "kind": "containers",
                "unit": None,
                "hosts": hosts,
                "containers": [f"glm4-srv-r{r}" for r in range(world)],
                "health_mode": "prometheus",
                "health_path": "/health",
                "metrics_path": "/metrics",
                "stop_timeout_s": 30,
                "start_timeout_s": 600,
                "typical_start_s": 45,
            },
            runtime_profile={
                "world_size": world,
                "format": "nvfp4",
                "max_context": 1048576,
                "slots": 2,
                "weights_per_rank_gib": 44.0,
                "kv_per_slot_1m_gib": 12.57,
                "drafter_gib": 1.8,
                "workspace_gib": 4.5,
                "rank0_extra_gib": 3.5,
                "os_baseline_gib": 8.0,
                "mem_floor_gib": 8.0,
                "f2_slot_protect": True,
                "idx_ring": True,
                "idx_owner": True,
                "mhc_tree": True,
                "coolidle": True,
            },
            status="active",
            actor="system",
        )
        return 3
