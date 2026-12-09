"""Rank-local DeepSeek-V4.1 Package: Plans, byte audit, recipes, EP ownership, Rule H."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from frozen_metadata import read_frozen
from test_deepseek_v41_fp4 import official_inspection
from test_model_package import _build_package, _write_activation, _write_json

from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_budget import deepseek_v41_memory_budget
from mirage.adapters.deepseek_v41_plan import (
    DEEPSEEK_V41_POSITION_CAPACITIES,
    compile_deepseek_v41_rank_plan,
    deepseek_v41_workspace_bytes,
)
from mirage.adapters.deepseek_v41_rank_audit import audit_rank_resident
from mirage.adapters.deepseek_v41_resident import (
    DeepseekV41ResidentCompiler,
    compile_deepseek_v41_rank_resident_recipes,
    widen_bf16_to_fp32,
)
from mirage.errors import MirageError
from mirage.inspection import TensorRecord
from mirage.model_binding import bind_model_package
from mirage.model_package import validate_model_plan, verify_model_package
from mirage.package import SourceTensorIdentity
from mirage.resident_build import ResidentBuildRecipe
from mirage.rule_h import (
    MEMORY_BUDGET_KIND_V1,
    OS_FLOOR_BYTES,
    budget_term,
    derive_rule_h,
    size_activation_rule_h,
    validate_memory_budget,
)
from mirage.source_reader import SourceTensorPayload

EVIDENCE = "deepseek-v41-flash-admission-20260919"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
DESIGN_MEM_TOTAL = 127_600_752 * 1024  # GB10 /proc/meminfo, design §3.2
SLOT_BYTES = 18_800_640
# Official TP2 rank shard in the checkpoint's dtypes (storage pair: FP8 wo_a + its
# scales, BF16 head), 1,332,346,880 B below the convert.py/FP32 layout.
RANK_SHARD_BYTES = 6_180_905_408
STORAGE_PAIR_SAVING = 40 * (2 * 4096 * 4096 - 4096 * 4096 - 128 * 128) + 64640 * 5120 * 2
# S5: the other rank's half of the 8 index sources' Indexer wq_b/scale/weights_proj.
INDEX_REPLICATION_BYTES = 22_302_720
# Both rank shards minus the replicated views: every split tensor whole and every
# replicated one once, in checkpoint dtypes (compressor wkv/wgate widened to FP32).
CENTRAL_CHECKPOINT_BYTES = 9_878_144_448


def _plans(contract, positions=131_072):
    return tuple(
        compile_deepseek_v41_rank_plan(
            contract,
            tp_rank=rank,
            model_id=MODEL,
            revision=REVISION,
            tokenizer_sha256="c" * 64,
            max_positions=positions,
        )
        for rank in (0, 1)
    )


class DeepseekV41RankPackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(
            read_frozen(f"{EVIDENCE}/bounded-inputs/reference/config.json")
        )
        cls.inspection = official_inspection(
            json.loads(read_frozen(f"{EVIDENCE}/inspection.json"))
        )
        cls.contract = inspect_deepseek_v41(config, cls.inspection)
        cls.plans = _plans(cls.contract)
        cls.headers = [
            (item.name, item.dtype, item.shape)
            for item in cls.inspection.tensor_records
        ]

    def test_rank_plans_hold_exactly_their_official_tp2_halves(self):
        views = [
            {item["view_id"]: item for item in plan["resident_operands"]}
            for plan in self.plans
        ]
        for rank, plan in enumerate(self.plans):
            validation = validate_model_plan(plan)
            self.assertEqual(
                (
                    validation.node_count,
                    validation.resident_operand_count,
                    validation.routed_domain_count,
                ),
                (247, 1219, 40),
            )
            self.assertEqual(
                plan["identity"]["graph_variant"],
                f"deepseek-v41-flash-text-decode-tp2-rank{rank}",
            )
            nodes = {node["node_id"]: node for node in plan["nodes"]}
            self.assertEqual(
                [
                    len(nodes[f"layer.{layer}.attention"]["resident_views"])
                    for layer in (0, 2, 3, 20, 24)
                ],
                [17, 26, 18, 25, 21],
            )
            prefix = "resident.layers.0.attn"
            self.assertEqual(
                nodes["layer.0.attention"]["resident_views"],
                [
                    "resident.layers.0.hc_attn_fn",
                    "resident.layers.0.hc_attn_scale",
                    "resident.layers.0.hc_attn_base",
                    "resident.layers.0.attn_norm.weight",
                    f"{prefix}.wq_a.weight",
                    f"{prefix}.wq_a.scale",
                    f"{prefix}.q_norm.weight",
                    f"{prefix}.wq_b.weight.rank{rank}",
                    f"{prefix}.wq_b.scale.rank{rank}",
                    f"{prefix}.wkv.weight",
                    f"{prefix}.wkv.scale",
                    f"{prefix}.kv_norm.weight",
                    f"{prefix}.attn_sink.rank{rank}",
                    f"{prefix}.wo_a.weight.rank{rank}",
                    f"{prefix}.wo_a.scale.rank{rank}",
                    f"{prefix}.wo_b.weight.rank{rank}",
                    f"{prefix}.wo_b.scale.rank{rank}",
                ],
            )
            self.assertEqual(
                nodes["embedding"]["resident_views"],
                [f"resident.embed.weight.rank{rank}"],
            )
            self.assertEqual(
                nodes["lm_head"]["resident_views"], [f"resident.head.weight.rank{rank}"]
            )
            local = views[rank]
            self.assertEqual(
                (
                    local[f"resident.embed.weight.rank{rank}"]["dtype"],
                    local[f"resident.embed.weight.rank{rank}"]["shape"],
                ),
                ("bf16", [64640, 5120]),
            )
            self.assertEqual(
                (
                    local[f"resident.head.weight.rank{rank}"]["dtype"],
                    local[f"resident.head.weight.rank{rank}"]["shape"],
                ),
                ("bf16", [64640, 5120]),
            )
            self.assertEqual(
                [
                    (local[f"{prefix}.wo_a.{name}.rank{rank}"]["dtype"],
                     local[f"{prefix}.wo_a.{name}.rank{rank}"]["shape"])
                    for name in ("weight", "scale")
                ],
                [("fp8_e4m3", [4096, 4096]), ("uint8", [128, 128])],
            )
            self.assertEqual(
                local[f"{prefix}.wq_b.weight.rank{rank}"]["shape"], [16384, 1280]
            )
            self.assertEqual(
                local[f"{prefix}.wo_b.weight.rank{rank}"]["shape"], [5120, 4096]
            )
            self.assertEqual(
                local[f"{prefix}.wo_b.scale.rank{rank}"]["shape"], [160, 128]
            )
            self.assertEqual(local[f"{prefix}.attn_sink.rank{rank}"]["shape"], [32])
            # S5: both ranks hold the 8 index sources' Indexer projections whole.
            for layer in (2, 8, 14, 20, 24, 28, 32, 36):
                index = f"resident.layers.{layer}.attn.indexer"
                self.assertEqual(
                    [
                        (local[f"{index}.{name}"]["dtype"], local[f"{index}.{name}"]["shape"])
                        for name in ("wq_b.weight", "wq_b.scale", "weights_proj.weight")
                    ],
                    [("fp8_e4m3", [4096, 1280]), ("uint8", [128, 40]), ("bf16", [32, 5120])],
                )
            self.assertEqual(
                nodes["layer.24.attention"]["resident_views"][17:20],
                [
                    "resident.layers.24.attn.indexer.wq_b.weight",
                    "resident.layers.24.attn.indexer.wq_b.scale",
                    "resident.layers.24.attn.indexer.weights_proj.weight",
                ],
            )
            self.assertFalse(any(".indexer." in view and ".rank" in view for view in local))
            self.assertFalse(any(view.endswith(f".rank{1 - rank}") for view in local))
            kernels = Counter(node["kernel_id"] for node in plan["nodes"])
            self.assertEqual(
                {
                    kind: kernels[f"deepseek_v41.attention.{kind}.tp2_local_h16x2{suffix}.v2"]
                    for kind, suffix in (("window", ""), ("full", "_index32"),
                                         ("reindex", "_index32"), ("reuse", ""))
                },
                {"window": 2, "full": 4, "reindex": 4, "reuse": 30},
            )
            self.assertFalse(any(
                kernel.startswith(("deepseek_v41.attention.full.tp2_local_h16x2.",
                                   "deepseek_v41.attention.reindex.tp2_local_h16x2."))
                or (kernel.startswith(("deepseek_v41.attention.", "deepseek_v41.lm_head."))
                    and kernel.endswith(".v1"))
                for kernel in kernels))
            self.assertEqual(
                (
                    kernels["deepseek_v41.engram_streamed.tp2_local.v1"],
                    kernels["deepseek_v41.ngram_hash.v1"],
                    kernels["deepseek_v41.embedding.tp2_local.v1"],
                    kernels["deepseek_v41.lm_head.tp2_local.v2"],
                ),
                (2, 1, 1, 1),
            )
            self.assertEqual(
                {
                    (
                        domain["expert_id_start"],
                        domain["expert_count"],
                        domain["owned_expert_start"],
                        domain["owned_expert_count"],
                        domain["top_k"],
                    )
                    for domain in plan["routed_domains"]
                },
                {(0, 384, 192 * rank, 192, 6)},
            )
            buffers = {item["buffer_id"]: item for item in plan["buffers"]}
            self.assertEqual(buffers["output.logits"]["shape"], [1, 129280])
            self.assertEqual(
                {node["workspace_bytes"] for node in plan["nodes"]}
                - set(deepseek_v41_workspace_bytes().values()),
                set(),
            )
        replicated = [
            {
                key: value
                for key, value in rank_views.items()
                if not key.endswith((".rank0", ".rank1"))
            }
            for rank_views in views
        ]
        self.assertEqual(replicated[0], replicated[1])
        split = [
            {
                key.removesuffix(f".rank{rank}"): {
                    field: item for field, item in value.items() if field != "view_id"
                }
                for key, value in rank_views.items()
                if key.endswith(f".rank{rank}")
            }
            for rank, rank_views in enumerate(views)
        ]
        self.assertEqual(split[0], split[1])
        # 266 official splits - 24 S5 Indexer views + 40 wo_a scale halves
        self.assertEqual(len(split[0]), 282)
        self.assertEqual(
            [node["node_id"] for node in self.plans[0]["nodes"]],
            [node["node_id"] for node in self.plans[1]["nodes"]],
        )
        self.assertEqual(self.plans[0]["buffers"], self.plans[1]["buffers"])

    def test_positions_capacities_size_state_and_rope(self):
        expected_state = {
            65_536: 215_531_524,
            131_072: 425_771_012,
            524_288: 1_687_207_940,
            1_048_576: 3_369_123_844,
        }
        self.assertIn(524_288, DEEPSEEK_V41_POSITION_CAPACITIES)
        for positions in DEEPSEEK_V41_POSITION_CAPACITIES:
            with self.subTest(positions=positions):
                plan = _plans(self.contract, positions)[1]
                validation = validate_model_plan(plan)
                buffers = {item["buffer_id"]: item for item in plan["buffers"]}
                views = {item["view_id"]: item for item in plan["resident_operands"]}
                self.assertEqual(
                    validation.session_state_bytes, expected_state[positions]
                )
                self.assertEqual(
                    views["resident.rope.compressed"]["shape"], [positions, 32, 2]
                )
                self.assertEqual(buffers["state.engram.token_cache"]["shape"], [positions])
                self.assertEqual(
                    buffers["state.layer.2.compressed_kv"]["shape"],
                    [positions // 2, 512],
                )
                self.assertEqual(
                    buffers["state.layer.20.index_k"]["shape"], [positions, 128]
                )
                self.assertEqual(
                    (
                        buffers["state.layer.20.candidates"]["dtype"],
                        buffers["state.layer.20.candidates"]["shape"],
                    ),
                    ("int32", [1, 2049]),
                )
                self.assertEqual(
                    validation.resident_operand_bytes,
                    RANK_SHARD_BYTES + INDEX_REPLICATION_BYTES + 517_952 + positions * 256,
                )
        for positions in (4096, 2_097_152):
            with self.assertRaisesRegex(MirageError, "position capacity"):
                compile_deepseek_v41_rank_plan(
                    self.contract,
                    tp_rank=0,
                    model_id=MODEL,
                    revision=REVISION,
                    tokenizer_sha256="c" * 64,
                    max_positions=positions,
                )
        for rank in (2, -1, True):
            with self.assertRaisesRegex(MirageError, "tp_rank"):
                compile_deepseek_v41_rank_plan(
                    self.contract,
                    tp_rank=rank,
                    model_id=MODEL,
                    revision=REVISION,
                    tokenizer_sha256="c" * 64,
                    max_positions=131_072,
                )
        workspaces = deepseek_v41_workspace_bytes()
        del workspaces["deepseek_v41.lm_head.tp2_local.v2"]
        with self.assertRaisesRegex(MirageError, "workspace map differs"):
            compile_deepseek_v41_rank_plan(
                self.contract,
                tp_rank=0,
                model_id=MODEL,
                revision=REVISION,
                tokenizer_sha256="c" * 64,
                max_positions=131_072,
                workspace_bytes=workspaces,
            )

    def test_resident_bytes_equal_the_official_rank_shards(self):
        audits = [
            audit_rank_resident(
                self.headers,
                plan["resident_operands"],
                tp_rank=rank,
                compress_ratios=self.contract.compress_ratios,
            )
            for rank, plan in enumerate(self.plans)
        ]
        for rank, audit in enumerate(audits):
            self.assertEqual(
                (
                    audit["official_rank_shard_views"],
                    audit["split_views"],
                    audit["index_replicated_views"],
                    audit["official_rank_shard_bytes"],
                    audit["index_replication_bytes"],
                    audit["generated_literal_bytes"],
                ),
                (1214, 282, 24, RANK_SHARD_BYTES, INDEX_REPLICATION_BYTES,
                 517_952 + 131_072 * 256),
            )
            self.assertEqual(
                audit["package_resident_bytes"],
                RANK_SHARD_BYTES + INDEX_REPLICATION_BYTES + 517_952 + 131_072 * 256,
            )
            self.assertEqual(
                audit["excluded_bytes"],
                {
                    "routed_experts": 288_777_830_400,
                    "engram_tables": 202_758_032_400,
                    "vision_router_bias": 61_440,
                    "dspark_and_vision_scopes": 8_903_411_592,
                },
            )
        self.assertEqual(
            sum(item["official_rank_shard_bytes"] for item in audits)
            - audits[0]["replicated_bytes"],
            CENTRAL_CHECKPOINT_BYTES,
        )
        tampered = copy.deepcopy(self.plans[0]["resident_operands"])
        head = next(
            item for item in tampered if item["view_id"] == "resident.head.weight.rank0"
        )
        head.update(dtype="bf16", element_bytes=2, bytes=head["bytes"] // 2)
        with self.assertRaisesRegex(MirageError, "official rank shard"):
            audit_rank_resident(
                self.headers,
                tampered,
                tp_rank=0,
                compress_ratios=self.contract.compress_ratios,
            )
        with self.assertRaisesRegex(MirageError, "outside the official rank shard"):
            audit_rank_resident(
                self.headers,
                self.plans[1]["resident_operands"],
                tp_rank=0,
                compress_ratios=self.contract.compress_ratios,
            )

    def test_rank_recipes_close_each_plan_one_view_at_a_time(self):
        for rank, plan in enumerate(self.plans):
            recipes = compile_deepseek_v41_rank_resident_recipes(
                self.contract, plan, rank
            )
            self.assertEqual(
                tuple(view for recipe in recipes for view in recipe.view_ids),
                tuple(item["view_id"] for item in plan["resident_operands"]),
            )
            self.assertEqual(
                Counter(recipe.transform_id for recipe in recipes),
                {
                    "identity": 926,
                    f"tp2-rank{rank}-rows": 202,
                    f"tp2-rank{rank}-columns": 80,
                    "bf16-to-fp32": 6,
                    "literal": 5,
                },
            )
            with self.assertRaisesRegex(MirageError, "Plan identity"):
                compile_deepseek_v41_rank_resident_recipes(
                    self.contract, plan, 1 - rank
                )

    def _budget(self, rank, plan, **side):
        validation = validate_model_plan(plan)
        return deepseek_v41_memory_budget(
            plan,
            tp_rank=rank,
            model_index_sha256="a" * 64,
            plan_sha256="b" * 64,
            resident_pack_bytes=validation.resident_operand_bytes + 2 * 1024**2,
            expert_block_count=7680,
            slot_bytes=SLOT_BYTES,
            **side,
        )

    def test_resident_bank_budget_preserves_legacy_zero(self):
        for rank, plan in enumerate(self.plans):
            self.assertEqual(self._budget(rank, plan),
                             self._budget(rank, plan, resident_states=0))

    def test_resident_bank_budget_admits_only_explicit_supported_options(self):
        for value in (-1, 9, True, False, 0.0, 2.0):
            with self.subTest(value=value), self.assertRaisesRegex(
                MirageError, "resident states"
            ):
                self._budget(0, self.plans[0], resident_states=value, side_slots=0)
        for count in range(1, 9):
            for side in ({}, {"side_slots": 1}):
                with self.subTest(count=count, side=side), self.assertRaisesRegex(
                    MirageError, "explicit side_slots=0"
                ):
                    self._budget(0, self.plans[0], resident_states=count, **side)
        for positions in (1, 131_072, 2_097_152):
            # Still validate the value; it has no effect on resident bank terms.
            budget = self._budget(0, self.plans[0], resident_states=2,
                                  side_slots=0, side_positions=positions)
            self.assertEqual(budget, self._budget(0, self.plans[0],
                             resident_states=2, side_slots=0))
        with self.assertRaises(MirageError):
            self._budget(0, self.plans[0], resident_states=2,
                         side_slots=0, side_positions=0)

    def test_resident_bank_budget_pays_full_histories_and_checkpoint_multiplier(self):
        for positions in (524_288, 1_048_576):
            for rank, plan in enumerate(_plans(self.contract, positions)):
                legacy = {t["name"]: t for t in self._budget(rank, plan)["terms"]}
                for count in range(1, 9):
                    with self.subTest(positions=positions, rank=rank, count=count):
                        budget = self._budget(rank, plan, resident_states=count, side_slots=0)
                        terms = {t["name"]: t for t in budget["terms"]}
                        self.assertNotIn("plan_buffers_main_slot", terms)
                        self.assertNotIn("plan_node_workspace", terms)
                        # Independently name the shared lane scratch used by
                        # resident_config; every other state owns a full history.
                        lane_scratch = {
                            f"state.layer.{layer}.index_topk"
                            for layer in (2, 8, 14, 20, 24, 28, 32, 36)
                        } | {"state.layer.20.candidates"}
                        persistent = [
                            b for b in plan["buffers"]
                            if b["storage"] == "session-state"
                            and b["buffer_id"] not in lane_scratch
                        ]
                        shared = [b for b in plan["buffers"] if b not in persistent]
                        self.assertEqual(
                            {b["buffer_id"] for b in shared if b["storage"] == "session-state"},
                            lane_scratch,
                        )
                        self.assertEqual(
                            sum(b["bytes"] for b in persistent),
                            5_267_456 + 3_208 * positions,
                        )
                        buffers = (
                            count * sum(b["bytes"] + b["alignment"] - 1 for b in persistent)
                            + sum(b["bytes"] + b["alignment"] - 1 for b in shared)
                        )
                        workspace = max(n["workspace_bytes"] for n in plan["nodes"])
                        workspace_alignment = max(n["workspace_alignment"] for n in plan["nodes"])
                        payload = buffers + 2 * (workspace + workspace_alignment - 1) + 16 * 1024**2
                        alignment = 2 * (count + 1) * (max(b["alignment"] for b in plan["buffers"]) - 1) + 2 * (workspace_alignment - 1)
                        self.assertEqual(terms["runtime_state_bank"]["bytes"], payload)
                        self.assertEqual(terms["runtime_state_bank_alignment"]["bytes"], alignment)
                        self.assertTrue(terms["runtime_state_bank"]["loader_ledger"])
                        self.assertTrue(terms["runtime_state_bank_alignment"]["loader_ledger"])
                        checkpoint = sum(b["bytes"] for b in plan["buffers"] if b["storage"] == "session-state" and b["buffer_id"].endswith((".window_kv", "_tail")))
                        self.assertEqual(terms["checkpoints"]["bytes"], 10 * count * checkpoint)  # KV2: 10 per bank
                        self.assertEqual(terms["aux_slot_state"]["bytes"], 0)
                        self.assertEqual(terms["swap_scratch"]["bytes"], 0)
                        self.assertEqual(budget["os_floor_bytes"], 8 * 1024**3)
                        replaced = {"plan_buffers_main_slot", "plan_node_workspace", "aux_slot_state", "swap_scratch", "checkpoints"}
                        self.assertEqual({k: v for k, v in legacy.items() if k not in replaced},
                                         {k: v for k, v in terms.items() if k not in replaced | {"runtime_state_bank", "runtime_state_bank_alignment"}})

    def test_resident_bank_rule_h_reduces_expert_slots_and_admits_loader_ceiling(self):
        for positions in (524_288, 1_048_576):
            for rank, plan in enumerate(_plans(self.contract, positions)):
                previous = None
                for count in range(1, 9):
                    with self.subTest(positions=positions, rank=rank, count=count):
                        budget = self._budget(rank, plan, resident_states=count, side_slots=0)
                        result = derive_rule_h(budget, mem_total_bytes=DESIGN_MEM_TOTAL)
                        terms = result["terms"]
                        steady = sum(t["bytes"] for t in terms if t["steady_state"])
                        outside = sum(t["bytes"] for t in terms
                                      if t["steady_state"] and not t["loader_ledger"])
                        loader = steady - outside + result["expert_arena_bytes"]
                        self.assertEqual(result["fixed_steady_state_bytes"], steady)
                        self.assertEqual(result["stream_slots"], 192)
                        self.assertEqual(result["expert_arena_bytes"], result["expert_slots"] * SLOT_BYTES)
                        self.assertGreaterEqual(result["expert_slots"], budget["minimum_slots"])
                        self.assertGreaterEqual(result["headroom_bytes"], 0)
                        self.assertLess(result["headroom_bytes"], SLOT_BYTES)
                        self.assertEqual(
                            loader + result["headroom_bytes"], result["cuda_uma_ceiling_bytes"]
                        )
                        self.assertEqual(
                            result["cuda_uma_ceiling_bytes"] + outside
                            + result["os_floor_bytes"] + result["external_baseline_bytes"],
                            DESIGN_MEM_TOTAL,
                        )
                        self.assertLessEqual(result["cuda_uma_ceiling_bytes"] + OS_FLOOR_BYTES,
                                             DESIGN_MEM_TOTAL)
                        if previous is not None:
                            self.assertGreater(steady, previous["fixed_steady_state_bytes"])
                            self.assertLess(result["expert_slots"], previous["expert_slots"])
                            self.assertLess(result["cuda_uma_ceiling_bytes"],
                                            previous["cuda_uma_ceiling_bytes"])
                        previous = result
                        minimum_mem = (OS_FLOOR_BYTES + result["external_baseline_bytes"]
                                       + steady + budget["minimum_slots"] * SLOT_BYTES)
                        minimum = derive_rule_h(budget, mem_total_bytes=minimum_mem)
                        self.assertEqual(minimum["expert_slots"], budget["minimum_slots"])
                        self.assertEqual(minimum["headroom_bytes"], 0)
                        with self.assertRaisesRegex(MirageError, "declared floor"):
                            derive_rule_h(budget, mem_total_bytes=minimum_mem - 1)
                        with self.assertRaisesRegex(MirageError, "cannot hold the fixed terms"):
                            derive_rule_h(budget, mem_total_bytes=minimum_mem
                                          - budget["minimum_slots"] * SLOT_BYTES)

    def test_resident_bank_budget_refuses_unclassified_session_state(self):
        plan = copy.deepcopy(self.plans[0])
        old = "state.layer.0.window_kv"
        new = "state.future_unknown"
        for buffer in plan["buffers"]:
            if buffer["buffer_id"] == old:
                buffer["buffer_id"] = new
        for node in plan["nodes"]:
            node["mutable_state"] = [new if name == old else name for name in node["mutable_state"]]
        with self.assertRaisesRegex(MirageError, "unclassified"):
            self._budget(0, plan, resident_states=2, side_slots=0)

    def test_side_slot_terms_match_the_serve_backend(self):
        # V11e's v41_serve startup line at p131072: aux_prefix_bytes=425746432,
        # swap_scratch_bytes=134217728; 8 main + 4 per side slot checkpoints.
        side = {"aux_slot_state", "checkpoints", "swap_scratch"}
        for slots, positions, expected in (
            (3, 131_072, (3 * 425_746_432, 20 * 5_267_456, 134_217_728)),
            (0, 131_072, (0, 8 * 5_267_456, 0)),
            (1, 32_768, (5_267_456 + 3_208 * 32_768, 12 * 5_267_456, 33_554_432)),
        ):
            terms = {
                term["name"]: term
                for term in self._budget(
                    0, self.plans[0], side_slots=slots, side_positions=positions
                )["terms"]
            }
            self.assertEqual(
                tuple(terms[name]["bytes"] for name in sorted(side)),
                (expected[0], expected[1], expected[2]),
            )
            self.assertTrue(all(terms[name]["steady_state"] and
                                not terms[name]["loader_ledger"] for name in side))
        default = {term["name"]: term["bytes"] for term in self._budget(0, self.plans[0])["terms"]}
        self.assertEqual(sum(default[name] for name in side), 1_516_806_144)
        clamped = {
            term["name"]: term["bytes"]
            for term in self._budget(0, _plans(self.contract, 65_536)[0])["terms"]
        }
        self.assertEqual(
            (clamped["aux_slot_state"], clamped["swap_scratch"]),
            (3 * (5_267_456 + 3_208 * 65_536), 1_024 * 65_536),
        )
        for bad in ({"side_slots": -1}, {"side_slots": 17}, {"side_positions": 0},
                    {"side_slots": True}):
            with self.assertRaisesRegex(MirageError, "side slots are malformed"):
                self._budget(0, self.plans[0], **bad)

    def test_rule_h_derivation_matches_design_budget(self):
        # Design §3.2 had one 32,768-position aux slot and 12 checkpoints (and no
        # swap scratch): side_slots=1 at 32,768 positions is that configuration.
        derived = [
            derive_rule_h(
                self._budget(rank, plan, side_slots=1, side_positions=32_768),
                mem_total_bytes=DESIGN_MEM_TOTAL,
            )
            for rank, plan in enumerate(self.plans)
        ]
        budget = self._budget(1, self.plans[1], side_slots=1, side_positions=32_768)
        # Design §3.2: Head 92.1 GB ~ 4,900 slots, Worker 93.1 GB ~ 4,950 with a
        # 1.1 GB Engram line on both hosts; V9 measured 1,071,378,432 B on rank 0
        # and none on rank 1, so the Worker's design figure gains that line back.
        engram = [
            item["bytes"]
            for result in derived
            for item in result["terms"]
            if item["name"] == "engram_row_cache"
        ]
        self.assertEqual(engram, [1_071_378_432, 0])
        warmup = (1_700_000_000, 1_700_000_000)  # measured runtime_warmup (V3), not in the design
        for rank, (result, design_gb) in enumerate(zip(derived, (92.1e9, 93.1e9 + 1.1e9))):
            terms = {term["name"]: term for term in result["terms"]}
            self.assertEqual(
                (terms["runtime_warmup"]["bytes"], terms["runtime_warmup"]["source"],
                 terms["runtime_warmup"]["steady_state"], terms["runtime_warmup"]["loader_ledger"]),
                (warmup[rank], "measured", True, False),
            )
            # The design's Resident had BF16 wo_a and an FP32 head (storage pair: smaller).
            # ... and a 16 GiB host floor (8 GiB since 2026-10-01).
            self.assertLess(abs(result["expert_arena_bytes"] + warmup[rank] - STORAGE_PAIR_SAVING
                                - (16 * 1024**3 - OS_FLOOR_BYTES) - design_gb), 1e9)
            self.assertLessEqual(
                result["fixed_steady_state_bytes"] + result["expert_arena_bytes"],
                DESIGN_MEM_TOTAL - OS_FLOOR_BYTES - result["external_baseline_bytes"],
            )
        # X_ext 3 -> 2 GB, no Engram service, and the ranks' measured warm-up difference
        gained = 10**9 + 1_071_378_432 + 1_700_000_000 - 1_700_000_000
        self.assertIn(
            derived[1]["expert_slots"] - derived[0]["expert_slots"],
            (gained // SLOT_BYTES, gained // SLOT_BYTES + 1),
        )
        terms = {term["name"]: term for term in derived[0]["terms"]}
        self.assertEqual(
            (
                terms["expert_streaming_ring"]["bytes"],
                terms["expert_streaming_ring"]["loader_ledger"],
            ),
            (192 * SLOT_BYTES, True),
        )
        self.assertEqual(derived[0]["stream_slots"], 192)
        self.assertEqual(
            terms["prefill_workspace"]["bytes"], 3_970_306_048
        )  # V8 W per rank
        self.assertAlmostEqual(
            (
                terms["plan_buffers_main_slot"]["bytes"]
                + terms["aux_slot_state"]["bytes"]
                + terms["checkpoints"]["bytes"]
            )
            / 1e9,
            0.6,
            places=1,
        )
        with self.assertRaisesRegex(MirageError, "declared floor"):
            derive_rule_h(budget, mem_total_bytes=30 * 1024**3)  # fixed terms incl. the warm-up fit
        with self.assertRaisesRegex(MirageError, "cannot hold the fixed terms"):
            derive_rule_h(budget, mem_total_bytes=12 * 1024**3)


class DeepseekV41RankTransformTest(unittest.TestCase):
    @staticmethod
    def _payload(record: TensorRecord, raw: bytes) -> SourceTensorPayload:
        return SourceTensorPayload(
            raw,
            SourceTensorIdentity(
                record.name,
                record.shard,
                record.offset,
                len(raw),
                hashlib.sha256(raw).hexdigest(),
            ),
        )

    def _run(
        self, transform: str, record: TensorRecord, raw: bytes, view: str
    ) -> bytes:
        recipe = ResidentBuildRecipe(view, transform, (view,), (record,))
        result = DeepseekV41ResidentCompiler({view: recipe})(
            recipe, (self._payload(record, raw),)
        )
        self.assertEqual(len(result), 1)
        return result[0].payload

    def test_rank_transforms_take_this_ranks_rows_or_columns(self):
        raw = bytes(range(24))  # [4, 6] FP8
        record = TensorRecord("w", "s", 0, 24, "F8_E4M3", (4, 6), "other", None)
        rows = [raw[index * 6 : (index + 1) * 6] for index in range(4)]
        self.assertEqual(
            self._run("tp2-rank0-rows", record, raw, "resident.w.rank0"),
            b"".join(rows[:2]),
        )
        self.assertEqual(
            self._run("tp2-rank1-rows", record, raw, "resident.w.rank1"),
            b"".join(rows[2:]),
        )
        self.assertEqual(
            self._run("tp2-rank1-columns", record, raw, "resident.w.rank1"),
            b"".join(row[3:] for row in rows),
        )
        with self.assertRaisesRegex(MirageError, "rank-local Resident recipe"):
            self._run("tp2-rank0-rows", record, raw, "resident.w.rank1")

    def test_bf16_widening_is_bit_exact_and_torch_free(self):
        values = [
            0x0000,
            0x8000,
            0x3F80,
            0xBF80,
            0x7F80,
            0xFF80,
            0x7FC1,
            0x0001,
            0x7F7F,
        ]
        raw = struct.pack(f"<{len(values)}H", *values)
        widened = widen_bf16_to_fp32(raw)
        self.assertEqual(
            struct.unpack(f"<{len(values)}I", widened),
            tuple(value << 16 for value in values),
        )
        record = TensorRecord("h", "s", 0, 8, "BF16", (2, 2), "other", None)
        payload = struct.pack("<4H", 1, 2, 3, 4)
        with self.assertRaisesRegex(MirageError, "unsupported"):
            self._run("tp2-rank1-rows-fp16-to-fp32", record, payload, "resident.h.rank1")
        if importlib.util.find_spec("torch") is not None:
            import torch

            expected = (
                torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                .float()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            self.assertEqual(widened, expected)

    def test_wo_a_storage_pair_dequantizes_to_the_central_half(self):
        # Each rank's FP8 rows + scale rows dequantize to its half of convert.py's BF16.
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch is required for the offline wo_a dequantization")
        weight = TensorRecord(
            "wo_a.weight", "s", 0, 64 * 32, "F8_E4M3", (64, 32), "other", None
        )
        scale = TensorRecord(
            "wo_a.scale", "s", 2048, 2, "F8_E8M0", (2, 1), "other", None
        )
        weight_raw = bytes((index * 7) % 120 for index in range(64 * 32))
        scale_raw = bytes([127, 128])
        sources = (self._payload(weight, weight_raw), self._payload(scale, scale_raw))
        central = ResidentBuildRecipe(
            "wo_a.tp2",
            "wo-a-dequant-bf16-tp2",
            ("wo_a.rank0", "wo_a.rank1"),
            (weight, scale),
        )
        halves = DeepseekV41ResidentCompiler({central.recipe_id: central})(
            central, sources
        )
        for rank in (0, 1):
            parts = []
            for record, raw in ((weight, weight_raw), (scale, scale_raw)):
                view = f"resident.{record.name}.rank{rank}"
                recipe = ResidentBuildRecipe(view, f"tp2-rank{rank}-rows", (view,), (record,))
                parts.append(DeepseekV41ResidentCompiler({view: recipe})(
                    recipe, (self._payload(record, raw),))[0].payload)
            half_weight = TensorRecord(
                "wo_a.weight", "s", 0, 32 * 32, "F8_E4M3", (32, 32), "other", None)
            half_scale = TensorRecord(
                "wo_a.scale", "s", 1024, 1, "F8_E8M0", (1, 1), "other", None)
            pair = ResidentBuildRecipe(
                "wo_a.half", "wo-a-dequant-bf16-tp2", ("wo_a.h0", "wo_a.h1"),
                (half_weight, half_scale))
            rows = DeepseekV41ResidentCompiler({pair.recipe_id: pair})(
                pair, (self._payload(half_weight, parts[0]),
                       self._payload(half_scale, parts[1])))
            self.assertEqual(rows[0].payload + rows[1].payload, halves[rank].payload)


class ExpertOwnershipDeclarationTest(unittest.TestCase):
    def _fixture(self, root: Path, **owned):
        fixture = _build_package(root)
        plan = fixture["plan"]
        domain = plan["routed_domains"][0]
        domain.update(expert_count=4, **owned)
        plan_sha = _write_json(root / "plan.json", plan)
        fixture["resident"]["plan_sha256"] = plan_sha
        resident_sha = _write_json(root / "resident/index.json", fixture["resident"])
        model = fixture["model"]
        model["plan"]["index_sha256"] = plan_sha
        model["resident"]["index_sha256"] = resident_sha
        _write_json(root / "model.index.json", model)
        return plan

    def test_owned_range_closes_a_partial_pool(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan = self._fixture(root, owned_expert_start=0, owned_expert_count=2)
            self.assertEqual(validate_model_plan(plan).routed_domain_count, 1)
            self.assertEqual(verify_model_package(root).expert_block_count, 2)
            self.assertEqual(
                verify_model_package(root, payload_hashes=False).expert_block_count, 2
            )
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            self._fixture(root)
            with self.assertRaisesRegex(MirageError, "routed Expert count differs"):
                verify_model_package(root)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            self._fixture(root, owned_expert_start=2, owned_expert_count=2)
            with self.assertRaisesRegex(MirageError, "domain/package closure"):
                verify_model_package(root)

    def test_owned_range_is_both_fields_and_inside_the_domain(self):
        with tempfile.TemporaryDirectory() as raw:
            plan = _build_package(Path(raw))["plan"]
        for owned, reason in (
            ({"owned_expert_start": 0}, "needs both fields"),
            ({"owned_expert_count": 1}, "needs both fields"),
            ({"owned_expert_start": 1, "owned_expert_count": 2}, "leaves its domain"),
            (
                {"owned_expert_start": 0, "owned_expert_count": 0},
                "owned_expert_count is outside",
            ),
        ):
            changed = copy.deepcopy(plan)
            changed["routed_domains"][0].update(owned)
            with self.subTest(owned=owned), self.assertRaisesRegex(MirageError, reason):
                validate_model_plan(changed)


class RuleHSizingTest(unittest.TestCase):
    def _budget(self, model_sha: str, plan_sha: str, **changes) -> dict[str, object]:
        budget = {
            "schema_version": 1,
            "kind": MEMORY_BUDGET_KIND_V1,
            "model_index_sha256": model_sha,
            "plan_sha256": plan_sha,
            "tp_rank": 0,
            "slot_bytes": 8,
            "minimum_slots": 1,
            "maximum_slots": 2,
            "stream_slots": 0,
            "external_baseline_bytes": 1000,
            "os_floor_bytes": OS_FLOOR_BYTES,
            "terms": [
                budget_term("resident", 16, source="package", loader_ledger=True),
                budget_term("plan_buffers", 36, source="plan", loader_ledger=True),
                budget_term("plan_workspace", 64, source="plan", loader_ledger=True),
                budget_term("page_table", 48, source="package", loader_ledger=True),
                budget_term("cuda", 4000, source="declared", loader_ledger=False),
            ],
        }
        budget.update(changes)
        return budget

    def test_budget_schema_fails_closed(self):
        budget = self._budget("a" * 64, "b" * 64)
        validate_memory_budget(budget)
        for field, value in (
            ("terms", []),
            ("minimum_slots", 3),
            ("slot_bytes", 0),
            ("plan_sha256", "B" * 64),
            ("stream_slots", 2),
        ):
            broken = dict(budget, **{field: value})
            with self.subTest(field=field), self.assertRaises(MirageError):
                validate_memory_budget(broken)
        repeated = dict(budget, terms=budget["terms"] + budget["terms"][:1])
        with self.assertRaisesRegex(MirageError, "repeated"):
            validate_memory_budget(repeated)
        ring = budget_term(
            "expert_streaming_ring", 8, source="declared", loader_ledger=True
        )
        with self.assertRaisesRegex(MirageError, "reserved"):
            validate_memory_budget(dict(budget, terms=budget["terms"] + [ring]))

    def test_ceiling_is_the_h1_budget_minus_terms_outside_the_loader(self):
        budget = self._budget(
            "a" * 64,
            "b" * 64,
            terms=[
                budget_term(
                    "mapped",
                    100,
                    source="package",
                    loader_ledger=True,
                    steady_state=False,
                ),
                budget_term("device", 102, source="package", loader_ledger=True),
                budget_term("ring", 50, source="declared", loader_ledger=False),
            ],
            maximum_slots=1000,
            stream_slots=3,
        )
        mem_total = OS_FLOOR_BYTES + 1000 + 1000
        result = derive_rule_h(budget, mem_total_bytes=mem_total)
        self.assertEqual(result["available_bytes"], 1000)
        self.assertEqual(result["fixed_steady_state_bytes"], 152 + 3 * 8)
        self.assertEqual(
            (result["expert_slots"], result["stream_slots"]),
            ((1000 - 152 - 24) // 8, 3),
        )
        self.assertEqual(result["cuda_uma_ceiling_bytes"], 1000 - 50)
        self.assertLessEqual(
            result["cuda_uma_ceiling_bytes"] + OS_FLOOR_BYTES, mem_total
        )
        capped = derive_rule_h(
            dict(budget, maximum_slots=10), mem_total_bytes=mem_total
        )
        self.assertEqual(capped["expert_slots"], 10 - 3)

    def test_size_activation_writes_a_new_rule_h_activation(self):
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            package = workspace / "package"
            _build_package(package)
            model_sha = hashlib.sha256(
                (package / "model.index.json").read_bytes()
            ).hexdigest()
            plan_sha = hashlib.sha256((package / "plan.json").read_bytes()).hexdigest()
            binding = workspace / "binding.json"
            bind_model_package(package, binding, expected_model_index_sha256=model_sha)
            manifest = _write_activation(
                workspace,
                package,
                binding,
                model_sha,
                updates={
                    "io": {
                        "mode": "io-uring-direct",
                        "queue_depth": 2,
                        "register_files": True,
                        "register_buffers": "disabled",
                    }
                },
            )
            before = manifest.read_bytes()
            budget_path = workspace / "memory-budget.json"
            _write_json(budget_path, self._budget(model_sha, plan_sha))
            mem_total = OS_FLOOR_BYTES + 1000 + 4164 + 8 + 4
            result = size_activation_rule_h(
                manifest, budget_path, mem_total_bytes=mem_total
            )
            self.assertEqual(manifest.read_bytes(), before)
            self.assertEqual(result["rule_h"]["expert_slots"], 1)
            self.assertEqual(result["activation"]["expert_pools"][0]["slots"], 1)
            self.assertEqual(result["activation"]["io"]["queue_depth"], 1)
            # 176 = H1 budget minus the 4,000 B outside the loader ledger; the
            # loader's own minimum (resident + buffers + workspace + arena +
            # page table = 172) must fit it.
            self.assertEqual(
                result["activation"]["limits"]["cuda_uma_ceiling_bytes"], 176
            )
            self.assertEqual(result["loader_ledger"]["minimum_cuda_uma_bytes"], 172)
            with self.assertRaisesRegex(MirageError, "declared floor"):
                size_activation_rule_h(
                    manifest, budget_path, mem_total_bytes=mem_total - 5
                )
            _write_json(budget_path, self._budget("c" * 64, plan_sha))
            with self.assertRaisesRegex(MirageError, "another Model Package"):
                size_activation_rule_h(manifest, budget_path, mem_total_bytes=mem_total)
            _write_json(budget_path, self._budget(model_sha, "d" * 64))
            with self.assertRaisesRegex(MirageError, "another Plan"):
                size_activation_rule_h(manifest, budget_path, mem_total_bytes=mem_total)


if __name__ == "__main__":
    unittest.main()
