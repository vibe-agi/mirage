"""Offline trace-to-report tests; no weights, Runtime or timing are simulated."""

from __future__ import annotations

import json
import math
import unittest
from copy import deepcopy
from dataclasses import replace

from mirage.causal_replay import replay_retention
from mirage.errors import MirageError
from mirage.model import Candidate, EventKey, ExpertKey, ExpertLayout, RouteEvent


def event(request, token, layer, *experts):
    return RouteEvent(EventKey(request, token, layer), (), frozenset(experts))


def layout(*entries):
    return ExpertLayout(
        {ExpertKey(layer_id, expert_id): size for layer_id, expert_id, size in entries}
    )


def keys(*pairs):
    return [
        {"layer_id": layer_id, "expert_id": expert_id} for layer_id, expert_id in pairs
    ]


class CausalReplayTest(unittest.TestCase):
    def test_empty_replay_keeps_initial_state_without_inventing_a_request_or_read(self):
        sizes = layout((0, 0, 7))
        for policy in ("lru", "decayed_frequency"):
            with self.subTest(policy=policy):
                report = replay_retention(
                    iter(()),
                    sizes,
                    capacity_bytes=7,
                    policy=policy,
                    initial_resident=(ExpertKey(0, 0),),
                    trace_scope="empty-fixture",
                )
                self.assertEqual(report["events"], [])
                self.assertEqual(report["final_resident"], keys((0, 0)))
                self.assertEqual(report["initial_resident_bytes"], 7)
                self.assertIsNone(report["initial_resident_read_bytes"])
                self.assertEqual(report["totals"]["peak_resident_bytes"], 7)
                self.assertTrue(
                    all(
                        value == 0
                        for name, value in report["totals"].items()
                        if name != "peak_resident_bytes"
                    )
                )
                json.dumps(report, allow_nan=False)

    def test_cold_then_warm_demand_accounts_only_modeled_missing_blocks(self):
        report = replay_retention(
            [event("r", 0, 0, 10, 20), event("r", 1, 0, 20, 10)],
            layout((0, 10, 4), (0, 20, 4)),
            capacity_bytes=8,
            trace_scope="synthetic-unit-fixture",
        )
        self.assertEqual(report["kind"], "mirage-causal-retention-replay")
        self.assertEqual(report["schema_version"], 1)
        self.assertFalse(report["native_execution"])
        self.assertIsNone(report["timing_model"])
        self.assertEqual(report["read_bytes_kind"], "modeled direct-block read")
        cold, warm = report["events"]
        self.assertEqual(cold["misses"], keys((0, 10), (0, 20)))
        self.assertEqual(cold["hits"], [])
        self.assertEqual(warm["hits"], keys((0, 10), (0, 20)))
        self.assertEqual(warm["misses"], [])
        self.assertEqual(
            [row["modeled_read_bytes"] for row in report["events"]], [8, 0]
        )
        self.assertEqual([row["resident_bytes"] for row in report["events"]], [8, 8])
        self.assertEqual(report["totals"]["modeled_read_bytes"], 8)
        self.assertEqual(report["totals"]["demand_bytes"], 16)
        self.assertEqual(report["totals"]["hit_experts"], 2)
        self.assertEqual(report["totals"]["miss_experts"], 2)
        self.assertEqual(report["totals"]["full_hit_events"], 1)
        json.dumps(report, allow_nan=False)

    def test_all_hits_are_protected_and_new_misses_are_more_recent_than_hits(self):
        report = replay_retention(
            [event("r", 0, 0, 10, 20), event("r", 1, 0, 40)],
            layout((0, 10, 4), (0, 20, 4), (0, 30, 4), (0, 40, 4)),
            capacity_bytes=8,
            initial_resident=(ExpertKey(0, 30), ExpertKey(0, 20)),
            trace_scope="synthetic-unit-fixture",
        )
        mixed, following = report["events"]
        self.assertEqual(mixed["hits"], keys((0, 20)))
        self.assertEqual(mixed["misses"], keys((0, 10)))
        self.assertEqual(mixed["evicted"], keys((0, 30)))
        self.assertEqual(following["evicted"], keys((0, 20)))
        self.assertEqual(report["totals"]["modeled_read_bytes"], 8)
        self.assertEqual(report["totals"]["evicted_experts"], 2)
        self.assertEqual(report["final_resident"], keys((0, 10), (0, 40)))

    def test_initial_residency_is_not_reinstalled_after_request_reset(self):
        events = [event("a", 0, 0, 10), event("b", 0, 0, 10)]
        sizes = layout((0, 10, 4))
        reset = replay_retention(
            events,
            sizes,
            capacity_bytes=4,
            initial_resident=(ExpertKey(0, 10),),
            trace_scope="fixture",
        )
        self.assertEqual([row["modeled_read_bytes"] for row in reset["events"]], [0, 4])
        self.assertTrue(reset["events"][1]["cache_reset"])
        self.assertEqual(reset["events"][1]["resident_bytes_before"], 0)
        self.assertEqual(reset["events"][1]["reset_removed"], keys((0, 10)))
        self.assertEqual(reset["totals"]["reset_removed_bytes"], 4)
        self.assertEqual(reset["totals"]["cache_resets"], 1)
        self.assertEqual(reset["totals"]["evicted_experts"], 0)
        self.assertIsNone(reset["initial_resident_read_bytes"])
        carried = replay_retention(
            events,
            sizes,
            capacity_bytes=4,
            initial_resident=(ExpertKey(0, 10),),
            reset_cache_between_requests=False,
            trace_scope="fixture",
        )
        self.assertEqual(
            [row["modeled_read_bytes"] for row in carried["events"]], [0, 0]
        )
        self.assertFalse(carried["events"][1]["cache_reset"])
        self.assertEqual(carried["totals"]["cache_resets"], 0)

    def test_supplied_order_is_preserved_and_requests_cannot_interleave_or_recur(self):
        sizes = layout((0, 10, 4), (1, 10, 4))
        ordered = [event("z", 0, 1, 10), event("z", 1, 0, 10), event("a", 0, 0, 10)]
        report = replay_retention(
            iter(ordered), sizes, capacity_bytes=8, trace_scope="fixture"
        )
        self.assertEqual(
            [row["request_id"] for row in report["events"]], ["z", "z", "a"]
        )
        self.assertEqual(
            [(row["token_index"], row["layer_id"]) for row in report["events"]],
            [(0, 1), (1, 0), (0, 0)],
        )
        for malformed in (
            [event("r", 0, 0, 10), event("r", 0, 0, 10)],
            [event("r", 1, 0, 10), event("r", 0, 1, 10)],
            [event("r", 0, 1, 10), event("r", 0, 0, 10)],
            [event("a", 0, 0, 10), event("b", 0, 0, 10), event("a", 1, 0, 10)],
        ):
            with self.subTest(malformed=malformed), self.assertRaises(MirageError):
                replay_retention(
                    malformed, sizes, capacity_bytes=8, trace_scope="fixture"
                )

    def test_decayed_frequency_can_keep_an_older_but_frequently_used_expert(self):
        events = [
            event("r", token, 0, expert)
            for token, expert in enumerate((10, 10, 10, 20, 30))
        ]
        sizes = layout((0, 10, 1), (0, 20, 1), (0, 30, 1))
        lru = replay_retention(events, sizes, capacity_bytes=2, trace_scope="fixture")
        frequency = replay_retention(
            events,
            sizes,
            capacity_bytes=2,
            policy="decayed_frequency",
            decay=1.0,
            trace_scope="fixture",
        )
        self.assertEqual(lru["events"][-1]["evicted"], keys((0, 10)))
        self.assertEqual(frequency["events"][-1]["evicted"], keys((0, 20)))
        self.assertEqual(
            frequency["events"][-1]["history"],
            {
                "layer_events_before": 4,
                "layer_events_after": 5,
                "decayed_opportunities_before": 4.0,
                "decayed_opportunities_after": 5.0,
            },
        )
        self.assertEqual(frequency["heat_model"]["update"], "after materialization")

    def test_invalid_configuration_and_initial_state_are_rejected(self):
        events = [event("r", 0, 0, 10)]
        sizes = layout((0, 10, 4), (0, 20, 4))
        for name, values in (
            ("capacity_bytes", (0, -1, True, 1.5, "4", None)),
            ("policy", ("unknown", "LRU", None, True)),
            ("decay", (0, -0.1, 1.1, math.inf, math.nan, True, ".99", None)),
            ("reset_cache_between_requests", (0, 1, None, "yes")),
            ("trace_scope", (None, "", " \t", 1, [])),
            (
                "initial_resident",
                (
                    None,
                    1,
                    (None,),
                    ((0, 10),),
                    (ExpertKey(0, True),),
                    (ExpertKey(-1, 10),),
                    (ExpertKey(0, 30),),
                    (ExpertKey(0, 10), ExpertKey(0, 10)),
                    (ExpertKey(0, 10), ExpertKey(0, 20)),
                ),
            ),
        ):
            for value in values:
                config = {"capacity_bytes": 4, "trace_scope": "fixture", name: value}
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaises(MirageError),
                ):
                    replay_retention(events, sizes, **config)

    def test_invalid_route_fields_and_undeclared_or_oversized_demands_are_rejected(
        self,
    ):
        sizes = layout((0, 10, 4), (0, 20, 5))
        malformed = [
            None,
            {},
            RouteEvent(None, (), frozenset({10})),
            event("r", 0, 0),
            event("", 0, 0, 10),
            event(" \t", 0, 0, 10),
            event(True, 0, 0, 10),
            event("r\0x", 0, 0, 10),
            event("r", -1, 0, 10),
            event("r", True, 0, 10),
            event("r", 0.5, 0, 10),
            event("r", 0, -1, 10),
            event("r", 0, True, 10),
            event("r", 0, 0, True),
            event("r", 0, 0, -1),
            event("r", 0, 0, "10"),
            event("r", 0, 0, 30),
            event("r", 0, 0, 10, 20),
            RouteEvent(EventKey("r", 0, 0), (), (10, 10)),
        ]
        for value in malformed:
            with self.subTest(value=value), self.assertRaises(MirageError):
                replay_retention(
                    [value], sizes, capacity_bytes=8, trace_scope="fixture"
                )
        with self.assertRaises(MirageError):
            replay_retention(None, sizes, capacity_bytes=8, trace_scope="fixture")

    def test_layout_validates_every_declared_key_and_byte_size(self):
        values = [None, {}, ExpertLayout(None), ExpertLayout([])]
        for key in (
            (0, 20),
            ExpertKey(-1, 20),
            ExpertKey(True, 20),
            ExpertKey(0, -1),
            ExpertKey(0, True),
        ):
            values.append(ExpertLayout({ExpertKey(0, 10): 4, key: 4}))
        for size in (0, -1, True, 1.5, "4", None):
            values.append(ExpertLayout({ExpertKey(0, 10): 4, ExpertKey(0, 20): size}))
        values.append(ExpertLayout({ExpertKey(0, 10): 4}, target_id=10))
        for value in values:
            with self.subTest(value=value), self.assertRaises(MirageError):
                replay_retention(
                    [event("r", 0, 0, 10)],
                    value,
                    capacity_bytes=8,
                    trace_scope="fixture",
                )

    def test_frequency_updates_only_after_materialization_decision(self):
        report = replay_retention(
            [event("r", 0, 1, 20), event("r", 1, 0, 10), event("r", 2, 0, 30)],
            layout((0, 10, 1), (0, 30, 1), (1, 20, 1)),
            capacity_bytes=2,
            policy="decayed_frequency",
            decay=0.5,
            trace_scope="fixture",
        )
        # Before the third demand both prior per-layer frequencies are 1.0, so
        # the older layer-1 Expert loses. Prematurely updating layer 0 would
        # lower Expert 10 to 1/3 and incorrectly evict it instead.
        self.assertEqual(report["events"][2]["evicted"], keys((1, 20)))
        self.assertEqual(
            report["events"][2]["history"],
            {
                "layer_events_before": 1,
                "layer_events_after": 2,
                "decayed_opportunities_before": 1.0,
                "decayed_opportunities_after": 1.5,
            },
        )

    def test_frequency_clock_and_opportunity_denominator_are_per_layer(self):
        sizes = layout((0, 10, 1), (0, 30, 1), (1, 20, 1), (2, 40, 1))
        interleaved_layers = [
            event("r", 0, 1, 20),
            event("r", 1, 0, 10),
            event("r", 1, 1, 20),
            event("r", 2, 1, 20),
            event("r", 3, 0, 30),
        ]
        report = replay_retention(
            interleaved_layers,
            sizes,
            capacity_bytes=2,
            policy="decayed_frequency",
            decay=0.5,
            trace_scope="fixture",
        )
        self.assertEqual(report["events"][-1]["history"]["layer_events_before"], 1)
        self.assertEqual(
            report["events"][-1]["history"]["decayed_opportunities_before"], 1.0
        )
        different_opportunities = [
            event("r", 0, 0, 10),
            event("r", 1, 0, 10),
            event("r", 2, 0, 10),
            event("r", 2, 1, 20),
            event("r", 3, 2, 40),
        ]
        normalized = replay_retention(
            different_opportunities,
            sizes,
            capacity_bytes=2,
            policy="decayed_frequency",
            decay=1,
            trace_scope="fixture",
        )
        # 3/3 and 1/1 are equally hot. Raw counts would evict Expert 20;
        # normalized frequency must break the tie by recency, evicting 10.
        self.assertEqual(normalized["events"][-1]["evicted"], keys((0, 10)))

    def test_decay_changes_retention_and_heat_survives_eviction_within_a_request(self):
        sizes = layout((0, 10, 1), (0, 20, 1), (0, 30, 1), (0, 40, 1))
        recent = [
            event("r", token, 0, expert)
            for token, expert in enumerate((10, 10, 10, 20, 30))
        ]
        decayed = replay_retention(
            recent,
            sizes,
            capacity_bytes=2,
            policy="decayed_frequency",
            decay=0.5,
            trace_scope="fixture",
        )
        self.assertEqual(decayed["events"][-1]["evicted"], keys((0, 10)))
        self.assertEqual(
            decayed["events"][-1]["history"]["decayed_opportunities_before"], 1.875
        )
        reloaded = [
            event("r", 0, 0, 10),
            event("r", 1, 0, 10),
            event("r", 2, 0, 10),
            event("r", 3, 0, 20),
            event("r", 4, 0, 20),
            event("r", 5, 0, 20, 30),
            event("r", 6, 0, 10),
            event("r", 7, 0, 40),
        ]
        retained_history = replay_retention(
            reloaded,
            sizes,
            capacity_bytes=2,
            policy="decayed_frequency",
            decay=1,
            trace_scope="fixture",
        )
        self.assertEqual(retained_history["events"][5]["evicted"], keys((0, 10)))
        self.assertEqual(retained_history["events"][6]["evicted"], keys((0, 30)))
        self.assertEqual(retained_history["events"][7]["evicted"], keys((0, 20)))

    def test_request_heat_resets_even_when_cache_is_carried(self):
        events = [
            event("a", token, 0, expert)
            for token, expert in enumerate((10, 10, 10, 20))
        ]
        events.append(event("b", 100, 0, 30))
        sizes = layout((0, 10, 1), (0, 20, 1), (0, 30, 1))
        for reset in (False, True):
            with self.subTest(reset=reset):
                report = replay_retention(
                    events,
                    sizes,
                    capacity_bytes=2,
                    policy="decayed_frequency",
                    decay=1,
                    reset_cache_between_requests=reset,
                    trace_scope="fixture",
                )
                last = report["events"][-1]
                self.assertEqual(last["history"]["layer_events_before"], 0)
                self.assertEqual(last["history"]["decayed_opportunities_before"], 0.0)
                self.assertEqual(last["evicted"], [] if reset else keys((0, 10)))
                self.assertEqual(last["resident_bytes_before"], 0 if reset else 2)

    def test_byte_capacity_and_initial_ties_do_not_depend_on_input_set_order(self):
        sizes = layout((0, 10, 2), (0, 20, 3), (0, 30, 5), (0, 40, 8))
        initial = (ExpertKey(0, 30), ExpertKey(0, 10), ExpertKey(0, 20))
        for policy in ("lru", "decayed_frequency"):
            with self.subTest(policy=policy):
                report = replay_retention(
                    [event("r", 0, 0, 40)],
                    sizes,
                    capacity_bytes=10,
                    policy=policy,
                    initial_resident=initial,
                    trace_scope="fixture",
                )
                reordered = replay_retention(
                    [event("r", 0, 0, 40)],
                    sizes,
                    capacity_bytes=10,
                    policy=policy,
                    initial_resident=reversed(initial),
                    trace_scope="fixture",
                )
                self.assertEqual(report, reordered)
                self.assertEqual(
                    report["events"][0]["evicted"], keys((0, 10), (0, 20), (0, 30))
                )
                self.assertEqual(report["events"][0]["evicted_bytes"], 10)
                self.assertEqual(report["totals"]["modeled_read_bytes"], 8)
                self.assertEqual(report["events"][0]["resident_bytes"], 8)
                self.assertEqual(report["totals"]["peak_resident_bytes"], 10)

    def test_every_legal_future_suffix_leaves_the_event_prefix_unchanged(self):
        events = [
            event("z", 0, 0, 10, 20),
            event("z", 0, 1, 30),
            event("z", 1, 0, 10),
            event("z", 2, 0, 40),
            event("a", 0, 1, 30),
            event("a", 1, 0, 20, 40),
        ]
        sizes = layout((0, 10, 4), (0, 20, 4), (0, 40, 4), (1, 20, 4), (1, 30, 4))
        initial = (ExpertKey(0, 20), ExpertKey(1, 20))
        for policy in ("lru", "decayed_frequency"):
            for reset in (False, True):
                config = {
                    "capacity_bytes": 8,
                    "policy": policy,
                    "decay": 0.5,
                    "initial_resident": initial,
                    "reset_cache_between_requests": reset,
                    "trace_scope": "fixture",
                }
                full = replay_retention(events, sizes, **config)
                for length in range(len(events) + 1):
                    with self.subTest(policy=policy, reset=reset, length=length):
                        prefix = replay_retention(events[:length], sizes, **config)
                        self.assertEqual(full["events"][:length], prefix["events"])

    def test_candidates_are_ignored_and_inputs_and_prior_counter_snapshots_are_not_mutated(
        self,
    ):
        events = [event("r", 0, 0, 10), event("r", 1, 0, 20), event("r", 2, 0, 10)]
        sizes = ExpertLayout(
            {ExpertKey(0, 10): 4, ExpertKey(0, 20): 4}, target_id="declared-fixture"
        )
        initial = [ExpertKey(0, 20), ExpertKey(0, 10)]
        before = deepcopy((events, sizes, initial))
        unrelated_evidence = [
            replace(
                row, candidates=(Candidate(-99, math.nan), Candidate(999, math.inf))
            )
            for row in events
        ]
        for policy in ("lru", "decayed_frequency"):
            report = replay_retention(
                events,
                sizes,
                capacity_bytes=8,
                policy=policy,
                initial_resident=initial,
                trace_scope="fixture",
            )
            ignored = replay_retention(
                unrelated_evidence,
                sizes,
                capacity_bytes=8,
                policy=policy,
                initial_resident=initial,
                trace_scope="fixture",
            )
            self.assertEqual(report, ignored)
            self.assertEqual(
                report["declared_model_metadata"]["target_id"], "declared-fixture"
            )
            json.dumps(report, allow_nan=False)
            self.assertEqual(
                [row["cumulative"]["events"] for row in report["events"]], [1, 2, 3]
            )
            report["events"][0]["cumulative"]["events"] = 99
            self.assertEqual(report["events"][1]["cumulative"]["events"], 2)
            self.assertEqual(report["totals"]["events"], 3)
        self.assertEqual((events, sizes, initial), before)

    def test_byte_and_expert_accounting_conserve_residency_across_eviction_and_reset(
        self,
    ):
        sizes = layout((0, 0, 2), (0, 1, 3), (0, 2, 5), (1, 0, 4))
        events = [
            event("a", 0, 0, 0, 1),
            event("a", 1, 0, 1, 2),
            event("a", 1, 1, 0),
            event("b", 0, 0, 0, 2),
        ]
        for policy in ("lru", "decayed_frequency"):
            for reset in (True, False):
                with self.subTest(policy=policy, reset=reset):
                    report = replay_retention(
                        events,
                        sizes,
                        capacity_bytes=8,
                        policy=policy,
                        initial_resident=(ExpertKey(1, 0),),
                        reset_cache_between_requests=reset,
                        trace_scope="fixture",
                    )
                    prior_bytes, prior_count = 4, 1
                    for row in report["events"]:
                        self.assertEqual(
                            row["demand_bytes"], row["hit_bytes"] + row["miss_bytes"]
                        )
                        self.assertEqual(row["modeled_read_bytes"], row["miss_bytes"])
                        self.assertEqual(
                            row["resident_bytes_before"],
                            prior_bytes - row["reset_removed_bytes"],
                        )
                        self.assertEqual(
                            row["resident_bytes"],
                            prior_bytes
                            - row["reset_removed_bytes"]
                            - row["evicted_bytes"]
                            + row["modeled_read_bytes"],
                        )
                        self.assertEqual(
                            row["resident_count"],
                            prior_count
                            - len(row["reset_removed"])
                            - len(row["evicted"])
                            + len(row["misses"]),
                        )
                        self.assertLessEqual(row["resident_bytes"], 8)
                        self.assertEqual(
                            len(row["demand"]), len(row["hits"]) + len(row["misses"])
                        )
                        cumulative = row["cumulative"]
                        self.assertEqual(
                            cumulative["demand_experts"],
                            cumulative["hit_experts"] + cumulative["miss_experts"],
                        )
                        self.assertEqual(
                            cumulative["demand_bytes"],
                            cumulative["hit_bytes"] + cumulative["modeled_read_bytes"],
                        )
                        prior_bytes, prior_count = (
                            row["resident_bytes"],
                            row["resident_count"],
                        )
                    self.assertEqual(
                        report["totals"], report["events"][-1]["cumulative"]
                    )
                    self.assertEqual(prior_count, len(report["final_resident"]))


if __name__ == "__main__":
    unittest.main()
