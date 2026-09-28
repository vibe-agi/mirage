"""Hand-worked tests at the offline command-to-report Interface."""

from __future__ import annotations

import json
import math
import random
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

from mirage.errors import MirageError
from mirage.model import Candidate, EventKey, ExpertKey, ExpertLayout, RouteEvent
from mirage.timed_prefetch_replay import (
    Advance,
    Demand,
    Prefetch,
    Release,
    replay_timed_prefetch,
)

A = ExpertKey(0, 10)
B = ExpertKey(0, 20)
C = ExpertKey(0, 30)
D = ExpertKey(0, 40)


def route(token, *keys):
    return RouteEvent(
        EventKey("r", token, keys[0].layer_id),
        (),
        frozenset(key.expert_id for key in keys),
    )


def replay(commands, **overrides):
    settings = {
        "capacity_bytes": 16,
        "service_ns": {key: 10 for key in (A, B, C, D)},
        "max_inflight_reads": 3,
        "max_prefetch_reads": 2,
        "max_prefetch_bytes": 8,
        "trace_scope": "hand-worked CPU fixture",
    }
    settings.update(overrides)
    return replay_timed_prefetch(
        commands, ExpertLayout({key: 4 for key in (A, B, C, D)}), **settings
    )


class TimedPrefetchReplayTest(unittest.TestCase):
    def test_cold_then_warm_demand_blocks_only_for_missing_materialization(self):
        cold, warm = route(0, A, B), route(1, A, B)
        report = replay([Demand(cold), Release(cold.key), Demand(warm)])
        self.assertEqual([row["wait_ns"] for row in report["demands"]], [20, 0])
        self.assertEqual([row["ready_ns"] for row in report["demands"]], [20, 20])
        self.assertEqual(report["totals"]["submitted_bytes"], 8)
        self.assertEqual(report["totals"]["completed_bytes"], 8)
        self.assertEqual(report["totals"]["demand_submitted_reads"], 2)
        self.assertEqual(report["totals"]["prefetch_submitted_reads"], 0)
        self.assertFalse(report["native_execution"])
        self.assertTrue(report["timing_model"]["assumption_only"])
        self.assertEqual(report["logical_time_ns"], 20)

    def test_prefetch_completing_at_arrival_is_ready_and_meets_zero_wait_deadline(self):
        report = replay([Prefetch((A,)), Advance(10), Demand(route(0, A), 0)])
        demand = report["demands"][0]
        self.assertEqual(demand["arrival_ns"], 10)
        self.assertEqual(demand["wait_ns"], 0)
        self.assertTrue(demand["whole_ready_at_arrival"])
        self.assertTrue(demand["deadline_met"])
        self.assertEqual(demand["loading_at_arrival"], [])
        self.assertEqual(report["totals"]["prefetch_submitted_reads"], 1)
        self.assertEqual(report["totals"]["demand_submitted_reads"], 0)
        self.assertEqual(report["totals"]["submitted_bytes"], 4)

    def test_partly_serviced_loading_coalesces_but_does_not_claim_zero_wait(self):
        report = replay([Prefetch((A,)), Advance(4), Demand(route(0, A))])
        demand = report["demands"][0]
        self.assertEqual(demand["wait_ns"], 6)
        self.assertFalse(demand["whole_ready_at_arrival"])
        self.assertEqual(demand["coalesced_reads"], 1)
        self.assertEqual(demand["submitted_reads"], 0)
        loading = demand["loading_reads_at_arrival"][0]
        self.assertEqual(loading["state"], "executing")
        self.assertEqual(loading["service_before_arrival_ns"], 4)
        self.assertEqual(loading["remaining_service_ns"], 6)
        self.assertEqual(report["totals"]["submitted_bytes"], 4)

    def test_queued_coalescence_does_not_treat_prior_queue_time_as_service(self):
        report = replay([Prefetch((A, B)), Advance(4), Demand(route(0, B))])
        demand = report["demands"][0]
        self.assertEqual(demand["wait_ns"], 16)
        loading = demand["loading_reads_at_arrival"][0]
        self.assertEqual(loading["state"], "queued")
        self.assertEqual(loading["service_before_arrival_ns"], 0)
        self.assertEqual(loading["remaining_service_ns"], 10)
        block = demand["materializations"][0]
        self.assertEqual(
            (block["submitted_ns"], block["started_ns"], block["completed_ns"]),
            (0, 10, 20),
        )
        self.assertEqual(report["totals"]["submitted_bytes"], 8)

    def test_whole_demand_deadline_is_scored_without_abandoning_absent_experts(self):
        report = replay([Prefetch((A,)), Advance(4), Demand(route(0, A, B), 15)])
        demand = report["demands"][0]
        self.assertEqual(
            (demand["ready_ns"], demand["wait_ns"], demand["deadline_ns"]), (20, 16, 19)
        )
        self.assertFalse(demand["deadline_met"])
        self.assertEqual(
            (
                demand["ready_at_arrival_bytes"],
                demand["loading_at_arrival_bytes"],
                demand["absent_at_arrival_bytes"],
            ),
            (0, 4, 4),
        )
        self.assertEqual(report["totals"]["deadline_evaluated"], 1)
        self.assertEqual(report["totals"]["deadline_met"], 0)
        self.assertEqual(report["totals"]["demand_wait_ns"], 16)
        self.assertEqual(report["totals"]["prefetch_submitted_bytes"], 4)
        self.assertEqual(report["totals"]["demand_submitted_bytes"], 4)
        self.assertEqual(report["totals"]["completed_bytes"], 8)

    def test_prefetch_budgets_skip_without_eviction_or_duplicate_reads(self):
        report = replay(
            [Prefetch((A, B, C)), Prefetch((A,)), Advance(20), Prefetch((C,))],
            capacity_bytes=8,
        )
        first = report["actions"][0]["outcomes"]
        self.assertEqual(
            [row["status"] for row in first], ["submitted", "submitted", "skipped"]
        )
        self.assertEqual(first[2]["reason"], "prefetch_read_limit")
        self.assertEqual(report["actions"][1]["outcomes"][0]["status"], "loading")
        self.assertEqual(
            report["actions"][3]["outcomes"][0]["reason"], "arena_capacity"
        )
        self.assertEqual(report["totals"]["submitted_bytes"], 8)
        self.assertEqual(report["totals"]["peak_inflight_reads"], 2)
        self.assertEqual(report["totals"]["peak_prefetch_bytes"], 8)
        disabled = replay(
            [Prefetch((A,)), Demand(route(0, A))],
            max_prefetch_reads=0,
            max_prefetch_bytes=0,
        )
        self.assertEqual(disabled["totals"]["prefetch_submitted_reads"], 0)
        self.assertEqual(disabled["demands"][0]["wait_ns"], 10)

    def test_wrong_prefetch_occupies_loading_space_until_completion_then_is_evicted(
        self,
    ):
        report = replay(
            [Prefetch((A,)), Advance(2), Demand(route(0, B))],
            capacity_bytes=4,
            max_prefetch_bytes=4,
        )
        demand = report["demands"][0]
        self.assertEqual(
            (demand["arrival_ns"], demand["ready_ns"], demand["wait_ns"]), (2, 20, 18)
        )
        self.assertEqual(demand["arena_wait_ns"], 8)
        self.assertEqual(demand["descriptor_wait_ns"], 0)
        self.assertEqual(demand["completion_wait_ns"], 10)
        self.assertEqual(demand["resource_wait_ns"], 8)
        self.assertEqual(report["totals"]["unused_prefetch_evicted_bytes"], 4)
        self.assertEqual(report["totals"]["submitted_bytes"], 8)
        evicted = [
            row for row in report["read_transitions"] if row["kind"] == "evicted"
        ]
        self.assertEqual(
            [(row["at_ns"], row["key"]["expert_id"]) for row in evicted], [(10, 10)]
        )

    def test_single_lease_requires_explicit_matching_release_while_prefetch_can_progress(
        self,
    ):
        first, second = route(0, A), route(1, B)
        before_release = [Demand(first), Prefetch((B,)), Advance(3)]
        for illegal in (Demand(second), Release(second.key)):
            with self.subTest(illegal=illegal), self.assertRaises(MirageError):
                replay([*before_release, illegal])
        report = replay([*before_release, Release(first.key), Demand(second)])
        held = report["actions"][2]["state"]
        self.assertEqual(held["pinned_bytes"], 4)
        self.assertEqual(held["loading_bytes"], 4)
        self.assertEqual(held["active_lease"]["event_key"]["token_index"], 0)
        self.assertIsNone(report["actions"][3]["state"]["active_lease"])
        self.assertEqual(report["actions"][3]["state"]["pinned_bytes"], 0)
        self.assertEqual(report["demands"][1]["wait_ns"], 7)

    def test_completion_dispatches_existing_fifo_before_same_time_new_demand(self):
        report = replay([Prefetch((A, B)), Advance(10), Demand(route(0, C))])
        self.assertEqual(report["demands"][0]["wait_ns"], 20)
        self.assertEqual(report["demands"][0]["ready_ns"], 30)
        boundary = [
            (row["kind"], row["read_id"])
            for row in report["read_transitions"]
            if row["at_ns"] == 10
        ]
        self.assertEqual(
            boundary,
            [("read_completed", 1), ("read_started", 2), ("read_submitted", 3)],
        )
        self.assertEqual(report["totals"]["submitted_bytes"], 12)

    def test_eof_does_not_drain_or_classify_pending_prefetch_as_waste_and_suffix_is_append_only(
        self,
    ):
        prefix = [Prefetch((A,)), Advance(4)]
        arrival = route(0, A)
        short = replay(prefix)
        full = replay([*prefix, Demand(arrival), Release(arrival.key)])
        self.assertEqual(short["logical_time_ns"], 4)
        self.assertEqual(short["totals"]["submitted_bytes"], 4)
        self.assertEqual(short["totals"]["completed_bytes"], 0)
        self.assertEqual(short["state"]["undemanded_loading_prefetch_bytes"], 4)
        self.assertEqual(short["totals"]["unused_prefetch_evicted_bytes"], 0)
        self.assertEqual(short["actions"], full["actions"][:2])
        self.assertEqual(
            short["read_transitions"],
            full["read_transitions"][: len(short["read_transitions"])],
        )
        self.assertEqual(full["demands"][0]["wait_ns"], 6)
        self.assertEqual(full["totals"]["completed_bytes"], 4)
        unused_ready = replay([Prefetch((A,)), Advance(10)])
        self.assertEqual(unused_ready["state"]["undemanded_ready_prefetch_bytes"], 4)
        self.assertEqual(unused_ready["totals"]["unused_prefetch_evicted_bytes"], 0)

    def test_configuration_service_table_and_initial_state_fail_closed_even_for_empty_trace(
        self,
    ):
        for name, values in (
            ("capacity_bytes", (0, -1, True, 2.5, None)),
            ("max_inflight_reads", (0, -1, True, 1.5, None, 2)),
            ("max_prefetch_reads", (-1, True, 1.5, None, 3)),
            ("max_prefetch_bytes", (-1, True, 1.5, None, 17)),
            ("trace_scope", (None, "", " \t", "a\0b", 4)),
            (
                "initial_resident",
                (
                    None,
                    1,
                    (None,),
                    ((0, 10),),
                    (A, A),
                    (ExpertKey(0, 999),),
                    (ExpertKey(True, 10),),
                ),
            ),
            (
                "service_ns",
                (
                    None,
                    [],
                    {},
                    {A: 10},
                    {**{key: 10 for key in (A, B, C, D)}, ExpertKey(1, 1): 10},
                ),
            ),
        ):
            for value in values:
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaises(MirageError),
                ):
                    replay([], **{name: value})
        for value in (0, -1, True, 1.5, math.inf, math.nan, "10", None):
            with self.subTest(service=value), self.assertRaises(MirageError):
                replay([], service_ns={A: value, B: 10, C: 10, D: 10})
        with self.assertRaises(MirageError):
            replay([], capacity_bytes=4, max_prefetch_bytes=4, initial_resident=(A, B))
        for bad_layout in (
            None,
            ExpertLayout(None),
            ExpertLayout({A: True}),
            ExpertLayout({ExpertKey(True, 10): 4}),
            ExpertLayout({A: 0}),
        ):
            with self.subTest(layout=bad_layout), self.assertRaises(MirageError):
                replay_timed_prefetch(
                    [],
                    bad_layout,
                    capacity_bytes=16,
                    service_ns={A: 10},
                    max_inflight_reads=3,
                    max_prefetch_reads=2,
                    max_prefetch_bytes=8,
                    trace_scope="fixture",
                )

    def test_commands_validate_time_keys_order_and_single_request_without_consuming_candidates(
        self,
    ):
        malformed = [
            None,
            {},
            Prefetch(None),
            Prefetch([A]),
            Prefetch((A, A)),
            Prefetch((ExpertKey(0, 999),)),
            Prefetch((ExpertKey(True, 10),)),
            Demand(None),
            Demand(RouteEvent(None, (), frozenset({10}))),
            Demand(RouteEvent(EventKey("r", 0, 0), (), frozenset())),
            Demand(RouteEvent(EventKey("r", 0, 0), (), (10, 10))),
        ]
        for value in (-1, True, 0.5, None, math.inf, math.nan, "4"):
            malformed.append(Advance(value))
            if value is not None:
                malformed.append(Demand(route(0, A), value))
        for event_key in (
            EventKey("", 0, 0),
            EventKey("a\0b", 0, 0),
            EventKey(None, 0, 0),
            EventKey("r", True, 0),
            EventKey("r", -1, 0),
            EventKey("r", 0, True),
        ):
            malformed.append(Demand(RouteEvent(event_key, (), frozenset({10}))))
        for ids in (
            frozenset({-1}),
            frozenset({True}),
            frozenset({"10"}),
            frozenset({999}),
        ):
            malformed.append(Demand(RouteEvent(EventKey("r", 0, 0), (), ids)))
        for command in malformed:
            with self.subTest(command=command), self.assertRaises(MirageError):
                replay([command])
        first = route(1, A)
        for following in (
            route(1, A),
            route(0, A),
            RouteEvent(EventKey("other", 2, 0), (), frozenset({10})),
        ):
            with self.subTest(following=following), self.assertRaises(MirageError):
                replay([Demand(first), Release(first.key), Demand(following)])
        with self.assertRaises(MirageError):
            replay([Demand(route(0, A, B, C))], capacity_bytes=8)
        with self.assertRaises(MirageError):
            replay(None)

    def test_report_binds_assumed_profile_budgets_and_unknown_initial_cost_as_plain_json(
        self,
    ):
        report = replay([], initial_resident=(B, A))
        self.assertEqual(report["kind"], "mirage-timed-prefetch-replay")
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["capacity_bytes"], 16)
        self.assertEqual(report["max_inflight_reads"], 3)
        self.assertEqual(report["max_prefetch_reads"], 2)
        self.assertEqual(report["max_prefetch_bytes"], 8)
        self.assertEqual(report["read_bytes_kind"], "modeled direct-block read")
        self.assertEqual(
            report["timing_model"]["arrival_model"], "closed_loop_compute_gaps"
        )
        self.assertEqual(
            [row["ns"] for row in report["timing_model"]["service_ns"]],
            [10, 10, 10, 10],
        )
        self.assertIsNone(report["timing_model"]["phase_breakdown_ns"])
        self.assertFalse(report["weights_read"])
        self.assertFalse(report["eof_drained"])
        self.assertFalse(report["prefetch_generation_causality_verified"])
        self.assertEqual(report["initial_resident_bytes"], 8)
        self.assertIsNone(report["initial_resident_read_bytes"])
        self.assertEqual(report["totals"]["submitted_bytes"], 0)
        self.assertEqual(report["totals"]["demands"], 0)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_demand_descriptors_are_bounded_and_wait_bins_partition_the_timeline(self):
        report = replay(
            [Demand(route(0, A, B, C))],
            max_inflight_reads=1,
            max_prefetch_reads=0,
            max_prefetch_bytes=0,
        )
        demand = report["demands"][0]
        self.assertEqual(
            (
                demand["wait_ns"],
                demand["descriptor_wait_ns"],
                demand["arena_wait_ns"],
                demand["completion_wait_ns"],
            ),
            (30, 20, 0, 10),
        )
        submitted = [
            row["at_ns"]
            for row in report["read_transitions"]
            if row["kind"] == "read_submitted"
        ]
        self.assertEqual(submitted, [0, 10, 20])
        self.assertEqual(report["totals"]["peak_inflight_reads"], 1)

    def test_variable_bytes_and_service_keep_existing_hits_protected_and_reads_origin_bound(
        self,
    ):
        sizes = ExpertLayout({A: 2, B: 3, C: 5, D: 8})
        first, last = route(0, A, B), route(1, D)
        report = replay_timed_prefetch(
            [Prefetch((A,)), Demand(first), Release(first.key), Demand(last)],
            sizes,
            capacity_bytes=10,
            service_ns={A: 7, B: 11, C: 13, D: 17},
            max_inflight_reads=3,
            max_prefetch_reads=2,
            max_prefetch_bytes=4,
            initial_resident=(C, B),
            trace_scope="variable hand-worked fixture",
        )
        self.assertEqual([row["wait_ns"] for row in report["demands"]], [7, 17])
        self.assertEqual([row["submitted_bytes"] for row in report["demands"]], [0, 8])
        self.assertEqual(report["totals"]["submitted_bytes"], 10)
        self.assertEqual(report["totals"]["prefetch_submitted_bytes"], 2)
        self.assertEqual(report["totals"]["demand_submitted_bytes"], 8)
        evicted = [
            row["key"]["expert_id"]
            for row in report["read_transitions"]
            if row["kind"] == "evicted"
        ]
        self.assertEqual(evicted, [30, 20])
        self.assertEqual(report["state"]["resident_bytes"], 10)
        self.assertEqual(report["totals"]["unused_prefetch_evicted_bytes"], 0)

    def test_ready_prefetch_does_not_touch_lru_and_full_demand_hits_precede_misses(
        self,
    ):
        skipped = replay(
            [Prefetch((B,)), Demand(route(0, A))],
            capacity_bytes=8,
            initial_resident=(C, B),
        )
        evicted = [
            row["key"]["expert_id"]
            for row in skipped["read_transitions"]
            if row["kind"] == "evicted"
        ]
        self.assertEqual(evicted, [20])
        first, mixed, final = route(0, B, C), route(1, A, B), route(2, D)
        report = replay(
            [
                Demand(first),
                Release(first.key),
                Demand(mixed),
                Release(mixed.key),
                Demand(final),
            ],
            capacity_bytes=8,
        )
        evicted = [
            row["key"]["expert_id"]
            for row in report["read_transitions"]
            if row["kind"] == "evicted"
        ]
        self.assertEqual(evicted, [30, 20])
        self.assertEqual(
            [key["expert_id"] for key in report["state"]["ready"]], [10, 40]
        )

    def test_used_prefetch_is_not_later_reclassified_as_unused_eviction(self):
        demand = route(0, A)
        report = replay(
            [
                Prefetch((A,)),
                Advance(10),
                Demand(demand),
                Release(demand.key),
                Demand(route(1, B)),
            ],
            capacity_bytes=4,
            max_prefetch_bytes=4,
        )
        self.assertEqual(report["totals"]["evicted_bytes"], 4)
        self.assertEqual(report["totals"]["unused_prefetch_evicted_bytes"], 0)

    def test_wait_delays_later_arrivals_but_never_changes_explicit_compute_gaps(self):
        first, second = route(0, A), route(1, B)
        commands = [
            Advance(4),
            Demand(first),
            Advance(3),
            Release(first.key),
            Demand(second),
        ]
        cold = replay(commands)
        hinted = replay([Prefetch((A,)), *commands])
        self.assertEqual([row["arrival_ns"] for row in cold["demands"]], [4, 17])
        self.assertEqual([row["arrival_ns"] for row in hinted["demands"]], [4, 13])
        self.assertEqual(cold["logical_time_ns"], 27)
        self.assertEqual(hinted["logical_time_ns"], 23)

    def test_candidates_are_ignored_commands_are_frozen_and_snapshots_do_not_alias(
        self,
    ):
        demand = route(0, A)
        commands = [Prefetch((A,)), Advance(4), Demand(demand), Release(demand.key)]
        before = deepcopy(commands)
        report = replay(commands)
        noisy = replace(
            demand, candidates=(Candidate(-99, math.nan), Candidate(999, math.inf))
        )
        changed = [Prefetch((A,)), Advance(4), Demand(noisy), Release(demand.key)]
        self.assertEqual(report, replay(changed))
        self.assertEqual(commands, before)
        for command, attribute, value in (
            (commands[0], "keys", (B,)),
            (commands[1], "ns", 2),
            (commands[2], "deadline_after_ns", 0),
            (commands[3], "event_key", route(1, B).key),
        ):
            with self.subTest(command=command), self.assertRaises(FrozenInstanceError):
                setattr(command, attribute, value)
        report["actions"][0]["cumulative"]["submitted_bytes"] = 999
        report["actions"][0]["state"]["loading"][0]["key"]["expert_id"] = 999
        self.assertEqual(report["totals"]["submitted_bytes"], 4)
        self.assertEqual(report["actions"][1]["cumulative"]["submitted_bytes"], 4)
        self.assertEqual(
            report["actions"][1]["state"]["loading"][0]["key"]["expert_id"], 10
        )
        self.assertEqual(
            report["demands"][0]["materializations"][0]["key"]["expert_id"], 10
        )

    def test_fixed_seed_multilayer_traces_preserve_every_prefix_and_resource_ledger(
        self,
    ):
        rng = random.Random(20260907)
        keys = (A, B, C, D, ExpertKey(2, 10), ExpertKey(2, 20))
        sizes = ExpertLayout(dict.fromkeys(keys, 4))
        service = {key: index * 2 + 3 for index, key in enumerate(keys)}
        for scenario in range(32):
            capacity = rng.choice((4, 8, 12, 16))
            read_limit = rng.randint(1, 4)
            settings = {
                "capacity_bytes": capacity,
                "service_ns": service,
                "max_inflight_reads": read_limit,
                "max_prefetch_reads": rng.randrange(read_limit),
                "max_prefetch_bytes": rng.randint(0, capacity),
                "initial_resident": tuple(
                    rng.sample(keys, rng.randint(0, capacity // 4))
                ),
                "trace_scope": "fixed-seed multilayer metadata fixture",
            }
            commands = []
            for token in range(4):
                candidates = keys[:4] if rng.randrange(2) == 0 else keys[4:]
                selected = tuple(
                    rng.sample(
                        candidates, rng.randint(1, min(len(candidates), capacity // 4))
                    )
                )
                event = route(token, *selected)
                commands.extend(
                    [
                        Prefetch(tuple(rng.sample(keys, rng.randint(0, 3)))),
                        Advance(rng.randint(0, 12)),
                        Demand(event, rng.choice((None, 0, 5, 20))),
                        Prefetch(tuple(rng.sample(keys, rng.randint(0, 3)))),
                        Advance(rng.randint(0, 12)),
                        Release(event.key),
                    ]
                )
            original = deepcopy((commands, sizes, settings))
            full = replay_timed_prefetch(commands, sizes, **settings)
            for length in range(len(commands) + 1):
                with self.subTest(scenario=scenario, prefix=length):
                    part = replay_timed_prefetch(
                        iter(commands[:length]), sizes, **settings
                    )
                    self.assertEqual(part["actions"], full["actions"][:length])
                    self.assertEqual(
                        part["demands"], full["demands"][: len(part["demands"])]
                    )
                    self.assertEqual(
                        part["read_transitions"],
                        full["read_transitions"][: len(part["read_transitions"])],
                    )
            for action in full["actions"]:
                total, state = action["cumulative"], action["state"]
                self.assertEqual(
                    total["submitted_bytes"] - total["completed_bytes"],
                    state["inflight_bytes"],
                )
                self.assertEqual(
                    total["submitted_reads"] - total["completed_reads"],
                    state["inflight_reads"],
                )
                self.assertEqual(
                    total["prefetch_submitted_bytes"]
                    - total["prefetch_completed_bytes"],
                    state["inflight_prefetch_bytes"],
                )
                self.assertEqual(state["loading_bytes"], state["inflight_bytes"])
                self.assertEqual(
                    state["resident_bytes"],
                    state["ready_bytes"] + state["loading_bytes"],
                )
                self.assertEqual(
                    state["resident_bytes"],
                    full["initial_resident_bytes"]
                    + total["submitted_bytes"]
                    - total["evicted_bytes"],
                )
                for operation in ("submitted", "completed"):
                    self.assertEqual(
                        total[operation + "_bytes"],
                        total["prefetch_" + operation + "_bytes"]
                        + total["demand_" + operation + "_bytes"],
                    )
                self.assertLessEqual(state["resident_bytes"], capacity)
                self.assertLessEqual(state["inflight_reads"], read_limit)
                self.assertLessEqual(
                    state["inflight_prefetch_reads"], settings["max_prefetch_reads"]
                )
                self.assertLessEqual(
                    state["inflight_prefetch_bytes"], settings["max_prefetch_bytes"]
                )
                if state["active_lease"] is not None:
                    self.assertEqual(
                        state["pinned_bytes"], 4 * len(state["active_lease"]["keys"])
                    )
            for demand in full["demands"]:
                self.assertEqual(
                    demand["wait_ns"],
                    demand["resource_wait_ns"] + demand["completion_wait_ns"],
                )
                self.assertEqual(
                    demand["resource_wait_ns"],
                    demand["arena_wait_ns"] + demand["descriptor_wait_ns"],
                )
            self.assertEqual((commands, sizes, settings), original)
            json.dumps(full, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
