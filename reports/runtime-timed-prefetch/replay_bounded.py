"""Fixed arbitrary timing-assumption sensitivity; not measured inference speed.

Use --self-test for the caller's hand case, or --output /new/empty-parent/run
for all 18 fixed cells. Full replay reports and summary are new artifacts;
the original source manifest, trace and previous receipts are never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import signal
import struct
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mirage.io_reader import BufferedPreadReader
from mirage.model import EventKey, ExpertKey, ExpertLayout, RouteEvent
from mirage.timed_prefetch_replay import (
    Advance,
    Demand,
    Prefetch,
    Release,
    replay_timed_prefetch,
)

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "reports/runtime-causal-retention"
MANIFEST_SHA = "71e284692d9e52a110280d248987544b8ff9f107bac4d2ebe48b26d23bfd610b"
SOURCE_PINS = {
    "src/mirage/timed_prefetch_replay.py": "b77d9dad0f1cbdd29440bfa6e1e4901c6866a4b0e8ffe8f13f02a56076fd7b11",
    "src/mirage/io_reader.py": "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
    "src/mirage/model.py": "19362557b28a0a7c234567511728af4fb4c0ffedcc641a7a134239af6ffa037f",
    "src/mirage/errors.py": "2520de54bceb890a4e419c2c82bbbab1b7d0d74db76d35e35ddd8b3c07c4f2d3",
}
BLOCK_BYTES = 38_043_648
ARTIFACT_PINS = {
    "events.jsonl": (
        75_292,
        "2ce4c080ada4a49f2d362392bbc6bd4fb25ddda95eba082d8ae4021ecbfdb570",
    ),
    "layout.json": (
        57_995,
        "d94b7f847ddbf2c11b6778d249f561ff8c55765ee103472345e4701c5b962c35",
    ),
}
OUTPUT_LIMIT = 256 * 1024 * 1024
SUMMARY_RESERVE = 64 * 1024
CPU_LIMIT = 180
CPU_WORK_LIMIT = 175
CAPACITIES = (16, 32, 128)
GAPS_NS = (0, 1_000_000, 10_000_000)
STRATEGIES = ("none", "same_layer_last_observed")
SERVICE_NS = 1_000_000


class BudgetStop(RuntimeError):
    """A conservative CPU or file-byte guard stopped the fixed grid."""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read_bounded(path, *, expected_sha=None, expected_bytes=None):
    reader = BufferedPreadReader(path)
    try:
        size = reader.identity.size
        require(0 <= size <= 4 * 1024 * 1024, "input exceeds metadata bound")
        if expected_bytes is not None:
            require(size == expected_bytes, f"input byte count differs: {path.name}")
        payload = reader.read_exact(0, size, str(path)) if size else b""
        reader.verify_unchanged()
    finally:
        reader.close()
    if expected_sha is not None:
        require(sha(payload) == expected_sha, f"input identity differs: {path.name}")
    return payload


def verify_sources():
    for name, expected in SOURCE_PINS.items():
        read_bounded(REPO / name, expected_sha=expected)


def load_inputs():
    raw = read_bounded(
        SOURCE / "source-manifest.json",
        expected_sha=MANIFEST_SHA,
        expected_bytes=87_133,
    )
    manifest = json.loads(raw)
    require(
        manifest["phase"] == "supplied_tokens"
        and manifest["timing_available"] is False,
        "frozen source phase or timing scope differs",
    )
    require(
        manifest["moe_layers"] == [3, 4, 5, 6] and manifest["position_count"] == 65,
        "frozen source extent differs",
    )
    require(
        manifest["capture"] == "first"
        and manifest["generated_tokens"] is False
        and manifest["full_model"] is False,
        "frozen capture claim differs",
    )
    require(
        manifest["target"]["revision"] == "187fb9fff6319062325ff825627ef6db084d9bc6",
        "Target revision differs",
    )
    require(len(manifest["artifacts"]) == 2, "export artifact closure differs")
    payloads = {}
    for artifact in manifest["artifacts"]:
        name = artifact["file"]
        require(
            name in ARTIFACT_PINS and name not in payloads,
            "unexpected or duplicate artifact",
        )
        size, digest = ARTIFACT_PINS[name]
        require(
            (artifact["bytes"], artifact["sha256"]) == (size, digest),
            "manifest artifact pin differs",
        )
        payloads[name] = read_bounded(
            SOURCE / name, expected_sha=digest, expected_bytes=size
        )
    basis = manifest["layout_basis"]
    require(
        basis["oracle_file"] == "reports/glm53-753b-layer3-expert0-package-oracle.json",
        "layout oracle path differs",
    )
    read_bounded(
        REPO / basis["oracle_file"],
        expected_sha=basis["oracle_sha256"],
        expected_bytes=3016,
    )
    require(
        basis["bytes_per_expert"] == BLOCK_BYTES
        and basis["capture_sha_is_not_weight_sha"] is True,
        "declared layout geometry or provenance differs",
    )

    # Parse the SAME verified bytes; do not hash and then reopen by pathname.
    layout_json = json.loads(payloads["layout.json"])
    sizes = {
        ExpertKey(item["layer_id"], item["expert_id"]): item["resident_bytes"]
        for item in layout_json["experts"]
    }
    expected = {
        ExpertKey(layer, expert): BLOCK_BYTES
        for layer in (3, 4, 5, 6)
        for expert in range(256)
    }
    require(
        len(layout_json["experts"]) == 1024 and sizes == expected,
        "layout domain differs",
    )
    rows = [json.loads(line) for line in payloads["events.jsonl"].splitlines()]
    require(len(rows) == 260 and len(manifest["routes"]) == 260, "route count differs")
    events = []
    for index, (row, captured) in enumerate(zip(rows, manifest["routes"])):
        token, layer = index // 4, 3 + index % 4
        require(
            (row["request_id"], row["token_index"], row["layer_id"])
            == (manifest["request_id"], token, layer),
            "event order or identity differs",
        )
        require(
            (
                captured["token_index"],
                captured["layer_id"],
                captured["shape"],
                captured["dtype"],
            )
            == (token, layer, [1, 8], "I32"),
            "captured route metadata differs",
        )
        ids = captured["ordered_expert_ids"]
        require(
            len(ids) == 8
            and len(set(ids)) == 8
            and all(type(value) is int and 0 <= value < 256 for value in ids),
            "captured route IDs differ",
        )
        require(
            sha(struct.pack("<8i", *ids)) == captured["sha256"],
            "captured ID bytes differ from manifest digest",
        )
        require(
            row["selected_expert_ids"] == sorted(ids),
            "export Demand differs from captured IDs",
        )
        # Artificial candidate order/scores are deliberately not consumed.
        events.append(
            RouteEvent(
                EventKey(row["request_id"], token, layer),
                (),
                frozenset(row["selected_expert_ids"]),
            )
        )
    target = layout_json["target"]
    require(
        target["id"] == manifest["target"]["model_id"], "layout Target identity differs"
    )
    layout = ExpertLayout(
        sizes, target_id=target["id"], target_sha256=target.get("sha256", "")
    )
    binding = {
        "source_manifest_file": "reports/runtime-causal-retention/source-manifest.json",
        "source_manifest_sha256": MANIFEST_SHA,
        "artifacts": manifest["artifacts"],
        "target": manifest["target"],
        "source_receipt": manifest["source_receipt"],
        "source_archive": manifest["source_archive"],
        "raw_worker_archive_reverified": False,
        "exported_metadata_reverified": True,
        "layout_basis": basis,
        "phase": "supplied_tokens",
        "moe_layers": [3, 4, 5, 6],
        "positions": 65,
        "events": 260,
        "expert_demands": 2080,
        "independent_capture_count": 1,
        "decode_trace": False,
        "full_model": False,
        "timing_available": False,
    }
    return tuple(events), layout, binding


def event_key(key):
    return {
        "request_id": key.request_id,
        "token_index": key.token_index,
        "layer_id": key.layer_id,
    }


def commands_for(events, strategy, gap_ns, audit):
    require(
        strategy in ("none", "same_layer_last_observed"), "unknown fixed-grid strategy"
    )
    history = {}
    for index, event in enumerate(events):
        # The current layer is a known schedule coordinate, not routing evidence.
        previous = history.get(event.key.layer_id) if strategy != "none" else None
        keys = () if previous is None else previous[1]
        audit.append(
            {
                "event_index": index,
                "demand": event_key(event.key),
                "source_released_event": None
                if previous is None
                else event_key(previous[0]),
                "prefetch_keys": [
                    {"layer_id": key.layer_id, "expert_id": key.expert_id}
                    for key in keys
                ],
            }
        )
        yield Prefetch(keys)
        yield Advance(gap_ns)
        yield Demand(event)
        yield Release(event.key)
        # The replayer asks for this next command only AFTER Release succeeded.
        history[event.key.layer_id] = (
            event.key,
            tuple(
                sorted(
                    ExpertKey(event.key.layer_id, value)
                    for value in event.selected_expert_ids
                )
            ),
        )


def dry_case():
    class GuardedRoute:
        def __init__(self, key, ids):
            self.key, self.ids, self.released = key, ids, False

        @property
        def selected_expert_ids(self):
            require(self.released, "caller inspected current IDs before Release")
            return frozenset(self.ids)

    a, b, c = ExpertKey(3, 10), ExpertKey(4, 20), ExpertKey(3, 30)
    rows = [
        GuardedRoute(EventKey("dry", 0, 3), (10,)),
        GuardedRoute(EventKey("dry", 0, 4), (20,)),
        GuardedRoute(EventKey("dry", 1, 3), (30,)),
        GuardedRoute(EventKey("dry", 2, 3), (10,)),
    ]
    iterator = commands_for(rows, "same_layer_last_observed", 5, [])
    for row, expected in zip(rows, ((), (), (a,), (c,))):
        require(
            next(iterator) == Prefetch(expected),
            "last-observed hints or layer isolation differ",
        )
        require(next(iterator) == Advance(5), "compute gap ordering differs")
        require(next(iterator).route is row, "Demand must use the actual current route")
        require(
            next(iterator) == Release(row.key), "Release must precede history update"
        )
        row.released = True
    require(next(iterator, None) is None, "unexpected command after last Release")
    real = [RouteEvent(row.key, (), frozenset(row.ids)) for row in rows]
    results = []
    for strategy in ("none", "same_layer_last_observed"):
        audit = []
        report = replay_timed_prefetch(
            commands_for(real, strategy, 5, audit),
            ExpertLayout({a: 4, b: 4, c: 4}),
            capacity_bytes=8,
            service_ns={a: 10, b: 10, c: 10},
            max_inflight_reads=2,
            max_prefetch_reads=1,
            max_prefetch_bytes=4,
            initial_resident=(),
            trace_scope="caller hand-worked synthetic fixture",
        )
        require(
            [item["ready_ns"] for item in report["demands"]] == [15, 30, 45, 60],
            "dry ready-time literal differs",
        )
        require(
            report["totals"]["submitted_bytes"] == 16, "dry read-byte literal differs"
        )
        require(report["totals"]["demand_wait_ns"] == 40, "dry wait literal differs")
        require(
            report["totals"]["prefetch_submitted_reads"] == 0,
            "dry only-empty behavior differs",
        )
        results.append(
            {
                "strategy": strategy,
                "submitted_bytes": 16,
                "modeled_wait_ns": 40,
                "ready_ns": [15, 30, 45, 60],
            }
        )
    return {
        "passed": True,
        "caller_current_ids_guarded_until_release": True,
        "known_current_layer_schedule_only": True,
        "rows": results,
    }


def check_cpu():
    if time.process_time() >= CPU_WORK_LIMIT:
        raise BudgetStop(
            "CPU work guard reached; reserve final record below 180 CPU seconds"
        )


def cpu_signal(_number, _frame):
    raise BudgetStop(
        "CPU soft limit reached; reserve final record below 180 CPU seconds"
    )


def write_new(directory, name, value, budget, *, final=False):
    require(Path(name).name == name, "output must be a direct child")
    if not final:
        check_cpu()
    encoded = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    if not final:
        check_cpu()
    limit = OUTPUT_LIMIT if final else OUTPUT_LIMIT - SUMMARY_RESERVE
    if budget["bytes"] + len(encoded) > limit:
        raise BudgetStop("256 MiB output budget reached (summary space reserved)")
    with (directory / name).open("xb") as stream:
        require(stream.write(encoded) == len(encoded), "short report write")
        stream.flush()
        os.fsync(stream.fileno())
    budget["bytes"] += len(encoded)
    return {"file": name, "bytes": len(encoded), "sha256": sha(encoded)}


def run_grid(output):
    # A new child of an existing directory; never overwrite or clean old output.
    directory = output.parent.resolve(strict=True) / output.name
    directory.mkdir()
    signal.signal(signal.SIGXCPU, cpu_signal)
    previous_soft, previous_hard = resource.getrlimit(resource.RLIMIT_CPU)
    hard = (
        CPU_LIMIT
        if previous_hard == resource.RLIM_INFINITY
        else min(CPU_LIMIT, previous_hard)
    )
    soft = min(CPU_WORK_LIMIT, hard)
    if previous_soft != resource.RLIM_INFINITY:
        soft = min(soft, previous_soft)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    budget = {"bytes": 0}
    rows = []
    summary = {
        "schema_version": 1,
        "kind": "bounded-timed-prefetch-assumption-sensitivity",
        "analysis_completed": False,
        "arbitrary_timing_assumptions": True,
        "measured_latency": False,
        "ttft_tpot_measured": False,
        "native_execution": False,
        "training_generalization_evaluation": False,
        "r3_completed": False,
        "policy_selected_for_native_runtime": False,
        "no_result_based_grid_selection": True,
        "initial_cache": "empty",
        "known_current_layer_schedule_only": True,
        "candidate_scores_consumed": False,
        "history_update": "after successful matching Release",
        "grid": {
            "capacity_blocks": list(CAPACITIES),
            "gap_ns": list(GAPS_NS),
            "strategies": list(STRATEGIES),
            "uniform_service_ns_per_block": SERVICE_NS,
            "max_inflight_reads": 8,
            "max_prefetch_reads": 4,
            "max_prefetch_bytes": 4 * BLOCK_BYTES,
        },
        "resource_limits": {
            "output_bytes": OUTPUT_LIMIT,
            "cpu_seconds": CPU_LIMIT,
            "cpu_work_guard_seconds": CPU_WORK_LIMIT,
        },
        "source_files_observed_sha256": SOURCE_PINS,
        "rows": rows,
        "scope": "one frozen 65-supplied-token four-layer trace; arbitrary assumption sensitivity, not performance or R3 completion",
    }
    runner_sha = sha(read_bounded(Path(__file__)))
    summary["runner_sha256"] = runner_sha
    pending_file = None
    try:
        check_cpu()
        verify_sources()
        summary["caller_hand_case"] = dry_case()
        events, layout, binding = load_inputs()
        summary["source"] = binding
        service = dict.fromkeys(layout.resident_bytes, SERVICE_NS)
        for blocks in CAPACITIES:
            for gap in GAPS_NS:
                for strategy in STRATEGIES:
                    check_cpu()
                    audit = []
                    report = replay_timed_prefetch(
                        commands_for(events, strategy, gap, audit),
                        layout,
                        capacity_bytes=blocks * BLOCK_BYTES,
                        service_ns=service,
                        max_inflight_reads=8,
                        max_prefetch_reads=4,
                        max_prefetch_bytes=4 * BLOCK_BYTES,
                        initial_resident=(),
                        trace_scope=summary["scope"],
                    )
                    total = report["totals"]
                    require(
                        total["demands"] == 260 and len(audit) == 260,
                        "incomplete grid cell",
                    )
                    require(
                        sum(
                            total[state + "_at_arrival_experts"]
                            for state in ("ready", "loading", "absent")
                        )
                        == 2080,
                        "Demand expert ledger differs",
                    )
                    require(
                        total["submitted_bytes"]
                        == total["prefetch_submitted_bytes"]
                        + total["demand_submitted_bytes"],
                        "all-origin read ledger differs",
                    )
                    counts = Counter()
                    for action in report["actions"]:
                        for result in action.get("outcomes", ()):
                            counts[
                                result["status"]
                                + (":" + result["reason"] if result["reason"] else "")
                            ] += 1
                    pending_file = f"{blocks}-blocks-gap-{gap}-{strategy}.json"
                    artifact = write_new(
                        directory,
                        pending_file,
                        {
                            "experiment": {
                                "capacity_blocks": blocks,
                                "gap_ns": gap,
                                "strategy": strategy,
                                "arbitrary_timing_assumptions": True,
                                "source_manifest_sha256": MANIFEST_SHA,
                                "replayer_source_sha256": SOURCE_PINS[
                                    "src/mirage/timed_prefetch_replay.py"
                                ],
                                "runner_sha256": runner_sha,
                                "causal_hint_audit": audit,
                            },
                            "replay": report,
                        },
                        budget,
                    )
                    pending_file = None
                    rows.append(
                        {
                            "capacity_blocks": blocks,
                            "gap_ns": gap,
                            "strategy": strategy,
                            "report": artifact,
                            "modeled_demand_wait_ns": total["demand_wait_ns"],
                            "modeled_horizon_ns": report["logical_time_ns"],
                            "modeled_submitted_bytes": total["submitted_bytes"],
                            "modeled_completed_bytes": total["completed_bytes"],
                            "modeled_submitted_reads": total["submitted_reads"],
                            "prefetch_submitted_reads": total[
                                "prefetch_submitted_reads"
                            ],
                            "prefetch_submitted_bytes": total[
                                "prefetch_submitted_bytes"
                            ],
                            "ready_at_arrival_experts": total[
                                "ready_at_arrival_experts"
                            ],
                            "loading_at_arrival_experts": total[
                                "loading_at_arrival_experts"
                            ],
                            "absent_at_arrival_experts": total[
                                "absent_at_arrival_experts"
                            ],
                            "whole_ready_at_arrival_demands": total[
                                "whole_ready_at_arrival_demands"
                            ],
                            "unused_prefetch_evicted_bytes": total[
                                "unused_prefetch_evicted_bytes"
                            ],
                            "eof_loading_bytes": report["state"]["loading_bytes"],
                            "prefetch_outcomes": dict(sorted(counts.items())),
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "completed_cells": len(rows),
                                "capacity_blocks": blocks,
                                "gap_ns": gap,
                                "strategy": strategy,
                                "prefetch_submitted_reads": total[
                                    "prefetch_submitted_reads"
                                ],
                            }
                        ),
                        flush=True,
                    )
        verify_sources()
        require(
            sha(read_bounded(Path(__file__))) == runner_sha,
            "runner changed during grid",
        )
        require(len(rows) == 18, "fixed grid incomplete")
        summary["comparisons"] = []
        for index in range(0, len(rows), 2):
            baseline, candidate = rows[index : index + 2]
            summary["comparisons"].append(
                {
                    "capacity_blocks": baseline["capacity_blocks"],
                    "gap_ns": baseline["gap_ns"],
                    "candidate_minus_none_modeled_read_bytes": candidate[
                        "modeled_submitted_bytes"
                    ]
                    - baseline["modeled_submitted_bytes"],
                    "candidate_minus_none_modeled_wait_ns": candidate[
                        "modeled_demand_wait_ns"
                    ]
                    - baseline["modeled_demand_wait_ns"],
                }
            )
        summary["analysis_completed"] = True
    except BaseException as error:
        summary["stop"] = {
            "type": type(error).__name__,
            "reason": str(error),
            "possibly_partial_file": pending_file,
        }
        raise
    finally:
        summary["full_report_bytes"] = budget["bytes"]
        summary_artifact = write_new(
            directory, "summary.json", summary, budget, final=True
        )
        print(
            json.dumps(
                {
                    "summary": summary_artifact,
                    "output_directory": str(directory),
                    "analysis_completed": summary["analysis_completed"],
                    "total_output_bytes": budget["bytes"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify_sources()
    if args.self_test:
        require(args.output is None, "--self-test does not publish grid output")
        print(json.dumps(dry_case(), sort_keys=True))
        return
    if args.output is None:
        parser.error("--output is required for the full fixed grid")
    raise SystemExit(run_grid(args.output))


if __name__ == "__main__":
    main()
