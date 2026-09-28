"""Compare frozen R1a LRU with actual ExpertArena public callbacks on CPU.

Cold-start equal-size single-thread metadata cases only. Every valid Demand
uses sorted Ready acquire/pin, all absent begin_fault, publish/acquire, release.
No CUDA, weights, storage, concurrent Loading, timing model, or initial-age
injection. Oversized Demands compare rejection only: native partial reservation
is aborted before any publication and its post-failure residency is not equated
with R1a's preflight rejection.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BLOCK_BYTES = 4096
SEED = 20260907


@dataclass(frozen=True)
class Case:
    name: str
    keys: tuple[tuple[int, int], ...]
    slots: int
    demands: tuple[tuple[int, ...], ...]
    reject: bool = False


def make_cases() -> list[Case]:
    cases = [
        Case("empty", ((0, 0),), 1, ()),
        Case(
            "mixed_hit_20_miss_10",
            ((0, 10), (0, 20), (0, 30), (0, 40)),
            2,
            ((1, 2), (0, 1), (3,)),
        ),
    ]
    small_keys = ((0, 10), (0, 20), (3, 10), (3, 20))
    for slots in (1, 2, 3):
        choices = [(0,), (1,), (2,), (3,)]
        if slots >= 2:
            choices += [(0, 1), (2, 3)]
        for index, demands in enumerate(itertools.product(choices, repeat=3)):
            cases.append(
                Case(f"exhaustive_{slots}_{index}", small_keys, slots, demands)
            )
    rng = random.Random(SEED)
    wide_keys = tuple(
        (layer, expert) for layer in (0, 2, 7, 11) for expert in (0, 10, 20)
    )
    for index in range(200):
        slots = index % 5 + 1
        demands = []
        for _ in range(rng.randint(5, 30)):
            layer_offset = rng.randrange(4) * 3
            size = rng.randint(1, min(slots, 3))
            # Keep raw Demand order shuffled; both public consumers canonicalize.
            demands.append(
                tuple(rng.sample(range(layer_offset, layer_offset + 3), size))
            )
        cases.append(Case(f"random_{index}", wide_keys, slots, tuple(demands)))
    for slots in (1, 2, 3, 4):
        case_keys = tuple((2, expert) for expert in range(slots + 1))
        cases.append(
            Case(
                f"oversized_{slots}",
                case_keys,
                slots,
                ((0,), tuple(range(slots + 1))),
                reject=True,
            )
        )
    return cases


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    directory = Path(__file__).resolve().parent
    binary = directory / "arena_oracle"
    command = [
        args.cxx,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        "-I",
        str(repo / "runtime/include"),
        str(directory / "arena_oracle.cpp"),
        str(repo / "runtime/src/arena.cpp"),
        "-o",
        str(binary),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    sys.path.insert(0, str(repo / "src"))
    from mirage.causal_replay import replay_retention
    from mirage.errors import MirageError
    from mirage.model import EventKey, ExpertKey, ExpertLayout, RouteEvent

    cases = make_cases()
    fields = [str(len(cases))]
    for case in cases:
        fields.append(f"{len(case.keys)} {case.slots} {len(case.demands)}")
        for demand in case.demands:
            fields.append(" ".join(map(str, (len(demand), *demand))))
    output = subprocess.run(
        [str(binary)],
        input="\n".join(fields) + "\n",
        check=True,
        capture_output=True,
        text=True,
    )
    records = iter(json.loads(line) for line in output.stdout.splitlines())
    compared_events = 0
    mixed_events = 0
    multi_miss_events = 0
    evictions = 0
    for identity, case in enumerate(cases):
        expert_keys = tuple(ExpertKey(*key) for key in case.keys)
        by_key = {key: page for page, key in enumerate(expert_keys)}
        layout = ExpertLayout(dict.fromkeys(expert_keys, BLOCK_BYTES))
        events = []
        for step, demand in enumerate(case.demands):
            layers = {case.keys[page][0] for page in demand}
            check(len(layers) == 1, "fixture Demand spans RouteEvent layers")
            layer = next(iter(layers))
            events.append(
                RouteEvent(
                    EventKey("single-synchronous-request", step, layer),
                    (),
                    frozenset(case.keys[page][1] for page in demand),
                )
            )
        config = {
            "capacity_bytes": case.slots * BLOCK_BYTES,
            "policy": "lru",
            "trace_scope": "CPU ExpertArena synchronous equal-size metadata oracle",
        }
        if case.reject:
            try:
                replay_retention(events, layout, **config)
            except MirageError:
                pass
            else:
                raise AssertionError(f"{case.name}: R1a accepted oversized Demand")
            report = replay_retention(events[:-1], layout, **config)
        else:
            report = replay_retention(events, layout, **config)

        def pages(values, mapping=by_key):
            return [
                mapping[ExpertKey(value["layer_id"], value["expert_id"])]
                for value in values
            ]

        for step, row in enumerate(report["events"]):
            native = next(records)
            label = f"{case.name} event {step}"
            check(
                (native["case"], native["event"], native["rejected"])
                == (identity, step, False),
                label + ": native event identity",
            )
            for name in ("hits", "misses", "evicted"):
                check(
                    native[name] == pages(row[name]),
                    f"{label}: {name}: native={native[name]}, R1a={pages(row[name])}",
                )
            prefix = replay_retention(events[: step + 1], layout, **config)
            check(
                native["resident"] == pages(prefix["final_resident"]),
                label + ": exact post-event residency",
            )
            check(
                row["resident_count"] == len(native["resident"]),
                label + ": resident count",
            )
            check(
                row["resident_bytes"] == len(native["resident"]) * BLOCK_BYTES,
                label + ": resident bytes",
            )
            check(
                row["modeled_read_bytes"] == len(native["misses"]) * BLOCK_BYTES,
                label + ": missing-block modeled bytes",
            )
            check(
                row["cumulative"]["miss_experts"]
                == native["faults"]
                == native["publications"],
                label + ": native fault/publication counts",
            )
            check(
                row["cumulative"]["evicted_experts"] == native["evictions"],
                label + ": native eviction count",
            )
            if case.name == "mixed_hit_20_miss_10" and step == 2:
                check(
                    native["evicted"] == [1],
                    "native regression must evict Expert 20, not 10",
                )
            compared_events += 1
            mixed_events += bool(native["hits"] and native["misses"])
            multi_miss_events += len(native["misses"]) > 1
            evictions += len(native["evicted"])
        if case.reject:
            rejected = next(records)
            check(
                rejected
                == {
                    "case": identity,
                    "event": len(events) - 1,
                    "rejected": True,
                    "publication_attempted": False,
                },
                case.name + ": native must reject before publication",
            )
        final = next(records)
        check(
            final["case"] == identity
            and final["final"]
            and final["rejected"] == case.reject,
            case.name + ": final identity",
        )
        if not case.reject:
            check(
                final["resident"] == pages(report["final_resident"]),
                case.name + ": final residency",
            )
    check(next(records, None) is None, "unexpected trailing native record")
    print(
        json.dumps(
            {
                "status": "PASS",
                "cases": len(cases),
                "exhaustive_cases": 496,
                "random_cases": 200,
                "random_seed": SEED,
                "oversized_rejection_cases": 4,
                "compared_events": compared_events,
                "mixed_hit_miss_events": mixed_events,
                "multi_miss_events": multi_miss_events,
                "native_evictions_compared": evictions,
                "block_bytes": BLOCK_BYTES,
                "capacities_slots": [1, 2, 3, 4, 5],
                "compile_command": shlex.join(command),
                "native_oracle": "ExpertArena public callbacks",
                "scope": "CPU single-thread synchronous equal-size metadata only",
                "cuda_execution": False,
                "weights_read": False,
                "io_executed": False,
                "timing_model": None,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
