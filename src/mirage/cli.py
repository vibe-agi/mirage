"""Command-line adapter for Mirage experiments."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from .errors import MirageError
from .mapping import fit_correspondence
from .model import ExperimentReport, MapFitConfig, SimulationConfig
from .simulator import simulate
from .trace_io import (
    load_execution_map,
    load_manifest,
    load_trace,
    uniform_layout,
    write_execution_map,
    write_trace,
)
from .vllm_adapter import decode_response

_BYTE_UNITS = {
    "": 1,
    "b": 1,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}


def parse_bytes(raw: str) -> int:
    match = re.fullmatch(r"([0-9]+)([A-Za-z]*)", raw.strip())
    if not match:
        raise MirageError(f"invalid byte quantity: {raw}")
    value = int(match.group(1))
    suffix = match.group(2).lower()
    if suffix not in _BYTE_UNITS:
        raise MirageError(f"unsupported byte suffix in: {raw}")
    result = value * _BYTE_UNITS[suffix]
    if result <= 0:
        raise MirageError(f"byte quantity must be positive: {raw}")
    return result


def _comma_values(raw: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise MirageError("expected at least one comma-separated value")
    return values


def _positive_int(raw: str, field: str) -> int:
    if not raw.isdigit() or int(raw) <= 0:
        raise MirageError(f"{field} must be a positive integer: {raw}")
    return int(raw)


def parse_layers(raw: str) -> tuple[int, ...]:
    layers: set[int] = set()
    for item in _comma_values(raw):
        if "-" in item:
            parts = item.split("-", 1)
            if len(parts) != 2 or not all(part.isdigit() for part in parts):
                raise MirageError(f"invalid layer range: {item}")
            start, stop = (int(part) for part in parts)
            if stop < start:
                raise MirageError(f"descending layer range: {item}")
            layers.update(range(start, stop + 1))
        elif item.isdigit():
            layers.add(int(item))
        else:
            raise MirageError(f"invalid layer: {item}")
    return tuple(sorted(layers))


def _write_report(path: Path, report: ExperimentReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, report: ExperimentReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "predictor": report.predictor,
            "evidence_mode": report.evidence_mode,
            **point.to_dict(),
        }
        for point in report.curves
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _simulate(args: argparse.Namespace) -> int:
    proxy = load_trace(args.proxy, role="proxy")
    target = load_trace(args.target, role="target")
    execution_map = (
        load_execution_map(args.execution_map)
        if args.execution_map is not None
        else None
    )
    if args.manifest is not None:
        layout = load_manifest(args.manifest)
    else:
        mapped_targets = (
            (
                item.expert
                for targets in execution_map.entries.values()
                for item in targets
            )
            if execution_map is not None
            else ()
        )
        layout = uniform_layout(
            (*proxy, *target),
            parse_bytes(args.uniform_expert_bytes),
            extra_experts=mapped_targets,
        )
    config = SimulationConfig(
        budgets=tuple(parse_bytes(value) for value in _comma_values(args.budgets)),
        window_sizes=tuple(
            _positive_int(value, "window size") for value in _comma_values(args.windows)
        ),
        evidence_mode=args.evidence,
    )
    report = simulate(proxy, target, layout, config, execution_map)
    _write_report(args.output, report)
    if args.curve_csv is not None:
        _write_csv(args.curve_csv, report)
    print(
        f"joined={report.joined_events} requests={report.requests} "
        f"predictor={report.predictor} "
        f"curves={len(report.curves)} output={args.output}"
    )
    return 0


def _fit_map(args: argparse.Namespace) -> int:
    proxy = load_trace(args.proxy, role="proxy")
    target = load_trace(args.target, role="target")
    identity = load_manifest(args.manifest) if args.manifest is not None else None
    execution_map = fit_correspondence(
        proxy,
        target,
        MapFitConfig(
            min_support=args.min_support,
            min_probability=args.min_probability,
            max_targets_per_source=args.max_targets_per_source,
        ),
        model_metadata=identity,
    )
    write_execution_map(args.output, execution_map)
    print(
        f"joined={execution_map.joined_events} "
        f"mapped_sources={len(execution_map.entries)} output={args.output}"
    )
    return 0


def _import_vllm(args: argparse.Namespace) -> int:
    events = decode_response(
        args.response,
        request_id=args.request_id,
        layers=parse_layers(args.layers),
        choice_index=args.choice_index,
        token_start=args.token_start,
        token_count=args.token_count,
    )
    write_trace(args.output, events)
    print(f"events={len(events)} output={args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mirage")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser(
        "simulate", help="sweep memory budgets over paired route traces"
    )
    command.add_argument("--proxy", type=Path, required=True)
    command.add_argument("--target", type=Path, required=True)
    layout = command.add_mutually_exclusive_group(required=True)
    layout.add_argument("--manifest", type=Path)
    layout.add_argument("--uniform-expert-bytes")
    command.add_argument("--budgets", required=True)
    command.add_argument("--windows", default="1,8,32,128")
    command.add_argument("--evidence", choices=("rank", "softmax"), default="rank")
    command.add_argument(
        "--execution-map",
        type=Path,
        help="optional correspondence learned from a disjoint calibration trace",
    )
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--curve-csv", type=Path)
    command.set_defaults(handler=_simulate)

    fit_map = subparsers.add_parser(
        "fit-map", help="fit Proxy-to-Target Expert correspondence"
    )
    fit_map.add_argument("--proxy", type=Path, required=True)
    fit_map.add_argument("--target", type=Path, required=True)
    fit_map.add_argument(
        "--manifest",
        type=Path,
        help="bind model ids and hashes into the generated execution map",
    )
    fit_map.add_argument("--min-support", type=int, default=1)
    fit_map.add_argument("--min-probability", type=float, default=0.0)
    fit_map.add_argument("--max-targets-per-source", type=int, default=32)
    fit_map.add_argument("--output", type=Path, required=True)
    fit_map.set_defaults(handler=_fit_map)

    importer = subparsers.add_parser(
        "import-vllm-response",
        help="convert vLLM routed_experts from a response into trace JSONL",
    )
    importer.add_argument("--response", type=Path, required=True)
    importer.add_argument("--request-id", required=True)
    importer.add_argument(
        "--layers",
        required=True,
        help="routed MoE layers, for example 3-44",
    )
    importer.add_argument("--choice-index", type=int, default=0)
    importer.add_argument("--token-start", type=int, default=0)
    importer.add_argument("--token-count", type=int)
    importer.add_argument("--output", type=Path, required=True)
    importer.set_defaults(handler=_import_vllm)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return int(args.handler(args))
    except (MirageError, OSError) as exc:
        parser.exit(2, f"mirage: error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
