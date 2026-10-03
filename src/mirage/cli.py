"""Command-line adapter for Mirage experiments."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from .activation import load_activation_manifest, validate_activation_inputs
from .activation_io import (
    BUFFER_POLICIES,
    IO_MODES,
    check_io_activation,
    derive_io_activation,
    write_new_activation,
)
from .agreement import compare_routes
from .block_store import PackedBlockStore
from .capture_client import capture_openai_routes
from .compiler import (
    ExpertCompileRequest,
    RouterCompileRequest,
    default_compiler_registry,
)
from .errors import MirageError
from .hf_acquisition import verify_hf_snapshot
from .hf_inspection import inspect_hf_model
from .hf_snapshot import freeze_hf_snapshot, load_hf_snapshot_receipt
from .inspection import compare_models, inspect_model, verify_model_inspection
from .io_benchmark import benchmark_pack_io
from .mapping import fit_correspondence
from .model import ExperimentReport, MapFitConfig, SimulationConfig
from .ownership import plan_expert_ownership
from .package import verify_execution_package
from .packing import pack_owner
from .physical import build_physical_manifest, load_physical_manifest
from .rule_h import size_activation_rule_h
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
from .vllm_patch import patch_routed_experts_capturer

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


def _emit_json(path: Path | None, payload: dict[str, object]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path is None:
        print(rendered, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered)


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


def _inspect(args: argparse.Namespace) -> int:
    inspection = inspect_model(args.model, hash_router=not args.skip_router_hash)
    _emit_json(
        args.output,
        inspection.to_dict(
            include_experts=args.include_experts,
            include_tensors=args.include_tensors,
        ),
    )
    if args.output is not None:
        print(
            f"model={inspection.model_id} tensors={inspection.indexed_tensors} "
            f"experts={len(inspection.expert_resident_bytes)} output={args.output}"
        )
    return 0


def _verify_inspection(args: argparse.Namespace) -> int:
    result = verify_model_inspection(args.model, args.expected)
    _emit_json(args.output, result.to_dict())
    if args.output is not None:
        print(
            f"model={result.model_id} tensors={result.indexed_tensors} "
            f"layout={result.layout_sha256} output={args.output}"
        )
    return 0


def _compare(args: argparse.Namespace) -> int:
    proxy = inspect_model(args.proxy, hash_router=not args.skip_router_hash)
    target = inspect_model(args.target, hash_router=not args.skip_router_hash)
    comparison = compare_models(proxy, target)
    _emit_json(args.output, comparison.to_dict())
    if args.output is not None:
        print(
            f"topology_compatible={comparison.topology_compatible} "
            f"router_content_equal={comparison.router_content_equal} "
            f"expert_storage_ratio={comparison.routed_expert_storage_ratio} "
            f"output={args.output}"
        )
    return 0


def _inspect_hf(args: argparse.Namespace) -> int:
    inspection = inspect_hf_model(
        args.repo,
        args.revision,
        hash_router=not args.skip_router_hash,
        workers=args.workers,
        cache_dir=args.cache_dir,
        endpoint=args.hf_endpoint,
    )
    _emit_json(
        args.output,
        inspection.to_dict(
            include_experts=args.include_experts,
            include_tensors=args.include_tensors,
        ),
    )
    if args.output is not None:
        print(
            f"model={inspection.model_id} tensors={inspection.indexed_tensors} "
            f"experts={len(inspection.expert_resident_bytes)} output={args.output}"
        )
    return 0


def _freeze_hf_snapshot(args: argparse.Namespace) -> int:
    receipt = freeze_hf_snapshot(
        args.repo,
        args.revision,
        endpoint=args.hf_endpoint,
    )
    _emit_json(args.output, receipt.to_dict())
    if args.output is not None:
        print(
            f"model={receipt.model_id} revision={receipt.revision} "
            f"files={receipt.file_count} bytes={receipt.repository_bytes} "
            f"output={args.output}"
        )
    return 0


def _verify_hf_snapshot(args: argparse.Namespace) -> int:
    receipt = load_hf_snapshot_receipt(args.receipt)
    result = verify_hf_snapshot(
        args.root,
        receipt,
        hash_mode=args.hash_mode,
        allowed_content_roots=tuple(args.allow_content_root),
    )
    _emit_json(args.output, result.to_dict())
    if args.output is not None:
        print(
            f"source={result.source} files={result.file_count} "
            f"verified_bytes={result.content_verified_bytes} "
            f"mode={result.hash_mode} output={args.output}"
        )
    return 0


def _compare_routes(args: argparse.Namespace) -> int:
    proxy = load_trace(args.proxy, role="proxy")
    target = load_trace(args.target, role="target")
    report = compare_routes(
        proxy,
        target,
        position_bucket_tokens=args.position_bucket_tokens,
    )
    _emit_json(args.output, report.to_dict())
    if args.output is not None:
        overall = next(item for item in report.slices if item.scope == "overall")
        print(
            f"joined={report.joined_events} requests={report.requests} "
            f"top_k_recall={overall.top_k_recall:.6f} "
            f"exact_top_k={overall.exact_top_k_rate:.6f} output={args.output}"
        )
    return 0


def _capture_openai(args: argparse.Namespace) -> int:
    summary = capture_openai_routes(
        args.prompts,
        endpoint=args.endpoint,
        model=args.model,
        layers=parse_layers(args.layers),
        output=args.output,
        raw_dir=args.raw_dir,
        timeout=args.timeout,
    )
    print(
        f"requests={summary.requests} events={summary.events} output={summary.output}"
    )
    return 0


def _patch_vllm_capture(args: argparse.Namespace) -> int:
    result = patch_routed_experts_capturer(args.file)
    print(f"result={result} file={args.file}")
    return 0


def _plan_ownership(args: argparse.Namespace) -> int:
    inspection = _inspection_from_source(args)
    plan = plan_expert_ownership(
        inspection, _comma_values(args.owners), policy=args.ownership_policy
    )
    _emit_json(args.output, plan.to_dict())
    byte_values = [item.resident_bytes for item in plan.owners]
    print(
        f"experts={len(plan.assignments)} owners={len(plan.owners)} "
        f"min_bytes={min(byte_values)} max_bytes={max(byte_values)} "
        f"output={args.output}"
    )
    return 0


def _inspection_from_source(args: argparse.Namespace):
    if args.model is not None:
        return inspect_model(args.model, hash_router=False)
    if args.revision is None:
        raise MirageError("--revision is required with --hf-repo")
    return inspect_hf_model(
        args.hf_repo,
        args.revision,
        hash_router=False,
        workers=args.workers,
        cache_dir=args.cache_dir,
        endpoint=args.hf_endpoint,
    )


def _build_physical_manifest(args: argparse.Namespace) -> int:
    inspection = _inspection_from_source(args)
    ownership = plan_expert_ownership(
        inspection, _comma_values(args.owners), policy=args.ownership_policy
    )
    manifest = build_physical_manifest(inspection, ownership)
    _emit_json(args.output, manifest.to_dict())
    print(
        f"experts={len(manifest.experts)} ranges={len(manifest.ranges)} "
        f"shards={len(manifest.shards)} resident_bytes={manifest.resident_bytes} "
        f"output={args.output}"
    )
    return 0


def _pack_owner(args: argparse.Namespace) -> int:
    inspection = inspect_model(args.model, hash_router=False)
    ownership = plan_expert_ownership(
        inspection, _comma_values(args.owners), policy=args.ownership_policy
    )
    manifest = build_physical_manifest(inspection, ownership)
    result = pack_owner(
        manifest,
        args.model,
        args.owner,
        args.output_dir,
        alignment=args.alignment,
        checkpoint_ranges=args.checkpoint_ranges,
    )
    print(
        f"owner={result.owner} tensors={len(result.tensors)} "
        f"data_bytes={result.data_bytes} padding_bytes={result.padding_bytes} "
        f"pack_bytes={result.pack_bytes} output={args.output_dir}"
    )
    return 0


def _pack_owner_manifest(args: argparse.Namespace) -> int:
    manifest = load_physical_manifest(args.manifest)
    layers = set(parse_layers(args.layers)) if args.layers else None
    expert_ids = set(parse_layers(args.expert_ids)) if args.expert_ids else None
    selected = (
        tuple(
            block.expert
            for block in manifest.experts
            if block.owner == args.owner
            and (layers is None or block.expert.layer_id in layers)
            and (expert_ids is None or block.expert.expert_id in expert_ids)
        )
        if layers is not None or expert_ids is not None
        else None
    )
    result = pack_owner(
        manifest,
        args.source_root,
        args.owner,
        args.output_dir,
        alignment=args.alignment,
        checkpoint_ranges=args.checkpoint_ranges,
        experts=selected,
    )
    print(
        f"owner={result.owner} tensors={len(result.tensors)} "
        f"data_bytes={result.data_bytes} padding_bytes={result.padding_bytes} "
        f"pack_bytes={result.pack_bytes} output={args.output_dir}"
    )
    return 0


def _bind_owner_pack(args: argparse.Namespace) -> int:
    with PackedBlockStore(
        args.pack_dir,
        expected_owner=args.owner,
        verify_pack=True,
    ) as store:
        receipt = store.write_binding_receipt(args.receipt)
    print(
        f"owner={receipt.owner} device={receipt.file.device} "
        f"inode={receipt.file.inode} bytes={receipt.file.size} "
        f"verified={receipt.content_verified} receipt={args.receipt}"
    )
    return 0


def _expert_coordinate(raw: str) -> tuple[int, int]:
    match = re.fullmatch(r"([0-9]+):([0-9]+)", raw.strip())
    if not match:
        raise MirageError(f"invalid Expert coordinate, expected layer:id: {raw}")
    return int(match.group(1)), int(match.group(2))


def _benchmark_pack_io(args: argparse.Namespace) -> int:
    from .model import ExpertKey

    with PackedBlockStore(
        args.pack_dir,
        expected_owner=args.owner,
        reader_mode=args.reader,
        direct_alignment=args.alignment,
        binding_receipt=args.binding_receipt,
    ) as store:
        if args.experts:
            experts = tuple(
                ExpertKey(*_expert_coordinate(item))
                for item in _comma_values(args.experts)
            )
        else:
            experts = store.available_experts[: args.limit]
        report = benchmark_pack_io(
            store,
            experts,
            rounds=args.rounds,
            cache_control=args.cache_control,
        )
    _emit_json(args.output, report.to_dict())
    first = report.first_pass_latency
    print(
        f"reader={report.reader_mode} experts={len(report.experts)} "
        f"rounds={len(report.rounds)} first_p50_ns={first.p50_ns} "
        f"first_p95_ns={first.p95_ns} output={args.output}"
    )
    return 0


def _compile_experts(args: argparse.Namespace) -> int:
    manifest = load_physical_manifest(args.manifest)
    layers = set(parse_layers(args.layers))
    expert_ids = set(parse_layers(args.expert_ids)) if args.expert_ids else None
    experts = tuple(
        block.expert
        for block in manifest.experts
        if block.owner == args.owner
        and block.expert.layer_id in layers
        and (expert_ids is None or block.expert.expert_id in expert_ids)
    )
    adapter = default_compiler_registry().resolve(
        args.source_root, requested=args.adapter
    )
    result = adapter.compile_experts(
        ExpertCompileRequest(
            manifest=manifest,
            source_root=args.source_root,
            output_dir=args.output_dir,
            owner=args.owner,
            experts=experts,
            target_sm=args.target_sm,
            alignment=args.alignment,
            pack_gap_bytes=args.pack_gap_bytes,
        )
    )
    print(
        f"owner={result.owner} blocks={len(result.blocks)} "
        f"slot_bytes={result.arena_slot_bytes} pack_bytes={result.pack_bytes} "
        f"pack_sha256={result.pack_sha256} output={args.output_dir}"
    )
    return 0


def _verify_execution_package(args: argparse.Namespace) -> int:
    result = verify_execution_package(args.package_dir)
    if args.output:
        _emit_json(args.output, result.to_dict())
    print(
        f"blocks={result.blocks} verified_blocks={result.verified_blocks} "
        f"pack_bytes={result.pack_bytes} pack_sha256={result.pack_sha256}"
    )
    return 0


def _compile_router(args: argparse.Namespace) -> int:
    inspection = inspect_model(args.model, hash_router=False)
    adapter = default_compiler_registry().resolve(args.model, requested=args.adapter)
    result = adapter.compile_router(
        RouterCompileRequest(
            inspection=inspection,
            source_root=args.model,
            output_dir=args.output_dir,
            layer_id=args.layer,
            target_sm=args.target_sm,
            alignment=args.alignment,
        )
    )
    print(
        f"layer={result.layer_id} experts={result.routed_experts} "
        f"top_k={result.top_k} stored_bytes={result.stored_bytes} "
        f"sha256={result.sha256} output={args.output_dir}"
    )
    return 0


def _validate_activation(args: argparse.Namespace) -> int:
    result = validate_activation_inputs(load_activation_manifest(args.manifest))
    _emit_json(args.output, result.to_dict())
    if args.output is not None:
        print(
            f"packages={result.package_count} experts={result.expert_count} "
            f"owners={len(result.owners)} slot_bytes={result.arena_slot_bytes} "
            f"output={args.output}"
        )
    return 0


def _size_activation(args: argparse.Namespace) -> int:
    result = size_activation_rule_h(
        args.manifest, args.budget, mem_total_bytes=args.mem_total, external_bytes=args.external
    )
    payload = result.pop("activation_payload")
    if args.output is not None:
        write_new_activation(args.output, payload, base=Path(result["activation_base"]))
        result["output"] = str(args.output)
    _emit_json(None, result)
    return 0


def _derive_activation_io(args: argparse.Namespace) -> int:
    if args.check:
        report = check_io_activation(args.manifest)
        _emit_json(None, report)
        return 0 if report["admitted"] else 1
    result = derive_io_activation(
        args.manifest,
        io_mode=args.io_mode,
        queue_depth=args.queue_depth,
        register_buffers=args.register_buffers,
        validate_inputs=not args.manifest_only,
    )
    payload = result.pop("payload")
    if args.output is not None:
        write_new_activation(args.output, payload, base=Path(result["activation_base"]))
        result["output"] = str(args.output)
    _emit_json(None, result)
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

    inspector = subparsers.add_parser(
        "inspect-model",
        help="inspect local Hugging Face safetensors topology and storage",
    )
    inspector.add_argument("--model", type=Path, required=True)
    inspector.add_argument("--output", type=Path)
    inspector.add_argument("--include-experts", action="store_true")
    inspector.add_argument(
        "--include-tensors",
        action="store_true",
        help="include every checked tensor's dtype, shape, and byte range",
    )
    inspector.add_argument("--skip-router-hash", action="store_true")
    inspector.set_defaults(handler=_inspect)

    inspection_verifier = subparsers.add_parser(
        "verify-model-inspection",
        help="require a local model to equal a frozen compact inspection",
    )
    inspection_verifier.add_argument("--model", type=Path, required=True)
    inspection_verifier.add_argument("--expected", type=Path, required=True)
    inspection_verifier.add_argument("--output", type=Path)
    inspection_verifier.set_defaults(handler=_verify_inspection)

    compare = subparsers.add_parser(
        "compare-models", help="audit a local Proxy/Target model pair"
    )
    compare.add_argument("--proxy", type=Path, required=True)
    compare.add_argument("--target", type=Path, required=True)
    compare.add_argument("--output", type=Path)
    compare.add_argument("--skip-router-hash", action="store_true")
    compare.set_defaults(handler=_compare)

    hf_inspector = subparsers.add_parser(
        "inspect-hf-model",
        help="inspect a pinned public Hugging Face model with byte ranges",
    )
    hf_inspector.add_argument("--repo", required=True)
    hf_inspector.add_argument("--revision", required=True)
    hf_inspector.add_argument("--workers", type=int, default=8)
    hf_inspector.add_argument(
        "--hf-endpoint",
        default="https://huggingface.co",
        help="Hugging Face-compatible origin used only for transport",
    )
    hf_inspector.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/mirage/hf-inspection",
    )
    hf_inspector.add_argument("--output", type=Path)
    hf_inspector.add_argument("--include-experts", action="store_true")
    hf_inspector.add_argument(
        "--include-tensors",
        action="store_true",
        help="include every checked tensor's dtype, shape, and byte range",
    )
    hf_inspector.add_argument("--skip-router-hash", action="store_true")
    hf_inspector.set_defaults(handler=_inspect_hf)

    route_comparison = subparsers.add_parser(
        "compare-routes",
        help="measure Proxy/Target Top-K drift by layer and position",
    )
    route_comparison.add_argument("--proxy", type=Path, required=True)
    route_comparison.add_argument("--target", type=Path, required=True)
    route_comparison.add_argument("--position-bucket-tokens", type=int, default=1024)
    route_comparison.add_argument("--output", type=Path)
    route_comparison.set_defaults(handler=_compare_routes)

    capture = subparsers.add_parser(
        "capture-openai",
        help="capture a bounded prompt-only pilot from a vLLM completions endpoint",
    )
    capture.add_argument("--prompts", type=Path, required=True)
    capture.add_argument("--endpoint", required=True)
    capture.add_argument("--model", required=True)
    capture.add_argument("--layers", required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--raw-dir", type=Path)
    capture.add_argument("--timeout", type=float, default=900.0)
    capture.set_defaults(handler=_capture_openai)

    patch_capture = subparsers.add_parser(
        "patch-vllm-capture",
        help="patch vLLM route capture for uniform MLA KV groups",
    )
    patch_capture.add_argument("--file", type=Path, required=True)
    patch_capture.set_defaults(handler=_patch_vllm_capture)

    ownership = subparsers.add_parser(
        "plan-ownership",
        help="split main routed Experts into contiguous per-layer owner ranges",
    )
    source = ownership.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--hf-repo")
    ownership.add_argument("--revision")
    ownership.add_argument("--owners", required=True)
    ownership.add_argument(
        "--ownership-policy",
        choices=("contiguous", "striped"),
        default="contiguous",
    )
    ownership.add_argument("--workers", type=int, default=8)
    ownership.add_argument(
        "--hf-endpoint",
        default="https://huggingface.co",
        help="Hugging Face-compatible origin used only for transport",
    )
    ownership.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/mirage/hf-inspection",
    )
    ownership.add_argument("--output", type=Path, required=True)
    ownership.set_defaults(handler=_plan_ownership)

    physical = subparsers.add_parser(
        "build-physical-manifest",
        help="bind safetensors byte ranges to Expert owners",
    )
    physical_source = physical.add_mutually_exclusive_group(required=True)
    physical_source.add_argument("--model", type=Path)
    physical_source.add_argument("--hf-repo")
    physical.add_argument("--revision")
    physical.add_argument("--owners", required=True)
    physical.add_argument(
        "--ownership-policy",
        choices=("contiguous", "striped"),
        default="contiguous",
    )
    physical.add_argument("--workers", type=int, default=8)
    physical.add_argument(
        "--hf-endpoint",
        default="https://huggingface.co",
        help="Hugging Face-compatible origin used only for transport",
    )
    physical.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/mirage/hf-inspection",
    )
    physical.add_argument("--output", type=Path, required=True)
    physical.set_defaults(handler=_build_physical_manifest)

    pack = subparsers.add_parser(
        "pack-owner",
        help="write one owner's Expert tensors into a sequential pack",
    )
    pack.add_argument("--model", type=Path, required=True)
    pack.add_argument("--owners", required=True)
    pack.add_argument(
        "--ownership-policy",
        choices=("contiguous", "striped"),
        default="contiguous",
    )
    pack.add_argument("--owner", required=True)
    pack.add_argument("--alignment", type=int, default=4096)
    pack.add_argument("--checkpoint-ranges", type=int, default=8)
    pack.add_argument("--output-dir", type=Path, required=True)
    pack.set_defaults(handler=_pack_owner)

    manifest_pack = subparsers.add_parser(
        "pack-owner-manifest",
        help="pack an optional Expert subset from a portable physical manifest",
    )
    manifest_pack.add_argument("--manifest", type=Path, required=True)
    manifest_pack.add_argument("--source-root", type=Path, required=True)
    manifest_pack.add_argument("--owner", required=True)
    manifest_pack.add_argument("--layers")
    manifest_pack.add_argument("--expert-ids")
    manifest_pack.add_argument("--alignment", type=int, default=4096)
    manifest_pack.add_argument("--checkpoint-ranges", type=int, default=8)
    manifest_pack.add_argument("--output-dir", type=Path, required=True)
    manifest_pack.set_defaults(handler=_pack_owner_manifest)

    bind = subparsers.add_parser(
        "bind-owner-pack",
        help="verify an owner pack and record its machine-local file identity",
    )
    bind.add_argument("--pack-dir", type=Path, required=True)
    bind.add_argument("--owner", required=True)
    bind.add_argument("--receipt", type=Path, required=True)
    bind.set_defaults(handler=_bind_owner_pack)

    io_benchmark = subparsers.add_parser(
        "benchmark-pack-io",
        help="measure a verified owner pack through one positional-I/O adapter",
    )
    io_benchmark.add_argument("--pack-dir", type=Path, required=True)
    io_benchmark.add_argument("--owner", required=True)
    io_benchmark.add_argument("--binding-receipt", type=Path, required=True)
    io_benchmark.add_argument("--reader", choices=("buffered", "direct"), required=True)
    io_benchmark.add_argument("--alignment", type=int, default=4096)
    io_benchmark.add_argument("--experts", help="comma-separated layer:id coordinates")
    io_benchmark.add_argument("--limit", type=int, default=16)
    io_benchmark.add_argument("--rounds", type=int, default=3)
    io_benchmark.add_argument(
        "--cache-control",
        choices=(
            "uncontrolled",
            "fadvise-dontneed",
            "externally-dropped",
            "warm",
        ),
        default="uncontrolled",
    )
    io_benchmark.add_argument("--output", type=Path, required=True)
    io_benchmark.set_defaults(handler=_benchmark_pack_io)

    compile_experts = subparsers.add_parser(
        "compile-experts",
        help="compile Experts through an auto-detected model Adapter",
    )
    compile_experts.add_argument("--manifest", type=Path, required=True)
    compile_experts.add_argument("--source-root", type=Path, required=True)
    compile_experts.add_argument("--owner", required=True)
    compile_experts.add_argument("--layers", required=True)
    compile_experts.add_argument("--expert-ids")
    compile_experts.add_argument("--adapter", default="auto")
    compile_experts.add_argument("--target-sm", required=True)
    compile_experts.add_argument("--alignment", type=int, default=4096)
    compile_experts.add_argument("--pack-gap-bytes", type=int, default=0)
    compile_experts.add_argument("--output-dir", type=Path, required=True)
    compile_experts.set_defaults(handler=_compile_experts)

    verify_package = subparsers.add_parser(
        "verify-execution-package",
        help="verify package and per-Expert block integrity",
    )
    verify_package.add_argument("--package-dir", type=Path, required=True)
    verify_package.add_argument("--output", type=Path)
    verify_package.set_defaults(handler=_verify_execution_package)

    compile_router = subparsers.add_parser(
        "compile-router",
        help="compile a resident Router through an auto-detected model Adapter",
    )
    compile_router.add_argument("--model", type=Path, required=True)
    compile_router.add_argument("--layer", type=int, required=True)
    compile_router.add_argument("--adapter", default="auto")
    compile_router.add_argument("--target-sm", required=True)
    compile_router.add_argument("--alignment", type=int, default=4096)
    compile_router.add_argument("--output-dir", type=Path, required=True)
    compile_router.set_defaults(handler=_compile_router)

    freeze_snapshot = subparsers.add_parser(
        "freeze-hf-snapshot",
        help="freeze a pinned Hugging Face file/content acquisition receipt",
    )
    freeze_snapshot.add_argument("--repo", required=True)
    freeze_snapshot.add_argument("--revision", required=True)
    freeze_snapshot.add_argument(
        "--hf-endpoint", default="https://huggingface.co"
    )
    freeze_snapshot.add_argument("--output", type=Path)
    freeze_snapshot.set_defaults(handler=_freeze_hf_snapshot)

    verify_snapshot = subparsers.add_parser(
        "verify-hf-snapshot",
        help="verify a local snapshot against a frozen acquisition receipt",
    )
    verify_snapshot.add_argument("--root", type=Path, required=True)
    verify_snapshot.add_argument("--receipt", type=Path, required=True)
    verify_snapshot.add_argument(
        "--hash-mode",
        choices=("metadata", "all"),
        default="all",
        help="metadata is download triage; all is required before Build",
    )
    verify_snapshot.add_argument(
        "--allow-content-root",
        type=Path,
        action="append",
        default=[],
        help="approved root for cache symlink targets; repeatable",
    )
    verify_snapshot.add_argument("--output", type=Path)
    verify_snapshot.set_defaults(handler=_verify_hf_snapshot)

    validate_activation = subparsers.add_parser(
        "validate-activation",
        help="validate a machine-local Runtime Activation Manifest",
    )
    validate_activation.add_argument("--manifest", type=Path, required=True)
    validate_activation.add_argument("--output", type=Path)
    validate_activation.set_defaults(handler=_validate_activation)

    size = subparsers.add_parser(
        "size-activation",
        help="derive the Expert Arena from Memory Rule H: MemTotal - floor - X_ext - every "
        "declared term (fails closed; the input Activation is never edited)",
    )
    size.add_argument("--manifest", type=Path, required=True)
    size.add_argument(
        "--budget", type=Path, required=True, help="memory-budget.json published with the Package"
    )
    size.add_argument("--mem-total", type=parse_bytes, help="default: /proc/meminfo MemTotal")
    size.add_argument(
        "--external", type=parse_bytes, help="measured baseline X_ext (default: the declared one)"
    )
    size.add_argument(
        "--output", type=Path, help="new Activation next to --manifest (created exclusively)"
    )
    size.set_defaults(handler=_size_activation)

    derive_io = subparsers.add_parser(
        "derive-activation-io",
        help="write a new v1 Activation with another Expert I/O policy (input is never edited)",
    )
    derive_io.add_argument("--manifest", type=Path, required=True)
    derive_io.add_argument(
        "--output", type=Path, help="new file next to --manifest (created exclusively)"
    )
    derive_io.add_argument("--io-mode", choices=IO_MODES, default="io-uring-direct")
    derive_io.add_argument(
        "--queue-depth", type=int, help="default: one full Arena demand wave, min(slots, 65536)"
    )
    derive_io.add_argument("--register-buffers", choices=BUFFER_POLICIES, default="disabled")
    derive_io.add_argument(
        "--manifest-only",
        action="store_true",
        help="skip binding/Package validation (e.g. an offline copy of the manifest)",
    )
    derive_io.add_argument(
        "--check",
        action="store_true",
        help="only report native I/O admission errors of --manifest; exit 1 if any",
    )
    derive_io.set_defaults(handler=_derive_activation_io)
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
