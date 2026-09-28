"""Four isolated original layer3 forwards, anchored to the unchanged 52c/671.

OFFLINE only: restore prior states, run unhooked then observed, require original
final states, and capture the actual HAS_INDEXER=False compilation. This is not
a native Package, a continuous prefix run, or a new numerical reference.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path


def require_same_bytes(actual, expected, label):
    """Compare opaque tensor bytes directly, never through JSON serialization."""
    if (
        type(actual) is not bytes
        or type(expected) is not bytes
        or len(actual) != len(expected)
    ):
        raise ValueError("immutable original byte extent differs: " + label)
    if actual != expected:
        offset = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        raise ValueError(f"{label} byte offset {offset} differs from original Worker")


def compare_state_bytes(expected_states, actual, *, position):
    """Require complete immutable raw states from an already authenticated source."""
    roles = [state.role for state in expected_states]
    if (
        type(actual) is not dict
        or len(set(roles)) != len(roles)
        or set(actual) != set(roles)
    ):
        raise ValueError("complete original state roles differ")
    rows = []
    for state in expected_states:
        value = actual[state.role]
        require_same_bytes(value, state.raw, f"p{position} {state.role}")
        rows.append(
            {
                "role": state.role,
                "bytes": len(value),
                "sha256": hashlib.sha256(value).hexdigest(),
                "byte_exact": True,
            }
        )
    return rows


def capture(args, staging):
    import layer_forward_probe as forward
    import layer_load_probe as load
    import norm_rope_probe as norm
    import query_rope_probe as query
    import shared_indexer_capture as observer
    import shared_indexer_history as history
    import sparse_mla_probe as pinned
    import verify_resident_operand_oracle as operands
    from nonzero_intermediates.capture import (
        _FIXED_HELPERS,
        require_same_profile,
        require_state_layout,
        source_files,
    )

    aot, frozen = query.aot, history.frozen
    sources = {
        Path(__file__): aot.file_sha256(Path(__file__)),
        Path(history.__file__): aot.file_sha256(Path(history.__file__)),
        Path(observer.__file__): aot.file_sha256(Path(observer.__file__)),
    }
    for name, digest in _FIXED_HELPERS.items():
        path = Path(__file__).parent / name
        frozen._same(aot.file_sha256(path), digest, "unchanged capture helper " + name)
        sources[path] = digest
    source_admission = Path(__file__).parent / "nonzero_intermediates/capture.py"
    source_admission_sha = (
        "6c4751e31ea0354e5da57f8ffbef9381daaa4ad5afb6a12c54069ea5bde262a5"
    )
    frozen._same(
        aot.file_sha256(source_admission),
        source_admission_sha,
        "unchanged shared source/profile admission helper",
    )
    sources[source_admission] = source_admission_sha
    source_files(pinned, args)
    for root, revision, label in (
        (args.vllm_source, pinned.layer_probe.freezer.VLLM_REVISION, "vLLM"),
        (args.deepgemm_source, pinned.common._DEEPGEMM_REVISION, "DeepGEMM"),
    ):
        aot.require_git_revision(root, revision, label)
    for variable, relative in (
        ("DG_JIT_CACHE_DIR", "deepgemm-cache"),
        ("TRITON_CACHE_DIR", "triton-cache"),
    ):
        path = staging / relative
        path.mkdir()
        os.environ[variable] = str(path)
    # These alter compilation/logging; use only the already pinned Worker
    # profile, never an environmental override to force an Oracle to match.
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        if name in os.environ:
            raise ValueError("detailed Lt logging is not part of the shared capture")

    import flashinfer
    import full_model_reference as full_reference
    import reference_profile
    import torch
    import triton
    import vllm
    from bridge_fixture import capture_official as official
    from torch.utils.cpp_extension import CUDA_HOME
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.common import kernels
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    official._validate_model_root(args.model_root)
    frozen._same(
        [torch.version.git_version, triton.__version__, flashinfer.__version__],
        ["cf30153c4c131c8164ee7798e5022d810682e2cb", "3.7.1", "0.6.17"],
        "actual reference versions",
    )
    site = Path(vllm.__file__).resolve().parent.parent
    binding = official.verify_reference_installation(args.image_binding, site_root=site)
    pinned_sources = source_files(pinned, args, site, binding)
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    for relative, digest in norm._TRITON_FILES.items():
        frozen._same(
            aot.file_sha256(site / relative), digest, "pinned Triton source " + relative
        )
        sources[site / relative] = digest
    ptxas = Path(get_ptxas(121).path)
    assembler = norm.assembler_evidence(
        path=str(ptxas),
        resolved_path=str(ptxas.resolve(strict=True)),
        sha256=aot.file_sha256(ptxas),
        version_output=get_ptxas_version(121),
    )
    sources[ptxas] = aot.file_sha256(ptxas)
    for name in ("config.json", "model.safetensors.index.json"):
        path = args.model_root / name
        sources[path] = aot.file_sha256(path)
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    frozen._same(
        [device.major, device.minor, device.multi_processor_count], [12, 1, 48], "GB10"
    )
    config = forward._make_vllm_config(args.model_root, 128, 64)
    rows = []

    def raw(value):
        return query._logical_bytes(value.detach().contiguous().cpu(), torch)

    def restore(value):
        dtype = {"BF16": torch.bfloat16, "U8": torch.uint8, "I32": torch.int32}[
            value.dtype
        ]
        tensor = (
            torch.frombuffer(bytearray(value.raw), dtype=dtype)
            .reshape(value.shape)
            .to(device="cuda")
        )
        require_state_layout(tensor, value)
        require_same_bytes(
            raw(tensor), value.raw, "actual restored source " + value.role
        )
        return tensor

    with history.shared_historical_inputs(args.reference) as fixture:
        original_helpers = fixture.receipt()["original_provenance"]["implementation"][
            "source_sha256"
        ]
        for name, module in (
            ("full_model_reference", full_reference),
            ("bridge_fixture.capture_official", official),
        ):
            path = Path(module.__file__)
            frozen._same(
                aot.file_sha256(path),
                original_helpers[name],
                "unchanged original helper " + name,
            )
            sources[path] = original_helpers[name]
        with (
            load._single_rank(config),
            set_current_vllm_config(config),
            reference_profile.worker_reference_profile(
                config,
                image_binding=args.image_binding,
                vllm_source=args.vllm_source,
                pdl_enabled=False,
            ) as profile,
            torch.inference_mode(),
        ):
            require_same_profile(
                json.loads(fixture.worker_profile_json), profile.identity
            )
            torch.cuda.reset_peak_memory_stats()
            topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
            reset_workspace_manager()
            init_workspace_manager(torch.device("cuda"))
            try:
                with forward._loaded_layer(args.model_root, 3, config, topk) as loaded:
                    layer = loaded.module
                    if (
                        type(layer) is not DeepseekV32DecoderLayer
                        or type(layer.self_attn) is not DeepseekV32Attention
                        or type(layer.self_attn.impl)
                        is not FlashInferMLASparseSM120Impl
                        or layer.self_attn.indexer is not None
                        or layer.self_attn.topk_indices_buffer is not topk
                    ):
                        raise ValueError(
                            "actual official shared layer3/provider/TopK owner differs"
                        )
                    caches, layouts = forward._allocate_caches(
                        layer, config, max_positions=128
                    )
                    frozen._same(
                        list(caches),
                        ["model.layers.3.self_attn.attn"],
                        "layer3 owns only its MLA cache",
                    )
                    cache = next(iter(caches.values()))
                    addresses = {
                        name: value.data_ptr() for name, value in caches.items()
                    }
                    for case in fixture.cases:
                        case_rows = []
                        for hooked in (False, True):
                            # Each independent replay starts from the original
                            # previous-position cache, NOT this capture's outputs.
                            if case.original_reset_zero:
                                cache.zero_()
                                require_same_bytes(
                                    raw(cache), bytes(83968), "original p0 reset"
                                )
                            else:
                                require_state_layout(cache, case.prior_cache)
                                cache.copy_(restore(case.prior_cache))
                                require_same_bytes(
                                    raw(cache),
                                    case.prior_cache.raw,
                                    "complete original prior cache",
                                )
                            inputs = {
                                value.role: restore(value)
                                for value in case.current_inputs
                            }
                            topk.fill_(-2)
                            topk[0].copy_(restore(case.inherited_topk))
                            require_same_bytes(
                                raw(topk[0]),
                                case.inherited_topk.raw,
                                "same-token original layer2 TopK",
                            )
                            metadata, slots = forward._decode_metadata(
                                layer, layouts, case.position
                            )
                            directory = (
                                staging
                                / f"position-{case.position}"
                                / ("observed" if hooked else "unhooked")
                            )
                            directory.mkdir(parents=True)
                            artifacts = {}

                            def save(
                                role,
                                tensor,
                                *,
                                artifacts=artifacts,
                                directory=directory,
                            ):
                                if (
                                    role in artifacts
                                    or not role.replace("_", "").isalnum()
                                ):
                                    raise ValueError(
                                        "duplicate/unsafe defined capture role"
                                    )
                                if not bool(
                                    torch.isfinite(tensor.float()).all().item()
                                ):
                                    raise ValueError(
                                        "nonfinite defined capture " + role
                                    )
                                with (directory / (role + ".bin")).open("xb") as stream:
                                    stream.write(raw(tensor))
                                record = aot.artifact_receipt(
                                    role, role + ".bin", directory
                                )
                                artifacts[role] = record
                                return copy.deepcopy(record)

                            hook = (
                                observer.observe_shared_indexer(
                                    torch, kernels, layer.self_attn, case.position, save
                                )
                                if hooked
                                else nullcontext(None)
                            )
                            with (
                                full_reference._capture_route(layer, True) as routes,
                                profile.observe_norms() as norms,
                                hook as observation,
                                set_forward_context(
                                    metadata,
                                    config,
                                    num_tokens=1,
                                    slot_mapping=slots,
                                    skip_compiled=True,
                                ),
                            ):
                                hidden, residual = layer(
                                    torch.tensor(
                                        [case.position],
                                        dtype=torch.int64,
                                        device="cuda",
                                    ),
                                    inputs["input_hidden"],
                                    inputs["input_residual"],
                                )
                                torch.cuda.synchronize()
                            frozen._same(
                                len(routes), 1, "one actual routed Expert selection"
                            )
                            frozen._same(
                                norms,
                                history._NORMS,
                                "actual original layer3 Norm dispatch",
                            )
                            actual = {
                                "hidden": hidden,
                                "residual": residual,
                                "topk": topk[0],
                                "route_ids": routes[0],
                                **caches,
                            }
                            for expected in case.expected_states:
                                require_state_layout(actual[expected.role], expected)
                            compared = compare_state_bytes(
                                case.expected_states,
                                {role: raw(value) for role, value in actual.items()},
                                position=case.position,
                            )
                            frozen._same(
                                {
                                    name: value.data_ptr()
                                    for name, value in caches.items()
                                },
                                addresses,
                                "unchanged original MLA allocation",
                            )
                            if hooked:
                                frozen._same(
                                    observation["completed"],
                                    True,
                                    "original shared calls completed",
                                )
                                blobs = observation.pop("kernel_artifacts")
                                for name, content in blobs.items():
                                    kernel_dir = directory / name
                                    kernel_dir.mkdir()
                                    for kind, payload in content.items():
                                        filename = (
                                            "kernel.cubin"
                                            if kind == "cubin"
                                            else "diagnostic.ptx"
                                        )
                                        with (kernel_dir / filename).open(
                                            "xb"
                                        ) as stream:
                                            stream.write(payload)
                                    compiled = observation["compiled"][name]
                                    cubin = kernel_dir / "kernel.cubin"
                                    frozen._same(
                                        aot.file_sha256(cubin),
                                        compiled["cubin_sha256"],
                                        "captured cubin bytes",
                                    )
                                    compiled["binary"] = aot.inspect_single_elf_no_ptx(
                                        Path(CUDA_HOME),
                                        cubin,
                                        expected_elf_arch="sm_121a",
                                    )
                                    frozen._same(
                                        list(
                                            aot.kernel_entry_symbols(
                                                Path(CUDA_HOME), cubin
                                            )
                                        ),
                                        [compiled["entry"]],
                                        "single original entry",
                                    )
                                    compiled["artifacts"] = {
                                        kind: aot.artifact_receipt(
                                            kind, filename, kernel_dir
                                        )
                                        for kind, filename in (
                                            ("cubin", "kernel.cubin"),
                                            ("diagnostic_ptx", "diagnostic.ptx"),
                                        )
                                    }
                            case_rows.append(
                                {
                                    "hooked": hooked,
                                    "states_byte_exact": True,
                                    "states": compared,
                                    "norm_dispatch": norms,
                                    "observation": observation,
                                    "artifacts": artifacts,
                                }
                            )
                            print(
                                f"position={case.position} hooked={hooked} original_states_byte_exact=true",
                                flush=True,
                            )
                            del hidden, residual, actual, inputs, routes
                        rows.append(
                            {
                                "position": case.position,
                                "token": case.token,
                                "runs": case_rows,
                            }
                        )
                    load_receipt = loaded.load_receipt
                    profile_identity = profile.identity
                    maximum = max(
                        torch.cuda.max_memory_allocated(),
                        torch.cuda.max_memory_reserved(),
                        load._rss_bytes(),
                    )
                    if maximum > 96 * 1024**3:
                        raise ValueError(
                            "bounded capture exceeded diagnostic 96GiB counter guard"
                        )
                    del layer, caches, cache, topk
            finally:
                reset_workspace_manager()
            libraries = pinned._loaded_libraries(site, binding)
        fixture_receipt = fixture.receipt()
    frozen._same(
        source_files(pinned, args, site, binding),
        pinned_sources,
        "unchanged native sources",
    )
    official.verify_reference_installation(args.image_binding, site_root=site)
    for path, digest in sources.items():
        frozen._same(aot.file_sha256(path), digest, "unchanged capture source/compiler")
    for row in rows:
        for run in row["runs"]:
            directory = (
                staging
                / f"position-{row['position']}"
                / ("observed" if run["hooked"] else "unhooked")
            )
            compiled = run["observation"]["compiled"] if run["hooked"] else {}
            frozen._same(
                sorted(p.name for p in directory.iterdir()),
                sorted([role + ".bin" for role in run["artifacts"]] + list(compiled)),
                "defined artifact and kernel directory closure",
            )
            for role, record in run["artifacts"].items():
                frozen._same(
                    aot.artifact_receipt(role, role + ".bin", directory),
                    record,
                    "unchanged captured defined tensor " + role,
                )
            for role, kernel in compiled.items():
                kernel_dir = directory / role
                frozen._path(kernel_dir)
                frozen._same(
                    sorted(p.name for p in kernel_dir.iterdir()),
                    ["diagnostic.ptx", "kernel.cubin"],
                    "compiled artifact file closure",
                )
                for kind, filename in (
                    ("cubin", "kernel.cubin"),
                    ("diagnostic_ptx", "diagnostic.ptx"),
                ):
                    frozen._same(
                        aot.artifact_receipt(kind, filename, kernel_dir),
                        kernel["artifacts"][kind],
                        "unchanged captured compiled " + kind,
                    )
                    frozen._same(
                        aot.file_sha256(kernel_dir / filename),
                        kernel[kind + "_sha256"],
                        "observed and saved compiled bytes " + kind,
                    )
    licenses = {}
    license_sources = {
        name: (getattr(args, root) / relative, digest)
        for name, (root, relative, digest) in pinned._LICENSES.items()
    }
    triton_license = "triton-3.7.1.dist-info/licenses/LICENSE"
    license_sources["triton.LICENSE"] = (
        site / triton_license,
        norm._TRITON_FILES[triton_license],
    )
    for name, (source, digest) in license_sources.items():
        aot.copy_regular_file(source, staging / name)
        frozen._same(
            aot.file_sha256(staging / name), digest, "copied pinned license " + name
        )
        licenses[name] = aot.artifact_receipt(name, name, staging)
    return {
        "schema_version": 1,
        "kind": "original-layer3-shared-indexer-capture",
        "capture_completed": True,
        "numerical_acceptance": False,
        "native_parity": False,
        "continuous_execution": False,
        "original_reference_rerun": False,
        "scope": "four isolated original-history restores, each unhooked then observed",
        "fixture": fixture_receipt,
        "rows": rows,
        "load": load_receipt,
        "worker_reference_profile": profile_identity,
        "assembler": assembler,
        "finalizer": finalizer,
        "upstream_sources": pinned_sources,
        "upstream_source_admission": {
            "vllm": {
                "kind": "git-checkout-and-pinned-files",
                "revision": pinned.layer_probe.freezer.VLLM_REVISION,
            },
            "deepgemm": {
                "kind": "git-checkout-and-pinned-files",
                "revision": pinned.common._DEEPGEMM_REVISION,
            },
            "flashinfer": {
                "kind": "pinned-source-archive-files",
                "revision": pinned._FLASHINFER_REVISION,
                "git_checkout_verified": False,
                "scope": "same exact source and license byte pins as the frozen original-call capture",
            },
        },
        "source_sha256": {str(p): d for p, d in sources.items()},
        "licenses": licenses,
        "mapped_libraries": libraries,
        "observed_allocator_rss_max_bytes": maximum,
        "complete_uma_budget_proven": False,
    }


def main(argv=None):
    from shared_indexer_history import frozen

    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "model-root",
        "vllm-source",
        "deepgemm-source",
        "flashinfer-source",
        "image-binding",
        "reference",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    for name in (
        "vllm_source",
        "deepgemm_source",
        "flashinfer_source",
        "image_binding",
        "reference",
        "output",
    ):
        setattr(args, name, frozen._path(getattr(args, name)))
    if args.output.exists():
        raise ValueError("fresh nonexistent capture output required")
    staging = Path(tempfile.mkdtemp(prefix=".shared-capture-", dir=args.output.parent))
    try:
        result = capture(args, staging)
        payload = frozen.aot.canonical_json(result) + b"\n"
        with (staging / "receipt.json").open("xb") as stream:
            stream.write(payload)
        frozen.aot.publish_staging_directory(staging, args.output)
        print(
            json.dumps(
                {"capture_completed": True, "receipt_sha256": frozen._sha(payload)}
            ),
            flush=True,
        )
    except BaseException as error:
        print(
            json.dumps(
                {
                    "capture_completed": False,
                    "retained_staging": str(staging),
                    "error": str(error),
                }
            ),
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    main()
