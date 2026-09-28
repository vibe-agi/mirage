"""Main-only bounded original-call capture, anchored to the frozen 52c/671 Worker.

Three isolated history restores, unhooked then observed; not a new continuous
reference or Mirage execution. Python/checkpoint/JIT are OFFLINE only.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nonzero_intermediates.history import frozen, historical_inputs

MODEL_SHA = "7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5"
PLAN_SHA = "16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6"
_FIXED_HELPERS = {
    "layer_forward_probe.py": "7877d9dcb5812f0b1fff82bf29c293376ee4a660cd0b142ad98109b28a45d073",
    "layer_load_probe.py": "8236dec469467d5c10276874c898970a03b98c75923b68f8ae5926f4ee80d365",
    "reference_profile.py": "37bd4308080e3c6c270b6280f83ea4cf1bb8fbf7f328b1f25b09bb01afd7f245",
    "verify_resident_operand_oracle.py": "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49",
    "sparse_mla_probe.py": "aba4bb7a775a0d1191431f44fc14d5351e9534dc3e89277b8c1133d6d415c59f",
}
# Existing reviewed Package-reader/binding corrections, also admitted by the
# Query native consumer. Do not edit historical producer sources or receipts.
_HELPER_TRANSITIONS = {
    "qkv_a_probe.py": (
        "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64",
        "d2efdd27f0d6ace4aeb0d1272780b3343ec3ece17159b7ebc2943767eca08319"),
    "verify_resident_operand_oracle.py": (
        "d4f34de21fc5416211dcce37cca899225a9b0e9f691f7389dcc44051109d35a9",
        "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49"),
}


def source_files(pinned, args, site=None, binding=None):
    helpers = dict(pinned._HELPERS)
    for name, (old, current) in _HELPER_TRANSITIONS.items():
        frozen._same(helpers[name], old, "known historical helper pin " + name)
        helpers[name] = current
    # Isolated offline source admission only; every file is still verified by
    # the original checker. Restore its original table on every exit.
    with patch.object(pinned, "_HELPERS", helpers):
        return pinned._source_files(args, site, binding)


def require_same_profile(previous, current):
    expected = copy.deepcopy(previous)
    helpers = expected["sources"]["helper_source_sha256"]
    frozen._same(helpers["aot_freeze_support"],
                 "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b",
                 "old Worker offline helper")
    helpers["aot_freeze_support"] = (
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380")
    frozen._same(current, expected, "same Worker numerical profile")


def require_state_layout(tensor, expected):
    dtype = {"BF16": "torch.bfloat16", "U8": "torch.uint8", "I32": "torch.int32"}[expected.dtype]
    frozen._same([str(tensor.dtype), list(tensor.shape)], [dtype, list(expected.shape)],
                 "actual frozen state dtype/shape " + expected.role)


def capture(args, staging):
    import layer_forward_probe as forward
    import layer_load_probe as load
    import query_rope_probe as query
    import sparse_mla_probe as pinned
    import verify_resident_operand_oracle as operands
    from nonzero_intermediates import history, observe

    aot = frozen.aot
    sources = {Path(__file__): aot.file_sha256(Path(__file__)),
               Path(history.__file__): aot.file_sha256(Path(history.__file__)),
               Path(observe.__file__): aot.file_sha256(Path(observe.__file__))}
    for name, digest in _FIXED_HELPERS.items():
        path = Path(__file__).parent.parent / name
        frozen._same(aot.file_sha256(path), digest, "frozen offline helper " + name)
        sources[path] = digest
    source_files(pinned, args)
    aot.require_git_revision(args.vllm_source, pinned.layer_probe.freezer.VLLM_REVISION, "vLLM")
    aot.require_git_revision(args.deepgemm_source, pinned.common._DEEPGEMM_REVISION, "DeepGEMM")
    for name, digest in (("config.json", operands._CONFIG_SHA256),
                         ("model.safetensors.index.json", operands._INDEX_SHA256)):
        path = args.model_root / name
        frozen._same(aot.file_sha256(path), digest, "official source " + name)
        sources[path] = digest
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        if name in os.environ:
            raise ValueError("detailed Lt logging is not part of this diagnostic")
    for variable, relative in (("DG_JIT_CACHE_DIR", "deepgemm-cache"),
                               ("TRITON_CACHE_DIR", "triton-cache")):
        path = staging / relative
        path.mkdir()
        os.environ[variable] = str(path)

    import flashinfer
    import reference_profile
    import torch
    import triton
    import vllm
    from bridge_fixture import capture_official as official
    from flashinfer.mla import _sparse_mla_sm120 as sparse
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers import sparse_attn_indexer as indexer
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.common import kernels
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    frozen._same([torch.version.git_version, triton.__version__, flashinfer.__version__],
                 ["cf30153c4c131c8164ee7798e5022d810682e2cb", "3.7.1", "0.6.17"],
                 "actual upstream versions")
    site = Path(vllm.__file__).resolve().parent.parent
    binding = official.verify_reference_installation(args.image_binding, site_root=site)
    pinned_sources = source_files(pinned, args, site, binding)
    finalizer = operands._finalizer_source(args.vllm_source, site, process_weights_after_loading)
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    frozen._same([device.major, device.minor, device.multi_processor_count], [12, 1, 48], "GB10")
    config = forward._make_vllm_config(args.model_root, 128, 64)
    rows, weight_rows, globals_rows = [], [], []

    def raw(value):
        return query._logical_bytes(value.detach().contiguous().cpu(), torch)

    with historical_inputs(args.reference) as fixture, operands._verified_package(
        args.package, MODEL_SHA
    ) as (package, read_view):
        frozen._same(package["verification"]["plan_sha256"], PLAN_SHA, "actual Plan")
        with load._single_rank(config), set_current_vllm_config(config), reference_profile.worker_reference_profile(
            config, image_binding=args.image_binding, vllm_source=args.vllm_source, pdl_enabled=False
        ) as profile, torch.inference_mode():
            require_same_profile(json.loads(fixture.worker_profile_json), profile.identity)
            torch.cuda.reset_peak_memory_stats()
            topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
            reset_workspace_manager()
            init_workspace_manager(torch.device("cuda"))
            try:
                with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
                    layer = loaded.module
                    if (type(layer) is not DeepseekV32DecoderLayer
                        or type(layer.self_attn) is not DeepseekV32Attention
                        or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl):
                        raise ValueError("actual official layer0/provider differs")
                    layer_views = [v for v in package["views"]
                                   if v["view_id"].startswith("resident.layer.0.")]
                    frozen._same(len(layer_views), 21, "complete layer0 weight closure")
                    parameters = {"model.layers.0." + n: v for n, v in layer.named_parameters()}
                    spec = operands._load_config(args.model_root)
                    for view in layer_views:
                        name = operands._native_parameter_name(view["view_id"])
                        weight_rows.append(operands._compare_native_operand(
                            parameters[name], view, read_view(view["view_id"]), spec))
                    parameters.clear()
                    rope = read_view("resident.rope.cos_sin_cache")
                    for name in ("rotary_emb", "indexer_rope_emb"):
                        if raw(getattr(layer.self_attn, name).cos_sin_cache[:128]) != rope:
                            raise ValueError("unchanged Package RoPE differs: " + name)
                    globals_rows.append({"role": "rope", "sha256": aot.sha256(rope), "bytes": len(rope)})
                    caches, layouts = forward._allocate_caches(layer, config, max_positions=128)
                    addresses = {name: value.data_ptr() for name, value in caches.items()}
                    selected = pinned.common.qkv_package_inputs(package)
                    for case in fixture.cases:
                        embedding = forward._read_tensor_row(args.model_root, "model.embed_tokens.weight", case.token).to(
                            device="cuda", dtype=config.model_config.dtype)
                        value = raw(embedding)
                        frozen._same(aot.sha256(value), case.expected_states[0].sha256, "actual current embedding")
                        if value != read_view(selected["embedding"]["view_id"],
                                              offset=case.token * 12288, length=12288):
                            raise ValueError("Package official embedding row differs")
                        case_rows = []
                        for hooked in (False, True):
                            # Explicit OFFLINE prior-state restoration. These
                            # bytes never go to the Mirage native executable.
                            for state in case.cache_inputs:
                                destination = caches[state.role]
                                frozen._same([str(destination.dtype), list(destination.shape)],
                                             ["torch.uint8", list(state.shape)], "prior cache geometry")
                                restored = torch.frombuffer(bytearray(state.raw), dtype=torch.uint8).reshape(state.shape)
                                destination.copy_(restored.to(device="cuda"))
                                frozen._same(aot.sha256(raw(destination)), state.sha256, "actual restored history")
                            topk.fill_(-2)
                            metadata, slots = forward._decode_metadata(layer, layouts, case.position)
                            torch.cuda.synchronize()
                            directory = staging / f"position-{case.position}" / ("observed" if hooked else "unhooked")
                            directory.mkdir(parents=True)
                            artifacts = {}

                            def save(role, tensor, *, artifacts=artifacts, directory=directory):
                                if role in artifacts or not role.replace("_", "").isalnum():
                                    raise ValueError("duplicate/unsafe capture role")
                                if not bool(torch.isfinite(tensor.float()).all().item()):
                                    raise ValueError("nonfinite defined capture " + role)
                                payload = raw(tensor)
                                path = directory / (role + ".bin")
                                with path.open("xb") as stream:
                                    stream.write(payload)
                                record = {"tensor": pinned.layer_probe._tensor(tensor),
                                          "artifact": aot.artifact_receipt(role, path.name, directory)}
                                artifacts[role] = record
                                return copy.deepcopy(record)

                            observer = observe.observe_nonzero(torch, kernels, indexer, sparse, layer.self_attn,
                                                               case.position, save) if hooked else nullcontext(None)
                            with profile.observe_norms() as norms, observer as observation, set_forward_context(
                                metadata, config, num_tokens=1, slot_mapping=slots, skip_compiled=True
                            ):
                                input_hidden = embedding.clone()
                                hidden, residual = layer(torch.tensor([case.position], dtype=torch.int64, device="cuda"),
                                                         input_hidden, None)
                                torch.cuda.synchronize()
                            actual = {"input_hidden": embedding, "hidden": hidden, "residual": residual,
                                      "topk": topk[0], **caches}
                            compared = []
                            for expected in case.expected_states:
                                require_state_layout(actual[expected.role], expected)
                                payload = raw(actual[expected.role])
                                frozen._same([len(payload), aot.sha256(payload)],
                                             [len(expected.raw), expected.sha256],
                                             f"original p{case.position} state " + expected.role)
                                compared.append({**expected.receipt(), "byte_exact": True})
                            frozen._same({n: v.data_ptr() for n, v in caches.items()}, addresses,
                                         "original cache allocation remains bound")
                            if hooked:
                                frozen._same(observation["completed"], True, "all actual calls observed")
                            case_rows.append({"hooked": hooked, "six_states_byte_exact": True,
                                              "states": compared, "norm_dispatch": norms,
                                              "observation": observation, "artifacts": artifacts})
                            print(f"position={case.position} hooked={hooked} six_states_byte_exact=true", flush=True)
                            del hidden, residual, input_hidden, actual
                        rows.append({"position": case.position, "token": case.token, "runs": case_rows})
                    load_receipt = loaded.load_receipt
                    profile_identity = profile.identity
                    maximum = max(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), load._rss_bytes())
                    if maximum > 96 * 1024**3:
                        raise ValueError("bounded reference exceeds diagnostic 96GiB counter guard")
                    del layer, caches, embedding, topk
            finally:
                reset_workspace_manager()
            libraries = pinned._loaded_libraries(site, binding)
        fixture_receipt = fixture.receipt()
        verification = copy.deepcopy(package["verification"])
    # All source-package and historical FDs have reverified and closed before
    # root-last publication. Keep compiler caches only as diagnostic artifacts.
    frozen._same(source_files(pinned, args, site, binding), pinned_sources, "unchanged native sources")
    official.verify_reference_installation(args.image_binding, site_root=site)
    for path, digest in sources.items():
        frozen._same(aot.file_sha256(path), digest, "unchanged capture helper/source")
    for row in rows:
        for run in row["runs"]:
            directory = staging / f"position-{row['position']}" / ("observed" if run["hooked"] else "unhooked")
            frozen._same(sorted(p.name for p in directory.iterdir()),
                         sorted(name + ".bin" for name in run["artifacts"]), "capture file closure")
            for role, record in run["artifacts"].items():
                frozen._same(aot.artifact_receipt(role, role + ".bin", directory),
                             record["artifact"], "unchanged captured artifact")
    licenses = {}
    for name, (root, relative, digest) in pinned._LICENSES.items():
        payload = (getattr(args, root) / relative).read_bytes()
        frozen._same(aot.sha256(payload), digest, "upstream license")
        with (staging / name).open("xb") as stream:
            stream.write(payload)
        licenses[name] = aot.artifact_receipt(name, name, staging)
    return {"schema_version": 1, "kind": "original-nonzero-layer0-intermediate-capture",
            "capture_completed": True, "numerical_acceptance": False,
            "mirage_native_qualified": False, "continuous_execution": False,
            "scope": "three isolated prior-cache restores, unhooked/observed original layer calls",
            "diagnostic_perturbation": "synchronized logical-view copies only",
            "fixture": fixture_receipt, "package_verification": verification,
            "package_operands": weight_rows, "package_globals": globals_rows,
            "load": load_receipt, "worker_reference_profile": profile_identity, "finalizer": finalizer,
            "rows": rows, "source_sha256": {str(p): d for p, d in sources.items()},
            "upstream_sources": pinned_sources, "helper_pin_transitions": _HELPER_TRANSITIONS,
            "mapped_libraries": libraries, "licenses": licenses,
            "observed_allocator_rss_max_bytes": maximum, "complete_uma_budget_proven": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-root", "package", "vllm-source", "deepgemm-source",
                 "flashinfer-source", "image-binding", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    for name in ("package", "vllm_source", "deepgemm_source", "flashinfer_source",
                 "image_binding", "reference", "output"):
        setattr(args, name, frozen._path(getattr(args, name)))
    if args.output.exists():
        raise ValueError("fresh nonexistent capture output required")
    staging = Path(tempfile.mkdtemp(prefix=".nonzero-capture-", dir=args.output.parent))
    try:
        report = capture(args, staging)
        payload = frozen.aot.canonical_json(report) + b"\n"
        with (staging / "receipt.json").open("xb") as stream:
            stream.write(payload)
        frozen.aot.publish_staging_directory(staging, args.output)
        print(json.dumps({"capture_completed": True, "receipt_sha256": frozen._sha(payload)}), flush=True)
    except BaseException as error:
        # Keep failed evidence; never leave a completed published root.
        print(json.dumps({"capture_completed": False, "retained_staging": str(staging),
                          "error": str(error)}), file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
