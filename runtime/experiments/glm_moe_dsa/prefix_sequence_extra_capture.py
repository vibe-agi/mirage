"""OFFLINE p1..64 layer3/tail supplement to the unchanged 52c/671 archive.

The two fresh upstream workers restore original history for isolated replays.
No restored input or capture is a Mirage online input. Byte authentication does
not prove that a producer ran, nor qualify continuous native execution or C4.
"""

from __future__ import annotations

import json
import argparse
import gc
import inspect
import math
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import prefix_extra_capture as old
import prefix_reference as original
from shared_indexer_history import SharedCase

frozen = old.frozen
aot = old.aot
POSITIONS = tuple(range(1, 65))
OBSERVED_ROLES = tuple(old._SPECS)
_PROFILE_SHA256 = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
_OLD_CAPTURE_SHA256 = "4798b78730987dda81a5996d48941d302929e3d3780e4442acf8da5779d3a821"


@dataclass(frozen=True)
class ReplaySequence:
    cases: tuple[SharedCase, ...]
    worker_profile_json: bytes
    original_provenance_json: bytes

    def receipt(self):
        return {
            "scope": {
                "offline_upstream_replay_only": True,
                "mirage_native_input_authorized": False,
                "positions": list(POSITIONS),
                "position_0_reused_from_frozen_pair": True,
                "continuous_prefix_execution": False,
                "complete_C4": False,
                "tail_is_prefix_diagnostic_not_full_model_prediction": True,
            },
            "cases": [case.receipt() for case in self.cases],
            "original": json.loads(self.original_provenance_json),
        }


@contextmanager
def replay_nonzero(original_dir):
    """Authenticate all original extents before selecting p1..64; reverify on exit."""
    with original.prefix_reference(original_dir) as reference:
        cases = []
        for p in POSITIONS:
            position = reference.positions[p]
            layer, producer = position.layers[3], position.layers[2]
            prior = reference.positions[p - 1].layers[3].expected_states[2]
            cases.append(SharedCase(
                p, position.token, layer.expected_inputs,
                producer.expected_states[:2], producer.expected_states[-1],
                prior, layer.expected_states,
            ))
        yield ReplaySequence(tuple(cases), reference.worker_profile_json,
                             reference.original_provenance_json)


@dataclass(frozen=True)
class PositionSupplement:
    position: int
    roles: tuple[tuple[str, bytes], ...]


@dataclass(frozen=True)
class NonzeroSupplement:
    positions: tuple[PositionSupplement, ...]
    worker_profile_json: bytes
    receipt_sha256: str
    producer_sha256: str


@dataclass(frozen=True)
class _PositionReference:
    """Only supplies the case used by the old position-independent byte helper."""
    case: SharedCase


def compare_position_pair(first, second, case):
    """Complete immutable byte comparison; no fresh-worker execution claim."""
    if type(case) is not SharedCase or type(case.position) is not int or case.position not in POSITIONS:
        raise ValueError("nonzero original position required")
    # Reuse the frozen 15-role finite/arithmetic/old-state byte checks. The
    # helper consumes only .case; this is not ReplayP0 and has no p0 receipt.
    reference = _PositionReference(case)
    checked = old.validate_capture(first, reference)
    old.validate_capture(second, reference)
    for name in OBSERVED_ROLES:
        if first[name] != second[name]:
            raise ValueError(f"fresh position {case.position} capture differs: {name}")
    return {"position": case.position, "byte_exact": True,
            "artifacts": checked["artifacts"],
            "upstream_execution_proven_by_bytes": False}


def run_position_passes(replay, execute):
    """Schedule fixed isolated upstream calls, not a model/runtime framework.

The external callable restores the case inputs/history and executes the already
loaded original layer/tail. A failed pass immediately stops the experiment.
"""
    if (type(replay) is not ReplaySequence or type(replay.cases) is not tuple
            or tuple((case.position, case.token) for case in replay.cases)
            != tuple((p, p + 42) for p in POSITIONS)):
        raise ValueError("exact p1..64 replay schedule required")
    rows = []
    for case in replay.cases:
        unhooked = execute(case, False)
        old.validate_role_set(unhooked, old._COMMON_ROLES, "unhooked complete roles")
        observed = execute(case, True)
        checked = old.validate_capture(observed, _PositionReference(case))
        for name in old._COMMON_ROLES:
            if type(unhooked[name]) is not bytes or unhooked[name] != observed[name]:
                raise ValueError(f"position {case.position} unhooked/observed differs: {name}")
        rows.append({"position": case.position, "token": case.token, "checked": checked})
    return rows


def _digest(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected lowercase SHA-256 required")
    return value


def _pair_fields(replay):
    return {
        "schema_version": 1, "kind": "glm-moe-dsa-prefix3-extra-nonzero-pair",
        "pair_verified": True, "fresh_worker_count": 2,
        "actual_position_replays": 256, "layer_loads_per_worker": 1,
        "tail_loads_per_worker": 1, "native_parity": False,
        "complete_C4": False, "original_65_reference_rerun": False,
        "public_blas_log_review_required": True,
        "reference": replay.receipt(), "scope": replay.receipt()["scope"],
        "head_weight_reference": old._HEAD_WEIGHT_REFERENCE,
    }


@contextmanager
def nonzero_reference(original_dir, nonzero_dir, *, receipt_sha256):
    """Authenticate all paired tensor bytes; fresh execution is Main's gate.

Keep each actual regular FD until exit and reverify it after the caller. The
returned producer SHA is read from THIS file, not trusted from a receipt field;
the caller must bind that SHA to its independently reviewed frozen source.
Compiler/provider/execution artifacts remain bound by the root receipt and are
independently audited by the producer's parent and Main, not executed here.
"""
    root = frozen._path(nonzero_dir)
    with ExitStack() as stack:
        retained = []

        def read(path, maximum, digest=None):
            path = frozen._path(path)
            reader = frozen.BufferedPreadReader(path)
            stack.callback(reader.close)
            if digest is None:
                if not 0 < reader.identity.size <= maximum:
                    raise ValueError("bounded source file size differs")
                digest = aot.sha256(reader.read_exact(0, reader.identity.size, path.name))
            payload = frozen._read(reader, path, maximum, _digest(digest))
            retained.append((reader, path, maximum, digest))
            return payload

        receipt_sha256 = _digest(receipt_sha256)
        receipt = frozen._json(read(root / "receipt.json", 32 * 1024**2, receipt_sha256))
        script = read(Path(__file__), 2 * 1024**2)
        producer_sha256 = aot.sha256(script)
        read(Path(old.__file__), 2 * 1024**2, _OLD_CAPTURE_SHA256)
        sources = receipt["source_sha256"]
        if type(sources) is not dict:
            raise ValueError("producer source map differs")
        for name, digest in sources.items():
            if type(name) is not str:
                raise ValueError("producer source path differs")
            _digest(digest)
        for filename, expected in (("prefix_sequence_extra_capture.py", producer_sha256),
                                   ("prefix_extra_capture.py", _OLD_CAPTURE_SHA256)):
            suffix = "/runtime/experiments/glm_moe_dsa/" + filename
            frozen._same([digest for name, digest in sources.items() if name.endswith(suffix)],
                         [expected], "actual reviewed producer source " + filename)
        replay = stack.enter_context(replay_nonzero(original_dir))
        for name, expected in _pair_fields(replay).items():
            frozen._same(receipt[name], expected, "nonzero pair receipt " + name)
        profile = aot.canonical_json(receipt["worker_reference_profile"])
        frozen._same(old.validate_profile(replay, receipt["worker_reference_profile"]),
                     _PROFILE_SHA256, "reviewed Worker profile")
        files = receipt["raw_files"]
        if type(files) is not dict:
            raise ValueError("complete raw file map required")
        for name, row in files.items():
            if (type(name) is not str or Path(name).is_absolute()
                    or any(part in ("", ".", "..") for part in name.split("/"))):
                raise ValueError("unsafe pair artifact path")
            if (type(row) is not dict or set(row) != {"file", "bytes", "sha256"}
                    or row["file"] != name or type(row["bytes"]) is not int or row["bytes"] < 0):
                raise ValueError("pair artifact descriptor differs")
            _digest(row["sha256"])
        expected_names = {
            f"{run}/position-{p:03d}/{directory}/{role}.bin"
            for p in POSITIONS for run in ("first", "second")
            for directory, roles in (("observed", OBSERVED_ROLES), ("unhooked", old._COMMON_ROLES))
            for role in roles
        }
        actual_names = {name for name in files if "/observed/" in name or "/unhooked/" in name}
        if actual_names != expected_names:
            raise ValueError("complete p1..64 paired raw role set differs")
        pairs, positions = [], []
        for case in replay.cases:
            captures = []
            for run in ("first", "second"):
                values = {}
                for directory, roles in (("observed", OBSERVED_ROLES), ("unhooked", old._COMMON_ROLES)):
                    for role in roles:
                        name = f"{run}/position-{case.position:03d}/{directory}/{role}.bin"
                        size = old._SPECS[role][3]
                        frozen._same(files[name]["bytes"], size, "original role extent " + name)
                        payload = read(root / name, size, files[name]["sha256"])
                        if directory == "observed":
                            values[role] = payload
                        elif payload != values[role]:
                            raise ValueError("observed/unhooked bytes differ: " + name)
                captures.append(values)
            pairs.append(compare_position_pair(*captures, case))
            positions.append(PositionSupplement(case.position, tuple(captures[0].items())))
        frozen._same(receipt["pair"], {"byte_exact": True, "positions": pairs,
                     "upstream_execution_proven_by_bytes": False}, "complete position-pair checks")
        try:
            yield NonzeroSupplement(tuple(positions), profile, receipt_sha256, producer_sha256)
        finally:
            for reader, path, maximum, digest in retained:
                frozen._read(reader, path, maximum, digest)


def _preflight(args):
    # The unchanged helper admits the pinned installation and source closure.
    # Its p0 context only reads the original archive; it executes no reference.
    sources = old._preflight(args)
    frozen._same(aot.file_sha256(Path(old.__file__)), _OLD_CAPTURE_SHA256,
                 "frozen p0 orchestration/helper source")
    with replay_nonzero(args.reference):
        pass
    return sources


def _worker(args):
    """One actual upstream layer/tail load; 128 isolated original calls."""
    sources = _preflight(args)
    import full_model_reference as full
    import kw_probe as kw
    import layer_forward_probe as forward
    import layer_load_probe as load
    import norm_rope_probe as norm_probe
    import reference_profile
    import sparse_mla_probe as pinned
    import verify_resident_operand_oracle as operands
    from bridge_fixture import capture_official as official
    from bridge_fixture.capture_hook import BridgeCaptureHook
    from lm_head_probe import probe as head_probe
    from nonzero_intermediates.capture import source_files
    from shared_indexer_probe import compare_state_bytes, require_same_bytes

    for name, expected in kw._vendor_environment(args.output).items():
        frozen._same(os.environ.get(name), expected, "capture environment " + name)
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        if name in os.environ:
            raise ValueError("detailed Lt logging is outside the frozen Worker profile")
    compiler_sources = old._pinned_compiler_sources(args)
    if args.compiler_source_root != args.output.parent / "compile-sources":
        raise ValueError("compiler source pool must belong to this fresh pair")
    wrappers = old.install_compiler_wrappers(
        args.output / "compiler-wrappers", cc=Path(old._COMPILERS["cc"][0]),
        cc_sha256=old._COMPILERS["cc"][1],
        cuda_utils_sha256=old._COMPILER_SOURCE_PINS["triton/backends/nvidia/driver.c"],
        nvcc=Path(old._COMPILERS["nvcc"][0]), nvcc_sha256=old._COMPILERS["nvcc"][1],
        compile_sources=args.compiler_source_root)
    os.environ.update(wrappers["environment"])
    for name, dirname in (("DG_JIT_CACHE_DIR", "deepgemm-cache"), ("TRITON_CACHE_DIR", "triton-cache")):
        directory = args.output / dirname
        directory.mkdir()
        os.environ[name] = str(directory)

    import torch
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers import logits_processor, utils
    from vllm.model_executor.layers import vocab_parallel_embedding as embedding
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import FlashInferMLASparseSM120Impl
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    frozen._same([device.major, device.minor, device.multi_processor_count], [12, 1, 48], "actual GB10")
    site = Path(vllm.__file__).resolve().parent.parent
    binding = official.verify_reference_installation(args.image_binding, site_root=site)
    upstream_sources = source_files(pinned, args, site, binding)
    extra_sources = {**head_probe._NORM_SOURCES, **head_probe._HEAD_SOURCES}
    for relative, digest in extra_sources.items():
        frozen._same(aot.file_sha256(site / relative), digest, "installed tail source " + relative)
    finalizer = operands._finalizer_source(args.vllm_source, site, process_weights_after_loading)
    config = forward._make_vllm_config(args.model_root, 128, 64)
    frozen._same(config.model_config.hf_config.routed_scaling_factor, 2.5, "official Router scale")

    def raw(value):
        return value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()

    def restore(value):
        dtype = {"BF16": torch.bfloat16, "I32": torch.int32, "U8": torch.uint8}[value.dtype]
        tensor = torch.frombuffer(bytearray(value.raw), dtype=dtype).reshape(value.shape).to("cuda:0")
        require_same_bytes(raw(tensor), value.raw, "restored OFFLINE input " + value.source_tensor)
        return tensor

    def identity(function):
        function = getattr(function, "__func__", function)
        path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
        relative = str(path.relative_to(site))
        digest = aot.file_sha256(path)
        frozen._same(aot.file_sha256(args.vllm_source / relative), digest, "actual callable/check-out bytes")
        return {"module": function.__module__, "qualname": function.__qualname__, "source": relative,
                "source_sha256": digest, "function_sha256": aot.sha256(inspect.getsource(function).encode())}

    def save(directory, role, value, artifacts):
        dtype, _, _, size = old._SPECS[role]
        expected = {"BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32,
                    "I64": torch.int64, "U8": torch.uint8}[dtype]
        old.validate_output_layout(value, role, expected)
        payload = raw(value)
        frozen._same(len(payload), size, "actual raw output extent " + role)
        if role in artifacts:
            raise ValueError("duplicate actual role " + role)
        with (directory / (role + ".bin")).open("xb") as stream:
            stream.write(payload)
        artifacts[role] = payload

    with replay_nonzero(args.reference) as replay:
        with (load._single_rank(config), set_current_vllm_config(config),
              reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
                  vllm_source=args.vllm_source, pdl_enabled=False) as profile,
              torch.inference_mode()):
            profile_sha = old.validate_profile(replay, profile.identity)
            frozen._same(profile_sha, _PROFILE_SHA256, "reviewed complete Worker profile")
            torch.cuda.reset_peak_memory_stats(0)
            reset_workspace_manager()
            init_workspace_manager(torch.device("cuda:0"))
            topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda:0")
            observations = []
            maximum = 0
            try:
                # Exactly one load scope for this fresh process, outside p1..64.
                with forward._loaded_layer(args.model_root, 3, config, topk) as loaded:
                    layer = loaded.module
                    if (type(layer) is not DeepseekV32DecoderLayer
                            or type(layer.self_attn) is not DeepseekV32Attention
                            or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl
                            or layer.self_attn.indexer is not None
                            or layer.self_attn.topk_indices_buffer is not topk):
                        raise ValueError("actual shared layer3/provider/TopK owner differs")
                    mlp, gate, runner = official._find_runner(layer)
                    callables = {
                        "select_experts": identity(runner.router.select_experts),
                        "moe_apply": identity(runner._apply_quant_method),
                        "final_norm": identity(fused_allreduce_rms_norm),
                        "head_constructor": identity(embedding.ParallelLMHead.__init__),
                        "head_gemm": identity(utils.default_unquantized_gemm),
                        "head_dispatch": identity(utils.dispatch_unquantized_gemm),
                    }
                    caches, layouts = forward._allocate_caches(layer, config, max_positions=128)
                    frozen._same(list(caches), ["model.layers.3.self_attn.attn"], "layer3 cache ownership")
                    cache = next(iter(caches.values()))
                    cache_pointer = cache.data_ptr()
                    with set_default_torch_dtype(config.model_config.dtype), torch.device("cuda:0"):
                        norm = RMSNorm(6144, eps=config.model_config.hf_config.rms_norm_eps)
                        head = embedding.ParallelLMHead(154880, 6144, quant_config=config.quant_config, prefix="lm_head")
                    if type(head.quant_method) is not embedding.UnquantizedEmbeddingMethod:
                        raise ValueError("official head is not native unquantized BF16")
                    tail_weights = {}
                    for name, parameter, digest in (
                        ("model.norm.weight", norm.weight, "4ecafb80e014a27ed61983b299f6c6344cb6a67d55c3b12259ddefade6235c6a"),
                        ("lm_head.weight", head.weight, old._HEAD_WEIGHT_SHA256)):
                        source = full._read_source_tensor(args.model_root, name)
                        source_raw = raw(source)
                        frozen._same(aot.sha256(source_raw), digest, "independent official tail source " + name)
                        getattr(parameter, "weight_loader", default_weight_loader)(parameter, source)
                        require_same_bytes(raw(parameter), source_raw, "loaded native tail weight " + name)
                        tail_weights[name] = {"sha256": digest, "bytes": len(source_raw),
                                              "shape": list(parameter.shape), "dtype": str(parameter.dtype)}
                        del source, source_raw
                    process_weights_after_loading(head, config.model_config, torch.device("cuda:0"))
                    frozen._same(aot.sha256(raw(head.weight)), old._HEAD_WEIGHT_SHA256, "native finalized head weight")
                    for name, expected in {"tp_size": 1, "tp_rank": 0, "num_embeddings": 154880,
                        "num_embeddings_padded": 154880, "org_vocab_size": 154880,
                        "padding_size": 64, "embedding_dim": 6144, "bias": None}.items():
                        frozen._same(getattr(head, name), expected, "native head field " + name)
                    processor = logits_processor.LogitsProcessor(154880)
                    settings = {name: getattr(processor, name) for name in
                                ("scale", "soft_cap", "vocab_size", "org_vocab_size", "logits_as_input")}
                    frozen._same(settings, {"scale": 1.0, "soft_cap": None, "vocab_size": 154880,
                                           "org_vocab_size": 154880, "logits_as_input": False}, "original LogitsProcessor")
                    frozen._same(str(processor.head_dtype), "torch.bfloat16", "original head dtype")
                    for name, function in (("head_weight_loader", head.weight.weight_loader),
                                          ("head_apply", head.quant_method.apply),
                                          ("processor", processor.forward), ("apply_head", processor._apply_head)):
                        callables[name] = identity(function)

                    def execute(case, hooked):
                        nonlocal maximum
                        directory = args.output / f"position-{case.position:03d}" / ("observed" if hooked else "unhooked")
                        directory.mkdir(parents=True)
                        artifacts = {}
                        # Every pass restores original p-1 state, NEVER current
                        # expected outputs or state produced by another replay.
                        prior = case.prior_cache
                        if prior is None or prior.source_tensor != f"position.{case.position - 1}.layer.3.model.layers.3.self_attn.attn":
                            raise ValueError("nonzero original cache predecessor differs")
                        frozen._same([str(cache.dtype), list(cache.shape)], ["torch.uint8", [2, 64, 656]], "actual prior cache geometry")
                        cache.copy_(restore(prior))
                        require_same_bytes(raw(cache), prior.raw, "actual original p-1 cache restore")
                        topk.fill_(-2)
                        topk[0].copy_(restore(case.inherited_topk))
                        inputs = {value.role: restore(value) for value in case.current_inputs}
                        metadata, slots = forward._decode_metadata(layer, layouts, case.position)
                        hook = BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner) if hooked else nullcontext(None)
                        with (full._capture_route(layer, True) as routes,
                              profile.observe_norms() as norms, hook as observation,
                              set_forward_context(metadata, config, num_tokens=1, slot_mapping=slots, skip_compiled=True)):
                            hidden, residual = layer(
                                torch.tensor([case.position], dtype=torch.int64, device="cuda:0"),
                                inputs["input_hidden"], inputs["input_residual"])
                            torch.cuda.synchronize(0)
                        frozen._same(norms, old._NORMS * 2, "original layer3 Norm dispatch")
                        frozen._same(len(routes), 1, "one real Router invocation")
                        actual_old = {"hidden": hidden, "residual": residual, "topk": topk[0], "route_ids": routes[0], **caches}
                        compare_state_bytes(case.expected_states, {name: raw(value) for name, value in actual_old.items()},
                                            position=case.position)
                        if hooked:
                            for role, value in observation.finish().items():
                                save(directory, role, value, artifacts)
                            require_same_bytes(artifacts["route_ids"], raw(routes[0]), "hook/public Router callback agreement")
                        for role, name in old._OLD_ROLES.items():
                            if role not in artifacts:
                                save(directory, role, actual_old[name], artifacts)
                        # Prefix tail consumes ACTUAL replay output copies. It
                        # must not mutate the layer's saved residual/KV inputs.
                        tail_hidden, tail_residual = hidden.clone(), residual.clone()
                        before = old._blas_facts(torch)
                        with profile.observe_norms() as tail_norms:
                            normalized, added = fused_allreduce_rms_norm(tail_hidden, tail_residual, norm)
                        frozen._same(tail_norms, old._NORMS, "actual final Norm dispatch")
                        save(directory, "final_norm", normalized, artifacts)
                        save(directory, "final_residual", added, artifacts)
                        stream = torch.cuda.current_stream(0).cuda_stream
                        head_observation = {}

                        def head_call(function, x, w, bias):
                            torch.cuda.synchronize(0)
                            require_same_bytes(raw(x), artifacts["final_norm"], "head actual input before")
                            result = function(x, w, bias)
                            torch.cuda.synchronize(0)
                            head_observation["projection_sha256"] = aot.sha256(raw(result))
                            require_same_bytes(raw(x), artifacts["final_norm"], "head actual input after")
                            head_observation["input_readonly"] = True
                            return result

                        head_hook = (head_probe.observe_head(torch, embedding, utils, normalized, head.weight, head_call)
                                     if hooked else nullcontext(None))
                        with head_hook as head_calls:
                            logits = processor(head, normalized)
                            torch.cuda.synchronize(0)
                        save(directory, "all_logits", logits, artifacts)
                        save(directory, "greedy", torch.argmax(logits[0]).reshape(1), artifacts)
                        if hooked:
                            frozen._same(head_observation["projection_sha256"], aot.sha256(artifacts["all_logits"]),
                                         "complete raw processor/head equality")
                        frozen._same(old._blas_facts(torch), before, "unchanged original BLAS policy")
                        frozen._same(torch.cuda.current_stream(0).cuda_stream, stream, "unchanged caller stream")
                        frozen._same(cache.data_ptr(), cache_pointer, "unchanged original cache allocation")
                        for role, name in old._OLD_ROLES.items():
                            require_same_bytes(raw(actual_old[name]), artifacts[role], "tail preserves layer state " + role)
                        maximum = max(maximum, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), load._rss_bytes())
                        if maximum > 96 * 1024**3:
                            raise ValueError("bounded offline capture exceeds diagnostic 96GiB counters")
                        observations.append({"position": case.position, "token": case.token, "hooked": hooked,
                            "norm_dispatch": norms, "tail_norm_dispatch": tail_norms,
                            "head_calls": head_calls, "head": head_observation, "blas_configuration": before,
                            "caller_stream": stream, "cache_pointer": cache_pointer,
                            "original_prior_cache_sha256": prior.sha256,
                            "original_current_input_sha256": {value.role: value.sha256 for value in case.current_inputs},
                            "original_same_token_topk_sha256": case.inherited_topk.sha256})
                        print(f"position={case.position} hooked={hooked} original_five_states_byte_exact=true", flush=True)
                        return artifacts

                    checked = run_position_passes(replay, execute)
                    for name, parameter in (("model.norm.weight", norm.weight), ("lm_head.weight", head.weight)):
                        frozen._same(aot.sha256(raw(parameter)), tail_weights[name]["sha256"], "unchanged native tail weight")
                    load_receipt = loaded.load_receipt
                    del layer, mlp, gate, runner, caches, cache, head, norm, processor
            finally:
                reset_workspace_manager()
            libraries = pinned._loaded_libraries(site, binding)
            blas_libraries = {}
            for name, text in kw.mapped_library_paths(Path("/proc/self/maps").read_text()).items():
                path = Path(text).resolve(strict=True)
                frozen._same(aot.file_sha256(path), kw._LIBRARIES[name], "actual mapped BLAS library")
                blas_libraries[name] = {"path": str(path), "sha256": kw._LIBRARIES[name]}
            actual_profile = profile.identity
        reference_receipt = replay.receipt()
    official.verify_reference_installation(args.image_binding, site_root=site)
    frozen._same(source_files(pinned, args, site, binding), upstream_sources, "unchanged pinned upstream sources")
    for relative, digest in extra_sources.items():
        frozen._same(aot.file_sha256(site / relative), digest, "unchanged installed tail source")
    frozen._same(_preflight(args), sources, "unchanged offline source closure")
    old._compiler_environment(wrappers["environment"])
    frozen._same(old._pinned_compiler_sources(args), compiler_sources, "unchanged compiler sources")
    licenses = {}
    license_sources = {name: (getattr(args, root) / relative, digest)
                       for name, (root, relative, digest) in pinned._LICENSES.items()}
    triton_license = "triton-3.7.1.dist-info/licenses/LICENSE"
    license_sources["triton.LICENSE"] = (site / triton_license, norm_probe._TRITON_FILES[triton_license])
    for name, (path, digest) in license_sources.items():
        aot.copy_regular_file(path, args.output / name)
        frozen._same(aot.file_sha256(args.output / name), digest, "copied upstream license")
        licenses[name] = aot.artifact_receipt(name, name, args.output)
    compiler_artifacts = {}
    for dirname in ("deepgemm-cache", "triton-cache"):
        for path in sorted((args.output / dirname).rglob("*")):
            frozen._path(path)
            if path.is_file():
                name = str(path.relative_to(args.output))
                compiler_artifacts[name] = aot.artifact_receipt("compiler", name, args.output)
    old._write_json(args.output / "worker.json", {
        "schema_version": 1, "kind": "glm-moe-dsa-prefix3-extra-nonzero",
        "worker_execution_completed": True, "pair_verified": False,
        "layer_load_count": 1, "tail_load_count": 1, "actual_position_replays": 128,
        "scope": reference_receipt["scope"], "reference": reference_receipt,
        "worker_reference_profile": actual_profile, "worker_profile_sha256": profile_sha,
        "source_sha256": sources, "upstream_sources": upstream_sources, "extra_upstream_sources": extra_sources,
        "finalizer": finalizer, "callables": callables, "tail_weights": tail_weights,
        "head_weight_reference": old._HEAD_WEIGHT_REFERENCE, "processor_settings": settings,
        "observations": observations, "checked": checked, "load": load_receipt,
        "mapped_libraries": libraries, "blas_libraries": blas_libraries, "licenses": licenses,
        "compiler_artifacts": compiler_artifacts, "compiler_wrapper_configuration": wrappers["configuration"],
        "compiler_wrapper_sources": compiler_sources, "observed_memory_counter_max_bytes": maximum,
        "complete_uma_budget_proven": False, "public_blas_log_review_required": True,
        "native_parity": False, "complete_C4": False,
    })
    gc.collect()


def _validate_worker(root, replay, sources, compiler_sources):
    """Reopen actual outputs; reuse the unchanged compiler/license file gates."""
    import norm_rope_probe as norm
    import sparse_mla_probe as pinned
    from lm_head_probe import probe as head

    record, payload = old._artifact(root, "worker.json", 32 * 1024**2)
    worker = frozen._json(payload)
    for name, expected in {
        "schema_version": 1, "kind": "glm-moe-dsa-prefix3-extra-nonzero",
        "worker_execution_completed": True, "pair_verified": False,
        "layer_load_count": 1, "tail_load_count": 1, "actual_position_replays": 128,
        "scope": replay.receipt()["scope"], "reference": replay.receipt(),
        "source_sha256": sources, "head_weight_reference": old._HEAD_WEIGHT_REFERENCE,
        "extra_upstream_sources": {**head._NORM_SOURCES, **head._HEAD_SOURCES},
        "complete_uma_budget_proven": False, "native_parity": False, "complete_C4": False,
        "public_blas_log_review_required": True, "compiler_wrapper_sources": compiler_sources,
    }.items():
        frozen._same(worker[name], expected, "worker identity " + name)
    frozen._same(old.validate_profile(replay, worker["worker_reference_profile"]),
                 _PROFILE_SHA256, "worker fixed profile")
    frozen._same(worker["worker_profile_sha256"], _PROFILE_SHA256, "worker profile hash")
    files, observed, checked = {"worker.json": record}, [], []
    for case in replay.cases:
        position_dir = root / f"position-{case.position:03d}"
        frozen._same(sorted(path.name for path in position_dir.iterdir()),
                     ["observed", "unhooked"], "complete position pass directories")
        runs = {}
        for dirname, roles in (("observed", OBSERVED_ROLES), ("unhooked", old._COMMON_ROLES)):
            directory = frozen._path(position_dir / dirname)
            frozen._same(sorted(path.name for path in directory.iterdir()),
                         sorted(role + ".bin" for role in roles), "raw role directory closure")
            values = {}
            for role in roles:
                name = str((directory / (role + ".bin")).relative_to(root))
                files[name], values[role] = old._artifact(root, name, old._SPECS[role][3])
                frozen._same(len(values[role]), old._SPECS[role][3], "raw output extent")
            runs[dirname] = values
        value = old.validate_capture(runs["observed"], _PositionReference(case))
        for role in old._COMMON_ROLES:
            if runs["observed"][role] != runs["unhooked"][role]:
                raise ValueError(f"actual p{case.position} observed/unhooked mismatch: {role}")
        observed.append(runs["observed"])
        checked.append({"position": case.position, "token": case.token, "checked": value})
    frozen._same(worker["checked"], checked, "all actual position byte checks")
    observations = worker["observations"]
    if type(observations) is not list or len(observations) != 128:
        raise ValueError("128 actual upstream observations required")
    first = observations[0]
    for case_index, case in enumerate(replay.cases):
        for pass_index in range(2):
            row = observations[2 * case_index + pass_index]
            for name, expected in {
                "position": case.position, "token": case.token, "hooked": bool(pass_index),
                "norm_dispatch": old._NORMS * 2, "tail_norm_dispatch": old._NORMS,
                "head_calls": {"dispatch_calls": 1, "linear_calls": 1} if pass_index else None,
                "head": {"input_readonly": True, "projection_sha256":
                         checked[case_index]["checked"]["artifacts"]["all_logits"]["sha256"]} if pass_index else {},
                "blas_configuration": first["blas_configuration"],
                "cache_pointer": first["cache_pointer"], "caller_stream": first["caller_stream"],
                "original_prior_cache_sha256": case.prior_cache.sha256,
                "original_current_input_sha256": {value.role: value.sha256 for value in case.current_inputs},
                "original_same_token_topk_sha256": case.inherited_topk.sha256,
            }.items():
                frozen._same(row[name], expected, f"actual p{case.position} pass observation " + name)
            for name in ("cache_pointer", "caller_stream"):
                if type(row[name]) is not int or row[name] <= 0:
                    raise ValueError("actual upstream pointer/stream required")
    maximum = worker["observed_memory_counter_max_bytes"]
    if type(maximum) is not int or not 0 < maximum <= 96 * 1024**3:
        raise ValueError("invalid bounded memory counter evidence")
    frozen._same(worker["tail_weights"], {
        "model.norm.weight": {"sha256": "4ecafb80e014a27ed61983b299f6c6344cb6a67d55c3b12259ddefade6235c6a",
                              "bytes": 12288, "shape": [6144], "dtype": "torch.bfloat16"},
        "lm_head.weight": {"sha256": old._HEAD_WEIGHT_SHA256, "bytes": 1903165440,
                           "shape": [154880, 6144], "dtype": "torch.bfloat16"},
    }, "independent official tail parameter bytes")
    expected_licenses = {name: row[2] for name, row in pinned._LICENSES.items()}
    expected_licenses["triton.LICENSE"] = norm._TRITON_FILES["triton-3.7.1.dist-info/licenses/LICENSE"]
    old.validate_role_set(worker["licenses"], expected_licenses, "license closure")
    for name, digest in expected_licenses.items():
        record, _ = old._artifact(root, name)
        frozen._same(record["sha256"], digest, "pinned license bytes")
        frozen._same(worker["licenses"][name], {"role": name, **record}, "license receipt")
        files[name] = record
    compiled, compiler_names = [], set()
    for dirname in ("deepgemm-cache", "triton-cache"):
        for path in (root / dirname).rglob("*"):
            frozen._path(path)
            if not path.is_dir():
                compiler_names.add(str(path.relative_to(root)))
    old.validate_role_set(compiler_names, worker["compiler_artifacts"], "complete compiler artifact inventory")
    for name in sorted(compiler_names):
        record, _ = old._artifact(root, name)
        frozen._same(worker["compiler_artifacts"][name], {"role": "compiler", **record}, "compiler artifact bytes")
        files[name] = record
        if Path(name).suffix in (".cubin", ".so"):
            compiled.append([Path(name).suffix, record["bytes"], record["sha256"]])
    if not compiled:
        raise ValueError("fresh reference worker produced no compiler binary")
    wrapper_root = root / "compiler-wrappers"
    wrapper_environment = {"CC": str(wrapper_root / "cc"), "DG_JIT_NVCC_COMPILER": str(wrapper_root / "nvcc")}
    configuration = {kind: {
        "compiler": str(Path(path).resolve(strict=True)), "compiler_sha256": digest,
        "cuda_utils_sha256": old._COMPILER_SOURCE_PINS["triton/backends/nvidia/driver.c"],
        "directory": str(wrapper_root), "compile_sources": str(root.parent / "compile-sources"),
        "environment": wrapper_environment,
    } for kind, (path, digest) in old._COMPILERS.items()}
    frozen._same(worker["compiler_wrapper_configuration"], configuration, "pinned compiler wrapper configuration")
    wrapper_review = old.verify_compiler_wrappers(wrapper_root, configuration, worker["compiler_artifacts"])
    if wrapper_review["version_probe_count"] != 1:
        raise ValueError("one real NVCC version probe required per fresh worker")
    files.update(wrapper_review["files"])
    for name in ("worker.stdout.log", "worker.stderr.log", "cublas.log"):
        files[name], payload = old._artifact(root, name, 64 * 1024**2)
        if name == "cublas.log" and not payload:
            raise ValueError("actual public cuBLAS log is absent")
    frozen._same(sorted(path.name for path in root.iterdir()), sorted([
        "worker.json", "deepgemm-cache", "triton-cache", "compiler-wrappers",
        "worker.stdout.log", "worker.stderr.log", "cublas.log", *expected_licenses,
        *(f"position-{p:03d}" for p in POSITIONS),
    ]), "complete worker root artifact closure")
    return worker, observed, files, sorted(compiled), wrapper_review


def _parent(args):
    sources = _preflight(args)
    old._compiler_environment({})
    compiler_sources = old._pinned_compiler_sources(args)
    import kw_probe as kw

    staging = Path(tempfile.mkdtemp(prefix=".prefix-nonzero-extra-", dir=args.output.parent))
    try:
        (staging / "compile-sources").mkdir()
        workers, captures, binaries, executions, reviews = [], [], [], [], []
        files = {}
        with replay_nonzero(args.reference) as replay:
            for name in ("first", "second"):
                directory = staging / name
                directory.mkdir()
                command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                           "--output", str(directory), "--compiler-source-root", str(staging / "compile-sources")]
                for key in old._PATH_ARGS:
                    command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
                execution = old.run_worker(command, directory, timeout=args.timeout_seconds,
                    environment={**os.environ, **kw._vendor_environment(directory)})
                worker, raw, artifacts, compiled, review = _validate_worker(directory, replay, sources, compiler_sources)
                workers.append(worker)
                captures.append(raw)
                binaries.append(compiled)
                executions.append(execution)
                reviews.append(review)
                files.update({name + "/" + key: {**value, "file": name + "/" + key}
                              for key, value in artifacts.items()})
            if executions[0]["pid"] == executions[1]["pid"]:
                raise ValueError("fresh worker process identities must differ")
            pair = {"byte_exact": True, "positions": [
                compare_position_pair(first, second, case)
                for first, second, case in zip(captures[0], captures[1], replay.cases)],
                "upstream_execution_proven_by_bytes": False}
            for name in ("worker_reference_profile", "upstream_sources", "extra_upstream_sources", "finalizer",
                         "callables", "tail_weights", "processor_settings", "load", "mapped_libraries", "blas_libraries"):
                frozen._same(workers[0][name], workers[1][name], "fresh stable provider/provenance " + name)
            frozen._same(binaries[0], binaries[1], "fresh compiler binary byte multiset")
            frozen._same(workers[0]["observations"][0]["blas_configuration"],
                         workers[1]["observations"][0]["blas_configuration"], "fresh worker BLAS policy")
            receipt = _pair_fields(replay)
        expected_sources = {row["source"]["sha256"] for review in reviews for row in review["invocations"]
                            if row["kind"] == "nvcc" and row["source"] is not None}
        source_root = staging / "compile-sources"
        frozen._same(sorted(path.name for path in source_root.iterdir()), sorted(expected_sources), "shared source-only pool")
        for digest in sorted(expected_sources):
            entry = frozen._path(source_root / digest)
            frozen._same(sorted(path.name for path in entry.iterdir()), ["kernel.cu"], "shared source-only entry")
            name = f"compile-sources/{digest}/kernel.cu"
            record, _ = old._artifact(staging, name, 8 * 1024**2)
            frozen._same(record["sha256"], digest, "content-addressed original compiler source")
            files[name] = record
        # Verify after both real children and successful original context exit.
        for name, expected in files.items():
            record, _ = old._artifact(staging, name)
            frozen._same(record, expected, "unchanged final artifact " + name)
        frozen._same(_preflight(args), sources, "unchanged source closure before publish")
        frozen._same(old._pinned_compiler_sources(args), compiler_sources, "unchanged compiler sources before publish")
        receipt.update({"source_sha256": sources, "worker_reference_profile": workers[0]["worker_reference_profile"],
            "executions": executions, "pair": pair, "raw_files": files, "compiler_binaries": binaries[0],
            "compiler_wrapper_sources": compiler_sources, "compiler_wrapper_reviews": reviews,
            "compiler_policy": "source-addressed same-path/same-cwd short-seeded NVCC; exact pinned Triton host path map; no binary/cache reuse"})
        receipt_sha = aot.sha256(aot.canonical_json(receipt) + b"\n")
        old._write_json(staging / "receipt.json", receipt)
        aot.publish_staging_directory(staging, args.output)
        print(json.dumps({"pair_verified": True, "receipt_sha256": receipt_sha,
                          "positions": list(POSITIONS), "complete_C4": False}), flush=True)
    except BaseException as error:
        if staging.is_dir():
            old._write_json(staging / "failure.json", {"pair_verified": False, "error": str(error),
                            "retained_staging": str(staging), "complete_C4": False})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--compiler-source-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout-seconds", type=float, default=3600)
    for name in (*old._PATH_ARGS, "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args(argv)
    for name in (*old._PATH_ARGS, "output"):
        setattr(args, name, frozen._path(getattr(args, name)))
    if not math.isfinite(args.timeout_seconds) or not 0 < args.timeout_seconds <= 3600:
        raise ValueError("timeout must be finite, positive and at most 3600 seconds")
    if args.worker:
        if not args.output.is_dir() or args.compiler_source_root is None:
            raise ValueError("worker requires its parent's fresh output and source-only directory")
        args.compiler_source_root = frozen._path(args.compiler_source_root)
        _worker(args)
    else:
        if args.output.exists() or args.compiler_source_root is not None:
            raise ValueError("parent requires a fresh nonexistent output; creates its own source-only directory")
        _parent(args)


if __name__ == "__main__":
    main()
