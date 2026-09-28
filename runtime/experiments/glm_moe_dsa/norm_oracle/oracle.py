"""Offline official-weight/native-library RMSNorm capture and host comparison.

This bounded experiment is not a decoder-layer or generation Oracle. Only the
capture subcommand imports Torch/vLLM; comparison consumes authenticated bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

_HERE = Path(__file__).resolve().parent
_EXPERIMENTS = _HERE.parent
_SHARED_TOOLS = _EXPERIMENTS.parents[1] / "backends/glm_moe_dsa_resident/tools"
for _entry in (_EXPERIMENTS, _EXPERIMENTS / "bridge_fixture", _SHARED_TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import freezer
from compare_shared_m1 import compare_bf16

KIND = "glm-moe-dsa-isolated-native-norm-oracle"
SCOPE = (
    "isolated official-weight/native-library inputs; not attention, a complete "
    "layer, consecutive-token forward, KV, generation, or the 96 GiB memory gate"
)
TARGET = {
    "model_id": freezer.MODEL_ID,
    "revision": freezer.MODEL_REVISION,
    "config_sha256": freezer.CONFIG_SHA256,
    "index_sha256": freezer.INDEX_SHA256,
    "source_layout_sha256": freezer.SOURCE_LAYOUT_SHA256,
}
SEMANTICS = {
    "epsilon": 1e-5,
    "dtype": "bf16",
    "hidden_size": 6144,
    "tensor_parallel_size": 1,
    "batch_invariant": False,
    "ir_provider": "vllm_c",
    "token_ids": [42, 43],
    "first_init": "copy current input to residual; RMSNorm without residual add",
    "add": "actual pinned fused_allreduce_rms_norm TP=1 native library",
    "final_residual": "native returned residual is diagnostic; no Plan writeback",
}
IR_PRIORITY = {
    name: ["vllm_c", "native"] for name in ("rms_norm", "fused_add_rms_norm")
}
SOURCE_HASHES = {
    "vllm/model_executor/model_loader/weight_utils.py": "b42ff2bd9301c4034592598f86a03df7d60a9fc7e13576054deb44bce9ceccf7",
    "vllm/model_executor/custom_op.py": "967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f",
    "vllm/config/vllm.py": "e535d12d22ee5c0ba06b255fcda4332a88bd74786f296921efcffb4a131b5adb",
    "vllm/model_executor/layers/layernorm.py": "3460eba01758849027bb59b8592626406e33ab25b23d2def729bb0ec42afce67",
    "vllm/models/common/ops/fused_allreduce_rms_norm.py": "036e07b212f3154fb58a26da97c18015315cc736f89097eac1b733456d4c3e4c",
    "vllm/ir/ops/layernorm.py": "65d33dcb96404ddde273acf84ef901151a8155a2cffc144bdd0c49fe1d576a22",
    "vllm/kernels/vllm_c.py": "ef37e71736807026f0b8ad187155b63f147984c03d287a78790ef8f8ed642ec1",
    "vllm/ir/op.py": "fd0355b398c0d96235bb6aba0c9c08f73c199429bd8ec2aed227178c297c1eb2",
    "vllm/models/deepseek_v32/nvidia/model.py": "e3b329da4d411ae9ef54043a3a664dc5defef1271a9aae4ff77267165a9e8574",
    "vllm/config/kernel.py": "469b72759d4ada114ca01c4f2e80d2ce7d3d5c6a57d78b71209cc7bec1a2994e",
    "vllm/platforms/cuda.py": "3e8e250f07800c418d6ec88e5161938b44accd0c819fa15f70c5454b62ad7815",
    "vllm/v1/worker/worker_base.py": "7da44338c2645ebf03d23394e452b31a8e3da1011fd1b42fcfcccfe99551b3fe",
    "csrc/libtorch_stable/layernorm_kernels.cu": "2041b5da8fa2e2868c1ef6133a46d4ae85ffdbc599a8a5da0c5e66cb91c573f6",
}
INSTALLED_SOURCE_HASHES = {
    name: digest for name, digest in SOURCE_HASHES.items() if name.startswith("vllm/")
}
INSTALLED_SOURCE_HASHES["vllm/platforms/cuda.py"] = (
    "654e62487ecc059feefe204897012622ec4ea85907775d37b9dde5fec47e3e7e"
)
INSTALLED_SOURCE_REVIEW = {
    "scope": "isolated BF16 M1 TP1 vllm_c Norm only; not full-layer qualification",
    "path": "vllm/platforms/cuda.py",
    "upstream_sha256": SOURCE_HASHES["vllm/platforms/cuda.py"],
    "installed_sha256": INSTALLED_SOURCE_HASHES["vllm/platforms/cuda.py"],
    "reason": (
        "SM12x index_kpool page alignment restricts page sizes to 64; "
        "is_arch_support_pdl restricts supported major versions to 9 and 10 "
        "to avoid KDA state races. Neither changes the isolated TP1 vllm_c "
        "Norm launch; get_default_ir_op_priority is unchanged."
    ),
}
IR_PRIORITY_FUNCTION = {
    "source_file": "vllm/platforms/cuda.py",
    "qualified_name": "CudaPlatformBase.get_default_ir_op_priority",
    "upstream_function_sha256": "e76566e9930f7123b9608ed1fef3d43b5c2dd91c55ba8cc7c82b7ef7cb25f3c2",
    "installed_function_sha256": "e76566e9930f7123b9608ed1fef3d43b5c2dd91c55ba8cc7c82b7ef7cb25f3c2",
    "unchanged": True,
}
NATIVE_LIBRARY = {
    "path": "vllm/_C_stable_libtorch.abi3.so",
    "bytes": 76336536,
    "sha256": "cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0",
}
REFERENCE = {
    "image": freezer.REFERENCE_IMAGE,
    "image_id": freezer.REFERENCE_IMAGE_ID,
    "image_binding_sha256": freezer.REFERENCE_BINDING_SHA256,
    "vllm_revision": freezer.VLLM_REVISION,
    "vllm_version": "0.1.dev20051+g487ecf187",
    "torch_version": "2.13.0+cu130",
    "torch_cuda_version": "13.0",
    "device_type": "cuda",
    "compute_capability": [12, 1],
    "source_files": SOURCE_HASHES,
    "installed_source_files": INSTALLED_SOURCE_HASHES,
    "installed_source_review": INSTALLED_SOURCE_REVIEW,
    "ir_priority_function": IR_PRIORITY_FUNCTION,
    "native_library": NATIVE_LIBRARY,
    "kernel_config.ir_op_priority": IR_PRIORITY,
    "batch_invariant": False,
    "ir_enable_torch_wrap": False,
}
CALLABLE_FILES = {
    "RMSNorm.forward_native": "vllm/model_executor/layers/layernorm.py",
    "RMSNorm.forward_cuda": "vllm/model_executor/layers/layernorm.py",
    "fused_allreduce_rms_norm": "vllm/models/common/ops/fused_allreduce_rms_norm.py",
    "vllm_c.rms_norm": "vllm/kernels/vllm_c.py",
    "vllm_c.fused_add_rms_norm": "vllm/kernels/vllm_c.py",
}
CAPTURE_HELPERS = (
    "bridge_fixture/capture_official.py",
    "bridge_fixture/freezer.py",
    "bind_reference_image.py",
    "full_model_reference.py",
    "layer_forward_probe.py",
    "layer_load_probe.py",
)
GAMMA_SOURCES = {
    "input_gamma": "model.layers.0.input_layernorm.weight",
    "post_gamma": "model.layers.0.post_attention_layernorm.weight",
    "final_gamma": "model.norm.weight",
}
CASES = tuple(
    {
        "name": f"{operation}_token{token}",
        "operation": operation,
        "token_id": token,
        "input": f"embedding_token{token}",
        "residual_input": f"embedding_token{85 - token}",
        "gamma": gamma,
        "output": f"{operation}_token{token}.output",
        "native_residual": f"{operation}_token{token}.residual",
        "residual_writeback": operation != "final_norm",
        "actual_provider": "vllm_c",
        "batch_invariant": False,
        "native_entry": "torch.ops._C."
        + ("rms_norm" if operation == "first_init" else "fused_add_rms_norm"),
    }
    for operation, gamma in (
        ("first_init", "input_gamma"),
        ("input_residual", "input_gamma"),
        ("post_attention", "post_gamma"),
        ("final_norm", "final_gamma"),
    )
    for token in (42, 43)
)
ARTIFACT_SHAPES = {
    "embedding_token42": (1, 6144),
    "embedding_token43": (1, 6144),
    **{role: (6144,) for role in GAMMA_SOURCES},
    **{
        case[role]: (1, 6144)
        for case in CASES
        for role in ("output", "native_residual")
    },
}
CANDIDATE_FILES = tuple(
    case[role] + ".bf16.bin"
    for case in CASES
    for role in (
        ("output", "native_residual") if case["residual_writeback"] else ("output",)
    )
)


class NormOracleError(ValueError):
    """An isolated Norm fixture or candidate failed its fixed contract."""


def _same(actual: object, expected: object, label: str) -> None:
    if freezer._canonical_bytes(actual) != freezer._canonical_bytes(expected):
        raise NormOracleError(f"Norm Oracle {label} differs")


def run_native_case(
    operation: str, hidden: object, residual: object, norm: object, fused: object
) -> tuple:
    """Only select the pinned decoder's call convention; never calculate RMSNorm."""
    if operation == "first_init":
        return norm(hidden), hidden
    if operation in ("input_residual", "post_attention", "final_norm"):
        return fused(hidden, residual, norm)
    raise NormOracleError(f"unsupported Norm operation: {operation}")


def capture_native_case(
    operation, hidden, residual, norm, fused, ir_op, batch_invariant
):
    """Observe actual native dispatch without replacing its math or arguments."""
    _same(batch_invariant, False, "batch_invariant")
    observed = []
    original = ir_op.dispatch

    def dispatch(*args, **kwargs):
        implementation = original(*args, **kwargs)
        _same(implementation.provider, "vllm_c", "actual provider")
        observed.append(implementation.provider)
        return implementation

    # Offline observation only. patch.object restores the original descriptor,
    # including on failure; no wrapper or Python dependency enters Runtime.
    with patch.object(ir_op, "dispatch", dispatch):
        output, new_residual = run_native_case(operation, hidden, residual, norm, fused)
    _same(observed, ["vllm_c"], "actual dispatch count/provider")
    return output, new_residual, observed[0]


def verify(oracle_dir: Path, expected_sha256: str) -> tuple[dict, dict[str, bytes]]:
    freezer._digest(expected_sha256, "Oracle receipt hash")
    if oracle_dir.is_symlink():
        raise NormOracleError("Oracle directory is unsafe")
    payload = freezer._read_regular_file(
        oracle_dir / "receipt.json", 128 * 1024, "Norm Oracle receipt"
    )
    receipt = json.loads(payload, object_pairs_hook=freezer._reject_duplicate_fields)
    if freezer.canonical_sha256(receipt) != expected_sha256:
        raise NormOracleError("Oracle receipt canonical hash differs")
    freezer._exact_mapping(
        receipt,
        {
            "schema_version",
            "kind",
            "scope",
            "target",
            "semantics",
            "reference",
            "sources",
            "cases",
            "artifacts",
            "capture_passes",
            "bitwise_repeatable",
            "capture_sha256",
            "capture_tool_sha256",
            "capture_helpers_sha256",
            "memory_samples_not_uma_budget_proof",
        },
        "Norm Oracle receipt",
    )
    freezer._digest(receipt["capture_tool_sha256"], "capture tool")
    helpers = freezer._exact_mapping(
        receipt["capture_helpers_sha256"], frozenset(CAPTURE_HELPERS), "capture helpers"
    )
    for name, digest in helpers.items():
        freezer._digest(digest, name)
    memory = receipt["memory_samples_not_uma_budget_proof"]
    if not isinstance(memory, list) or len(memory) != 2:
        raise NormOracleError("memory samples must describe both completed captures")
    for index, row in enumerate(memory):
        freezer._exact_mapping(
            row,
            {
                "pass",
                "rss_bytes",
                "cuda_peak_allocated_bytes",
                "cuda_peak_reserved_bytes",
            },
            "memory sample",
        )
        _same(row["pass"], index, "memory sample pass")
        for key in (
            "rss_bytes",
            "cuda_peak_allocated_bytes",
            "cuda_peak_reserved_bytes",
        ):
            freezer._integer(row[key], key)
    for key, expected in (
        ("schema_version", 1),
        ("kind", KIND),
        ("scope", SCOPE),
        ("target", TARGET),
        ("semantics", SEMANTICS),
        ("cases", list(CASES)),
        ("capture_passes", 2),
        ("bitwise_repeatable", True),
    ):
        _same(receipt.get(key), expected, key)
    reference = freezer._exact_mapping(
        receipt.get("reference"),
        frozenset(REFERENCE) | {"callables", "native_library_loaded_path"},
        "reference",
    )
    for key, expected in REFERENCE.items():
        _same(reference.get(key), expected, f"reference.{key}")
    loaded = reference["native_library_loaded_path"]
    if (
        not isinstance(loaded, str)
        or not Path(loaded).is_absolute()
        or not loaded.endswith("/" + NATIVE_LIBRARY["path"])
    ):
        raise NormOracleError("reference.native_library_loaded_path differs")
    callables = freezer._exact_mapping(
        reference["callables"], frozenset(CALLABLE_FILES), "reference.callables"
    )
    for name, relative in CALLABLE_FILES.items():
        row = freezer._exact_mapping(
            callables[name],
            {"source_file", "source_file_sha256", "function_source_sha256"},
            name,
        )
        _same(row["source_file"], relative, name)
        _same(row["source_file_sha256"], SOURCE_HASHES[relative], name)
        freezer._digest(row["function_source_sha256"], name)
    rows = freezer._exact_mapping(
        receipt.get("artifacts"), frozenset(ARTIFACT_SHAPES), "artifacts"
    )
    artifacts = {}
    for role, shape in ARTIFACT_SHAPES.items():
        row = rows[role]
        expected = {
            "file": role + ".bf16.bin",
            "dtype": "bf16",
            "shape": list(shape),
            "element_strides": [1] if len(shape) == 1 else [6144, 1],
            "bytes": 12288,
        }
        freezer._exact_mapping(row, frozenset(expected) | {"sha256"}, role)
        for key, value in expected.items():
            _same(row[key], value, f"descriptor {role}.{key}")
        data = freezer._read_regular_file(oracle_dir / expected["file"], 12288, role)
        if len(data) != 12288 or hashlib.sha256(data).hexdigest() != row.get("sha256"):
            raise NormOracleError(f"Norm Oracle artifact content differs: {role}")
        freezer._validate_bf16_finite(data, role)
        artifacts[role] = data
    if receipt.get("capture_sha256") != freezer.canonical_sha256(rows):
        raise NormOracleError("Norm Oracle capture hash differs")
    sources = freezer._exact_mapping(
        receipt.get("sources"),
        frozenset(GAMMA_SOURCES) | {"embedding_token42", "embedding_token43"},
        "sources",
    )
    for role, row in sources.items():
        freezer._exact_mapping(row, {"tensor_name", "shard", "row", "raw_sha256"}, role)
        _same(
            row["tensor_name"],
            GAMMA_SOURCES.get(role, "model.embed_tokens.weight"),
            f"source {role}",
        )
        _same(
            row["row"],
            None if role in GAMMA_SOURCES else int(role[-2:]),
            f"source row {role}",
        )
        _same(row["raw_sha256"], rows[role]["sha256"], f"source hash {role}")
        shard = row["shard"]
        if (
            not isinstance(shard, str)
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
            or "\\" in shard
        ):
            raise NormOracleError(f"unsafe source shard: {role}")
    for case in CASES:
        if (
            case["operation"] == "first_init"
            and artifacts[case["native_residual"]] != artifacts[case["input"]]
        ):
            raise NormOracleError(
                f"initial residual is not current input: {case['name']}"
            )
    return receipt, artifacts


def compare(oracle_dir: Path, expected_sha256: str, candidate_dir: Path) -> dict:
    receipt, expected = verify(oracle_dir, expected_sha256)
    if candidate_dir.is_symlink() or not candidate_dir.is_dir():
        raise NormOracleError("candidate directory is missing or unsafe")
    cases = []
    for case in CASES:
        row = {"name": case["name"]}
        for role in (
            ("output", "native_residual") if case["residual_writeback"] else ("output",)
        ):
            name = case[role] + ".bf16.bin"
            actual = freezer._read_regular_file(candidate_dir / name, 12288, name)
            scores = compare_bf16(actual, expected[case[role]])
            scores.update(
                {
                    "file": name,
                    "bytes": len(actual),
                    "actual_sha256": hashlib.sha256(actual).hexdigest(),
                    "expected_sha256": receipt["artifacts"][case[role]]["sha256"],
                }
            )
            if role == "native_residual":
                scores["passed"] = scores["bitwise_equal"] and scores["all_finite"]
            row["output" if role == "output" else "residual"] = scores
        cases.append(row)
    return {
        "schema_version": 1,
        "kind": "glm-moe-dsa-isolated-norm-comparison",
        "oracle_sha256": expected_sha256,
        "scope": receipt["scope"],
        "compared_artifacts": len(CANDIDATE_FILES),
        "cases": cases,
        "passed": all(
            score["passed"]
            for row in cases
            for role, score in row.items()
            if role != "name"
        ),
    }


def capture(
    model_root: Path, vllm_source: Path, output: Path, image_binding: Path
) -> dict:
    output = freezer.fixture_output_path(output)
    if output.exists():
        raise NormOracleError("output already exists; choose a new directory")
    if not output.parent.is_dir():
        raise NormOracleError("output parent must already be a directory")
    # Local model/config/source only. These flags precede any reference imports.
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "VLLM_NO_USAGE_STATS",
        "DO_NOT_TRACK",
    ):
        os.environ[name] = "1"
    import aot_freeze_support as aot_support
    import capture_official as support

    root = support._validate_model_root(model_root)
    source = vllm_source.resolve(strict=True)
    aot_support.require_git_revision(source, freezer.VLLM_REVISION, "vLLM")
    for relative, digest in SOURCE_HASHES.items():
        _same(
            support._file_sha256(source / relative), digest, f"pinned source {relative}"
        )
    binding = support.verify_reference_installation(image_binding)
    spec = find_spec("vllm")
    site_root = Path(spec.origin).resolve(strict=True).parent.parent
    # The old immutable image binding did not cover platforms/cuda.py. Extend
    # its existing reconciliation mechanism, not its historical receipt or pin.
    extension = support.image_support.build_binding(
        {
            "reference_sources": {
                "vllm": {
                    "revision": freezer.VLLM_REVISION,
                    "files": [
                        {
                            "path": name,
                            "sha256": SOURCE_HASHES[name],
                            "bytes": (source / name).stat().st_size,
                        }
                        for name in INSTALLED_SOURCE_HASHES
                    ],
                }
            }
        },
        site_root,
        {
            INSTALLED_SOURCE_REVIEW["path"]: (
                INSTALLED_SOURCE_REVIEW["installed_sha256"],
                INSTALLED_SOURCE_REVIEW["reason"],
            )
        },
        (),
    )
    installed_sources = {
        row["path"]: row["observed_sha256"]
        for row in extension["python_source"]["files"]
    }
    _same(installed_sources, INSTALLED_SOURCE_HASHES, "installed source extension")

    import torch
    from vllm import envs, ir
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
    from vllm.platforms.cuda import CudaPlatformBase

    priority_function = CudaPlatformBase.get_default_ir_op_priority
    _same(
        str(Path(inspect.getsourcefile(priority_function)).resolve()),
        str(site_root / IR_PRIORITY_FUNCTION["source_file"]),
        "IR priority function path",
    )
    priority_function_receipt = {
        **IR_PRIORITY_FUNCTION,
        "installed_function_sha256": hashlib.sha256(
            inspect.getsource(priority_function).encode()
        ).hexdigest(),
    }
    _same(
        priority_function_receipt,
        IR_PRIORITY_FUNCTION,
        "IR priority function unchanged",
    )

    _same(version("vllm"), REFERENCE["vllm_version"], "vLLM version")
    _same(torch.__version__, REFERENCE["torch_version"], "Torch version")
    _same(torch.version.cuda, REFERENCE["torch_cuda_version"], "Torch CUDA version")
    if not torch.cuda.is_available():
        raise NormOracleError("capture requires the pinned CUDA reference image")
    torch.cuda.set_device(0)
    _same(list(torch.cuda.get_device_capability(0)), [12, 1], "compute capability")
    _same(bool(envs.VLLM_BATCH_INVARIANT), False, "batch_invariant")
    config = support.forward_support._make_vllm_config(root, 128, 64)
    priority = asdict(config.kernel_config.ir_op_priority)
    _same(priority, IR_PRIORITY, "config.kernel_config.ir_op_priority")
    _same(config.compilation_config.ir_enable_torch_wrap, False, "ir_enable_torch_wrap")
    target_config = support.load_support._load_object(
        root / "config.json", "Target config"
    )
    text_config = support.load_support._validate_target(target_config, 0)
    _same(text_config.get("rms_norm_eps"), 1e-5, "official rms_norm_eps")
    index = support.load_support._load_object(
        root / "model.safetensors.index.json", "Target index"
    )
    reference = {
        **REFERENCE,
        "installed_source_files": installed_sources,
        "ir_priority_function": priority_function_receipt,
        "kernel_config.ir_op_priority": priority,
        "callables": {},
    }
    artifacts = {}
    payloads = {}
    sources = {}
    memory = []

    def remember(role, value, pass_payloads):
        tensor = support._tensor_to_capture(value, role)
        _same(tensor.dtype, "bf16", f"{role} dtype")
        _same(list(tensor.shape), list(ARTIFACT_SHAPES[role]), f"{role} shape")
        freezer._validate_bf16_finite(tensor.payload, role)
        pass_payloads[role] = tensor.payload
        return {
            "file": role + ".bf16.bin",
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "element_strides": list(tensor.element_strides),
            "bytes": len(tensor.payload),
            "sha256": hashlib.sha256(tensor.payload).hexdigest(),
        }

    with (
        support.load_support._single_rank(config),
        config.kernel_config.ir_op_priority.set_priority(),
        ir.enable_torch_wrap(config.compilation_config.ir_enable_torch_wrap),
        torch.inference_mode(),
    ):
        _same(get_tensor_model_parallel_world_size(), 1, "native tensor parallel size")
        library = import_module("vllm._C_stable_libtorch")
        library_path = Path(library.__file__).resolve(strict=True)
        _same(
            str(library_path),
            str(site_root / NATIVE_LIBRARY["path"]),
            "loaded native library path",
        )
        _same(
            support._file_sha256(library_path),
            NATIVE_LIBRARY["sha256"],
            "loaded native library hash",
        )
        _same(
            next(
                row
                for row in binding["native_artifacts"]
                if row["path"] == NATIVE_LIBRARY["path"]
            ),
            NATIVE_LIBRARY,
            "bound native library",
        )
        reference["native_library_loaded_path"] = str(library_path)
        native = import_module("vllm.kernels.vllm_c")
        functions = {
            "RMSNorm.forward_native": RMSNorm.forward_native,
            "RMSNorm.forward_cuda": RMSNorm.forward_cuda,
            "fused_allreduce_rms_norm": fused_allreduce_rms_norm,
            "vllm_c.rms_norm": native.rms_norm.impl_fn,
            "vllm_c.fused_add_rms_norm": native.fused_add_rms_norm.impl_fn,
        }
        for name, function in functions.items():
            relative = CALLABLE_FILES[name]
            _same(
                str(Path(inspect.getsourcefile(function)).resolve()),
                str(site_root / relative),
                f"callable path {name}",
            )
            reference["callables"][name] = {
                "source_file": relative,
                "source_file_sha256": SOURCE_HASHES[relative],
                "function_source_sha256": hashlib.sha256(
                    inspect.getsource(function).encode()
                ).hexdigest(),
            }
        torch.cuda.reset_peak_memory_stats(0)
        for pass_id in range(2):
            pass_payloads = {}
            inputs = {}
            norms = {}
            for token in (42, 43):
                role = f"embedding_token{token}"
                inputs[role] = support.forward_support._read_tensor_row(
                    root, "model.embed_tokens.weight", token
                )
            for role, name in GAMMA_SOURCES.items():
                inputs[role] = support.full_reference._read_source_tensor(root, name)
            for role, value in inputs.items():
                artifacts[role] = remember(role, value, pass_payloads)
                name = GAMMA_SOURCES.get(role, "model.embed_tokens.weight")
                sources[role] = {
                    "tensor_name": name,
                    "shard": index["weight_map"][name],
                    "row": None if role in GAMMA_SOURCES else int(role[-2:]),
                    "raw_sha256": artifacts[role]["sha256"],
                }
            for role in GAMMA_SOURCES:
                norm = RMSNorm(
                    6144, eps=text_config["rms_norm_eps"], dtype=torch.bfloat16
                ).to("cuda:0")
                if type(norm) is not RMSNorm or getattr(
                    norm._forward_method, "__func__", None
                ) not in (RMSNorm.forward_cuda, RMSNorm.forward_native):
                    raise NormOracleError(
                        "RMSNorm selected a non-pinned forward method"
                    )
                default_weight_loader(norm.weight, inputs[role])
                _same(remember(role, norm.weight, {}), artifacts[role], "loaded gamma")
                norms[role] = norm
            observed_cases = []
            for case in CASES:
                hidden = inputs[case["input"]].to("cuda:0").clone()
                residual = inputs[case["residual_input"]].to("cuda:0").clone()
                norm = norms[case["gamma"]]
                if any(
                    not value.is_contiguous() or value.data_ptr() % 16
                    for value in (hidden, residual, norm.weight)
                ):
                    raise NormOracleError(
                        "native BF16 inputs must be contiguous and 16-byte aligned"
                    )
                ir_op = (
                    ir.ops.rms_norm
                    if case["operation"] == "first_init"
                    else ir.ops.fused_add_rms_norm
                )
                result, new_residual, provider = capture_native_case(
                    case["operation"],
                    hidden,
                    residual,
                    norm,
                    fused_allreduce_rms_norm,
                    ir_op,
                    bool(envs.VLLM_BATCH_INVARIANT),
                )
                torch.cuda.synchronize(0)
                if result.device.type != "cuda" or new_residual.device.type != "cuda":
                    raise NormOracleError("native outputs are not CUDA tensors")
                artifacts[case["output"]] = remember(
                    case["output"], result, pass_payloads
                )
                artifacts[case["native_residual"]] = remember(
                    case["native_residual"], new_residual, pass_payloads
                )
                observed_cases.append(
                    {
                        **case,
                        "actual_provider": provider,
                        "batch_invariant": bool(envs.VLLM_BATCH_INVARIANT),
                    }
                )
            _same(observed_cases, list(CASES), "observed cases")
            if pass_id and pass_payloads != payloads:
                raise NormOracleError("native Norm capture is not bitwise repeatable")
            payloads = pass_payloads
            memory.append(
                {
                    "pass": pass_id,
                    "rss_bytes": support.load_support._rss_bytes(),
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                }
            )
            del inputs, norms, norm, hidden, residual, result, new_residual
            torch.cuda.synchronize(0)

    receipt = {
        "schema_version": 1,
        "kind": KIND,
        "scope": SCOPE,
        "target": TARGET,
        "semantics": SEMANTICS,
        "reference": reference,
        "sources": sources,
        "cases": observed_cases,
        "artifacts": artifacts,
        "capture_passes": 2,
        "bitwise_repeatable": True,
        "capture_sha256": freezer.canonical_sha256(artifacts),
        "capture_tool_sha256": support._file_sha256(Path(__file__)),
        "capture_helpers_sha256": {
            name: support._file_sha256(_EXPERIMENTS / name) for name in CAPTURE_HELPERS
        },
        "memory_samples_not_uma_budget_proof": memory,
    }
    output.mkdir()  # No exist_ok: concurrent/previous evidence is never overwritten.
    try:
        for role, payload in payloads.items():
            freezer._write_file_durable(output / artifacts[role]["file"], payload)
        freezer._write_receipt_durable(output / "receipt.json", receipt)
        freezer._fsync_directory(output.parent)
        digest = freezer.canonical_sha256(receipt)
        verify(output, digest)
    except BaseException:
        # Withdraw only this publication marker; keep partial raw evidence.
        (output / "receipt.json").unlink(missing_ok=True)
        try:
            freezer._fsync_directory(output)
        except OSError:
            pass
        raise
    return {
        "captured": True,
        "oracle_sha256": digest,
        "output": str(output),
        "scope": SCOPE,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    comparison = subcommands.add_parser("compare", help="host-only raw comparison")
    comparison.add_argument("--oracle", required=True, type=Path)
    comparison.add_argument("--oracle-sha256", required=True)
    comparison.add_argument("--candidate", required=True, type=Path)
    capture_parser = subcommands.add_parser(
        "capture", help="offline pinned CUDA Oracle generation only"
    )
    capture_parser.add_argument("--model-root", required=True, type=Path)
    capture_parser.add_argument("--vllm-source", required=True, type=Path)
    capture_parser.add_argument("--output", required=True, type=Path)
    capture_parser.add_argument(
        "--image-binding",
        type=Path,
        default=_EXPERIMENTS.parents[2]
        / "reports/glm53-753b-vllm-reference-image.json",
    )
    args = parser.parse_args()
    try:
        if args.command == "capture":
            result = capture(
                args.model_root, args.vllm_source, args.output, args.image_binding
            )
        else:
            result = compare(args.oracle, args.oracle_sha256, args.candidate)
    except (RuntimeError, OSError, ValueError, ImportError) as error:
        print(json.dumps({"passed": False, "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result.get("captured") or result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
