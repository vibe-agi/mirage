"""OFFLINE p0 layer3 MoE and prefix-tail reference supplement.

Historical inputs may be restored ONLY into the pinned upstream reference.
This module has no Mirage native wire, and its outputs are expected-only.
Neither an isolated replay nor a prefix-tail diagnostic qualifies complete C4.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import math
import os
import signal
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from shared_indexer_history import SharedCase, frozen, shared_historical_inputs

aot = frozen.aot

_SPECS = {
    "ffn_input": ("BF16", (1, 6144), (6144, 1), 12288),
    "router_logits": ("F32", (1, 256), (256, 1), 1024),
    "route_ids": ("I32", (1, 8), (8, 1), 32),
    "route_weights": ("F32", (1, 8), (8, 1), 32),
    "shared_output": ("BF16", (1, 6144), (6144, 1), 12288),
    "routed_output": ("BF16", (1, 6144), (6144, 1), 12288),
    "combined_output": ("BF16", (1, 6144), (6144, 1), 12288),
    "layer_hidden": ("BF16", (1, 6144), (6144, 1), 12288),
    "layer_residual": ("BF16", (1, 6144), (6144, 1), 12288),
    "mla_cache": ("U8", (2, 64, 656), (41984, 656, 1), 83968),
    "inherited_topk": ("I32", (2048,), (1,), 8192),
    "final_norm": ("BF16", (1, 6144), (6144, 1), 12288),
    "final_residual": ("BF16", (1, 6144), (6144, 1), 12288),
    "all_logits": ("BF16", (1, 154880), (154880, 1), 309760),
    "greedy": ("I64", (1,), (1,), 8),
}
_OLD_ROLES = {
    "layer_hidden": "hidden",
    "layer_residual": "residual",
    "mla_cache": "model.layers.3.self_attn.attn",
    "inherited_topk": "topk",
    "route_ids": "route_ids",
}
_COMMON_ROLES = tuple(_OLD_ROLES) + (
    "final_norm",
    "final_residual",
    "all_logits",
    "greedy",
)
_PATH_ARGS = (
    "model_root",
    "vllm_source",
    "deepgemm_source",
    "flashinfer_source",
    "image_binding",
    "reference",
)
_HELPER_IMPORTS = (
    "bridge_fixture.capture_hook",
    "bridge_fixture.capture_official",
    "full_model_reference",
    "layer_forward_probe",
    "layer_load_probe",
    "reference_profile",
    "lm_head_probe.probe",
    "nonzero_intermediates.capture",
    "norm_rope_probe",
    "sparse_mla_probe",
    "verify_resident_operand_oracle",
    "shared_indexer_probe",
    "norm_oracle.oracle",
)
_NORMS = [
    {
        "op": "fused_add_rms_norm",
        "actual_provider": "vllm_c",
        "batch_invariant": False,
        "pinned_implementation": True,
    }
]
# Filled only from the previous independently authenticated official head weight;
# no logits or normalized hidden from that old layer0 receipt may be reused.
_HEAD_WEIGHT_SHA256 = "864f488a0074d236062a4f24800940df7ba611dba76238d4f9f847d9659e11cd"
_HEAD_WEIGHT_REFERENCE = {
    "first_receipt_sha256": "0839df137012cca9579bc93f1d2ca75918b35f934b65fbb3e1bc8696edc5971f",
    "repeat_receipt_sha256": "09432f749c96c67951896e27475b2f0cb2ba660e6eb4fe1ce781ffc2c8156ace",
    "source": "lm_head.weight",
    "shard": "model-00001-of-00141.safetensors",
    "offset": 402008,
    "length": 1903165440,
    "sha256": _HEAD_WEIGHT_SHA256,
    "old_outputs_reused": False,
}
_COMPILERS = {
    "nvcc": (
        "/usr/local/cuda/bin/nvcc",
        "fbb111f057786ddd10ba723d993cc7dd43abf978b6baa32fedd3c9d806dc79e1",
    ),
    "cc": (
        "/usr/bin/gcc",
        "a20520ee21543f243d40636a9181a142c45ecd989de31ab86b99a8ea5ada870d",
    ),
}
_COMPILER_SOURCE_PINS = {
    "deepgemm/csrc/jit/compiler.hpp": "47ed54531ada33fd4d34c7877c66e90c779cc06fcf121a42d7d8a9aee235fce6",
    "deepgemm/csrc/jit/device_runtime.hpp": "1c9731802ae764e2288be039143b4d086f377ffb347e4eed877020b42f1a9bc6",
    "triton/runtime/build.py": "26c6ddd4dba3534ce54790f12d2b75729f51e467c48b2f740dd62b7c75a85b39",
    "triton/backends/nvidia/driver.py": "992ba21e12ee170a904f3a1caca24a78ce3dd66b661087faea5973b995480f63",
    "triton/backends/nvidia/driver.c": "835f068cf517d237dc62be91275261e260c2bae985a9242fd28866303c1e5a60",
}
_COMPILER_OVERRIDE_ENV = (
    "CXX",
    "CPP",
    "CFLAGS",
    "CXXFLAGS",
    "CPPFLAGS",
    "LDFLAGS",
    "CUDAHOSTCXX",
    "NVCC_CCBIN",
    "NVCC_APPEND_FLAGS",
    "NVCC_PREPEND_FLAGS",
    "GCC_EXEC_PREFIX",
    "COMPILER_PATH",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "LIBRARY_PATH",
    "DG_JIT_USE_NVRTC",
    "DG_JIT_CPP_STANDARD",
    "DG_JIT_WITH_LINEINFO",
    "DG_JIT_DEBUG",
    "DG_JIT_PTXAS_VERBOSE",
    "DG_JIT_PTXAS_CHECK",
    "DG_JIT_DUMP_ASM",
    "DG_JIT_DUMP_PTX",
    "DG_JIT_DUMP_SASS",
)


def _compiler_environment(expected):
    for name in _COMPILER_OVERRIDE_ENV:
        if name in os.environ:
            raise ValueError("unapproved compiler environment: " + name)
    for name in ("CC", "DG_JIT_NVCC_COMPILER"):
        if os.environ.get(name) != expected.get(name):
            raise ValueError("unapproved compiler executable environment: " + name)


def _compiler_arguments(kind, argv):
    if (
        not isinstance(argv, list)
        or not argv
        or len(argv) > 256
        or any(
            not isinstance(value, str) or not value or "\0" in value for value in argv
        )
    ):
        raise ValueError("unapproved compiler argument structure")
    if kind == "nvcc" and argv == ["--version"]:
        return
    forbidden = (
        "random-seed",
        "prefix-map",
        "fast-math",
        "use_fast_math",
        "NDEBUG",
        "__FILE__",
        "--fmad",
        "--ftz",
        "--prec-",
        "--options-file",
        "-optf",
        "@",
        "-include",
        "-fplugin",
        "-specs",
        "-B",
        "--compiler-bindir",
        "-ccbin",
    )
    if any(any(token in value for token in forbidden) for value in argv):
        raise ValueError("unapproved compiler flag")
    if argv.count("-o") != 1 or argv.index("-o") + 1 >= len(argv):
        raise ValueError("unapproved compiler output arguments")
    if (
        not Path(argv[0]).is_absolute()
        or not Path(argv[argv.index("-o") + 1]).is_absolute()
    ):
        raise ValueError("unapproved compiler relative input/output")
    for value in argv[1:]:
        if (value.startswith("-O") and value != "-O3") or (
            value.startswith(("-std=", "--std=")) and value != "-std=c++20"
        ):
            raise ValueError("unapproved compiler optimization/language flag")
    # These two known producers have a pinned command vocabulary. Do not let
    # an unknown compiler option silently extend the frozen math profile.
    # Other CC sources are delegated unchanged, without our prefix-map.
    if kind == "nvcc" or Path(argv[0]).name == "cuda_utils.c":
        allowed = (
            {
                "-cubin",
                "-std=c++20",
                "-O3",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--diag-suppress=39,161,174,177,186,940",
                "--ptxas-options=--register-usage-level=10",
                "-gencode=arch=compute_120f,code=sm_120f",
                "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
            }
            if kind == "nvcc"
            else {"-O3", "-shared", "-fPIC", "-Wno-psabi", "-l:libcuda.so.1"}
        )
        output_index = argv.index("-o")
        for index, value in enumerate(argv[1:], 1):
            if index in (output_index, output_index + 1):
                continue
            path_flag = value[:2] in (("-I",) if kind == "nvcc" else ("-I", "-L"))
            if value not in allowed and not (
                path_flag and Path(value[2:]).is_absolute()
            ):
                raise ValueError("unapproved compiler producer flag: " + value)


def _pinned_compiler_sources(args):
    spec = importlib.util.find_spec("triton")
    if spec is None or spec.origin is None:
        raise ValueError("pinned Triton compiler source is absent")
    roots = {
        "deepgemm": args.deepgemm_source,
        "triton": Path(spec.origin).resolve().parent,
    }
    result = {}
    for name, digest in _COMPILER_SOURCE_PINS.items():
        component, relative = name.split("/", 1)
        path = roots[component] / relative
        raw = _read_file(path, 1024**2)
        frozen._same(aot.sha256(raw), digest, "pinned compiler source " + name)
        result[name] = {"path": str(path), "bytes": len(raw), "sha256": digest}
    return result


def _local_sources():
    for name in _HELPER_IMPORTS:
        importlib.import_module(name)
    paths = {Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        value = getattr(module, "__file__", None)
        if not value or not str(value).endswith(".py"):
            continue
        path = Path(value).resolve()
        if frozen._REPO in path.parents:
            paths.add(path)
    return {str(path): aot.file_sha256(path) for path in sorted(paths)}


def _preflight(args):
    import sparse_mla_probe as pinned
    from bridge_fixture import capture_official as official
    from lm_head_probe import probe as head
    from nonzero_intermediates.capture import source_files

    official._validate_model_root(args.model_root)
    aot.require_git_revision(
        args.vllm_source, pinned.layer_probe.freezer.VLLM_REVISION, "vLLM"
    )
    aot.require_git_revision(
        args.deepgemm_source, pinned.common._DEEPGEMM_REVISION, "DeepGEMM"
    )
    source_files(pinned, args)
    for relative, digest in {**head._NORM_SOURCES, **head._HEAD_SOURCES}.items():
        frozen._same(
            aot.file_sha256(args.vllm_source / relative),
            digest,
            "tail source " + relative,
        )
    with replay_p0(args.reference):
        pass
    return _local_sources()


def _blas_facts(torch):
    return {
        "preferred_library": str(torch.backends.cuda.preferred_blas_library()),
        "configured_cublas_workspace_bytes": torch.backends.cuda.cublas_workspace_size(),
        "configured_cublaslt_workspace_bytes": torch.backends.cuda.cublaslt_workspace_size(),
        "workspace_values_are_not_algorithm_requirements": True,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "TORCH_BLAS_PREFER_CUBLASLT",
                "CUBLAS_WORKSPACE_CONFIG",
                "CUBLASLT_WORKSPACE_SIZE",
                "TORCH_CUBLASLT_UNIFIED_WORKSPACE",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            )
        },
    }


def _write_json(path, value):
    with path.open("xb") as stream:
        stream.write(aot.canonical_json(value) + b"\n")


def _compiler_launcher(kind, config):
    module = Path(__file__).resolve()
    return (
        "#!" + sys.executable + "\n"
        "import hashlib, json, sys\nfrom pathlib import Path\n"
        f"source=Path({str(module)!r})\n"
        f"if hashlib.sha256(source.read_bytes()).hexdigest() != {aot.file_sha256(module)!r}:\n"
        " raise RuntimeError('compiler wrapper module identity changed')\n"
        f"sys.path.insert(0, {str(module.parent)!r})\n"
        "from prefix_extra_capture import run_compiler_wrapper\n"
        f"raise SystemExit(run_compiler_wrapper({kind!r}, json.loads({aot.canonical_json(config).decode()!r}), sys.argv[1:]))\n"
    )


def install_compiler_wrappers(
    directory,
    *,
    cc,
    cc_sha256,
    cuda_utils_sha256,
    nvcc=None,
    nvcc_sha256=None,
    compile_sources=None,
):
    """Install private OFFLINE launchers; never select a numerical provider."""
    _compiler_environment({})
    directory = frozen._path(directory)
    directory.mkdir()
    (directory / "calls").mkdir()
    compilers = {"cc": (cc, cc_sha256)}
    if nvcc is not None:
        compilers["nvcc"] = (nvcc, nvcc_sha256)
        compile_sources = frozen._path(compile_sources)
        if not compile_sources.is_dir():
            raise ValueError("shared compile source directory is absent")
    environment = {
        "CC" if kind == "cc" else "DG_JIT_NVCC_COMPILER": str(directory / kind)
        for kind in compilers
    }
    configurations = {}
    for kind, (path, digest) in compilers.items():
        compiler = Path(path).resolve(strict=True)
        frozen._same(
            aot.sha256(_read_file(compiler, 256 * 1024**2)), digest, "compiler identity"
        )
        config = {
            "compiler": str(compiler),
            "compiler_sha256": digest,
            "cuda_utils_sha256": cuda_utils_sha256,
            "directory": str(directory),
            "compile_sources": str(compile_sources)
            if compile_sources is not None
            else None,
            "environment": environment,
        }
        wrapper = directory / kind
        with wrapper.open("x") as stream:
            stream.write(_compiler_launcher(kind, config))
        wrapper.chmod(0o700)
        environment["CC" if kind == "cc" else "DG_JIT_NVCC_COMPILER"] = str(wrapper)
        configurations[kind] = config
    return {"environment": environment, "configuration": configurations}


def run_compiler_wrapper(kind, config, argv):
    """Delegate a real compile and retain its actual arguments and artifacts."""
    if kind not in ("cc", "nvcc"):
        raise ValueError("unsupported compiler wrapper")
    _compiler_environment(config["environment"])
    _compiler_arguments(kind, argv)
    compiler = Path(config["compiler"])
    compiler_raw = _read_file(compiler, 256 * 1024**2)
    frozen._same(
        aot.sha256(compiler_raw), config["compiler_sha256"], "compiler identity"
    )
    version_only = kind == "nvcc" and argv == ["--version"]
    source = None if version_only else frozen._path(Path(argv[0]))
    source_raw = b"" if version_only else _read_file(source, 8 * 1024**2)
    if not version_only:
        output_path = frozen._path(Path(argv[argv.index("-o") + 1]))
        if output_path.parent != source.parent or output_path.exists():
            raise ValueError(
                "fresh compiler output must remain in the original source directory"
            )
    additions, forwarded, cwd = [], list(argv), str(Path.cwd())
    compiled_source = source
    if kind == "cc" and source.name == "cuda_utils.c":
        frozen._same(
            aot.sha256(source_raw),
            config["cuda_utils_sha256"],
            "pinned Triton driver source",
        )
        additions = [f"-ffile-prefix-map={source.parent}=/tmp/tmpmirage00"]
    elif kind == "nvcc" and not version_only:
        frozen._same(source.name, "kernel.cu", "DeepGEMM source name")
        source_root = frozen._path(Path(config["compile_sources"]))
        published = frozen._path(source_root / aot.sha256(source_raw))
        if not published.exists():
            staging = Path(tempfile.mkdtemp(prefix=".source-", dir=source_root))
            with (staging / "kernel.cu").open("xb") as stream:
                stream.write(source_raw)
                stream.flush()
                os.fsync(stream.fileno())
            aot.publish_staging_directory(staging, published)
        frozen._same(
            sorted(path.name for path in published.iterdir()),
            ["kernel.cu"],
            "source-only directory",
        )
        compiled_source = published / "kernel.cu"
        if _read_file(compiled_source, 8 * 1024**2) != source_raw:
            raise ValueError("content-addressed compile source differs")
        forwarded[0] = str(compiled_source)
        cwd = str(published)
        additions = ["--frandom-seed=0x" + aot.sha256(source_raw)[:7]]
    command = [str(compiler), *forwarded, *additions]
    call = Path(
        tempfile.mkdtemp(prefix=kind + "-", dir=Path(config["directory"]) / "calls")
    )
    source_record = (
        None
        if version_only
        else {
            "path": str(source),
            "bytes": len(source_raw),
            "sha256": aot.sha256(source_raw),
        }
    )
    record = {
        "kind": kind,
        "original_argv": list(argv),
        "command": command,
        "source": source_record,
        "compiler": {
            "path": str(compiler),
            "sha256": aot.sha256(compiler_raw),
            "bytes": len(compiler_raw),
        },
        "compiled_source": None
        if version_only
        else {**source_record, "path": str(compiled_source)},
        "original_cwd": str(Path.cwd()),
        "cwd": cwd,
    }
    _write_json(call / "request.json", record)
    if not version_only:
        with (call / "source.bin").open("xb") as stream:
            stream.write(source_raw)
    with (
        (call / "stdout.log").open("xb") as stdout,
        (call / "stderr.log").open("xb") as stderr,
    ):
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=cwd)
        code = process.wait()
    for name, output in (("stdout.log", sys.stdout), ("stderr.log", sys.stderr)):
        raw = _read_file(call / name, 32 * 1024**2)
        output.buffer.write(raw)
        output.flush()
    if not version_only and _read_file(source, 8 * 1024**2) != source_raw:
        raise ValueError("compiler input changed during invocation")
    if not version_only and _read_file(compiled_source, 8 * 1024**2) != source_raw:
        raise ValueError("fixed compiler input changed during invocation")
    if _read_file(compiler, 256 * 1024**2) != compiler_raw:
        raise ValueError("compiler changed during invocation")
    record["exit_code"] = code
    record["compiler_pid"] = process.pid
    if code == 0 and not version_only:
        output = Path(argv[argv.index("-o") + 1])
        raw = _read_file(output, 128 * 1024**2)
        record["output"] = {
            "path": str(output),
            "bytes": len(raw),
            "sha256": aot.sha256(raw),
        }
    _write_json(call / "result.json", record)
    return code


def verify_compiler_wrappers(directory, configuration, compiler_artifacts):
    """Reconcile retained real invocations with the independently read cache."""
    directory = frozen._path(directory)
    root = directory.parent
    files, invocations, claimed, required = {}, [], Counter(), Counter()
    compiler_identities = {}
    for name, expected in compiler_artifacts.items():
        suffix = Path(name).suffix
        if suffix == ".so" or (
            suffix == ".cubin" and name.startswith("deepgemm-cache/")
        ):
            record, _ = _artifact(root, name)
            frozen._same(
                [record["bytes"], record["sha256"]],
                [expected["bytes"], expected["sha256"]],
                "compiler cache artifact",
            )
            required[(suffix, record["bytes"], record["sha256"])] += 1
    frozen._same(
        sorted(path.name for path in directory.iterdir()),
        sorted(["calls", *configuration]),
        "compiler wrapper root closure",
    )
    for kind, config in configuration.items():
        if kind not in ("cc", "nvcc") or config["directory"] != str(directory):
            raise ValueError("compiler wrapper configuration differs")
        name = (directory / kind).relative_to(root).as_posix()
        record, raw = _artifact(root, name)
        if raw != _compiler_launcher(kind, config).encode():
            raise ValueError("compiler launcher source differs")
        files[name] = record
        compiler_raw = _read_file(Path(config["compiler"]), 256 * 1024**2)
        frozen._same(
            aot.sha256(compiler_raw),
            config["compiler_sha256"],
            "current compiler identity",
        )
        compiler_identities[kind] = {
            "path": config["compiler"],
            "sha256": aot.sha256(compiler_raw),
            "bytes": len(compiler_raw),
        }
    versions = 0
    for call in sorted((directory / "calls").iterdir()):
        frozen._path(call)
        request = frozen._json(_read_file(call / "request.json", 1024**2))
        result = frozen._json(_read_file(call / "result.json", 1024**2))
        request_keys = {
            "kind",
            "original_argv",
            "command",
            "source",
            "compiler",
            "compiled_source",
            "original_cwd",
            "cwd",
        }
        frozen._same(sorted(request), sorted(request_keys), "compiler request fields")
        kind = request["kind"]
        if kind not in configuration:
            raise ValueError("unbound compiler invocation")
        config = configuration[kind]
        argv = request["original_argv"]
        _compiler_arguments(kind, argv)
        version = kind == "nvcc" and argv == ["--version"]
        result_keys = (
            request_keys
            | {"exit_code", "compiler_pid"}
            | (set() if version else {"output"})
        )
        frozen._same(sorted(result), sorted(result_keys), "compiler result fields")
        expected_files = ["request.json", "result.json", "stdout.log", "stderr.log"]
        command, cwd = [config["compiler"], *argv], request["original_cwd"]
        if not Path(cwd).is_absolute():
            raise ValueError("compiler working directory is not absolute")
        if version:
            versions += 1
            frozen._same(
                [request["source"], request["compiled_source"]],
                [None, None],
                "version probe source",
            )
        else:
            expected_files.append("source.bin")
            raw = _read_file(call / "source.bin", 8 * 1024**2)
            source_record = {
                "path": argv[0],
                "bytes": len(raw),
                "sha256": aot.sha256(raw),
            }
            frozen._same(request["source"], source_record, "compiler original source")
            compiled_source = argv[0]
            if kind == "cc" and Path(argv[0]).name == "cuda_utils.c":
                frozen._same(
                    source_record["sha256"],
                    config["cuda_utils_sha256"],
                    "pinned compiler source",
                )
                command.append(
                    f"-ffile-prefix-map={Path(argv[0]).parent}=/tmp/tmpmirage00"
                )
            elif kind == "nvcc":
                compiled_source = str(
                    Path(config["compile_sources"])
                    / source_record["sha256"]
                    / "kernel.cu"
                )
                if _read_file(Path(compiled_source), 8 * 1024**2) != raw:
                    raise ValueError("compiler fixed source bytes differ")
                command[1] = compiled_source
                command.append("--frandom-seed=0x" + source_record["sha256"][:7])
                cwd = str(Path(compiled_source).parent)
            frozen._same(
                request["compiled_source"],
                {**source_record, "path": compiled_source},
                "compiler materialized source",
            )
        frozen._same(request["command"], command, "compiler request command")
        frozen._same(request["cwd"], cwd, "compiler invocation cwd")
        frozen._same(
            {key: result.get(key) for key in request},
            request,
            "compiler result command/source",
        )
        frozen._same(result.get("exit_code"), 0, "actual compiler exit")
        if type(result.get("compiler_pid")) is not int or result["compiler_pid"] <= 0:
            raise ValueError("actual compiler process identity is absent")
        frozen._same(
            request["compiler"], compiler_identities[kind], "compiler receipt identity"
        )
        if not version:
            output = result["output"]
            frozen._same(
                output["path"],
                argv[argv.index("-o") + 1],
                "compiler original output path",
            )
            claimed[
                (Path(output["path"]).suffix, output["bytes"], output["sha256"])
            ] += 1
        elif "output" in result:
            raise ValueError("compiler version probe cannot claim a binary")
        frozen._same(
            sorted(path.name for path in call.iterdir()),
            sorted(expected_files),
            "compiler invocation files",
        )
        for filename in expected_files:
            name = (call / filename).relative_to(root).as_posix()
            files[name], _ = _artifact(root, name, 32 * 1024**2)
        invocations.append(result)
    if claimed != required or not claimed:
        raise ValueError(
            "compiler invocation outputs do not close actual cache artifacts"
        )
    return {
        "files": files,
        "invocations": invocations,
        "actual_compile_count": sum(claimed.values()),
        "version_probe_count": versions,
    }


def validate_output_layout(value, role, expected_dtype):
    """Validate actual external tensor metadata before copying capture bytes."""
    _, shape, strides, _ = _SPECS[role]
    if value.dtype is not expected_dtype:
        raise ValueError("actual output dtype differs: " + role)
    frozen._same(
        [tuple(value.shape), tuple(value.stride()), str(value.device)],
        [shape, strides, "cuda:0"],
        "actual output geometry " + role,
    )


def validate_role_set(actual, expected, label):
    """Compare a fixed raw-role inventory without depending on iteration order."""
    frozen._same(sorted(actual), sorted(expected), label)


def _worker(args):
    """Original upstream math only; Main owns every actual CUDA invocation."""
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
    compiler_sources = _pinned_compiler_sources(args)
    if args.compiler_source_root != args.output.parent / "compile-sources":
        raise ValueError("compiler source pool must belong to this fresh capture pair")
    compiler_wrappers = install_compiler_wrappers(
        args.output / "compiler-wrappers",
        cc=Path(_COMPILERS["cc"][0]),
        cc_sha256=_COMPILERS["cc"][1],
        cuda_utils_sha256=_COMPILER_SOURCE_PINS["triton/backends/nvidia/driver.c"],
        nvcc=Path(_COMPILERS["nvcc"][0]),
        nvcc_sha256=_COMPILERS["nvcc"][1],
        compile_sources=args.compiler_source_root,
    )
    os.environ.update(compiler_wrappers["environment"])
    for name, dirname in (
        ("DG_JIT_CACHE_DIR", "deepgemm-cache"),
        ("TRITON_CACHE_DIR", "triton-cache"),
    ):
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
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    frozen._same(
        [device.major, device.minor, device.multi_processor_count],
        [12, 1, 48],
        "actual GB10",
    )
    site = Path(vllm.__file__).resolve().parent.parent
    binding = official.verify_reference_installation(args.image_binding, site_root=site)
    upstream_sources = source_files(pinned, args, site, binding)
    extra_sources = {**head_probe._NORM_SOURCES, **head_probe._HEAD_SOURCES}
    for relative, digest in extra_sources.items():
        frozen._same(
            aot.file_sha256(site / relative),
            digest,
            "installed tail source " + relative,
        )
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    config = forward._make_vllm_config(args.model_root, 128, 64)
    frozen._same(
        config.model_config.hf_config.routed_scaling_factor,
        2.5,
        "official Router scale",
    )

    def raw(value):
        return (
            value.detach()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .cpu()
            .numpy()
            .tobytes()
        )

    def restore(value):
        dtype = {"BF16": torch.bfloat16, "I32": torch.int32}[value.dtype]
        result = (
            torch.frombuffer(bytearray(value.raw), dtype=dtype)
            .reshape(value.shape)
            .to("cuda:0")
        )
        require_same_bytes(
            raw(result), value.raw, "restored OFFLINE upstream input " + value.role
        )
        return result

    def identity(function):
        function = getattr(function, "__func__", function)
        path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
        relative = str(path.relative_to(site))
        digest = aot.file_sha256(path)
        frozen._same(
            aot.file_sha256(args.vllm_source / relative),
            digest,
            "actual callable/check-out bytes",
        )
        return {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "source": relative,
            "source_sha256": digest,
            "function_sha256": aot.sha256(inspect.getsource(function).encode()),
        }

    def save(directory, role, value, artifacts):
        dtype, _, _, size = _SPECS[role]
        expected_dtype = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "I32": torch.int32,
            "I64": torch.int64,
            "U8": torch.uint8,
        }[dtype]
        validate_output_layout(value, role, expected_dtype)
        payload = raw(value)
        frozen._same(len(payload), size, "actual output raw extent " + role)
        if role in artifacts:
            raise ValueError("duplicate actual capture role: " + role)
        with (directory / (role + ".bin")).open("xb") as stream:
            stream.write(payload)
        artifacts[role] = payload

    with replay_p0(args.reference) as replay:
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
            profile_sha = validate_profile(replay, profile.identity)
            torch.cuda.reset_peak_memory_stats(0)
            reset_workspace_manager()
            init_workspace_manager(torch.device("cuda:0"))
            topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda:0")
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
                            "actual shared layer3/provider/TopK owner differs"
                        )
                    mlp, gate, runner = official._find_runner(layer)
                    # These are original bound functions, captured before any wrapper.
                    callables = {
                        "select_experts": identity(runner.router.select_experts),
                        "moe_apply": identity(runner._apply_quant_method),
                        "final_norm": identity(fused_allreduce_rms_norm),
                        "head_constructor": identity(embedding.ParallelLMHead.__init__),
                        "head_gemm": identity(utils.default_unquantized_gemm),
                        "head_dispatch": identity(utils.dispatch_unquantized_gemm),
                    }
                    caches, layouts = forward._allocate_caches(
                        layer, config, max_positions=128
                    )
                    frozen._same(
                        list(caches),
                        ["model.layers.3.self_attn.attn"],
                        "layer3 cache ownership",
                    )
                    cache = next(iter(caches.values()))
                    cache_pointer = cache.data_ptr()
                    with (
                        set_default_torch_dtype(config.model_config.dtype),
                        torch.device("cuda:0"),
                    ):
                        norm = RMSNorm(
                            6144, eps=config.model_config.hf_config.rms_norm_eps
                        )
                        head = embedding.ParallelLMHead(
                            154880,
                            6144,
                            quant_config=config.quant_config,
                            prefix="lm_head",
                        )
                    if (
                        type(head.quant_method)
                        is not embedding.UnquantizedEmbeddingMethod
                    ):
                        raise ValueError("official head is not native unquantized BF16")
                    tail_weights = {}
                    for name, parameter, expected_sha in (
                        (
                            "model.norm.weight",
                            norm.weight,
                            "4ecafb80e014a27ed61983b299f6c6344cb6a67d55c3b12259ddefade6235c6a",
                        ),
                        ("lm_head.weight", head.weight, _HEAD_WEIGHT_SHA256),
                    ):
                        source = full._read_source_tensor(args.model_root, name)
                        source_raw = raw(source)
                        frozen._same(
                            aot.sha256(source_raw),
                            expected_sha,
                            "independent official tail source " + name,
                        )
                        getattr(parameter, "weight_loader", default_weight_loader)(
                            parameter, source
                        )
                        require_same_bytes(
                            raw(parameter),
                            source_raw,
                            "loaded native tail weight " + name,
                        )
                        tail_weights[name] = {
                            "sha256": expected_sha,
                            "bytes": len(source_raw),
                            "shape": list(parameter.shape),
                            "dtype": str(parameter.dtype),
                        }
                        del source, source_raw
                    process_weights_after_loading(
                        head, config.model_config, torch.device("cuda:0")
                    )
                    frozen._same(
                        aot.sha256(raw(head.weight)),
                        _HEAD_WEIGHT_SHA256,
                        "native finalized head weight",
                    )
                    for name, expected in {
                        "tp_size": 1,
                        "tp_rank": 0,
                        "num_embeddings": 154880,
                        "num_embeddings_padded": 154880,
                        "org_vocab_size": 154880,
                        "padding_size": 64,
                        "embedding_dim": 6144,
                        "bias": None,
                    }.items():
                        frozen._same(
                            getattr(head, name), expected, "native head field " + name
                        )
                    processor = logits_processor.LogitsProcessor(154880)
                    settings = {
                        name: getattr(processor, name)
                        for name in (
                            "scale",
                            "soft_cap",
                            "vocab_size",
                            "org_vocab_size",
                            "logits_as_input",
                        )
                    }
                    frozen._same(
                        settings,
                        {
                            "scale": 1.0,
                            "soft_cap": None,
                            "vocab_size": 154880,
                            "org_vocab_size": 154880,
                            "logits_as_input": False,
                        },
                        "original LogitsProcessor",
                    )
                    frozen._same(
                        str(processor.head_dtype),
                        "torch.bfloat16",
                        "original head dtype",
                    )
                    for name, function in (
                        ("head_weight_loader", head.weight.weight_loader),
                        ("head_apply", head.quant_method.apply),
                        ("processor", processor.forward),
                        ("apply_head", processor._apply_head),
                    ):
                        callables[name] = identity(function)
                    passes, observations = [], []
                    for hooked in (False, True):
                        directory = args.output / ("observed" if hooked else "unhooked")
                        directory.mkdir()
                        artifacts = {}
                        cache.zero_()
                        require_same_bytes(
                            raw(cache), bytes(83968), "original p0 reset"
                        )
                        topk.fill_(-2)
                        topk[0].copy_(restore(replay.case.inherited_topk))
                        inputs = {
                            value.role: restore(value)
                            for value in replay.case.current_inputs
                        }
                        metadata, slots = forward._decode_metadata(layer, layouts, 0)
                        hook = (
                            BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner)
                            if hooked
                            else nullcontext(None)
                        )
                        with (
                            full._capture_route(layer, True) as routes,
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
                                torch.tensor([0], dtype=torch.int64, device="cuda:0"),
                                inputs["input_hidden"],
                                inputs["input_residual"],
                            )
                            torch.cuda.synchronize(0)
                        frozen._same(norms, _NORMS * 2, "original layer3 Norm dispatch")
                        frozen._same(len(routes), 1, "one real Router invocation")
                        actual_old = {
                            "hidden": hidden,
                            "residual": residual,
                            "topk": topk[0],
                            "route_ids": routes[0],
                            **caches,
                        }
                        compare_state_bytes(
                            replay.case.expected_states,
                            {key: raw(value) for key, value in actual_old.items()},
                            position=0,
                        )
                        if hooked:
                            for role, value in observation.finish().items():
                                save(directory, role, value, artifacts)
                            require_same_bytes(
                                artifacts["route_ids"],
                                raw(routes[0]),
                                "hook/public Router callback agreement",
                            )
                        for role, old_name in _OLD_ROLES.items():
                            if role not in artifacts:
                                save(directory, role, actual_old[old_name], artifacts)
                        # Tail MUST consume copies of actual replay results, not
                        # original expected hidden uploaded as a second input path.
                        tail_hidden, tail_residual = hidden.clone(), residual.clone()
                        before = _blas_facts(torch)
                        with profile.observe_norms() as tail_norms:
                            normalized, added = fused_allreduce_rms_norm(
                                tail_hidden, tail_residual, norm
                            )
                        frozen._same(tail_norms, _NORMS, "actual final Norm dispatch")
                        save(directory, "final_norm", normalized, artifacts)
                        save(directory, "final_residual", added, artifacts)
                        stream = torch.cuda.current_stream(0).cuda_stream
                        head_observation = {}

                        def head_call(
                            function,
                            x,
                            w,
                            bias,
                            *,
                            artifacts=artifacts,
                            head_observation=head_observation,
                        ):
                            torch.cuda.synchronize(0)
                            require_same_bytes(
                                raw(x),
                                artifacts["final_norm"],
                                "head actual input before",
                            )
                            result = function(x, w, bias)
                            torch.cuda.synchronize(0)
                            head_observation["projection_sha256"] = aot.sha256(
                                raw(result)
                            )
                            require_same_bytes(
                                raw(x),
                                artifacts["final_norm"],
                                "head actual input after",
                            )
                            head_observation["input_readonly"] = True
                            return result

                        head_hook = (
                            head_probe.observe_head(
                                torch,
                                embedding,
                                utils,
                                normalized,
                                head.weight,
                                head_call,
                            )
                            if hooked
                            else nullcontext(None)
                        )
                        with head_hook as head_calls:
                            logits = processor(head, normalized)
                            torch.cuda.synchronize(0)
                        save(directory, "all_logits", logits, artifacts)
                        save(
                            directory,
                            "greedy",
                            torch.argmax(logits[0]).reshape(1),
                            artifacts,
                        )
                        if hooked:
                            frozen._same(
                                head_observation["projection_sha256"],
                                aot.sha256(artifacts["all_logits"]),
                                "complete raw processor/head equality",
                            )
                        frozen._same(
                            _blas_facts(torch), before, "unchanged original BLAS policy"
                        )
                        frozen._same(
                            torch.cuda.current_stream(0).cuda_stream,
                            stream,
                            "unchanged caller stream",
                        )
                        frozen._same(
                            cache.data_ptr(),
                            cache_pointer,
                            "unchanged original MLA cache storage",
                        )
                        for role, old_name in _OLD_ROLES.items():
                            require_same_bytes(
                                raw(actual_old[old_name]),
                                artifacts[role],
                                "tail preserves layer state " + role,
                            )
                        observations.append(
                            {
                                "hooked": hooked,
                                "norm_dispatch": norms,
                                "tail_norm_dispatch": tail_norms,
                                "head_calls": head_calls,
                                "head": head_observation,
                                "blas_configuration": before,
                                "caller_stream": stream,
                                "cache_pointer": cache_pointer,
                            }
                        )
                        passes.append(artifacts)
                    checked = validate_capture(passes[1], replay)
                    validate_role_set(
                        passes[0],
                        _COMMON_ROLES,
                        "unhooked capture role closure",
                    )
                    for role in _COMMON_ROLES:
                        require_same_bytes(
                            passes[0][role], passes[1][role], "unhooked/hooked " + role
                        )
                    for name, parameter in (
                        ("model.norm.weight", norm.weight),
                        ("lm_head.weight", head.weight),
                    ):
                        frozen._same(
                            aot.sha256(raw(parameter)),
                            tail_weights[name]["sha256"],
                            "unchanged native tail weight",
                        )
                    load_receipt = loaded.load_receipt
                    maximum = max(
                        torch.cuda.max_memory_allocated(),
                        torch.cuda.max_memory_reserved(),
                        load._rss_bytes(),
                    )
                    if maximum > 96 * 1024**3:
                        raise ValueError(
                            "bounded offline capture exceeds diagnostic 96GiB counters"
                        )
                    del layer, mlp, gate, runner, caches, cache, head, norm, processor
            finally:
                reset_workspace_manager()
            libraries = pinned._loaded_libraries(site, binding)
            blas_libraries = {}
            for name, path_text in kw.mapped_library_paths(
                Path("/proc/self/maps").read_text()
            ).items():
                path = Path(path_text).resolve(strict=True)
                frozen._same(
                    aot.file_sha256(path),
                    kw._LIBRARIES[name],
                    "actual mapped BLAS library",
                )
                blas_libraries[name] = {
                    "path": str(path),
                    "sha256": kw._LIBRARIES[name],
                }
            actual_profile = profile.identity
        reference_receipt = replay.receipt()
    official.verify_reference_installation(args.image_binding, site_root=site)
    frozen._same(
        source_files(pinned, args, site, binding),
        upstream_sources,
        "unchanged pinned upstream sources",
    )
    for relative, digest in extra_sources.items():
        frozen._same(
            aot.file_sha256(site / relative), digest, "unchanged installed tail source"
        )
    frozen._same(_preflight(args), sources, "unchanged offline source closure")
    _compiler_environment(compiler_wrappers["environment"])
    frozen._same(
        _pinned_compiler_sources(args), compiler_sources, "unchanged compiler sources"
    )
    licenses = {}
    license_sources = {
        name: (getattr(args, root) / relative, digest)
        for name, (root, relative, digest) in pinned._LICENSES.items()
    }
    triton_license = "triton-3.7.1.dist-info/licenses/LICENSE"
    license_sources["triton.LICENSE"] = (
        site / triton_license,
        norm_probe._TRITON_FILES[triton_license],
    )
    for name, (path, digest) in license_sources.items():
        aot.copy_regular_file(path, args.output / name)
        frozen._same(
            aot.file_sha256(args.output / name), digest, "copied upstream license"
        )
        licenses[name] = aot.artifact_receipt(name, name, args.output)
    compiler_artifacts = {}
    for dirname in ("deepgemm-cache", "triton-cache"):
        for path in sorted((args.output / dirname).rglob("*")):
            frozen._path(path)
            if path.is_file():
                compiler_artifacts[str(path.relative_to(args.output))] = (
                    aot.artifact_receipt(
                        "compiler", str(path.relative_to(args.output)), args.output
                    )
                )
    _write_json(
        args.output / "worker.json",
        {
            "schema_version": 1,
            "kind": "glm-moe-dsa-prefix3-extra-p0",
            "worker_execution_completed": True,
            "pair_verified": False,
            "scope": reference_receipt["scope"],
            "reference": reference_receipt,
            "worker_reference_profile": actual_profile,
            "worker_profile_sha256": profile_sha,
            "source_sha256": sources,
            "upstream_sources": upstream_sources,
            "extra_upstream_sources": extra_sources,
            "finalizer": finalizer,
            "callables": callables,
            "tail_weights": tail_weights,
            "head_weight_reference": _HEAD_WEIGHT_REFERENCE,
            "processor_settings": settings,
            "observations": observations,
            "checked": checked,
            "load": load_receipt,
            "mapped_libraries": libraries,
            "blas_libraries": blas_libraries,
            "licenses": licenses,
            "compiler_artifacts": compiler_artifacts,
            "compiler_wrapper_configuration": compiler_wrappers["configuration"],
            "compiler_wrapper_sources": compiler_sources,
            "observed_memory_counter_max_bytes": maximum,
            "complete_uma_budget_proven": False,
            "public_blas_log_review_required": True,
            "native_parity": False,
        },
    )
    gc.collect()


def _bf16_values(raw):
    return [
        struct.unpack("<f", struct.pack("<I", bits << 16))[0]
        for (bits,) in struct.iter_unpack("<H", raw)
    ]


def validate_capture(actual, replay):
    """Raw contract for an authenticated replay, not producer/CUDA proof.

    The caller must obtain replay through replay_p0 and require successful
    context exit. This pure comparator does not authenticate a caller-made
    dataclass or turn literal synthetic bytes into an upstream reference.
    """
    if type(actual) is not dict or set(actual) != set(_SPECS):
        raise ValueError("complete p0 capture role set differs")
    rows = {}
    for role, (dtype, shape, strides, size) in _SPECS.items():
        raw = actual[role]
        if type(raw) is not bytes or len(raw) != size:
            raise ValueError("immutable capture byte extent differs: " + role)
        if dtype == "BF16" and any(
            bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", raw)
        ):
            raise ValueError("nonfinite BF16 capture: " + role)
        if dtype == "F32" and not all(
            math.isfinite(value) for (value,) in struct.iter_unpack("<f", raw)
        ):
            raise ValueError("nonfinite FP32 capture: " + role)
        rows[role] = {
            "bytes": size,
            "dtype": dtype,
            "shape": list(shape),
            "element_strides": list(strides),
            "sha256": aot.sha256(raw),
        }
    old = {value.role: value.raw for value in replay.case.expected_states}
    from shared_indexer_probe import require_same_bytes

    for role, original in _OLD_ROLES.items():
        require_same_bytes(actual[role], old[original], "original p0 " + original)
    require_same_bytes(
        actual["combined_output"], actual["layer_hidden"], "MLP result is layer hidden"
    )
    from bridge_fixture.freezer import (
        BridgeFixtureError,
        CapturedTensor,
        _validate_final_add,
    )

    try:
        _validate_final_add(
            {
                role: CapturedTensor("bf16", (1, 6144), (6144, 1), actual[role])
                for role in ("shared_output", "routed_output", "combined_output")
            },
            "actual p0",
        )
    except BridgeFixtureError as error:
        raise ValueError(str(error)) from error
    weights = struct.unpack("<8f", actual["route_weights"])
    # Frozen official Router semantics, not a floating-point parity tolerance.
    if not all(value > 0 for value in weights) or not math.isclose(
        sum(weights), 2.5, rel_tol=1e-5, abs_tol=1e-5
    ):
        raise ValueError("route weights violate official positive scaled semantics")
    logits = _bf16_values(actual["all_logits"])
    greedy = struct.unpack("<q", actual["greedy"])[0]
    if greedy != max(range(len(logits)), key=logits.__getitem__):
        raise ValueError("greedy is not the first maximum of complete BF16 logits")
    return {
        "old_states_byte_exact": True,
        "greedy_token": greedy,
        "artifacts": rows,
        "upstream_execution_proven_by_bytes": False,
    }


def compare_capture_pair(first, second, replay):
    """Compare independently produced raw captures; process proof is external."""
    from shared_indexer_probe import require_same_bytes

    checked = validate_capture(first, replay)
    validate_capture(second, replay)
    for role in _SPECS:
        require_same_bytes(first[role], second[role], "fresh pair " + role)
    return {
        "byte_exact": True,
        "artifacts": checked["artifacts"],
        "fresh_worker_execution_proven_by_bytes": False,
    }


@dataclass(frozen=True)
class ReplayP0:
    case: SharedCase
    worker_profile_json: bytes
    original_provenance_json: bytes

    def receipt(self):
        return {
            "scope": {
                "offline_upstream_replay_only": True,
                "mirage_native_input_authorized": False,
                "positions": [0],
                "positions_1_through_64_executed": False,
                "continuous_prefix_execution": False,
                "complete_C4": False,
                "tail_is_prefix_diagnostic_not_full_model_prediction": True,
            },
            "case": self.case.receipt(),
            "original": json.loads(self.original_provenance_json),
        }


@contextmanager
def replay_p0(reference_dir):
    """Retain and reverify the complete original archive; select only p0."""
    with shared_historical_inputs(reference_dir) as fixture:
        yield ReplayP0(
            fixture.cases[0],
            fixture.worker_profile_json,
            fixture.original_provenance_json,
        )


def validate_profile(replay, current):
    """Only the already reviewed publisher-source metadata transition is legal."""
    from nonzero_intermediates.capture import require_same_profile

    previous = json.loads(replay.worker_profile_json)
    frozen._same(
        aot.sha256(replay.worker_profile_json),
        "03c6eb9fe2ff6cb508fcdc54c6f5845bc7afac3b67d14c1fadd4309a82c080cc",
        "original Worker profile",
    )
    require_same_profile(previous, current)
    return aot.sha256(aot.canonical_json(current))


def run_worker(command, directory, *, timeout, environment):
    """One real fresh process; retain logs and never accept nonzero teardown."""
    with (
        (directory / "worker.stdout.log").open("xb") as stdout,
        (directory / "worker.stderr.log").open("xb") as stderr,
    ):
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            if isinstance(error, subprocess.TimeoutExpired):
                raise ValueError(f"worker timeout; retained {directory}") from error  # noqa: TRY004
            raise
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        else:
            raise ValueError(
                f"worker exited with live descendants; retained {directory}"
            )
    if code:
        raise ValueError(f"worker exit {code}; retained {directory}")
    logs = {
        name: _artifact(directory, name, 64 * 1024**2)[0]
        for name in ("worker.stdout.log", "worker.stderr.log")
    }
    return {"command": command, "exit_code": 0, "pid": process.pid, "logs": logs}


def _read_file(path, maximum):
    """The shared opened-FD regular-file reader also rejects FIFOs promptly."""
    path = frozen._path(path)
    reader = frozen.BufferedPreadReader(path)
    try:
        if not 0 <= reader.identity.size <= maximum:
            raise ValueError("bounded capture file size differs: " + str(path))
        payload = (
            reader.read_exact(0, reader.identity.size, path.name)
            if reader.identity.size
            else b""
        )
        reader.verify_unchanged()
        # Bind the retained FD to the actual path again before releasing it.
        if payload:
            frozen._read(reader, path, maximum, aot.sha256(payload))
        else:
            if type(reader.identity).from_stat(path.stat()) != reader.identity:
                raise ValueError("empty log path identity changed")
            frozen._path(path)
        return payload
    finally:
        reader.close()


def _artifact(root, name, maximum=128 * 1024**2):
    if (
        type(name) is not str
        or not name
        or Path(name).is_absolute()
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise ValueError("unsafe capture artifact path")
    value = _read_file(root / name, maximum)
    return {"file": name, "bytes": len(value), "sha256": aot.sha256(value)}, value


def _validate_worker(root, replay, sources, compiler_sources):
    import norm_rope_probe as norm
    import sparse_mla_probe as pinned
    from lm_head_probe import probe as head
    from shared_indexer_probe import require_same_bytes

    worker_raw = _read_file(root / "worker.json", 16 * 1024**2)
    worker = frozen._json(worker_raw)
    for key, expected in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-prefix3-extra-p0",
        "worker_execution_completed": True,
        "pair_verified": False,
        "scope": replay.receipt()["scope"],
        "reference": replay.receipt(),
        "source_sha256": sources,
        "head_weight_reference": _HEAD_WEIGHT_REFERENCE,
        "extra_upstream_sources": {**head._NORM_SOURCES, **head._HEAD_SOURCES},
        "complete_uma_budget_proven": False,
        "native_parity": False,
        "public_blas_log_review_required": True,
        "compiler_wrapper_sources": compiler_sources,
    }.items():
        frozen._same(worker.get(key), expected, "worker identity " + key)
    frozen._same(
        validate_profile(replay, worker["worker_reference_profile"]),
        worker["worker_profile_sha256"],
        "worker profile hash",
    )
    actual = {}
    all_files = {
        "worker.json": {
            "file": "worker.json",
            "bytes": len(worker_raw),
            "sha256": aot.sha256(worker_raw),
        }
    }
    for dirname, roles in (("unhooked", _COMMON_ROLES), ("observed", _SPECS)):
        frozen._same(
            sorted(path.name for path in (root / dirname).iterdir()),
            sorted(role + ".bin" for role in roles),
            "raw role directory closure",
        )
        values = {}
        for role in roles:
            name = dirname + "/" + role + ".bin"
            record, raw = _artifact(root, name, _SPECS[role][3])
            frozen._same(len(raw), _SPECS[role][3], "actual raw output extent")
            all_files[name], values[role] = record, raw
        actual[dirname] = values
    checked = validate_capture(actual["observed"], replay)
    frozen._same(worker["checked"], checked, "worker complete byte contract")
    for role in _COMMON_ROLES:
        require_same_bytes(
            actual["unhooked"][role],
            actual["observed"][role],
            "unhooked/hooked " + role,
        )
    observations = worker["observations"]
    if type(observations) is not list or len(observations) != 2:
        raise ValueError("one unhooked and one observed pass required")
    for index, row in enumerate(observations):
        frozen._same(row["hooked"], bool(index), "worker pass order")
        frozen._same(row["norm_dispatch"], _NORMS * 2, "actual layer3 Norm provider")
        frozen._same(row["tail_norm_dispatch"], _NORMS, "actual tail Norm provider")
        frozen._same(
            row["head_calls"],
            {"dispatch_calls": 1, "linear_calls": 1} if index else None,
            "actual head observation",
        )
        frozen._same(
            row["head"],
            {
                "input_readonly": True,
                "projection_sha256": checked["artifacts"]["all_logits"]["sha256"],
            }
            if index
            else {},
            "actual complete head output",
        )
    frozen._same(
        observations[0]["blas_configuration"],
        observations[1]["blas_configuration"],
        "same pass BLAS policy",
    )
    frozen._same(
        observations[0]["cache_pointer"],
        observations[1]["cache_pointer"],
        "same retained reference cache",
    )
    maximum = worker["observed_memory_counter_max_bytes"]
    if type(maximum) is not int or not 0 < maximum <= 96 * 1024**3:
        raise ValueError("invalid bounded memory counter evidence")
    weights = worker["tail_weights"]
    frozen._same(
        weights,
        {
            "model.norm.weight": {
                "sha256": "4ecafb80e014a27ed61983b299f6c6344cb6a67d55c3b12259ddefade6235c6a",
                "bytes": 12288,
                "shape": [6144],
                "dtype": "torch.bfloat16",
            },
            "lm_head.weight": {
                "sha256": _HEAD_WEIGHT_SHA256,
                "bytes": 1903165440,
                "shape": [154880, 6144],
                "dtype": "torch.bfloat16",
            },
        },
        "independent official tail parameter bytes",
    )
    expected_licenses = {name: row[2] for name, row in pinned._LICENSES.items()}
    expected_licenses["triton.LICENSE"] = norm._TRITON_FILES[
        "triton-3.7.1.dist-info/licenses/LICENSE"
    ]
    validate_role_set(worker["licenses"], expected_licenses, "license closure")
    for name, digest in expected_licenses.items():
        record, _ = _artifact(root, name)
        frozen._same(record["sha256"], digest, "pinned license bytes")
        frozen._same(
            worker["licenses"][name], {"role": name, **record}, "license receipt"
        )
        all_files[name] = record
    compiled = []
    compiler_names = set()
    for dirname in ("deepgemm-cache", "triton-cache"):
        for path in (root / dirname).rglob("*"):
            frozen._path(path)
            if not path.is_dir():
                compiler_names.add(str(path.relative_to(root)))
    validate_role_set(
        compiler_names,
        worker["compiler_artifacts"],
        "complete compiler artifact inventory",
    )
    for name in sorted(compiler_names):
        record, _ = _artifact(root, name)
        frozen._same(
            worker["compiler_artifacts"][name],
            {"role": "compiler", **record},
            "compiler artifact bytes",
        )
        all_files[name] = record
        if Path(name).suffix in (".cubin", ".so"):
            compiled.append([Path(name).suffix, record["bytes"], record["sha256"]])
    if not compiled:
        raise ValueError("fresh reference worker did not record any compiler binary")
    wrapper_root = root / "compiler-wrappers"
    wrapper_environment = {
        "CC": str(wrapper_root / "cc"),
        "DG_JIT_NVCC_COMPILER": str(wrapper_root / "nvcc"),
    }
    expected_configuration = {
        kind: {
            "compiler": str(Path(path).resolve(strict=True)),
            "compiler_sha256": digest,
            "cuda_utils_sha256": _COMPILER_SOURCE_PINS[
                "triton/backends/nvidia/driver.c"
            ],
            "directory": str(wrapper_root),
            "compile_sources": str(root.parent / "compile-sources"),
            "environment": wrapper_environment,
        }
        for kind, (path, digest) in _COMPILERS.items()
    }
    frozen._same(
        worker["compiler_wrapper_configuration"],
        expected_configuration,
        "pinned compiler wrapper configuration",
    )
    wrapper_review = verify_compiler_wrappers(
        wrapper_root, expected_configuration, worker["compiler_artifacts"]
    )
    if wrapper_review["version_probe_count"] != 1:
        raise ValueError("one real NVCC version probe is required per fresh worker")
    all_files.update(wrapper_review["files"])
    for name in ("worker.stdout.log", "worker.stderr.log", "cublas.log"):
        all_files[name], value = _artifact(root, name, 64 * 1024**2)
        if name == "cublas.log" and not value:
            raise ValueError("actual public cuBLAS log is absent")
    frozen._same(
        sorted(path.name for path in root.iterdir()),
        sorted(
            [
                "worker.json",
                "unhooked",
                "observed",
                "deepgemm-cache",
                "triton-cache",
                "compiler-wrappers",
                "worker.stdout.log",
                "worker.stderr.log",
                "cublas.log",
                *expected_licenses,
            ]
        ),
        "complete worker root artifact closure",
    )
    return worker, actual["observed"], all_files, sorted(compiled), wrapper_review


def _parent(args):
    sources = _preflight(args)
    _compiler_environment({})
    compiler_sources = _pinned_compiler_sources(args)
    import kw_probe as kw

    staging = Path(tempfile.mkdtemp(prefix=".prefix-extra-", dir=args.output.parent))
    try:
        (staging / "compile-sources").mkdir()
        workers, actual, raw_files, binaries, executions, wrapper_reviews = (
            [],
            [],
            {},
            [],
            [],
            [],
        )
        with replay_p0(args.reference) as replay:
            for name in ("first", "second"):
                directory = staging / name
                directory.mkdir()
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--position",
                    "0",
                    "--output",
                    str(directory),
                    "--compiler-source-root",
                    str(staging / "compile-sources"),
                ]
                for key in _PATH_ARGS:
                    command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
                execution = run_worker(
                    command,
                    directory,
                    timeout=args.timeout_seconds,
                    environment={**os.environ, **kw._vendor_environment(directory)},
                )
                worker, raw, files, compiled, wrapper_review = _validate_worker(
                    directory, replay, sources, compiler_sources
                )
                workers.append(worker)
                actual.append(raw)
                binaries.append(compiled)
                executions.append(execution)
                wrapper_reviews.append(wrapper_review)
                raw_files.update(
                    {
                        name + "/" + key: {**value, "file": name + "/" + key}
                        for key, value in files.items()
                    }
                )
            pair = compare_capture_pair(*actual, replay)
            for key in (
                "worker_reference_profile",
                "upstream_sources",
                "extra_upstream_sources",
                "finalizer",
                "callables",
                "tail_weights",
                "processor_settings",
                "load",
                "mapped_libraries",
                "blas_libraries",
            ):
                frozen._same(
                    workers[0][key],
                    workers[1][key],
                    "fresh worker stable provider/provenance " + key,
                )
            frozen._same(
                binaries[0], binaries[1], "fresh compiler binary byte multiset"
            )
            frozen._same(
                workers[0]["observations"][0]["blas_configuration"],
                workers[1]["observations"][0]["blas_configuration"],
                "fresh worker BLAS policy",
            )
            reference_receipt = replay.receipt()
        expected_source_ids = {
            row["source"]["sha256"]
            for review in wrapper_reviews
            for row in review["invocations"]
            if row["kind"] == "nvcc" and row["source"] is not None
        }
        source_root = staging / "compile-sources"
        frozen._same(
            sorted(path.name for path in source_root.iterdir()),
            sorted(expected_source_ids),
            "shared compiler source-only pool",
        )
        for digest in sorted(expected_source_ids):
            entry = frozen._path(source_root / digest)
            frozen._same(
                sorted(path.name for path in entry.iterdir()),
                ["kernel.cu"],
                "shared compiler source-only entry",
            )
            name = f"compile-sources/{digest}/kernel.cu"
            record, _ = _artifact(staging, name, 8 * 1024**2)
            frozen._same(
                record["sha256"], digest, "shared compiler source content address"
            )
            raw_files[name] = record
        # Reopen/hash every actual file after both children have exited. Only a
        # successful retained-source exit and this final closure permit root-last.
        for name, expected in raw_files.items():
            record, _ = _artifact(staging, name)
            frozen._same(
                [record["bytes"], record["sha256"]],
                [expected["bytes"], expected["sha256"]],
                "unchanged final artifact " + name,
            )
        frozen._same(
            _preflight(args), sources, "unchanged source closure before publish"
        )
        frozen._same(
            _pinned_compiler_sources(args),
            compiler_sources,
            "unchanged compiler sources before publish",
        )
        receipt = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-prefix3-extra-p0-pair",
            "pair_verified": True,
            "scope": reference_receipt["scope"],
            "reference": reference_receipt,
            "source_sha256": sources,
            "worker_reference_profile": workers[0]["worker_reference_profile"],
            "actual_p0_replays": 4,
            "fresh_worker_count": 2,
            "executions": executions,
            "pair": pair,
            "raw_files": raw_files,
            "compiler_binaries": binaries[0],
            "compiler_wrapper_sources": compiler_sources,
            "compiler_wrapper_reviews": wrapper_reviews,
            "compiler_policy": "source-addressed same-path/same-cwd short-seeded NVCC; exact pinned Triton host path map; no binary/cache reuse",
            "head_weight_reference": _HEAD_WEIGHT_REFERENCE,
            "public_blas_log_review_required": True,
            "native_parity": False,
            "original_65_reference_rerun": False,
        }
        receipt_sha = aot.sha256(aot.canonical_json(receipt) + b"\n")
        _write_json(staging / "receipt.json", receipt)
        aot.publish_staging_directory(staging, args.output)
        print(
            json.dumps(
                {
                    "pair_verified": True,
                    "receipt_sha256": receipt_sha,
                }
            ),
            flush=True,
        )
    except BaseException as error:
        if staging.is_dir():
            _write_json(
                staging / "failure.json",
                {
                    "pair_verified": False,
                    "error": str(error),
                    "retained_staging": str(staging),
                },
            )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", type=int, choices=(0,), default=0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--compiler-source-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout-seconds", type=float, default=900)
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
    for key in (*_PATH_ARGS, "output"):
        setattr(args, key, frozen._path(getattr(args, key)))
    if not args.worker and args.output.exists():
        raise ValueError("fresh nonexistent output is required")
    if not math.isfinite(args.timeout_seconds) or not 0 < args.timeout_seconds <= 3600:
        raise ValueError("timeout must be finite, positive and at most 3600 seconds")
    if args.worker:
        if not args.output.is_dir():
            raise ValueError("worker requires its parent's fresh output directory")
        if args.compiler_source_root is None:
            raise ValueError(
                "worker requires its parent's shared compile source directory"
            )
        args.compiler_source_root = frozen._path(args.compiler_source_root)
        _worker(args)
    else:
        if args.compiler_source_root is not None:
            raise ValueError("parent creates a new source-only compiler directory")
        _parent(args)


if __name__ == "__main__":
    main()
