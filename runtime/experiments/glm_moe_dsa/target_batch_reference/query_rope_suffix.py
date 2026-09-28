"""Capture the original layer-0 M=2 Query/RoPE call during suffix recovery.

The observer keeps the upstream Triton call and backend ``torch.cat`` intact.
Synchronized tensor copies and compiler artifacts are offline diagnostics, not
an online Runtime path or a complete-layer numerical acceptance.
"""

from __future__ import annotations

import difflib
import inspect
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from target_batch_reference import norm_rope_suffix as norm

import query_rope_probe as query


_ROPE_ROWS = 1_048_576
_ROPE_SHAPE = [_ROPE_ROWS, 64]
_MAX_ARTIFACT = 64 * 1024**2
_ROPE_BYTES = _ROPE_ROWS * 64 * 2
_MAX_TENSOR_STORAGE = _ROPE_BYTES
_ROPE_ROLES = {"query_q_rope_table", "query_index_rope_table"}
_DTYPES = {
    "torch.int64": ("I64", 8),
    "torch.bfloat16": ("BF16", 2),
    "torch.float32": ("F32", 4),
    "torch.float8_e4m3fn": ("U8", 1),
}
_TENSOR_ARGUMENTS = {
    "query_positions": ("pos_ptr", "torch.int64", [2]),
    "query_q_pe": ("q_pe_ptr", "torch.bfloat16", [2, 64, 64]),
    "query_q_rope_table": ("q_pe_cos_sin_ptr", "torch.bfloat16", _ROPE_SHAPE),
    "query_index_q": ("index_q_ptr", "torch.bfloat16", [2, 32, 128]),
    "query_index_rope_table": ("index_q_cos_sin_ptr", "torch.bfloat16", _ROPE_SHAPE),
    "query_q_latent": ("ql_nope_ptr", "torch.bfloat16", [2, 64, 512]),
    "query_q_scale": ("q_scale_ptr", "torch.float32", None),
    "query_index_weights": ("index_weights_ptr", "torch.bfloat16", [2, 32]),
}
_KERNEL_OUTPUTS = {
    "query_index_q_fp8": ("index_q_fp8_ptr", "torch.float8_e4m3fn", [2, 32, 128]),
    "query_adjusted_weights": ("index_weights_out_ptr", "torch.float32", [2, 32]),
}
_VLLM_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


class QueryRopeSuffixError(norm.NormRopeSuffixError):
    """The original M=2 Query/RoPE boundary differed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise QueryRopeSuffixError(message)


def _file(path: Path) -> bytes:
    try:
        raw = norm.read_regular(path, _MAX_ARTIFACT)
    except (OSError, RuntimeError, ValueError) as error:
        raise QueryRopeSuffixError("query provenance file cannot be admitted") from error
    _require(bool(raw), "query provenance file extent differs")
    return raw


def _metadata(value, dtype: str, shape: list[int] | None, label: str) -> dict[str, object]:
    actual_dtype = str(value.dtype)
    actual_shape = list(value.shape)
    strides = list(value.stride())
    offset = value.storage_offset()
    storage = value.untyped_storage()
    storage_bytes = storage.nbytes()
    _require(actual_dtype == dtype and actual_dtype in _DTYPES, label + " dtype differs")
    _require(str(value.device) == "cuda:0", label + " device differs")
    if shape is None:
        _require(actual_shape in ([], [1]), label + " scalar shape differs")
    else:
        _require(
            actual_shape == shape,
            f"{label} shape differs: expected {shape}, actual {actual_shape}",
        )
    _require(
        len(strides) == len(actual_shape)
        and all(type(size) is int and size > 0 for size in actual_shape)
        and all(type(stride) is int and stride >= 0 for stride in strides),
        label + " strides differ",
    )
    covered = 1
    for stride, size in sorted(
        (stride, size) for stride, size in zip(strides, actual_shape) if size > 1
    ):
        _require(stride >= covered, label + " view overlaps itself")
        covered += (size - 1) * stride
    width = _DTYPES[dtype][1]
    extent = offset + 1 + sum(
        (size - 1) * stride for size, stride in zip(actual_shape, strides)
    )
    _require(
        type(offset) is int and offset >= 0
        and type(storage_bytes) is int and 0 < storage_bytes <= _MAX_TENSOR_STORAGE
        and value.element_size() == width and extent * width <= storage_bytes,
        label + " storage extent differs",
    )
    storage_pointer, device_pointer = storage.data_ptr(), value.data_ptr()
    _require(
        type(storage_pointer) is int and storage_pointer > 0
        and device_pointer == storage_pointer + offset * width,
        label + " pointer identity differs",
    )
    return {
        "dtype": actual_dtype,
        "device": "cuda:0",
        "shape": actual_shape,
        "element_strides": strides,
        "storage_offset": offset,
        "storage_bytes": storage_bytes,
        "element_bytes": width,
        "storage_pointer": storage_pointer,
        "device_pointer": device_pointer,
        "object_id": id(value),
    }


def _public(metadata: dict[str, object]) -> dict[str, object]:
    return {
        key: metadata[key]
        for key in (
            "dtype", "device", "shape", "element_strides", "storage_offset",
            "storage_bytes", "element_bytes",
        )
    }


def _contiguous(shape: list[int]) -> list[int]:
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return result


def _rope_parts(role: str, form: str, raw: bytes, metadata: dict[str, object]):
    _require(
        len(raw) == _ROPE_BYTES and _ROPE_BYTES == 2 * _MAX_ARTIFACT,
        role + " complete RoPE bytes differ",
    )
    digest = norm.sha(raw)
    result = {}
    for index in range(2):
        start = index * _MAX_ARTIFACT
        part = raw[start : start + _MAX_ARTIFACT]
        logical = form == "logical"
        name = f"{role}_{form}_part{index}"
        result[name] = {
            "raw": part,
            "dtype": "BF16" if logical else "U8",
            "shape": [_ROPE_ROWS // 2, 64] if logical else [len(part)],
            "element_strides": [64, 1] if logical else [1],
            "actual_view": {
                "kind": "tensor-" + form + "-byte-image-part",
                "part_index": index,
                "byte_offset": start,
                "bytes": len(part),
                "total_bytes": len(raw),
                "complete_sha256": digest,
                "source_view": _public(metadata),
            },
        }
    return result


def _capture_tensor(torch, role: str, value, metadata: dict[str, object], *, storage: bool):
    logical = value.detach().contiguous()
    _require(bool(torch.isfinite(logical.float()).all().item()), role + " is nonfinite")
    logical_raw = norm.batch._raw(logical)
    logical_shape = list(metadata["shape"])
    encoded_dtype = _DTYPES[str(metadata["dtype"])][0]
    if role in _ROPE_ROLES:
        result = _rope_parts(role, "logical", logical_raw, metadata)
    elif encoded_dtype == "U8":
        logical_record = {
            "raw": logical_raw,
            "dtype": "U8",
            "shape": [len(logical_raw)],
            "element_strides": [1],
            "actual_view": {
                "kind": "tensor-logical-byte-image",
                "encoded_dtype": "FP8_E4M3",
                "source_view": _public(metadata),
            },
        }
        result = {role + "_logical": logical_record}
    else:
        published_shape = logical_shape or [1]
        logical_record = {
            "raw": logical_raw,
            "dtype": encoded_dtype,
            "shape": published_shape,
            "element_strides": _contiguous(published_shape),
            "actual_view": _public(metadata),
        }
        result = {role + "_logical": logical_record}
    if storage:
        backing = value.untyped_storage()
        raw_view = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
            backing, 0, (backing.nbytes(),), (1,)
        )
        storage_raw = norm.batch._raw(raw_view)
        if role in _ROPE_ROLES:
            result.update(_rope_parts(role, "storage", storage_raw, metadata))
        else:
            result[role + "_storage"] = {
                "raw": storage_raw,
                "dtype": "U8",
                "shape": [len(storage_raw)],
                "element_strides": [1],
                "actual_view": {
                    "kind": "tensor-full-storage-byte-image",
                    "element_strides": [1],
                    "storage_offset": 0,
                    "storage_bytes": len(storage_raw),
                    "source_view": _public(metadata),
                },
            }
    return result


def _capture_artifact(role: str, raw: bytes, filename: str, source: str):
    _require(bool(raw) and len(raw) <= _MAX_ARTIFACT, "query artifact extent differs: " + role)
    return {
        role: {
            "raw": raw,
            "dtype": "U8",
            "shape": [len(raw)],
            "element_strides": [1],
            "actual_view": {
                "kind": "offline-provenance",
                "original_filename": filename,
                "source": source,
            },
        }
    }


def _source_context(args) -> tuple[dict[str, object], dict[str, tuple[bytes, str, str]], Path]:
    import triton
    import vllm
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version

    site = Path(vllm.__file__).resolve(strict=True).parent.parent
    upstream = args.vllm_source.resolve(strict=True)
    rows = {}
    for scope, root, expected in (
        ("upstream", upstream, query._SOURCES),
        ("installed", site, query._INSTALLED_SOURCES),
        ("triton", site, query.rope_probe._TRITON_FILES),
    ):
        rows[scope] = []
        for relative, digest in sorted(expected.items()):
            path = root / relative
            _require(query.aot.file_sha256(path) == digest, "query source differs: " + relative)
            rows[scope].append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
    _require(triton.__version__ == "3.7.1", "query Triton version differs")
    ptxas = get_ptxas(121).path
    assembler = query.rope_probe.assembler_evidence(
        path=ptxas,
        resolved_path=str(Path(ptxas).resolve(strict=True)),
        sha256=query.aot.file_sha256(Path(ptxas)),
        version_output=get_ptxas_version(121),
    )
    upstream_backend = _file(upstream / query._BACKEND_SOURCE)
    installed_backend = _file(site / query._BACKEND_SOURCE)
    backend_diff = "".join(
        difflib.unified_diff(
            upstream_backend.decode().splitlines(keepends=True),
            installed_backend.decode().splitlines(keepends=True),
            fromfile="upstream/" + query._BACKEND_SOURCE,
            tofile="installed/" + query._BACKEND_SOURCE,
        )
    ).encode()
    kernel_source = _file(site / "vllm/models/deepseek_v32/common/kernels.py")
    vllm_license = _file(upstream / "LICENSE")
    triton_license_path = site / "triton-3.7.1.dist-info/licenses/LICENSE"
    triton_license = _file(triton_license_path)
    _require(norm.sha(vllm_license) == _VLLM_LICENSE_SHA256, "vLLM license differs")
    _require(
        norm.sha(triton_license) == query.rope_probe._TRITON_FILES[
            "triton-3.7.1.dist-info/licenses/LICENSE"
        ],
        "Triton license differs",
    )
    artifacts = {
        "query_artifact_kernel_source": (kernel_source, "upstream-kernels.py", "installed pinned vLLM"),
        "query_artifact_backend_diff": (backend_diff, "sm120-backend-source.diff", "pinned upstream-to-installed reconciliation"),
        "query_artifact_vllm_license": (vllm_license, "vllm.LICENSE", "pinned vLLM checkout"),
        "query_artifact_triton_license": (triton_license, "triton.LICENSE", "pinned Triton installation"),
    }
    helper_modules = {
        "query_rope_probe.py": query,
        "latent_bmm_probe.py": query.layer_probe,
        "kw_probe.py": query.layer_probe.kw,
        "qkv_a_probe.py": query.layer_probe.kw.common,
    }
    helper_root = Path(query.__file__).resolve(strict=True).parent
    helpers = {}
    for name, module in helper_modules.items():
        path = Path(module.__file__).resolve(strict=True)
        _require(path == helper_root / name, "query helper path differs: " + name)
        helpers[name] = query.aot.file_sha256(path)
    return {
        "vllm_revision": norm.pinned.VLLM_REVISION,
        "files": rows,
        "backend_reconciliation": {
            "path": query._BACKEND_SOURCE,
            "upstream_sha256": norm.sha(upstream_backend),
            "installed_sha256": norm.sha(installed_backend),
            "status": "allowed-mismatch; full attention qualification remains pending",
        },
        "assembler": assembler,
        "helpers": helpers,
        "observer": {
            "path": "target_batch_reference/query_rope_suffix.py",
            "sha256": query.aot.file_sha256(Path(__file__).resolve()),
        },
    }, artifacts, site


def _original_native_kernel(triton, kernels, attention):
    native = kernels._fused_q_kernel
    forward = inspect.unwrap(type(attention).forward)
    _require(
        type(native) is triton.runtime.jit.JITFunction
        and getattr(native.run, "__func__", None) is type(native).run,
        "query kernel is not the original Triton provider",
    )
    _require(
        forward.__globals__.get("fused_q") is kernels.fused_q,
        "attention does not call the original fused_q wrapper",
    )
    return native


def _native_kernel(attention):
    import triton
    from vllm.models.deepseek_v32.common import kernels

    return _original_native_kernel(triton, kernels, attention)


def _same_view(left, right, label: str) -> None:
    left, right = dict(left), dict(right)
    left.pop("object_id", None)
    right.pop("object_id", None)
    _require(left == right, label + " view differs")


def _observer(args):
    @contextmanager
    def observe(torch, layer):
        attention = layer.self_attn
        provider = type(attention.impl)
        _require(
            provider.__module__ == query._BACKEND_MODULE
            and provider.__name__ == "FlashInferMLASparseSM120Impl"
            and attention._fp8_query is False
            and attention.impl.supports_quant_query_input is False,
            "query provider or BF16 branch differs",
        )
        geometry = {name: getattr(attention.impl, name, None) for name in query._BACKEND_GEOMETRY}
        _require(geometry == query._BACKEND_GEOMETRY, "query backend geometry differs")
        native = _native_kernel(attention)
        original_run, original_cat = native.run, torch.cat
        builtin = getattr(getattr(torch, "_C", None), "_VariableFunctions", None)
        _require(builtin is not None and original_cat is builtin.cat, "torch.cat is not ATen cat")
        forward = inspect.unwrap(provider.forward_mqa)
        source_before, source_artifacts, site = _source_context(args)
        captures: dict[str, dict[str, object]] = {}
        observed: dict[str, object] = {"kernel_calls": 0, "concat_calls": 0}
        extra = {"captures": {}, "evidence": {}}

        def remember(role, value, dtype, shape, *, storage):
            metadata = _metadata(value, dtype, shape, role)
            if role in _ROPE_ROLES:
                _require(
                    value is attention.rotary_emb.cos_sin_cache,
                    role + " owner differs",
                )
                actual = {
                    "element_strides": metadata["element_strides"],
                    "storage_offset": metadata["storage_offset"],
                    "storage_bytes": metadata["storage_bytes"],
                }
                expected = {
                    "element_strides": [64, 1],
                    "storage_offset": 0,
                    "storage_bytes": _ROPE_BYTES,
                }
                _require(
                    actual == expected,
                    f"{role} full table view differs: expected {expected}, actual {actual}",
                )
            additions = _capture_tensor(torch, role, value, metadata, storage=storage)
            _require(not set(additions) & set(captures), "duplicate query capture role")
            captures.update(additions)
            return metadata

        def run(*call_args, **kwargs):
            _require(observed["kernel_calls"] == 0, "duplicate query kernel call")
            observed["kernel_calls"] = 1
            arguments = dict(
                inspect.signature(native.fn).bind(
                    *call_args,
                    **{key: value for key, value in kwargs.items() if key in query.ARGUMENT_NAMES},
                ).arguments
            )
            _require(list(arguments) == query.ARGUMENT_NAMES, "query argument order differs")
            for name, expected in query._CONSTANTS.items():
                _require(arguments[name] == expected, "query constant differs: " + name)
            launch = {name: kwargs.get(name) for name in ("grid", "launch_pdl", "num_warps")}
            _require(
                list(launch["grid"] or ()) == [3, 2, 32]
                and launch["launch_pdl"] is False and launch["num_warps"] == 1,
                "query actual M=2 launch differs",
            )
            metadata = {}
            torch.cuda.synchronize()
            for role, (name, dtype, shape) in _TENSOR_ARGUMENTS.items():
                metadata[name] = remember(role, arguments[name], dtype, shape, storage=True)
            for pointer, stride_names in {
                "q_pe_ptr": ("q_pe_stride0", "q_pe_stride1"),
                "q_pe_cos_sin_ptr": ("q_pe_cos_sin_stride",),
                "index_q_ptr": ("index_q_stride0", "index_q_stride1"),
                "index_q_cos_sin_ptr": ("index_q_cos_sin_stride",),
                "ql_nope_ptr": ("ql_nope_stride0", "ql_nope_stride1"),
                "index_weights_ptr": ("index_weights_stride",),
            }.items():
                _require(
                    [arguments[name] for name in stride_names]
                    == metadata[pointer]["element_strides"][:len(stride_names)],
                    pointer + " scalar strides differ",
                )
            compiled = original_run(*call_args, **kwargs)
            torch.cuda.synchronize()
            for role, (name, dtype, shape) in _KERNEL_OUTPUTS.items():
                metadata[name] = remember(role, arguments[name], dtype, shape, storage=False)
            q_pe_out = _metadata(
                arguments["q_pe_out_ptr"], "torch.bfloat16", [2, 64, 64], "query q_pe output"
            )
            mqa_q_fp8 = _metadata(
                arguments["mqa_q_fp8_ptr"], "torch.bfloat16", [2, 64, 64],
                "query unused packed output",
            )
            _require(
                arguments["mqa_q_fp8_ptr"] is arguments["q_pe_out_ptr"],
                "query unused BF16 pack alias differs",
            )
            _same_view(mqa_q_fp8, q_pe_out, "query unused BF16 pack alias")
            for pointer, stride_names in {
                "index_q_fp8_ptr": ("index_q_fp8_stride0", "index_q_fp8_stride1"),
                "mqa_q_fp8_ptr": ("mqa_q_fp8_stride0", "mqa_q_fp8_stride1"),
                "q_pe_out_ptr": ("q_pe_out_stride0", "q_pe_out_stride1"),
                "index_weights_out_ptr": ("index_weights_out_stride",),
            }.items():
                view = ({"q_pe_out_ptr": q_pe_out, "mqa_q_fp8_ptr": mqa_q_fp8}.get(pointer)
                        or metadata[pointer])
                _require(
                    [arguments[name] for name in stride_names]
                    == view["element_strides"][:len(stride_names)],
                    pointer + " scalar strides differ",
                )
            observed.update(arguments=arguments, launch=launch, compiled=compiled,
                            q_pe_out=q_pe_out)
            return compiled

        def cat(*cat_args, **kwargs):
            caller = sys._getframe(1)
            try:
                matched = caller.f_code is forward.__code__ and caller.f_locals.get("self") is attention.impl
                call_site = {"file": caller.f_code.co_filename, "function": caller.f_code.co_name,
                             "line": caller.f_lineno}
            finally:
                del caller
            if not matched:
                return original_cat(*cat_args, **kwargs)
            _require(observed["concat_calls"] == 0 and "arguments" in observed,
                     "duplicate or out-of-order query concat")
            _require(len(cat_args) == 1 and type(cat_args[0]) is tuple
                     and len(cat_args[0]) == 2 and kwargs == {"dim": -1},
                     "query concat call differs")
            arguments = observed["arguments"]
            left = _metadata(cat_args[0][0], "torch.bfloat16", [2, 64, 512], "query concat latent")
            right = _metadata(cat_args[0][1], "torch.bfloat16", [2, 64, 64], "query concat rope")
            _same_view(left, _metadata(arguments["ql_nope_ptr"], "torch.bfloat16",
                                       [2, 64, 512], "query latent argument"), "query latent alias")
            _same_view(right, observed["q_pe_out"], "query rope alias")
            result = original_cat(*cat_args, **kwargs)
            torch.cuda.synchronize()
            remember("query_mla_query", result, "torch.bfloat16", [2, 64, 576], storage=False)
            observed["concat_calls"] = 1
            observed["concat_call_site"] = call_site
            return result

        with patch.object(native, "run", run), patch.object(torch, "cat", cat):
            yield extra
            _require(observed["kernel_calls"] == 1 and observed["concat_calls"] == 1,
                     "expected one query kernel and one concat")
            compiler = query.compiled_kernel_evidence(
                observed["compiled"], observed["arguments"], observed["launch"]
            )
            _require(
                dict(compiler["metadata"]["extern_libs"])
                == {"libdevice": str(site / "triton/backends/nvidia/lib/libdevice.10.bc")},
                "query compiled libdevice differs",
            )
            compiled_artifacts = {
                "query_artifact_kernel_cubin": (
                    observed["compiled"].asm["cubin"], "kernel.cubin", "actual Triton compiled kernel"
                ),
                "query_artifact_kernel_ptx": (
                    observed["compiled"].asm["ptx"].encode(), "kernel.ptx", "actual Triton PTX diagnostic"
                ),
            }
            for role, (raw, filename, source) in {**source_artifacts, **compiled_artifacts}.items():
                additions = _capture_artifact(role, raw, filename, source)
                _require(not set(additions) & set(captures), "duplicate query artifact role")
                captures.update(additions)
            source_after, artifacts_after, _ = _source_context(args)
            _require(source_after == source_before, "query sources changed during observation")
            _require(
                {role: norm.sha(row[0]) for role, row in artifacts_after.items()}
                == {role: norm.sha(row[0]) for role, row in source_artifacts.items()},
                "query provenance artifacts changed",
            )
            extra["captures"] = captures
            extra["evidence"] = {
                "schema_version": 1,
                "kind": "glm53-753b-layer0-m2-original-query-rope-observation",
                "offline_only": True,
                "original_triton_and_cat_preserved": True,
                "kernel_calls": 1,
                "concat_calls": 1,
                "backend_geometry": geometry,
                "concat_call_site": observed["concat_call_site"],
                "compiler": compiler,
                "workspace": {
                    "implicit_scratch_bytes": compiler["implicit_scratch_bytes"],
                    "runtime_workspace_claimed": False,
                },
                "sources": source_before,
                "artifacts": {
                    role: {"original_filename": row[1], "source": row[2],
                           "bytes": len(row[0]), "sha256": norm.sha(row[0])}
                    for role, row in {**source_artifacts, **compiled_artifacts}.items()
                },
                "outputs": ["query_mla_query", "query_index_q_fp8",
                            "query_adjusted_weights"],
                "output_materialization": {
                    "direct_logical": ["query_mla_query", "query_index_q_fp8",
                                       "query_adjusted_weights"],
                    "q_pe_out": (
                        "not published separately; it is the final 64 elements of "
                        "query_mla_query's last dimension"
                    ),
                    "full_output_storage_read": False,
                },
                "profile_binding": {
                    "enforced_by_outer_norm_rope_suffix": True,
                    "reference_image": norm.pinned.REFERENCE_IMAGE,
                    "reference_image_id": norm.pinned.REFERENCE_IMAGE_ID,
                },
                "diagnostic_perturbation": (
                    "synchronize and copy initialized logical values and complete input storage; "
                    "output padding is never read"
                ),
            }

    return observe


def run(args) -> dict[str, object]:
    return norm.run(args, extra_observer=_observer(args))


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm_source", "image_binding", "reference_a", "reference_b", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    try:
        receipt = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    print(
        "status=" + str(receipt["status"])
        + " query_calls=" + str(receipt["extra_observation"]["kernel_calls"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
