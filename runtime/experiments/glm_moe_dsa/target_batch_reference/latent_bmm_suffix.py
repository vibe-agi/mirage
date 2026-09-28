"""Capture the two original layer-0 M=2 latent BMMs during suffix recovery.

This offline observer neither replaces ``torch.bmm`` math nor interprets the
vendor log.  It adds immutable logical and full-storage operands to the
existing Norm/RoPE suffix receipt so one execution binds both seams.
"""

from __future__ import annotations

import hashlib
import os
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

from target_batch_reference import norm_rope_suffix as norm


_ATTENTION_SOURCE = {
    "path": "vllm/models/deepseek_v32/attention.py",
    "sha256": "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
}
_LIBRARIES = {
    "libcublas.so.13": "4e346a7b60a01552bd9bf4bbc6c862e11eb851559c3da3572293345de6aaed75",
    "libcublasLt.so.13": "930418840b747413584867cb7167dd5911dcf4184135589e0334527e9abbac9f",
    "libtorch_cuda.so": "3db19ad428ce41d67d5267cae04872e101a4cf72449eee27cfc4c424f6eb50b7",
}
_LOGGER_ENVIRONMENT = {
    "CUBLAS_LOGINFO_DBG": "1",
    "CUBLAS_LOGDEST_DBG": "stderr",
}
_MAX_CAPTURE_STORAGE = 64 * 1024**2
_CASES = (
    {
        "name": "q",
        "function": "forward",
        "weight": "W_UK_T",
        "input_shape": [64, 2, 192],
        "input_strides": [256, 16384, 1],
        "input_offset": 0,
        "input_storage": 65536,
        "weight_shape": [64, 192, 512],
        "weight_strides": [448, 1, 28672],
        "weight_offset": 0,
        "weight_storage": 29360128,
        "output_shape": [64, 2, 512],
        "out_required": False,
    },
    {
        "name": "value",
        "function": "_sparse_indexer_and_attn",
        "weight": "W_UV",
        "input_shape": [64, 2, 512],
        "input_strides": None,
        "input_offset": None,
        "input_storage": None,
        "weight_shape": [64, 512, 256],
        "weight_strides": [448, 28672, 1],
        "weight_offset": 192,
        "weight_storage": 29360128,
        "output_shape": [64, 2, 256],
        "out_required": True,
    },
)


class LatentBmmSuffixError(norm.NormRopeSuffixError):
    """The observed original M=2 BMM boundary differed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LatentBmmSuffixError(message)


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _contiguous_strides(shape: list[int]) -> list[int]:
    strides = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        strides[index] = strides[index + 1] * shape[index + 1]
    return strides


def _tensor_metadata(
    value,
    shape: list[int],
    label: str,
    *,
    strides: list[int] | None = None,
    offset: int | None = None,
    storage_bytes: int | None = None,
) -> dict[str, object]:
    actual_shape = list(value.shape)
    actual_strides = list(value.stride())
    actual_offset = value.storage_offset()
    storage = value.untyped_storage()
    actual_storage = storage.nbytes()
    element_bytes = value.element_size()
    _require(str(value.dtype) == "torch.bfloat16", label + " dtype differs")
    _require(str(value.device) == "cuda:0", label + " device differs")
    _require(actual_shape == shape, label + " shape differs")
    _require(
        len(actual_shape) == len(actual_strides)
        and all(type(size) is int and size > 0 for size in actual_shape)
        and all(type(stride) is int and stride > 0 for stride in actual_strides),
        label + " strides are invalid",
    )
    _require(
        type(actual_offset) is int
        and actual_offset >= 0
        and type(actual_storage) is int
        and 0 < actual_storage <= _MAX_CAPTURE_STORAGE
        and element_bytes == 2,
        label + " storage metadata differs",
    )
    # Sorting dimensions by stride proves this accepted view has no internal
    # overlap while still allowing the first real output capture to freeze an
    # upstream layout rather than a Mirage Plan layout.
    covered = 1
    for stride, size in sorted(zip(actual_strides, actual_shape)):
        _require(stride >= covered, label + " view overlaps itself")
        covered += (size - 1) * stride
    end = (actual_offset + 1 + sum(
        (size - 1) * stride
        for size, stride in zip(actual_shape, actual_strides)
    )) * element_bytes
    _require(end <= actual_storage, label + " view exceeds storage")
    storage_pointer = storage.data_ptr()
    device_pointer = value.data_ptr()
    _require(
        type(storage_pointer) is int
        and storage_pointer > 0
        and type(device_pointer) is int
        and device_pointer == storage_pointer + actual_offset * element_bytes,
        label + " storage pointer identity differs",
    )
    if strides is not None:
        _require(actual_strides == strides, label + " strides differ")
    if offset is not None:
        _require(actual_offset == offset, label + " storage offset differs")
    if storage_bytes is not None:
        _require(actual_storage == storage_bytes, label + " storage capacity differs")
    return {
        "dtype": "BF16",
        "shape": actual_shape,
        "element_strides": actual_strides,
        "storage_offset": actual_offset,
        "storage_bytes": actual_storage,
        "element_bytes": element_bytes,
        "storage_pointer": storage_pointer,
        "device_pointer": device_pointer,
        "object_id": id(value),
    }


def _public_view(metadata: dict[str, object]) -> dict[str, object]:
    return {
        key: metadata[key]
        for key in (
            "dtype",
            "shape",
            "element_strides",
            "storage_offset",
            "storage_bytes",
            "element_bytes",
        )
    }


def _pointers(metadata: dict[str, object]) -> dict[str, int]:
    return {
        key: int(metadata[key])
        for key in ("device_pointer", "storage_pointer", "object_id")
    }


def _capture_pair(torch, role: str, value, metadata) -> dict[str, dict[str, object]]:
    logical = value.detach().contiguous()
    _require(
        bool(torch.isfinite(logical.float()).all().item()),
        role + " contains a non-finite value",
    )
    storage = value.untyped_storage()
    storage_view = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )
    logical_raw = norm.batch._raw(logical)
    storage_raw = norm.batch._raw(storage_view)
    shape = list(metadata["shape"])
    storage_size = int(metadata["storage_bytes"])
    return {
        role + "_logical": {
            "raw": logical_raw,
            "dtype": "BF16",
            "shape": shape,
            "element_strides": _contiguous_strides(shape),
            "actual_view": _public_view(metadata),
        },
        role + "_storage": {
            "raw": storage_raw,
            "dtype": "U8",
            "shape": [storage_size],
            "element_strides": [1],
            "actual_view": {
                "element_strides": [1],
                "storage_offset": 0,
                "storage_bytes": storage_size,
                "source_view": _public_view(metadata),
            },
        },
    }


def _blas_facts(torch) -> dict[str, object]:
    return {
        "preferred_library": str(torch.backends.cuda.preferred_blas_library()),
        "configured_cublas_workspace_bytes": torch.backends.cuda.cublas_workspace_size(),
        "configured_cublaslt_workspace_bytes": torch.backends.cuda.cublaslt_workspace_size(),
        "configured_workspace_is_not_algorithm_scratch": True,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_bf16_reduced_precision_reduction": bool(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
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


def _call_site(expected_function: str) -> dict[str, object]:
    caller = sys._getframe(2)
    try:
        path = Path(caller.f_code.co_filename).resolve(strict=True)
        function = caller.f_code.co_name
        line = caller.f_lineno
    finally:
        del caller
    _require(
        path.as_posix().endswith("/" + _ATTENTION_SOURCE["path"]),
        "BMM call-site file differs",
    )
    _require(function == expected_function, "BMM call-site function differs")
    _require(_file_sha(path) == _ATTENTION_SOURCE["sha256"], "BMM source hash differs")
    return {
        "source": _ATTENTION_SOURCE["path"],
        "source_sha256": _ATTENTION_SOURCE["sha256"],
        "function": function,
        "line": line,
    }


def _mapped_libraries() -> dict[str, object]:
    paths = {name: set() for name in _LIBRARIES}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        raw = fields[5]
        name = Path(raw.removesuffix(" (deleted)")).name
        if name in paths:
            _require(
                raw.startswith("/") and not raw.endswith(" (deleted)"),
                "BLAS mapping is not live",
            )
            paths[name].add(raw)
    _require(
        all(len(values) == 1 for values in paths.values()),
        "BLAS mappings are missing or ambiguous",
    )
    result = {}
    for name, values in paths.items():
        raw = next(iter(values))
        path = Path(raw).resolve(strict=True)
        digest = _file_sha(path)
        _require(digest == _LIBRARIES[name], name + " hash differs")
        result[name] = {
            "mapped_path": raw,
            "resolved_path": str(path),
            "bytes": path.stat().st_size,
            "sha256": digest,
        }
    return result


def _emit_marker(marker: str) -> None:
    sys.stderr.flush()
    sys.stderr.write(marker + "\n")
    sys.stderr.flush()


@contextmanager
def observe_latent_bmms(torch, layer):
    """Observe exactly the two original M=2 BMM calls and then restore Torch."""

    for name, expected in _LOGGER_ENVIRONMENT.items():
        _require(os.environ.get(name) == expected, "vendor logger " + name + " differs")
    original = torch.bmm
    builtin = getattr(getattr(torch, "_C", None), "_VariableFunctions", None)
    _require(builtin is not None and original is builtin.bmm, "torch.bmm is not ATen bmm")
    attention = layer.self_attn
    captures: dict[str, dict[str, object]] = {}
    calls: list[dict[str, object]] = []
    extra: dict[str, object] = {"captures": {}, "evidence": {}}

    def remember(role: str, value, metadata) -> None:
        additions = _capture_pair(torch, role, value, metadata)
        _require(not (set(additions) & set(captures)), "duplicate BMM capture role")
        captures.update(additions)

    def observed(*args, **kwargs):
        _require(len(calls) < len(_CASES), "unexpected extra latent BMM call")
        case = _CASES[len(calls)]
        _require(len(args) == 2, case["name"] + " BMM positional arguments differ")
        expected_keys = {"out"} if case["out_required"] else set()
        _require(set(kwargs) == expected_keys, case["name"] + " BMM out contract differs")
        weight = getattr(attention, case["weight"])
        _require(args[1] is weight, case["name"] + " BMM weight identity differs")
        call_site = _call_site(case["function"])
        input_metadata = _tensor_metadata(
            args[0],
            case["input_shape"],
            case["name"] + " BMM input",
            strides=case["input_strides"],
            offset=case["input_offset"],
            storage_bytes=case["input_storage"],
        )
        weight_metadata = _tensor_metadata(
            args[1],
            case["weight_shape"],
            case["name"] + " BMM weight",
            strides=case["weight_strides"],
            offset=case["weight_offset"],
            storage_bytes=case["weight_storage"],
        )
        out = kwargs.get("out")
        out_before = (
            None
            if out is None
            else _tensor_metadata(out, case["output_shape"], "value BMM out")
        )
        remember("bmm_" + case["name"] + "_input", args[0], input_metadata)
        remember("bmm_" + case["name"] + "_weight", args[1], weight_metadata)
        before = _blas_facts(torch)
        torch.cuda.synchronize()
        begin = "MIRAGE_LATENT_BMM_M2_" + case["name"].upper() + "_BEGIN"
        end = "MIRAGE_LATENT_BMM_M2_" + case["name"].upper() + "_END"
        _emit_marker(begin)
        try:
            result = original(*args, **kwargs)
            torch.cuda.synchronize()
        finally:
            _emit_marker(end)
        after = _blas_facts(torch)
        _require(after == before, case["name"] + " BMM BLAS configuration drifted")
        output_metadata = _tensor_metadata(
            result, case["output_shape"], case["name"] + " BMM output"
        )
        if out is not None:
            _require(
                result is out and output_metadata == out_before,
                "value BMM out object/view identity differs",
            )
        remember("bmm_" + case["name"] + "_output", result, output_metadata)
        calls.append(
            {
                "operation": case["name"] + "_latent_bmm",
                "input": _public_view(input_metadata),
                "weight": _public_view(weight_metadata),
                "output": _public_view(output_metadata),
                "out_before": None if out_before is None else _public_view(out_before),
                "returned_is_out": None if out is None else True,
                "argument_pointers": {
                    "input": _pointers(input_metadata),
                    "weight": _pointers(weight_metadata),
                    "output": _pointers(output_metadata),
                },
                "cublas_operand_mapping": {
                    "A": "weight",
                    "B": "input",
                    "C": "output",
                },
                "call_site": call_site,
                "blas_configuration": before,
                "vendor_log_markers": {"begin": begin, "end": end},
                "public_blas_api": None,
                "algorithm": None,
                "algorithm_workspace_bytes": None,
            }
        )
        return result

    torch.bmm = observed
    try:
        yield extra
        _require(len(calls) == 2, "expected exactly two ordered latent BMM calls")
        extra["captures"] = captures
        extra["evidence"] = {
            "schema_version": 1,
            "kind": "glm53-753b-layer0-m2-original-latent-bmm-observation",
            "offline_only": True,
            "original_torch_bmm_preserved": True,
            "calls": calls,
            "call_count": len(calls),
            "warmup_calls": 0,
            "vendor_logger": {
                "environment": dict(_LOGGER_ENVIRONMENT),
                "markers_delimit_only_original_calls": True,
                "interpretation_pending": True,
            },
            "loaded_libraries": _mapped_libraries(),
            "source": {
                "observer": {
                    "path": "target_batch_reference/latent_bmm_suffix.py",
                    "sha256": _file_sha(Path(__file__).resolve()),
                },
                "attention": dict(_ATTENTION_SOURCE),
            },
            "profile_binding": {
                "enforced_by_outer_norm_rope_suffix": True,
                "reference_image": norm.pinned.REFERENCE_IMAGE,
                "reference_image_id": norm.pinned.REFERENCE_IMAGE_ID,
            },
            "diagnostic_perturbation": (
                "synchronize and copy initialized logical/full-storage values "
                "outside each original BMM; value out-before bytes are never read"
            ),
        }
    finally:
        torch.bmm = original


def run(args) -> dict[str, object]:
    for name, value in _LOGGER_ENVIRONMENT.items():
        os.environ[name] = value
    return norm.run(args, extra_observer=observe_latent_bmms)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "vllm_source",
        "image_binding",
        "reference_a",
        "reference_b",
        "output",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    try:
        receipt = run(parser.parse_args())
    except (LatentBmmSuffixError, OSError, RuntimeError, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    print(
        "status="
        + str(receipt["status"])
        + " bmm_calls="
        + str(receipt["extra_observation"]["call_count"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
