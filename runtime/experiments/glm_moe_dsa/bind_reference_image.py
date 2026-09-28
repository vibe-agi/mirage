"""Bind installed reference-image Python/native files to frozen source hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath


class ImageBindingError(RuntimeError):
    """Raised when an image differs from its frozen implementation sources."""


def _load_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ImageBindingError(f"cannot load {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ImageBindingError(f"{label} must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise ImageBindingError(
            f"cannot hash reference-image file: {path.name}"
        ) from exc
    return digest.hexdigest()


def _safe_relative(value: object) -> PurePosixPath:
    if not isinstance(value, str):
        raise ImageBindingError("source path must be a string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ImageBindingError(f"unsafe source path: {value}")
    return path


def _source_records(graph: dict[str, object]) -> tuple[str, list[dict[str, object]]]:
    sources = graph.get("reference_sources")
    if not isinstance(sources, dict):
        raise ImageBindingError("graph has no reference_sources")
    vllm = sources.get("vllm")
    if not isinstance(vllm, dict):
        raise ImageBindingError("graph has no vLLM source receipt")
    revision = vllm.get("revision")
    files = vllm.get("files")
    if not isinstance(revision, str) or len(revision) != 40:
        raise ImageBindingError("vLLM revision is not immutable")
    if not isinstance(files, list) or not files:
        raise ImageBindingError("vLLM source receipt has no files")
    result = []
    for raw in files:
        if not isinstance(raw, dict):
            raise ImageBindingError("vLLM source file record is invalid")
        logical = _safe_relative(raw.get("path"))
        expected_hash = raw.get("sha256")
        expected_bytes = raw.get("bytes")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or isinstance(expected_bytes, bool)
            or not isinstance(expected_bytes, int)
            or expected_bytes <= 0
        ):
            raise ImageBindingError(f"source receipt is invalid: {logical}")
        result.append(
            {
                "path": logical.as_posix(),
                "bytes": expected_bytes,
                "sha256": expected_hash,
            }
        )
    if len({record["path"] for record in result}) != len(result):
        raise ImageBindingError("vLLM source receipt contains duplicate paths")
    return revision, result


def build_binding(
    graph: dict[str, object],
    site_root: Path,
    allowed_mismatches: dict[str, tuple[str, str]],
    native_artifacts: tuple[str, ...],
) -> dict[str, object]:
    revision, expected_files = _source_records(graph)
    observed_files = []
    seen_allowed: set[str] = set()
    for expected in expected_files:
        logical = str(expected["path"])
        path = site_root.joinpath(*PurePosixPath(logical).parts)
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ImageBindingError(
                f"missing reference-image source: {logical}"
            ) from exc
        digest = _sha256(path)
        equal = size == expected["bytes"] and digest == expected["sha256"]
        status = "equal"
        reason = None
        if not equal:
            allowed = allowed_mismatches.get(logical)
            if allowed is None or allowed[0] != digest:
                raise ImageBindingError(
                    f"reference-image source differs without an exact allowance: {logical}"
                )
            status = "allowed-mismatch"
            reason = allowed[1]
            seen_allowed.add(logical)
        observed_files.append(
            {
                "path": logical,
                "expected_bytes": expected["bytes"],
                "observed_bytes": size,
                "expected_sha256": expected["sha256"],
                "observed_sha256": digest,
                "status": status,
                "reason": reason,
            }
        )
    unused = set(allowed_mismatches) - seen_allowed
    if unused:
        raise ImageBindingError(f"allowed mismatch was not exercised: {min(unused)}")

    native = []
    for raw in native_artifacts:
        logical = _safe_relative(raw).as_posix()
        path = site_root.joinpath(*PurePosixPath(logical).parts)
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ImageBindingError(f"missing native artifact: {logical}") from exc
        native.append({"path": logical, "bytes": size, "sha256": _sha256(path)})
    return {
        "vllm_revision": revision,
        "python_source": {
            "file_count": len(observed_files),
            "equal_count": sum(row["status"] == "equal" for row in observed_files),
            "allowed_mismatch_count": sum(
                row["status"] == "allowed-mismatch" for row in observed_files
            ),
            "all_closed": True,
            "files": observed_files,
        },
        "native_artifacts": native,
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--hardware-device", required=True)
    parser.add_argument("--compute-capability", required=True)
    parser.add_argument("--driver-version", required=True)
    parser.add_argument(
        "--allow-mismatch",
        nargs=3,
        action="append",
        metavar=("PATH", "OBSERVED_SHA256", "REASON"),
        default=[],
    )
    parser.add_argument("--native-artifact", action="append", default=[])
    args = parser.parse_args()

    import torch
    import vllm

    allowed: dict[str, tuple[str, str]] = {}
    for logical, digest, reason in args.allow_mismatch:
        if logical in allowed or len(digest) != 64 or not reason:
            parser.error(
                "allowed mismatches must be unique and carry an exact hash/reason"
            )
        allowed[logical] = (digest, reason)
    site_root = Path(vllm.__file__).resolve().parent.parent
    try:
        binding = build_binding(
            _load_object(args.graph, "frozen graph"),
            site_root,
            allowed,
            tuple(args.native_artifact),
        )
    except ImageBindingError as exc:
        parser.error(str(exc))
    receipt = {
        "schema_version": 1,
        "kind": "bounded-reference-image-binding",
        "status": "pass",
        "container": {
            "image": args.container_image,
            "image_id": args.container_image_id,
            "architecture": "linux/arm64",
        },
        "graph_sha256": _sha256(args.graph),
        "runtime": {
            "vllm_version": _package_version("vllm"),
            "vllm_revision": binding["vllm_revision"],
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "flashinfer_python_version": _package_version("flashinfer-python"),
            "triton_version": _package_version("triton"),
            "cutlass_dsl_version": _package_version("nvidia-cutlass-dsl"),
        },
        "hardware_binding": {
            "device": args.hardware_device,
            "compute_capability": args.compute_capability,
            "driver_version": args.driver_version,
        },
        "python_source": binding["python_source"],
        "native_artifacts": binding["native_artifacts"],
        "acceptance_scope": {
            "purpose": "bounded layer-streamed reference only",
            "online_runtime_dependency": False,
            "numerical_authority_without_comparison": False,
        },
    }
    _atomic_json(args.output, receipt)
    source = receipt["python_source"]
    assert isinstance(source, dict)
    print(
        f"source_files={source['file_count']} equal={source['equal_count']} "
        f"allowed_mismatch={source['allowed_mismatch_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
