"""Scoped pinned Worker numerical profile for offline reference diagnostics.

This module never approves a full-layer Oracle. The image's known cuda.py
patches remain pending attention review, independently of isolated Norm evidence.
Only entering the context imports Torch/vLLM; nothing belongs in online Runtime.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

# New profile extension only: pristine and pinned image bytes are identical.
# Do not add this to the historical isolated Norm pin table or image binding.
_WORKER_SOURCE_HASHES = {
    "vllm/v1/worker/gpu_worker.py": "b2e580d74e7259ff2cbc82dabf38a43409ea5584d143880436583d9fc1ceedf1",
}


class ReferenceProfileError(RuntimeError):
    """The pinned profile, installation, or observed dispatch differs."""


def _same(actual, expected, label):
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ReferenceProfileError(f"Worker reference profile {label} differs")


def _sources(vllm_source, image_binding, site_root, pins, official):
    import aot_freeze_support

    source = vllm_source.resolve(strict=True)
    aot_freeze_support.require_git_revision(source, pins.freezer.VLLM_REVISION, "vLLM")
    binding = official.verify_reference_installation(image_binding, site_root=site_root)
    source_hashes = {**pins.SOURCE_HASHES, **_WORKER_SOURCE_HASHES}
    installed_hashes = {**pins.INSTALLED_SOURCE_HASHES, **_WORKER_SOURCE_HASHES}
    graph = {
        "reference_sources": {
            "vllm": {
                "revision": pins.freezer.VLLM_REVISION,
                "files": [
                    {
                        "path": name,
                        "sha256": digest,
                        "bytes": (source / name).stat().st_size,
                    }
                    for name, digest in source_hashes.items()
                ],
            }
        }
    }
    # Reuse the existing verifier for the pinned checkout and installed extension.
    # This is byte reconciliation, not reuse of isolated Norm's patch approval.
    official.image_support.build_binding(graph, source, {}, ())
    graph["reference_sources"]["vllm"]["files"] = [
        row
        for row in graph["reference_sources"]["vllm"]["files"]
        if row["path"] in installed_hashes
    ]
    patch_path = "vllm/platforms/cuda.py"
    extension = official.image_support.build_binding(
        graph,
        site_root,
        {
            patch_path: (
                pins.INSTALLED_SOURCE_HASHES[patch_path],
                "Known image bytes only; attention qualification pending, not approved.",
            )
        },
        (),
    )
    installed = {
        row["path"]: row["observed_sha256"]
        for row in extension["python_source"]["files"]
    }
    _same(installed, installed_hashes, "installed source extension")
    _same(
        next(
            (
                row
                for row in binding["native_artifacts"]
                if row["path"] == pins.NATIVE_LIBRARY["path"]
            ),
            None,
        ),
        pins.NATIVE_LIBRARY,
        "bound native library",
    )
    deep_gemm = {
        "wrapper_source": next(
            (
                row
                for row in binding["python_source"]["files"]
                if row["path"] == "vllm/utils/deep_gemm.py"
            ),
            None,
        ),
        "native_artifact": next(
            (
                row
                for row in binding["native_artifacts"]
                if row["path"]
                == "vllm/third_party/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so"
            ),
            None,
        ),
    }
    if any(row is None for row in deep_gemm.values()):
        raise ReferenceProfileError(
            "DeepGEMM source/native artifact is not image-bound"
        )
    return {
        "image_id": pins.freezer.REFERENCE_IMAGE_ID,
        "image_binding_sha256": official._file_sha256(image_binding),
        "vllm_revision": pins.freezer.VLLM_REVISION,
        "upstream_source_files": source_hashes,
        "installed_source_files": installed,
        "native_library": dict(pins.NATIVE_LIBRARY),
        "deep_gemm": deep_gemm,
        "helper_source_sha256": {
            "reference_profile": official._file_sha256(Path(__file__)),
            "norm_oracle_pins": official._file_sha256(Path(pins.__file__)),
            "capture_official": official._file_sha256(Path(official.__file__)),
            "bind_reference_image": official._file_sha256(
                Path(official.image_support.__file__)
            ),
            "aot_freeze_support": official._file_sha256(
                Path(aot_freeze_support.__file__)
            ),
        },
    }


class ReferenceProfile:
    """An active offline profile; identity is a detached JSON-safe snapshot."""

    def __init__(self, identity, ops, batch_invariant, check, native_impls):
        self._identity = identity
        self._ops = ops
        self._batch_invariant = batch_invariant
        self._check = check
        self._active = True
        self._native_impls = native_impls
        self._native_functions = {
            name: impl.impl_fn for name, impl in native_impls.items()
        }

    @property
    def identity(self):
        return json.loads(json.dumps(self._identity, allow_nan=False))

    @contextmanager
    def observe_norms(self):
        """Observe actual calls; neither select providers nor replace their math."""
        if not self._active:
            raise ReferenceProfileError("Worker reference profile is closed")
        self._check()
        observations = []
        with ExitStack() as stack:
            for name, op in self._ops.items():
                original = op.dispatch

                def dispatch(*args, _name=name, _original=original, **kwargs):
                    row = {
                        "op": _name,
                        "actual_provider": None,
                        "pinned_implementation": False,
                        "batch_invariant": self._batch_invariant(),
                    }
                    observations.append(row)
                    self._check()
                    implementation = _original(*args, **kwargs)
                    row["actual_provider"] = implementation.provider
                    _same(implementation.provider, "vllm_c", "actual provider")
                    if (
                        implementation is not self._native_impls[_name]
                        or implementation.impl_fn is not self._native_functions[_name]
                    ):
                        raise ReferenceProfileError(
                            "actual Norm implementation differs from pinned vllm_c"
                        )
                    row["pinned_implementation"] = True
                    return implementation

                stack.enter_context(patch.object(op, "dispatch", dispatch))
            yield observations
            self._check()
            if not observations or any(
                row["actual_provider"] != "vllm_c"
                or row["batch_invariant"] is not False
                or not row["pinned_implementation"]
                for row in observations
            ):
                raise ReferenceProfileError("missing or rejected actual Norm dispatch")


@contextmanager
def worker_reference_profile(
    config, *, image_binding: Path, vllm_source: Path, pdl_enabled: bool = False
):
    """Enter inside the runner's existing single-rank context, before layer load.

    Add ``profile.identity`` to every NEW receipt and resume identity before
    reading progress. Pending diagnostics must not be published as accepted
    full-layer evidence. This helper cannot turn that qualification flag on.
    ``pdl_enabled=True`` is an offline qualification-only override, not a CLI or
    online Runtime option. Default mode rejects pre-existing enabled PDL.
    """
    if type(pdl_enabled) is not bool:
        raise ReferenceProfileError("pdl_enabled must be a bool")
    from bridge_fixture import capture_official as official
    from norm_oracle import oracle as pins

    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise ReferenceProfileError("pinned vLLM installation is absent")
    site_root = Path(spec.origin).resolve(strict=True).parent.parent
    try:
        sources = _sources(vllm_source, image_binding, site_root, pins, official)
    except (OSError, RuntimeError, ValueError) as error:
        raise ReferenceProfileError(f"source verification failed: {error}") from error

    import torch
    from vllm import envs, ir
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.platforms.cuda import CudaPlatformBase

    if not torch.cuda.is_available():
        raise ReferenceProfileError("Worker reference profile requires CUDA")

    dg_support = importlib.import_module("vllm.utils.deep_gemm")
    dg_sources = sources["deep_gemm"]
    _same(
        str(Path(dg_support.__file__).resolve(strict=True)),
        str(site_root / dg_sources["wrapper_source"]["path"]),
        "DeepGEMM wrapper path",
    )
    _same(
        official._file_sha256(Path(dg_support.__file__)),
        dg_sources["wrapper_source"]["observed_sha256"],
        "DeepGEMM wrapper source",
    )
    wrapper_callables = {
        name: getattr(dg_support, name) for name in ("_import_deep_gemm", "_lazy_init")
    }
    dg_sources["wrapper_function_source_sha256"] = {}
    for name, function in wrapper_callables.items():
        function = inspect.unwrap(function)
        _same(
            str(Path(inspect.getsourcefile(function) or "").resolve()),
            str(site_root / dg_sources["wrapper_source"]["path"]),
            "DeepGEMM wrapper callable source",
        )
        dg_sources["wrapper_function_source_sha256"][name] = hashlib.sha256(
            inspect.getsource(function).encode()
        ).hexdigest()
    dg = dg_support._import_deep_gemm()
    module_name = "vllm.third_party.deep_gemm"
    if dg is None or dg is not importlib.import_module(module_name):
        raise ReferenceProfileError("DeepGEMM selected module is not vendored")
    _same(dg.__name__, module_name, "DeepGEMM module name")
    module_path = Path(dg.__file__).resolve(strict=True)
    _same(
        str(module_path),
        str(site_root / "vllm/third_party/deep_gemm/__init__.py"),
        "DeepGEMM module path",
    )
    dg_native = importlib.import_module(module_name + "._C")
    if dg._C is not dg_native:
        raise ReferenceProfileError("DeepGEMM loaded native module differs")
    native_path = Path(dg_native.__file__).resolve(strict=True)
    _same(
        str(native_path),
        str(site_root / dg_sources["native_artifact"]["path"]),
        "DeepGEMM loaded native path",
    )
    _same(
        official._file_sha256(native_path),
        dg_sources["native_artifact"]["sha256"],
        "DeepGEMM loaded native hash",
    )
    native_pdl = {name: getattr(dg_native, name) for name in ("get_pdl", "set_pdl")}
    for name in native_pdl:
        if not callable(getattr(dg, name, None)) or getattr(dg, name) is not getattr(
            dg_native, name
        ):
            raise ReferenceProfileError("DeepGEMM PDL callable is not native")
    dg_sources.update(
        {
            "module": module_name,
            "module_file": str(module_path),
            "module_file_sha256": official._file_sha256(module_path),
            "loaded_native_path": str(native_path),
        }
    )
    _same(CudaPlatformBase.is_arch_support_pdl(), False, "installed PDL predicate")
    previous_pdl = dg.get_pdl()
    if type(previous_pdl) is not bool:
        raise ReferenceProfileError("DeepGEMM PDL state must be a bool")
    if not pdl_enabled:
        _same(previous_pdl, False, "pre-existing DeepGEMM PDL")
    original_pdl_predicate = inspect.getattr_static(
        CudaPlatformBase, "is_arch_support_pdl"
    )

    def runtime_facts():
        return {
            "torch_version": torch.__version__,
            "vllm_version": importlib.metadata.version("vllm"),
            "torch_cuda_version": torch.version.cuda,
            "compute_capability": list(torch.cuda.get_device_capability()),
            "device_type": config.device_config.device_type,
            "device_index": torch.cuda.current_device(),
            "dtype": str(config.model_config.dtype),
            "enforce_eager": config.model_config.enforce_eager,
            "tensor_parallel_size": config.parallel_config.tensor_parallel_size,
            "pipeline_parallel_size": config.parallel_config.pipeline_parallel_size,
            "native_tensor_parallel_size": get_tensor_model_parallel_world_size(),
            "batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "VLLM_FLOAT32_MATMUL_PRECISION": envs.VLLM_FLOAT32_MATMUL_PRECISION,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cuda_matmul_allow_bf16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
            "hf_text_config.index_kpool": getattr(
                config.model_config.hf_text_config, "index_kpool", None
            ),
            "model_config.is_hybrid": config.model_config.is_hybrid,
            "cache_config.block_size": config.cache_config.block_size,
            "indexer_block_alignment": CudaPlatformBase._get_indexer_block_alignment(
                config
            ),
            "platform.is_arch_support_pdl": CudaPlatformBase.is_arch_support_pdl(),
            "deep_gemm.platform_is_arch_support_pdl": dg_support.current_platform.is_arch_support_pdl(),
            "deep_gemm.get_pdl": native_pdl["get_pdl"](),
        }

    _same(
        envs.VLLM_FLOAT32_MATMUL_PRECISION, "highest", "VLLM_FLOAT32_MATMUL_PRECISION"
    )
    previous_precision = torch.get_float32_matmul_precision()
    previous_bf16_reduction = (
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    )
    with ExitStack() as settings:
        settings.callback(torch.set_float32_matmul_precision, previous_precision)
        settings.callback(
            setattr,
            torch.backends.cuda.matmul,
            "allow_bf16_reduced_precision_reduction",
            previous_bf16_reduction,
        )
        active_pdl_predicate = (
            classmethod(lambda cls: True) if pdl_enabled else original_pdl_predicate
        )
        settings.enter_context(
            patch.object(CudaPlatformBase, "is_arch_support_pdl", active_pdl_predicate)
        )
        settings.callback(native_pdl["set_pdl"], previous_pdl)
        # Match pinned GPU Worker initialization, restoring even if entry fails.
        torch.set_float32_matmul_precision(envs.VLLM_FLOAT32_MATMUL_PRECISION)
        # Match the bound native probe's BF16 policy, not a new math mode.
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        if pdl_enabled:
            dg.set_pdl(True)
        dg_support._lazy_init()
        runtime = runtime_facts()
        _same(
            runtime,
            {
                **{
                    name: pins.REFERENCE[name]
                    for name in (
                        "torch_version",
                        "vllm_version",
                        "torch_cuda_version",
                        "compute_capability",
                        "device_type",
                    )
                },
                "device_index": 0,
                "dtype": "torch.bfloat16",
                "enforce_eager": True,
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "native_tensor_parallel_size": 1,
                "batch_invariant": False,
                "VLLM_FLOAT32_MATMUL_PRECISION": "highest",
                "float32_matmul_precision": "highest",
                "cuda_matmul_allow_tf32": False,
                "cuda_matmul_allow_bf16_reduced_precision_reduction": True,
                "hf_text_config.index_kpool": None,
                "model_config.is_hybrid": False,
                "cache_config.block_size": 64,
                "indexer_block_alignment": None,
                "platform.is_arch_support_pdl": pdl_enabled,
                "deep_gemm.platform_is_arch_support_pdl": pdl_enabled,
                "deep_gemm.get_pdl": pdl_enabled,
            },
            "runtime",
        )
        priority = asdict(config.kernel_config.ir_op_priority)
        _same(priority, pins.IR_PRIORITY, "config.kernel_config.ir_op_priority")
        _same(
            config.compilation_config.ir_enable_torch_wrap,
            False,
            "ir_enable_torch_wrap",
        )
        priority_function = CudaPlatformBase.get_default_ir_op_priority
        _same(
            str(Path(inspect.getsourcefile(priority_function)).resolve()),
            str(site_root / pins.IR_PRIORITY_FUNCTION["source_file"]),
            "IR priority function path",
        )
        _same(
            hashlib.sha256(inspect.getsource(priority_function).encode()).hexdigest(),
            pins.IR_PRIORITY_FUNCTION["installed_function_sha256"],
            "IR priority function source",
        )
        library = importlib.import_module("vllm._C_stable_libtorch")
        library_path = Path(library.__file__).resolve(strict=True)
        _same(
            str(library_path),
            str(site_root / pins.NATIVE_LIBRARY["path"]),
            "loaded native library path",
        )
        _same(
            official._file_sha256(library_path),
            pins.NATIVE_LIBRARY["sha256"],
            "loaded native library hash",
        )
        sources["native_library_loaded_path"] = str(library_path)
        sources["ir_priority_function"] = dict(pins.IR_PRIORITY_FUNCTION)
        ir_state = importlib.import_module("vllm.ir.op")

        # WorkerBase.__init__ installs these for its lifetime. The official scoped
        # equivalents have the same dispatch behavior and restore prior globals.
        with (
            config.kernel_config.ir_op_priority.set_priority(),
            ir.enable_torch_wrap(False),
        ):
            ops = {name: getattr(ir.ops, name) for name in priority}
            effective = {name: op.get_priority() for name, op in ops.items()}
            _same(effective, priority, "effective IR priority")
            native = importlib.import_module("vllm.kernels.vllm_c")
            native_impls = {name: getattr(native, name) for name in priority}
            callables = {}
            relative = "vllm/kernels/vllm_c.py"
            for name, implementation in native_impls.items():
                if ops[name].impls.get("vllm_c") is not implementation:
                    raise ReferenceProfileError(
                        "registered Norm implementation differs from pinned vllm_c"
                    )
                _same(implementation.provider, "vllm_c", "native provider")
                _same(
                    str(
                        Path(
                            inspect.getsourcefile(implementation.impl_fn) or ""
                        ).resolve()
                    ),
                    str(site_root / relative),
                    "native implementation source path",
                )
                callables[name] = {
                    "provider": "vllm_c",
                    "source_file": relative,
                    "source_file_sha256": sources["installed_source_files"][relative],
                    "function_source_sha256": hashlib.sha256(
                        inspect.getsource(implementation.impl_fn).encode()
                    ).hexdigest(),
                }
            sources["norm_provider_callables"] = callables

            def check():
                if (
                    any(
                        getattr(dg_support, name) is not function
                        for name, function in wrapper_callables.items()
                    )
                    or dg_support._import_deep_gemm() is not dg
                    or dg._C is not dg_native
                    or any(
                        getattr(dg, name) is not function
                        or getattr(dg_native, name) is not function
                        for name, function in native_pdl.items()
                    )
                ):
                    raise ReferenceProfileError(
                        "DeepGEMM callables during observation differ"
                    )
                if (
                    inspect.getattr_static(CudaPlatformBase, "is_arch_support_pdl")
                    is not active_pdl_predicate
                ):
                    raise ReferenceProfileError(
                        "runtime PDL predicate during observation differs"
                    )
                _same(runtime_facts(), runtime, "runtime during observation")
                _same(
                    asdict(config.kernel_config.ir_op_priority),
                    priority,
                    "configured priority during observation",
                )
                _same(
                    config.compilation_config.ir_enable_torch_wrap,
                    False,
                    "torch wrap during observation",
                )
                _same(
                    ir_state._ENABLE_TORCH_WRAP,
                    False,
                    "actual torch wrap during observation",
                )
                _same(
                    {name: op.get_priority() for name, op in ops.items()},
                    priority,
                    "effective IR priority during observation",
                )

            check()
            profile = ReferenceProfile(
                {
                    "scope": "offline Worker profile diagnostics; not a full-layer Oracle approval",
                    "full_layer_qualified": False,
                    "attention_patch_qualification": {
                        "status": "pending",
                        "path": "vllm/platforms/cuda.py",
                        "upstream_sha256": pins.SOURCE_HASHES["vllm/platforms/cuda.py"],
                        "installed_sha256": pins.INSTALLED_SOURCE_HASHES[
                            "vllm/platforms/cuda.py"
                        ],
                        "differences": [
                            "SM12x index_kpool page size restricted to 64",
                            "PDL support restricted to major versions 9 and 10",
                        ],
                        "isolated_norm_approval_reused": False,
                    },
                    "sources": sources,
                    "runtime": runtime,
                    "kernel_config.ir_op_priority": priority,
                    "effective_ir_op_priority": effective,
                    "ir_enable_torch_wrap": False,
                    "deep_gemm_pdl": {
                        "requested_enabled": pdl_enabled,
                        "qualification_only_override": pdl_enabled,
                        "installed_platform_predicate": False,
                        "entry_deep_gemm_pdl": previous_pdl,
                    },
                },
                ops,
                lambda: envs.VLLM_BATCH_INVARIANT,
                check,
                native_impls,
            )
            try:
                yield profile
                check()
            finally:
                profile._active = False
