"""Host-only profile contracts; these fixtures are not numerical evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import reference_profile


@contextmanager
def host_installation():
    """Alternate tiny trust-root data; the real file/hash verifiers still run.

    Torch/vLLM are external host doubles. None of their returned objects or
    source bytes claim to be the official mathematical implementation.
    """
    from bridge_fixture import capture_official as official
    from norm_oracle import oracle as pins

    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        source, site = root / "source", root / "site"
        source.mkdir()
        site.mkdir()
        (source / ".git").mkdir()
        (source / ".git/HEAD").write_text(pins.freezer.VLLM_REVISION)
        files = {
            "vllm/platforms/cuda.py": (
                "class CudaPlatformBase:\n"
                "    @classmethod\n"
                "    def get_default_ir_op_priority(cls, config):\n"
                "        return config.kernel_config.ir_op_priority\n"
                "    @classmethod\n"
                "    def _get_indexer_block_alignment(cls, config):\n"
                "        pool = getattr(config.model_config.hf_text_config, 'index_kpool', None)\n"
                "        return pool * 32 if pool and pool > 1 else None\n"
                "    @classmethod\n"
                "    def is_arch_support_pdl(cls):\n"
                "        return False\n"
            ),
            "vllm/kernels/vllm_c.py": (
                "def rms_norm(*args, **kwargs):\n    return args\n"
                "def fused_add_rms_norm(*args, **kwargs):\n    return args\n"
            ),
            "vllm/v1/worker/worker_base.py": "# host-only Worker source fixture\n",
            "vllm/v1/worker/gpu_worker.py": "# host-only FP32 Worker source fixture\n",
            "vllm/utils/deep_gemm.py": (
                "initialized = False\n"
                "init_error = None\n"
                "def _import_deep_gemm():\n    return selected_module\n"
                "def _lazy_init():\n"
                "    global initialized\n"
                "    if initialized:\n        return\n"
                "    if current_platform.is_arch_support_pdl():\n"
                "        selected_module.set_pdl(True)\n"
                "    if init_error is not None:\n        raise init_error\n"
                "    initialized = True\n"
            ),
            "vllm/third_party/deep_gemm/__init__.py": "# host-only vendored module\n",
            "csrc/libtorch_stable/layernorm_kernels.cu": "// host-only source\n",
        }
        installed = {
            name: value for name, value in files.items() if name.startswith("vllm/")
        }
        installed["vllm/platforms/cuda.py"] += "# host-only known image difference\n"
        for base, content in ((source, files), (site, installed)):
            for name, value in content.items():
                path = base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)
        source_hashes = {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in files.items()
            if name
            not in (
                "vllm/v1/worker/gpu_worker.py",
                "vllm/utils/deep_gemm.py",
                "vllm/third_party/deep_gemm/__init__.py",
            )
        }
        installed_hashes = {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in installed.items()
            if name
            not in (
                "vllm/v1/worker/gpu_worker.py",
                "vllm/utils/deep_gemm.py",
                "vllm/third_party/deep_gemm/__init__.py",
            )
        }
        worker_source_hashes = {
            "vllm/v1/worker/gpu_worker.py": hashlib.sha256(
                files["vllm/v1/worker/gpu_worker.py"].encode()
            ).hexdigest()
        }
        stack.enter_context(
            patch.object(
                reference_profile,
                "_WORKER_SOURCE_HASHES",
                worker_source_hashes,
            )
        )
        modules = {}
        for name, relative in (
            ("vllm.platforms.cuda", "vllm/platforms/cuda.py"),
            ("vllm.kernels.vllm_c", "vllm/kernels/vllm_c.py"),
            ("vllm.utils.deep_gemm", "vllm/utils/deep_gemm.py"),
            ("vllm.third_party.deep_gemm", "vllm/third_party/deep_gemm/__init__.py"),
        ):
            spec = importlib.util.spec_from_file_location(name, site / relative)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules[name] = module
        native = modules["vllm.kernels.vllm_c"]
        for name in ("rms_norm", "fused_add_rms_norm"):
            setattr(
                native,
                name,
                SimpleNamespace(provider="vllm_c", impl_fn=getattr(native, name)),
            )
        priority_fn = modules[
            "vllm.platforms.cuda"
        ].CudaPlatformBase.get_default_ir_op_priority
        fn_hash = hashlib.sha256(inspect.getsource(priority_fn).encode()).hexdigest()
        priority_source = {
            **pins.IR_PRIORITY_FUNCTION,
            "upstream_function_sha256": fn_hash,
            "installed_function_sha256": fn_hash,
        }
        library_path = site / pins.NATIVE_LIBRARY["path"]
        library_path.write_bytes(b"host-only native artifact")
        native_library = {
            "path": pins.NATIVE_LIBRARY["path"],
            "bytes": library_path.stat().st_size,
            "sha256": hashlib.sha256(library_path.read_bytes()).hexdigest(),
        }
        modules["vllm._C_stable_libtorch"] = SimpleNamespace(__file__=str(library_path))
        dg_relative = "vllm/third_party/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so"
        dg_path = site / dg_relative
        dg_path.write_bytes(b"host-only DeepGEMM native artifact")
        dg_state = SimpleNamespace(pdl=False)
        dg_native = SimpleNamespace(
            __name__="vllm.third_party.deep_gemm._C",
            __file__=str(dg_path),
            get_pdl=lambda: dg_state.pdl,
            set_pdl=lambda value: setattr(dg_state, "pdl", value),
        )
        dg = modules["vllm.third_party.deep_gemm"]
        dg._C = dg_native
        dg.get_pdl, dg.set_pdl = dg_native.get_pdl, dg_native.set_pdl
        modules["vllm.third_party.deep_gemm._C"] = dg_native
        dg_support = modules["vllm.utils.deep_gemm"]
        dg_support.selected_module = dg
        dg_support.current_platform = modules["vllm.platforms.cuda"].CudaPlatformBase()
        graph = {
            "reference_sources": {
                "vllm": {
                    "revision": pins.freezer.VLLM_REVISION,
                    "files": [
                        {
                            "path": "vllm/v1/worker/worker_base.py",
                            "bytes": len(files["vllm/v1/worker/worker_base.py"]),
                            "sha256": source_hashes["vllm/v1/worker/worker_base.py"],
                        },
                        {
                            "path": "vllm/utils/deep_gemm.py",
                            "bytes": len(files["vllm/utils/deep_gemm.py"]),
                            "sha256": hashlib.sha256(
                                files["vllm/utils/deep_gemm.py"].encode()
                            ).hexdigest(),
                        },
                    ],
                }
            }
        }
        binding = official.image_support.build_binding(
            graph, site, {}, (native_library["path"], dg_relative)
        )
        binding.update(
            {
                "status": "pass",
                "container": {
                    "image": pins.freezer.REFERENCE_IMAGE,
                    "image_id": pins.freezer.REFERENCE_IMAGE_ID,
                },
                "runtime": {"vllm_revision": pins.freezer.VLLM_REVISION},
            }
        )
        binding_path = root / "binding.json"
        binding_path.write_text(json.dumps(binding))
        binding_hash = hashlib.sha256(binding_path.read_bytes()).hexdigest()
        for target, name, value in (
            (pins, "SOURCE_HASHES", source_hashes),
            (pins, "INSTALLED_SOURCE_HASHES", installed_hashes),
            (pins, "IR_PRIORITY_FUNCTION", priority_source),
            (pins, "NATIVE_LIBRARY", native_library),
            (
                pins,
                "REFERENCE",
                {**pins.REFERENCE, "image_binding_sha256": binding_hash},
            ),
            (official, "REFERENCE_BINDING_SHA256", binding_hash),
            (official, "_CAPTURE_UPSTREAM_FILES", {}),
        ):
            stack.enter_context(patch.object(target, name, value))

        class IrOp:
            def __init__(self, name):
                self.name = name
                self.priority = ["native"]
                self.provider = "vllm_c"
                self.impls = {"vllm_c": getattr(native, name)}

            def get_priority(self):
                return list(self.priority)

            def dispatch(self, *args, **kwargs):
                return (
                    self.impls["vllm_c"]
                    if self.provider == "vllm_c"
                    else SimpleNamespace(
                        provider=self.provider, impl_fn=self.impls["vllm_c"].impl_fn
                    )
                )

            def __call__(self, *args, **kwargs):
                return self.dispatch(*args, **kwargs).impl_fn(*args, **kwargs)

        ops = {name: IrOp(name) for name in ("rms_norm", "fused_add_rms_norm")}

        @dataclass
        class Priorities:
            rms_norm: list = field(default_factory=lambda: ["vllm_c", "native"])
            fused_add_rms_norm: list = field(
                default_factory=lambda: ["vllm_c", "native"]
            )

            @contextmanager
            def set_priority(self):
                old = {name: op.priority for name, op in ops.items()}
                try:
                    for name, op in ops.items():
                        op.priority = list(getattr(self, name))
                    yield
                finally:
                    for name, op in ops.items():
                        op.priority = old[name]

        ir = SimpleNamespace(ops=SimpleNamespace(**ops), torch_wrap=True)
        ir_state = SimpleNamespace(_ENABLE_TORCH_WRAP=True)

        @contextmanager
        def enable_torch_wrap(value):
            old = ir.torch_wrap
            old_actual = ir_state._ENABLE_TORCH_WRAP
            try:
                ir.torch_wrap = value
                ir_state._ENABLE_TORCH_WRAP = value
                yield
            finally:
                ir.torch_wrap = old
                ir_state._ENABLE_TORCH_WRAP = old_actual

        ir.enable_torch_wrap = enable_torch_wrap
        envs = SimpleNamespace(
            VLLM_BATCH_INVARIANT=False, VLLM_FLOAT32_MATMUL_PRECISION="highest"
        )
        precision = SimpleNamespace(value="high")

        class Matmul:
            allow_tf32 = True
            allow_bf16_reduced_precision_reduction = False

        matmul = Matmul()

        def set_float32_matmul_precision(value):
            precision.value = value
            matmul.allow_tf32 = value != "highest"

        torch = SimpleNamespace(
            __version__="2.13.0+cu130",
            version=SimpleNamespace(cuda="13.0"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda *_: (12, 1),
            ),
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)),
            get_float32_matmul_precision=lambda: precision.value,
            set_float32_matmul_precision=set_float32_matmul_precision,
        )
        distributed = SimpleNamespace(world_size=1)
        distributed.get_tensor_model_parallel_world_size = lambda: (
            distributed.world_size
        )
        config = SimpleNamespace(
            kernel_config=SimpleNamespace(ir_op_priority=Priorities()),
            compilation_config=SimpleNamespace(ir_enable_torch_wrap=False),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1
            ),
            model_config=SimpleNamespace(
                dtype="torch.bfloat16",
                enforce_eager=True,
                hf_text_config=SimpleNamespace(index_kpool=None),
                is_hybrid=False,
            ),
            device_config=SimpleNamespace(device_type="cuda"),
            cache_config=SimpleNamespace(block_size=64),
        )
        modules.update(
            {
                "torch": torch,
                "vllm": SimpleNamespace(ir=ir, envs=envs),
                "vllm.distributed": distributed,
                "vllm.ir.op": ir_state,
            }
        )
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(
            patch(
                "importlib.util.find_spec",
                return_value=SimpleNamespace(origin=str(site / "vllm/__init__.py")),
            )
        )
        (site / "vllm/__init__.py").write_text("# host-only package\n")
        stack.enter_context(
            patch("importlib.metadata.version", return_value="0.1.dev20051+g487ecf187")
        )
        yield SimpleNamespace(
            config=config,
            source=source,
            site=site,
            binding=binding_path,
            ir=ir,
            ops=ops,
            envs=envs,
            torch=torch,
            distributed=distributed,
            platform=modules["vllm.platforms.cuda"].CudaPlatformBase,
            dg=dg,
            dg_support=dg_support,
        )


class ReferenceProfileTest(unittest.TestCase):
    def test_non_boolean_pdl_request_fails_before_loading_or_mutation(self):
        for value in (None, 0, 1, "true"):
            with self.subTest(value=value), host_installation() as host:
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError, "must be a bool"
                    ),
                    reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                        pdl_enabled=value,
                    ),
                ):
                    self.fail("invalid PDL request entered")
                self.assertFalse(host.dg_support.initialized)
                self.assertIs(host.dg.get_pdl(), False)
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")

    def test_default_does_not_silently_clear_preexisting_deep_gemm_pdl(self):
        for initialized in (False, True):
            with self.subTest(initialized=initialized), host_installation() as host:
                host.dg_support.initialized = initialized
                host.dg.set_pdl(True)
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError,
                        "pre-existing DeepGEMM PDL",
                    ),
                    reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                    ),
                ):
                    self.fail("pre-existing PDL was hidden")
                self.assertIs(host.dg.get_pdl(), True)
                self.assertIs(host.dg_support.initialized, initialized)
                self.assertIs(host.platform.is_arch_support_pdl(), False)
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")

    def test_non_baseline_installed_predicate_is_rejected_in_both_modes(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), host_installation() as host:
                unexpected = classmethod(lambda cls: True)
                host.platform.is_arch_support_pdl = unexpected
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError,
                        "installed PDL predicate",
                    ),
                    reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                        pdl_enabled=enabled,
                    ),
                ):
                    self.fail("unexpected installed predicate entered")
                self.assertIs(
                    inspect.getattr_static(host.platform, "is_arch_support_pdl"),
                    unexpected,
                )
                self.assertIs(host.dg.get_pdl(), False)

    def test_wrong_deep_gemm_module_native_path_or_unbound_callable_fails_closed(self):
        for kind in (
            "external",
            "module path",
            "native path",
            "native module",
            "getter",
        ):
            with self.subTest(kind=kind), host_installation() as host:
                original = inspect.getattr_static(host.platform, "is_arch_support_pdl")
                if kind == "external":
                    host.dg_support.selected_module = SimpleNamespace(
                        __name__="deep_gemm"
                    )
                elif kind == "module path":
                    host.dg.__file__ = str(
                        host.source / "vllm/third_party/deep_gemm/__init__.py"
                    )
                elif kind == "native path":
                    alternate = host.source / "unbound-native.so"
                    alternate.write_bytes(Path(host.dg._C.__file__).read_bytes())
                    host.dg._C.__file__ = str(alternate)
                elif kind == "native module":
                    host.dg._C = SimpleNamespace()
                else:
                    host.dg.get_pdl = lambda: False
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError, "DeepGEMM"
                    ),
                    reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                        pdl_enabled=True,
                    ),
                ):
                    self.fail("unbound DeepGEMM entered")
                self.assertFalse(host.dg_support.initialized)
                self.assertIs(
                    inspect.getattr_static(host.platform, "is_arch_support_pdl"),
                    original,
                )
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")

    def test_pdl_override_restores_after_initializer_entry_or_body_failure(self):
        for failure in (
            "lazy init",
            "partial setter",
            "ignored setter",
            "runtime validation",
            "body",
        ):
            with self.subTest(failure=failure), host_installation() as host:
                original = inspect.getattr_static(host.platform, "is_arch_support_pdl")
                error = RuntimeError("qualification failed")
                if failure == "lazy init":
                    host.dg_support.init_error = error
                elif failure in ("partial setter", "ignored setter"):
                    original_setter = host.dg.set_pdl

                    def setter(
                        value, _failure=failure, _original=original_setter, _error=error
                    ):
                        if _failure == "partial setter":
                            _original(value)
                            if value:
                                raise _error

                    host.dg.set_pdl = host.dg._C.set_pdl = setter
                elif failure == "runtime validation":
                    host.config.model_config.is_hybrid = True
                with (
                    self.assertRaises(RuntimeError) as caught,
                    reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                        pdl_enabled=True,
                    ),
                ):
                    self.assertIs(host.dg.get_pdl(), True)
                    raise error
                if failure not in ("runtime validation", "ignored setter"):
                    self.assertIs(caught.exception, error)
                self.assertIs(host.dg.get_pdl(), False)
                self.assertIs(
                    inspect.getattr_static(host.platform, "is_arch_support_pdl"),
                    original,
                )
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)
                self.assertIs(
                    host.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                    False,
                )

    def test_config_math_and_pdl_drift_rejects_and_restores_both_modes(self):
        mutations = {
            "index_kpool": lambda h, mode: setattr(
                h.config.model_config.hf_text_config, "index_kpool", 2
            ),
            "hybrid": lambda h, mode: setattr(h.config.model_config, "is_hybrid", True),
            "block size": lambda h, mode: setattr(
                h.config.cache_config, "block_size", 128
            ),
            "alignment": lambda h, mode: setattr(
                h.platform,
                "_get_indexer_block_alignment",
                classmethod(lambda cls, config: 64),
            ),
            "predicate": lambda h, mode: setattr(
                h.platform, "is_arch_support_pdl", classmethod(lambda cls: not mode)
            ),
            "PDL": lambda h, mode: h.dg.set_pdl(not mode),
            "precision": lambda h, mode: h.torch.set_float32_matmul_precision("medium"),
            "TF32": lambda h, mode: setattr(
                h.torch.backends.cuda.matmul, "allow_tf32", True
            ),
        }
        for enabled in (False, True):
            for point in ("dispatch", "exit"):
                for label, mutate in mutations.items():
                    with (
                        self.subTest(enabled=enabled, point=point, label=label),
                        host_installation() as host,
                    ):
                        original = inspect.getattr_static(
                            host.platform, "is_arch_support_pdl"
                        )
                        with (
                            self.assertRaisesRegex(
                                reference_profile.ReferenceProfileError, "runtime"
                            ),
                            reference_profile.worker_reference_profile(
                                host.config,
                                image_binding=host.binding,
                                vllm_source=host.source,
                                pdl_enabled=enabled,
                            ) as profile,
                        ):
                            if point == "dispatch":
                                with profile.observe_norms() as observations:
                                    mutate(host, enabled)
                                    host.ops["rms_norm"]("must not dispatch")
                            else:
                                mutate(host, enabled)
                        if point == "dispatch":
                            self.assertEqual(len(observations), 1)
                            self.assertIsNone(observations[0]["actual_provider"])
                        self.assertIs(host.dg.get_pdl(), False)
                        self.assertIs(
                            inspect.getattr_static(
                                host.platform, "is_arch_support_pdl"
                            ),
                            original,
                        )
                        self.assertEqual(
                            host.torch.get_float32_matmul_precision(), "high"
                        )
                        self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)

    def test_replaced_deep_gemm_wrapper_callable_is_not_a_pinned_initialization(self):
        for name in ("_import_deep_gemm", "_lazy_init"):
            with self.subTest(name=name), host_installation() as host:
                setattr(host.dg_support, name, lambda: host.dg)
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError, "DeepGEMM.*source"
                    ),
                    reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                    ),
                ):
                    self.fail("replaced initialization entered")

    def test_explicit_pdl_is_qualification_only_and_restores_existing_state(self):
        for already_initialized in (False, True):
            with (
                self.subTest(initialized=already_initialized),
                host_installation() as host,
            ):
                host.dg_support.initialized = already_initialized
                original = inspect.getattr_static(host.platform, "is_arch_support_pdl")
                with reference_profile.worker_reference_profile(
                    host.config,
                    image_binding=host.binding,
                    vllm_source=host.source,
                    pdl_enabled=True,
                ) as profile:
                    identity = profile.identity
                    self.assertIs(identity["full_layer_qualified"], False)
                    self.assertEqual(
                        identity["attention_patch_qualification"]["status"], "pending"
                    )
                    self.assertIs(
                        identity["deep_gemm_pdl"]["qualification_only_override"], True
                    )
                    self.assertIs(
                        identity["runtime"]["platform.is_arch_support_pdl"], True
                    )
                    self.assertIs(identity["runtime"]["deep_gemm.get_pdl"], True)
                    self.assertIs(host.dg.get_pdl(), True)
                    self.assertIs(
                        host.dg_support.current_platform.is_arch_support_pdl(), True
                    )
                    with profile.observe_norms() as observations:
                        host.ops["rms_norm"]("host-only dispatch")
                    self.assertEqual(observations[0]["actual_provider"], "vllm_c")
                self.assertIs(
                    inspect.getattr_static(host.platform, "is_arch_support_pdl"),
                    original,
                )
                self.assertIs(host.dg.get_pdl(), False)
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")

    def test_pdl_qualification_mode_changes_identity_without_changing_sources(self):
        with host_installation() as host:
            with reference_profile.worker_reference_profile(
                host.config,
                image_binding=host.binding,
                vllm_source=host.source,
            ) as profile:
                baseline = profile.identity
            with reference_profile.worker_reference_profile(
                host.config,
                image_binding=host.binding,
                vllm_source=host.source,
                pdl_enabled=True,
            ) as profile:
                qualification = profile.identity
            self.assertEqual(baseline["sources"], qualification["sources"])
            self.assertNotEqual(baseline["runtime"], qualification["runtime"])
            self.assertIs(
                baseline["deep_gemm_pdl"]["qualification_only_override"], False
            )
            self.assertIs(
                qualification["deep_gemm_pdl"]["qualification_only_override"], True
            )

    def test_default_pdl_uses_initialized_bound_vendored_library(self):
        with host_installation() as host:
            with reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile:
                identity = profile.identity
                self.assertIs(
                    identity["runtime"]["platform.is_arch_support_pdl"], False
                )
                self.assertIs(identity["runtime"]["deep_gemm.get_pdl"], False)
                self.assertIs(
                    identity["deep_gemm_pdl"]["qualification_only_override"], False
                )
                self.assertTrue(host.dg_support.initialized)
                source = identity["sources"]["deep_gemm"]
                bound = json.loads(host.binding.read_text())["native_artifacts"][1]
                self.assertEqual(source["native_artifact"], bound)
                self.assertEqual(
                    source["loaded_native_path"],
                    str(Path(host.dg._C.__file__).resolve()),
                )
                self.assertEqual(source["module"], "vllm.third_party.deep_gemm")
            self.assertIs(host.dg.get_pdl(), False)

    def test_effective_attention_config_is_frozen_as_runtime_facts(self):
        with (
            host_installation() as host,
            reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile,
        ):
            runtime = profile.identity["runtime"]
            self.assertIsNone(runtime["hf_text_config.index_kpool"])
            self.assertIs(runtime["model_config.is_hybrid"], False)
            self.assertEqual(runtime["cache_config.block_size"], 64)
            self.assertIsNone(runtime["indexer_block_alignment"])

    def test_fp32_worker_source_is_a_new_strict_extension_not_an_old_pin_edit(self):
        from norm_oracle import oracle as pins

        with host_installation() as host:
            worker = "vllm/v1/worker/gpu_worker.py"
            self.assertNotIn(worker, pins.SOURCE_HASHES)
            self.assertNotIn(worker, pins.INSTALLED_SOURCE_HASHES)
            with reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile:
                sources = profile.identity["sources"]
                expected = hashlib.sha256(
                    (host.source / worker).read_bytes()
                ).hexdigest()
                self.assertEqual(sources["upstream_source_files"][worker], expected)
                self.assertEqual(sources["installed_source_files"][worker], expected)

    def test_worker_fp32_precision_is_installed_bound_and_restored(self):
        with host_installation() as host:
            self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
            with reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile:
                self.assertEqual(host.torch.get_float32_matmul_precision(), "highest")
                self.assertFalse(host.torch.backends.cuda.matmul.allow_tf32)
                runtime = profile.identity["runtime"]
                self.assertEqual(runtime["VLLM_FLOAT32_MATMUL_PRECISION"], "highest")
                self.assertEqual(runtime["float32_matmul_precision"], "highest")
                self.assertIs(runtime["cuda_matmul_allow_tf32"], False)
            self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
            self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)

    def test_bf16_reduction_policy_is_installed_and_restores_caller_state(self):
        for previous in (False, True):
            for enabled in (False, True):
                with (
                    self.subTest(previous=previous, pdl_enabled=enabled),
                    host_installation() as host,
                ):
                    matmul = host.torch.backends.cuda.matmul
                    matmul.allow_bf16_reduced_precision_reduction = previous
                    with reference_profile.worker_reference_profile(
                        host.config,
                        image_binding=host.binding,
                        vllm_source=host.source,
                        pdl_enabled=enabled,
                    ):
                        self.assertIs(
                            matmul.allow_bf16_reduced_precision_reduction, True
                        )
                    self.assertIs(
                        matmul.allow_bf16_reduced_precision_reduction, previous
                    )

    def test_bf16_policy_is_bound_and_drift_rejected_at_observation_and_exit(self):
        for enabled in (False, True):
            for point in ("observe entry", "dispatch", "observe exit", "profile exit"):
                with (
                    self.subTest(pdl_enabled=enabled, point=point),
                    host_installation() as host,
                ):
                    matmul = host.torch.backends.cuda.matmul
                    matmul.allow_bf16_reduced_precision_reduction = True
                    with (
                        self.assertRaisesRegex(
                            reference_profile.ReferenceProfileError, "runtime"
                        ),
                        reference_profile.worker_reference_profile(
                            host.config,
                            image_binding=host.binding,
                            vllm_source=host.source,
                            pdl_enabled=enabled,
                        ) as profile,
                    ):
                        if point == "observe entry":
                            matmul.allow_bf16_reduced_precision_reduction = False
                        with profile.observe_norms():
                            if point == "dispatch":
                                matmul.allow_bf16_reduced_precision_reduction = False
                            host.ops["rms_norm"]("host-only dispatch")
                            if point == "observe exit":
                                matmul.allow_bf16_reduced_precision_reduction = False
                        if point == "profile exit":
                            matmul.allow_bf16_reduced_precision_reduction = False
                    self.assertIs(
                        profile.identity["runtime"][
                            "cuda_matmul_allow_bf16_reduced_precision_reduction"
                        ],
                        True,
                    )
                    self.assertIs(matmul.allow_bf16_reduced_precision_reduction, True)
                    self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                    self.assertTrue(matmul.allow_tf32)

    def test_partial_or_ignored_bf16_setter_rejects_entry_and_restores_caller(self):
        for failure in ("partial setter", "ignored setter"):
            with self.subTest(failure=failure), host_installation() as host:
                matmul = host.torch.backends.cuda.matmul
                state = SimpleNamespace(value=False)
                error = RuntimeError("BF16 setter failed after changing state")

                def set_reduction(
                    _, value, *, _failure=failure, _state=state, _error=error
                ):
                    if _failure == "partial setter" or value is False:
                        _state.value = value
                    if _failure == "partial setter" and value is True:
                        raise _error

                with patch.object(
                    type(matmul),
                    "allow_bf16_reduced_precision_reduction",
                    property(lambda _, _state=state: _state.value, set_reduction),
                ):
                    with (
                        self.assertRaises(RuntimeError) as caught,
                        reference_profile.worker_reference_profile(
                            host.config,
                            image_binding=host.binding,
                            vllm_source=host.source,
                            pdl_enabled=True,
                        ),
                    ):
                        self.fail("failed BF16 policy setter entered")
                    if failure == "partial setter":
                        self.assertIs(caught.exception, error)
                    else:
                        self.assertIsInstance(
                            caught.exception, reference_profile.ReferenceProfileError
                        )
                        self.assertIn("runtime", str(caught.exception))
                    self.assertIs(matmul.allow_bf16_reduced_precision_reduction, False)
                    self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                    self.assertTrue(matmul.allow_tf32)
                    self.assertIs(host.platform.is_arch_support_pdl(), False)
                    self.assertIs(host.dg.get_pdl(), False)
                    self.assertTrue(host.ir.torch_wrap)

    def test_profile_exit_rejects_fp32_policy_drift_and_restores_caller(self):
        mutations = {
            "precision": lambda h: h.torch.set_float32_matmul_precision("medium"),
            "TF32": lambda h: setattr(h.torch.backends.cuda.matmul, "allow_tf32", True),
            "env": lambda h: setattr(h.envs, "VLLM_FLOAT32_MATMUL_PRECISION", "high"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), host_installation() as host:
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError, "runtime"
                    ),
                    reference_profile.worker_reference_profile(
                        host.config, image_binding=host.binding, vllm_source=host.source
                    ),
                ):
                    mutate(host)
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)

    def test_non_highest_effective_environment_is_rejected_without_mutation(self):
        for precision in ("high", "medium"):
            with self.subTest(precision=precision), host_installation() as host:
                host.envs.VLLM_FLOAT32_MATMUL_PRECISION = precision
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError,
                        "VLLM_FLOAT32_MATMUL_PRECISION",
                    ),
                    reference_profile.worker_reference_profile(
                        host.config, image_binding=host.binding, vllm_source=host.source
                    ),
                ):
                    self.fail("non-baseline environment entered")
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)

    def test_fp32_policy_drift_is_rejected_before_native_dispatch(self):
        mutations = {
            "precision": lambda h: h.torch.set_float32_matmul_precision("medium"),
            "TF32": lambda h: setattr(h.torch.backends.cuda.matmul, "allow_tf32", True),
            "env": lambda h: setattr(h.envs, "VLLM_FLOAT32_MATMUL_PRECISION", "high"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), host_installation() as host:
                original = host.ops["rms_norm"].dispatch
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError, "runtime"
                    ),
                    reference_profile.worker_reference_profile(
                        host.config, image_binding=host.binding, vllm_source=host.source
                    ) as profile,
                    profile.observe_norms() as observations,
                ):
                    mutate(host)
                    host.ops["rms_norm"]("must not dispatch")
                self.assertEqual(len(observations), 1)
                self.assertIsNone(observations[0]["actual_provider"])
                self.assertFalse(observations[0]["pinned_implementation"])
                self.assertEqual(host.ops["rms_norm"].dispatch, original)
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)

    def test_partially_failed_precision_entry_restores_the_caller(self):
        with host_installation() as host:
            original = host.torch.set_float32_matmul_precision
            error = RuntimeError("precision setter failed after changing state")

            def partially_failing_setter(precision):
                original(precision)
                if precision == "highest":
                    raise error

            host.torch.set_float32_matmul_precision = partially_failing_setter
            with (
                self.assertRaises(RuntimeError) as caught,
                reference_profile.worker_reference_profile(
                    host.config, image_binding=host.binding, vllm_source=host.source
                ),
            ):
                self.fail("failed precision setter entered")
            self.assertIs(caught.exception, error)
            self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
            self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(host.ir.torch_wrap)

    def test_import_needs_neither_torch_nor_vllm(self):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; import reference_profile; "
                    "assert 'torch' not in sys.modules; assert 'vllm' not in sys.modules"
                ),
            ],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_settings_are_scoped_and_identity_stays_pending(self):
        with host_installation() as host:
            with reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile:
                self.assertFalse(host.ir.torch_wrap)
                self.assertEqual(
                    host.ops["rms_norm"].get_priority(), ["vllm_c", "native"]
                )
                identity = json.loads(json.dumps(profile.identity))
                self.assertIs(identity["full_layer_qualified"], False)
                self.assertEqual(
                    identity["attention_patch_qualification"]["status"], "pending"
                )
            self.assertTrue(host.ir.torch_wrap)
            self.assertEqual(host.ops["rms_norm"].get_priority(), ["native"])

    def test_observes_each_real_dispatch_without_replacing_the_result(self):
        for names in (
            ("rms_norm",),
            ("fused_add_rms_norm",),
            ("rms_norm", "fused_add_rms_norm"),
        ):
            with (
                self.subTest(names=names),
                host_installation() as host,
                reference_profile.worker_reference_profile(
                    host.config, image_binding=host.binding, vllm_source=host.source
                ) as profile,
            ):
                marker = object()
                with profile.observe_norms() as observations:
                    for name in names:
                        self.assertEqual(host.ops[name](marker), (marker,))
                self.assertEqual(
                    observations,
                    [
                        {
                            "op": name,
                            "actual_provider": "vllm_c",
                            "pinned_implementation": True,
                            "batch_invariant": False,
                        }
                        for name in names
                    ],
                )

    def test_fallback_is_rejected_and_partial_observations_survive_cleanup(self):
        with host_installation() as host:
            originals = {name: op.dispatch for name, op in host.ops.items()}
            with (
                self.assertRaisesRegex(
                    reference_profile.ReferenceProfileError, "provider"
                ),
                reference_profile.worker_reference_profile(
                    host.config, image_binding=host.binding, vllm_source=host.source
                ) as profile,
                profile.observe_norms() as observations,
            ):
                host.ops["rms_norm"]("first")
                host.ops["fused_add_rms_norm"].provider = "native"
                host.ops["fused_add_rms_norm"]("second")
            self.assertEqual(
                [row["actual_provider"] for row in observations], ["vllm_c", "native"]
            )
            self.assertEqual(
                {name: op.dispatch for name, op in host.ops.items()}, originals
            )
            self.assertTrue(host.ir.torch_wrap)
            self.assertEqual(host.ops["rms_norm"].get_priority(), ["native"])

    def test_empty_or_caught_failed_dispatch_cannot_close_an_observation(self):
        with (
            host_installation() as host,
            reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile,
        ):
            with (
                self.assertRaisesRegex(
                    reference_profile.ReferenceProfileError, "dispatch"
                ),
                profile.observe_norms(),
            ):
                pass
            with (
                self.assertRaisesRegex(
                    reference_profile.ReferenceProfileError, "dispatch"
                ),
                profile.observe_norms(),
            ):
                host.ops["rms_norm"].provider = "native"
                try:
                    host.ops["rms_norm"]("input")
                except reference_profile.ReferenceProfileError:
                    pass

    def test_runtime_or_requested_priority_mismatch_fails_before_installation(self):
        mutations = {
            "batch invariant": lambda h: setattr(h.envs, "VLLM_BATCH_INVARIANT", True),
            "configured TP": lambda h: setattr(
                h.config.parallel_config, "tensor_parallel_size", 2
            ),
            "actual TP": lambda h: setattr(h.distributed, "world_size", 2),
            "Torch version": lambda h: setattr(
                h.torch, "__version__", "another-version"
            ),
            "CUDA version": lambda h: setattr(h.torch.version, "cuda", "12.0"),
            "device": lambda h: setattr(
                h.torch.cuda, "get_device_capability", lambda *_: (9, 0)
            ),
            "dtype": lambda h: setattr(h.config.model_config, "dtype", "torch.float32"),
            "torch wrap": lambda h: setattr(
                h.config.compilation_config, "ir_enable_torch_wrap", True
            ),
            "priority": lambda h: setattr(
                h.config.kernel_config.ir_op_priority, "rms_norm", ["native"]
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), host_installation() as host:
                mutate(host)
                with (
                    self.assertRaises(reference_profile.ReferenceProfileError),
                    reference_profile.worker_reference_profile(
                        host.config, image_binding=host.binding, vllm_source=host.source
                    ),
                ):
                    self.fail("incompatible profile entered")
                self.assertTrue(host.ir.torch_wrap)
                self.assertEqual(host.ops["rms_norm"].get_priority(), ["native"])
                self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
                self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)

    def test_batch_change_during_a_call_is_rejected_before_native_math(self):
        with (
            host_installation() as host,
            self.assertRaisesRegex(reference_profile.ReferenceProfileError, "runtime"),
            reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile,
            profile.observe_norms(),
        ):
            host.envs.VLLM_BATCH_INVARIANT = True
            host.ops["rms_norm"]("input")

    def test_changed_binding_source_patch_or_native_library_fails_closed(self):
        for location in (
            "binding",
            "source",
            "installed",
            "native",
            "worker source",
            "worker installed",
            "DeepGEMM wrapper",
            "DeepGEMM native",
        ):
            with self.subTest(location=location), host_installation() as host:
                path = {
                    "binding": host.binding,
                    "source": host.source / "vllm/platforms/cuda.py",
                    "installed": host.site / "vllm/platforms/cuda.py",
                    "native": host.site / "vllm/_C_stable_libtorch.abi3.so",
                    "worker source": host.source / "vllm/v1/worker/gpu_worker.py",
                    "worker installed": host.site / "vllm/v1/worker/gpu_worker.py",
                    "DeepGEMM wrapper": host.site / "vllm/utils/deep_gemm.py",
                    "DeepGEMM native": Path(host.dg._C.__file__),
                }[location]
                path.write_bytes(path.read_bytes() + b"\nunknown-change\n")
                with (
                    self.assertRaisesRegex(
                        reference_profile.ReferenceProfileError, "source verification"
                    ),
                    reference_profile.worker_reference_profile(
                        host.config, image_binding=host.binding, vllm_source=host.source
                    ),
                ):
                    self.fail("changed installation entered")
                self.assertTrue(host.ir.torch_wrap)

    def test_same_provider_with_replaced_implementation_never_reaches_math(self):
        for replace in ("implementation", "function"):
            with self.subTest(replace=replace), host_installation() as host:
                math_calls = []

                def impostor(*args, _calls=math_calls, **kwargs):
                    _calls.append(args)
                    return args

                with reference_profile.worker_reference_profile(
                    host.config, image_binding=host.binding, vllm_source=host.source
                ) as profile:
                    with (
                        self.assertRaisesRegex(
                            reference_profile.ReferenceProfileError, "implementation"
                        ),
                        profile.observe_norms(),
                    ):
                        if replace == "implementation":
                            host.ops["rms_norm"].impls["vllm_c"] = SimpleNamespace(
                                provider="vllm_c", impl_fn=impostor
                            )
                        else:
                            host.ops["rms_norm"].impls["vllm_c"].impl_fn = impostor
                        host.ops["rms_norm"]("input")
                    self.assertEqual(math_calls, [])

    def test_actual_torch_wrap_must_match_the_scoped_profile(self):
        with (
            host_installation() as host,
            reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile,
            self.assertRaisesRegex(
                reference_profile.ReferenceProfileError, "torch wrap"
            ),
            profile.observe_norms(),
            host.ir.enable_torch_wrap(True),
        ):
            host.ops["rms_norm"]("input")

    def test_identity_is_detached_and_changed_source_cannot_reuse_it(self):
        from norm_oracle import oracle as pins

        with host_installation() as host:

            def identity():
                with reference_profile.worker_reference_profile(
                    host.config, image_binding=host.binding, vllm_source=host.source
                ) as profile:
                    attempted_approval = profile.identity
                    attempted_approval["full_layer_qualified"] = True
                    attempted_approval["kernel_config.ir_op_priority"][
                        "rms_norm"
                    ].clear()
                    self.assertIs(profile.identity["full_layer_qualified"], False)
                    self.assertEqual(
                        profile.identity["kernel_config.ir_op_priority"]["rms_norm"],
                        ["vllm_c", "native"],
                    )
                    return profile.identity

            first = identity()
            self.assertEqual(identity(), first)
            path = host.site / "vllm/platforms/cuda.py"
            path.write_bytes(
                path.read_bytes() + b"# a second host-only trust-root fixture\n"
            )
            with patch.dict(
                pins.INSTALLED_SOURCE_HASHES,
                {
                    "vllm/platforms/cuda.py": hashlib.sha256(
                        path.read_bytes()
                    ).hexdigest()
                },
            ):
                second = identity()
            self.assertNotEqual(first, second)
            self.assertEqual(
                first["sources"]["upstream_source_files"],
                second["sources"]["upstream_source_files"],
            )
            self.assertNotEqual(
                first["sources"]["installed_source_files"],
                second["sources"]["installed_source_files"],
            )

    def test_observer_cannot_reenter_a_closed_profile(self):
        # A prior caller may already have equivalent globals; scope closure
        # still matters and must not rely on a coincidental priority mismatch.
        with (
            host_installation() as host,
            host.config.kernel_config.ir_op_priority.set_priority(),
            host.ir.enable_torch_wrap(False),
        ):
            with reference_profile.worker_reference_profile(
                host.config, image_binding=host.binding, vllm_source=host.source
            ) as profile:
                pass
            with (
                self.assertRaisesRegex(
                    reference_profile.ReferenceProfileError, "closed"
                ),
                profile.observe_norms(),
            ):
                host.ops["rms_norm"]("input")

    def test_late_body_error_is_not_replaced_and_observation_is_not_a_pass(self):
        with host_installation() as host:
            error = RuntimeError("late native failure")
            original = host.ops["rms_norm"].dispatch
            with (
                self.assertRaises(RuntimeError) as caught,
                reference_profile.worker_reference_profile(
                    host.config, image_binding=host.binding, vllm_source=host.source
                ) as profile,
                profile.observe_norms() as observations,
            ):
                self.assertIs(
                    host.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                    True,
                )
                host.ops["rms_norm"]("input")
                raise error
            self.assertIs(caught.exception, error)
            self.assertEqual(len(observations), 1)
            self.assertNotIn("passed", observations[0])
            self.assertEqual(host.ops["rms_norm"].dispatch, original)
            self.assertTrue(host.ir.torch_wrap)
            self.assertEqual(host.torch.get_float32_matmul_precision(), "high")
            self.assertTrue(host.torch.backends.cuda.matmul.allow_tf32)
            self.assertIs(
                host.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                False,
            )


if __name__ == "__main__":
    unittest.main()
