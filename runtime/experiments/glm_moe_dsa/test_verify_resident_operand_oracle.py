import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import verify_resident_operand_oracle as oracle
from verify_resident_operand_oracle import (
    _CONFIG_SHA256,
    _INDEX_SHA256,
    _LAYOUT_SHA256,
    _MEMORY_CEILING_BYTES,
    _MODEL_ID,
    _REFERENCE_IMAGE,
    _REFERENCE_IMAGE_ID,
    _REVISION,
    ResidentOperandOracleError,
    _mla_native_layout,
    _native_parameter_name,
    _validate_oracle_binding,
)

from mirage.inspection import TensorRecord

_SPEC = importlib.util.spec_from_file_location(
    "resident_oracle_package_fixture",
    Path(__file__).resolve().parents[3] / "tests/test_model_package.py",
)
assert _SPEC is not None and _SPEC.loader is not None
package_fixture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(package_fixture)


def _published_package(root: Path) -> dict[str, object]:
    """Reuse the real portable-package fixture; never pretend it is official."""
    fixture = package_fixture._build_package(root)
    names = {
        "embedding": "resident.embedding.weight",
        "router": "resident.layer.0.input_norm.gamma",
        "norm": "resident.layer.0.post_attention_norm.gamma",
        "lm_head": "resident.layer.1.input_norm.gamma",
    }
    for operand in fixture["plan"]["resident_operands"]:
        operand["view_id"] = names[operand["view_id"]]
    for node in fixture["plan"]["nodes"]:
        node["resident_views"] = [names[name] for name in node["resident_views"]]
    for view in fixture["resident"]["views"]:
        view["view_id"] = names[view["view_id"]]
    _publish_metadata(root, fixture)
    return fixture


def _publish_metadata(root: Path, fixture: dict[str, object]) -> str:
    plan_sha = package_fixture._write_json(root / "plan.json", fixture["plan"])
    fixture["resident"]["plan_sha256"] = plan_sha
    resident_sha = package_fixture._write_json(
        root / "resident/index.json", fixture["resident"]
    )
    fixture["model"]["plan"]["index_sha256"] = plan_sha
    fixture["model"]["resident"]["index_sha256"] = resident_sha
    return package_fixture._write_json(root / "model.index.json", fixture["model"])


class PublishedResidentLayerTests(unittest.TestCase):
    def test_finalizer_rejects_same_name_from_wrong_file_or_unreviewed_bytes(
        self,
    ) -> None:
        def process_weights_after_loading():
            raise AssertionError("host source verification must never call native math")

        process_weights_after_loading.__module__ = (
            "vllm.model_executor.model_loader.utils"
        )
        process_weights_after_loading.__qualname__ = "process_weights_after_loading"
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with self.assertRaisesRegex(ResidentOperandOracleError, "callable"):
                oracle._finalizer_source(root, root, process_weights_after_loading)
            path = root / oracle._FINALIZER_FILE
            path.parent.mkdir(parents=True)
            payload = "def process_weights_after_loading():\n    raise AssertionError('must not run')\n"
            path.write_text(payload)
            spec = importlib.util.spec_from_file_location(
                "vllm.model_executor.model_loader.utils", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with self.assertRaisesRegex(ResidentOperandOracleError, "source hash"):
                oracle._finalizer_source(
                    root, root, module.process_weights_after_loading
                )

    def test_source_provenance_is_checked_against_actual_source_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "weights.bin").write_bytes(b"-DATA+")
            name = "model.layers.0.input_layernorm.weight"
            record = TensorRecord(
                name, "weights.bin", 1, 4, "BF16", (2,), "other", None
            )
            inspection = SimpleNamespace(
                tensor_records=(record,), shard_file_bytes={"weights.bin": 6}
            )
            source = {
                "name": name,
                "shard": "weights.bin",
                "offset": 1,
                "length": 4,
                "sha256": package_fixture._sha(b"DATA"),
            }
            view = {"view_id": "resident.layer.0.input_norm.gamma", "sources": [source]}
            self.assertEqual(
                oracle._package_source_provenance(root, inspection, [view], 0),
                [{**source, "dtype": "BF16", "shape": [2]}],
            )
            for changes in (
                {"sha256": "0" * 64},
                {"offset": 2},
                {"length": 2},
                {"name": "model.layers.1.input_layernorm.weight"},
            ):
                with (
                    self.subTest(changes=changes),
                    self.assertRaises(ResidentOperandOracleError),
                ):
                    oracle._package_source_provenance(
                        root,
                        inspection,
                        [{**view, "sources": [{**source, **changes}]}],
                        0,
                    )

    def test_external_root_precedes_payload_reads_and_rejects_broken_tree(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _published_package(root)
            (root / "resident/resident.pack").unlink()
            with (
                self.assertRaisesRegex(
                    ResidentOperandOracleError, "external Model root"
                ),
                oracle._verified_package(root, "0" * 64),
            ):
                self.fail("must not enter with an unbound root")
        for mutation in ("pack", "descriptor", "missing-view", "traversal"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                fixture = _published_package(root)
                if mutation == "pack":
                    (root / "resident/resident.pack").write_bytes(b"BADD" * 4)
                elif mutation == "descriptor":
                    fixture["resident"]["views"][1]["dtype"] = "int16"
                elif mutation == "missing-view":
                    fixture["resident"]["views"].pop()
                else:
                    fixture["model"]["plan"]["relative_path"] = "inner/../plan.json"
                digest = _publish_metadata(root, fixture)
                with (
                    self.assertRaises(ResidentOperandOracleError),
                    oracle._verified_package(root, digest),
                ):
                    self.fail("must not enter with a broken identity tree")

    def test_official_entry_rejects_fixture_target_before_importing_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _published_package(root)
            kwargs = {
                "package_root": root,
                "expected_model_root_sha256": oracle._file_sha256(
                    root / "model.index.json"
                ),
                "model_root": root / "absent-checkpoint",
                "layer_id": 0,
                "vllm_source": root / "absent-source",
                "image_binding": root / "absent-binding",
                "container_image": _REFERENCE_IMAGE,
                "container_image_id": _REFERENCE_IMAGE_ID,
            }
            with patch.dict(sys.modules, {"torch": None, "vllm": None}):
                with self.assertRaisesRegex(ResidentOperandOracleError, "Target"):
                    oracle.verify_resident_package_layer(**kwargs)
                for field, value in (
                    ("container_image_id", "sha256:" + "0" * 64),
                    ("memory_ceiling_bytes", True),
                    ("layer_id", True),
                ):
                    with (
                        self.subTest(field=field),
                        self.assertRaises(ResidentOperandOracleError),
                    ):
                        oracle.verify_resident_package_layer(**{**kwargs, field: value})

    def test_bound_view_range_read_does_not_claim_all_layer_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _published_package(root)
            digest = oracle._file_sha256(root / "model.index.json")
            with oracle._verified_package(root, digest) as (package, read_view):
                self.assertEqual(len(package["views"]), 4)
                self.assertEqual(
                    read_view("resident.embedding.weight", offset=2, length=2), b"AA"
                )
                self.assertNotIn("all_layer_views_compared", package)
                for offset, length in (
                    (True, 2),
                    (0, True),
                    (-1, 2),
                    (4, 1),
                    (3, 2),
                    (0, 0),
                    (0, -1),
                    (0, 1.0),
                ):
                    with (
                        self.subTest(offset=offset, length=length),
                        self.assertRaises(ResidentOperandOracleError),
                    ):
                        read_view(
                            "resident.embedding.weight", offset=offset, length=length
                        )

    def test_returned_metadata_cannot_redirect_or_widen_a_bound_view(self) -> None:
        for mutation in ("redirect", "widen", "hash", "clear"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                _published_package(root)
                digest = oracle._file_sha256(root / "model.index.json")
                with oracle._verified_package(root, digest) as (package, read_view):
                    views = {row["view_id"]: row for row in package["views"]}
                    identifier = "resident.layer.0.input_norm.gamma"
                    target = views[identifier]
                    if mutation == "redirect":
                        donor = views["resident.layer.0.post_attention_norm.gamma"]
                        target.update(offset=donor["offset"], sha256=donor["sha256"])
                    elif mutation == "widen":
                        target.update(
                            length=8, sha256=package_fixture._sha(b"BBBBCCCC")
                        )
                        with self.assertRaises(ResidentOperandOracleError):
                            read_view(identifier, length=8)
                    elif mutation == "hash":
                        target["sha256"] = "0" * 64
                    else:
                        target.clear()
                    self.assertEqual(read_view(identifier), b"BBBB")

    def test_metadata_growth_during_final_hash_cannot_publish_success(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _published_package(root)
            target = root / "plan.json"
            target_identity = (target.stat().st_dev, target.stat().st_ino)
            digest = oracle._file_sha256(root / "model.index.json")
            pread = os.pread
            grew = False

            def append_after_read(fd, size, offset):
                nonlocal grew
                result = pread(fd, size, offset)
                info = os.fstat(fd)
                if not grew and (info.st_dev, info.st_ino) == target_identity:
                    grew = True
                    with target.open("ab") as stream:
                        stream.write(b"trailing-invalid-json")
                return result

            guard = patch("os.pread", side_effect=append_after_read)
            self.addCleanup(guard.stop)
            with (
                self.assertRaisesRegex(ResidentOperandOracleError, "changed"),
                oracle._verified_package(root, digest),
            ):
                guard.start()
                # Only the context's post-verification runs under the OS fault.
            guard.stop()
            self.assertTrue(grew)

    def test_native_comparison_requires_cuda_dtype_shape_stride_and_exact_bytes(
        self,
    ) -> None:
        payload = b"\x80\x3f\x00\x40"
        operand = {
            "view_id": "resident.layer.0.input_norm.gamma",
            "shape": [2],
            "element_strides": [1],
            "dtype": "bf16",
            "element_bytes": 2,
            "bytes": 4,
        }

        def tensor(**changes):
            values = {
                "shape": [2],
                "strides": [1],
                "dtype": "torch.bfloat16",
                "element_bytes": 2,
                "device": "cuda",
                "payload": payload,
            }
            values.update(changes)
            native = SimpleNamespace(
                shape=values["shape"],
                dtype=values["dtype"],
                device=SimpleNamespace(type=values["device"]),
            )
            native.detach = lambda: native
            native.stride = lambda: values["strides"]
            native.storage_offset = lambda: 0
            native.element_size = lambda: values["element_bytes"]
            native.view = lambda _: native
            native.cpu = lambda: native
            native.numpy = lambda: SimpleNamespace(tobytes=lambda: values["payload"])
            return native

        torch = SimpleNamespace(
            uint8="torch.uint8", as_strided=lambda value, *_args, **_kwargs: value
        )
        with patch.dict(sys.modules, {"torch": torch}):
            result = oracle._compare_native_operand(tensor(), operand, payload, None)
            self.assertTrue(result["byte_exact"])
            self.assertEqual(result["sha256"], package_fixture._sha(payload))
            for changes in (
                {"dtype": "torch.int16"},
                {"device": "cpu"},
                {"element_bytes": 1},
                {"shape": [1, 2]},
                {"strides": [2]},
                {"payload": b"BAD!"},
                {"payload": payload + b"\x00"},
            ):
                with (
                    self.subTest(changes=changes),
                    self.assertRaises(ResidentOperandOracleError),
                ):
                    oracle._compare_native_operand(
                        tensor(**changes), operand, payload, None
                    )

    def test_no_success_after_partial_reads_or_late_package_changes(self) -> None:
        for mutation in ("partial", "root", "unselected-pack-bytes"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                _published_package(root)
                digest = oracle._file_sha256(root / "model.index.json")
                with (
                    self.assertRaises(ResidentOperandOracleError),
                    oracle._verified_package_layer(root, digest, layer_id=0) as (
                        _,
                        read_view,
                    ),
                ):
                    read_view("resident.layer.0.input_norm.gamma")
                    if mutation != "partial":
                        read_view("resident.layer.0.post_attention_norm.gamma")
                    if mutation == "root":
                        with (root / "model.index.json").open("ab") as stream:
                            stream.write(b" ")
                    elif mutation == "unselected-pack-bytes":
                        with (root / "resident/resident.pack").open("r+b") as stream:
                            stream.write(b"Z")

    def test_rejects_symlinks_in_package_root_metadata_and_packs(self) -> None:
        for relative in (
            ".",
            "model.index.json",
            "plan.json",
            "resident",
            "resident/resident.pack",
            "experts/node-a/experts.pack",
        ):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as raw:
                root = Path(raw) / "package"
                _published_package(root)
                digest = oracle._file_sha256(root / "model.index.json")
                original = root if relative == "." else root / relative
                moved = original.with_name(original.name + ".real")
                original.rename(moved)
                original.symlink_to(moved.name)
                with (
                    self.assertRaisesRegex(ResidentOperandOracleError, "symlink"),
                    oracle._verified_package_layer(root, digest, layer_id=0) as (
                        _,
                        read_view,
                    ),
                ):
                    read_view("resident.layer.0.input_norm.gamma")
                    read_view("resident.layer.0.post_attention_norm.gamma")

    def test_static_fifo_files_are_rejected_without_blocking_package_reads(
        self,
    ) -> None:
        # Isolate the deadline: a regression must not hang the host test runner.
        code = f"""
import sys
sys.path[:] = {sys.path!r}
from pathlib import Path
import verify_resident_operand_oracle as oracle
try:
    with oracle._verified_package(Path(sys.argv[1]), sys.argv[2]):
        pass
except oracle.ResidentOperandOracleError as error:
    print(error)
else:
    raise AssertionError('non-regular Package file entered')
"""
        for relative in (
            "model.index.json",
            "plan.json",
            "resident/index.json",
            "resident/resident.pack",
            "experts/node-a/index.json",
            "experts/node-a/experts.pack",
        ):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                _published_package(root)
                digest = oracle._file_sha256(root / "model.index.json")
                path = root / relative
                path.rename(path.with_name(path.name + ".regular"))
                os.mkfifo(path)
                result = subprocess.run(
                    [sys.executable, "-B", "-c", code, str(root), digest],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("regular file", result.stdout)

    def test_fifo_swapped_in_at_open_is_rejected_by_shared_package_entry(self) -> None:
        # Both the Oracle's layer reader and QKV's whole-Package reader use this
        # entry. Replace the file only at the OS open, after path admission.
        code = f"""
import io, os, sys
sys.path[:] = {sys.path!r}
from pathlib import Path
from unittest.mock import patch
import verify_resident_operand_oracle as oracle
root, digest, relative, mode, phase = sys.argv[1:]
target = Path(root).resolve() / relative
swapped = False
entered = False
def substitute(original, path, *args, **kwargs):
    global swapped
    trigger = (target.parent / 'resident/resident.pack'
               if phase == 'pack-open' else target)
    if (not swapped and (phase in ('open', 'pack-open') or entered)
            and not isinstance(path, int) and Path(path) == trigger):
        swapped = True
        target.rename(target.with_name(target.name + '.before-fifo'))
        os.mkfifo(target)
    return original(path, *args, **kwargs)
os_open, io_open = os.open, io.open
with patch('os.open', lambda *a, **kw: substitute(os_open, *a, **kw)), \\
     patch('io.open', lambda *a, **kw: substitute(io_open, *a, **kw)):
    try:
        context = (oracle._verified_package_layer(Path(root), digest, layer_id=0)
                   if mode == 'resident' else oracle._verified_package(Path(root), digest))
        with context as (package, read):
            entered = True
            if phase in ('open', 'pack-open'):
                raise AssertionError('swapped FIFO was admitted')
            for view in package['views']:
                read(view['view_id'])
        raise AssertionError('metadata recheck admitted swapped FIFO')
    except oracle.ResidentOperandOracleError as error:
        assert swapped and 'regular file' in str(error), str(error)
"""
        for mode in ("resident", "qkv"):
            for relative in (
                "model.index.json",
                "plan.json",
                "resident/index.json",
                "resident/resident.pack",
                "experts/node-a/index.json",
                "experts/node-a/experts.pack",
            ):
                phases = (
                    ("open", "recheck") if relative.endswith(".json") else ("open",)
                )
                if relative == "plan.json":
                    phases += ("pack-open",)
                for phase in phases:
                    with (
                        self.subTest(mode=mode, relative=relative, phase=phase),
                        tempfile.TemporaryDirectory() as raw,
                    ):
                        root = Path(raw)
                        _published_package(root)
                        digest = oracle._file_sha256(root / "model.index.json")
                        result = subprocess.run(
                            [
                                sys.executable,
                                "-B",
                                "-c",
                                code,
                                str(root),
                                digest,
                                relative,
                                mode,
                                phase,
                            ],
                            capture_output=True,
                            text=True,
                            timeout=2,
                            check=False,
                        )
                        self.assertEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )

    def test_reads_every_selected_view_from_bound_pack_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _published_package(root)
            expected = oracle._file_sha256(root / "model.index.json")
            with oracle._verified_package_layer(root, expected, layer_id=0) as (
                package,
                read_view,
            ):
                self.assertEqual(
                    package["verification"]["model_index_sha256"], expected
                )
                self.assertEqual(
                    [row["view_id"] for row in package["views"]],
                    [
                        "resident.layer.0.input_norm.gamma",
                        "resident.layer.0.post_attention_norm.gamma",
                    ],
                )
                self.assertEqual(
                    package["excludedGlobalViews"], ["resident.embedding.weight"]
                )
                self.assertEqual(
                    package["excludedOtherLayerViews"],
                    ["resident.layer.1.input_norm.gamma"],
                )
                self.assertEqual(
                    read_view("resident.layer.0.input_norm.gamma"), b"BBBB"
                )
                self.assertEqual(
                    read_view("resident.layer.0.post_attention_norm.gamma"), b"CCCC"
                )
                with self.assertRaises(ResidentOperandOracleError):
                    read_view("resident.layer.1.input_norm.gamma")


class ResidentOperandOracleBindingTests(unittest.TestCase):
    def _binding(self) -> dict[str, object]:
        return {
            "model_id": _MODEL_ID,
            "revision": _REVISION,
            "config_sha256": _CONFIG_SHA256,
            "index_sha256": _INDEX_SHA256,
            "layout_sha256": _LAYOUT_SHA256,
            "container_image": _REFERENCE_IMAGE,
            "container_image_id": _REFERENCE_IMAGE_ID,
            "memory_ceiling_bytes": _MEMORY_CEILING_BYTES,
        }

    def test_accepts_only_the_pinned_target_image_and_gate(self) -> None:
        _validate_oracle_binding(**self._binding())

    def test_rejects_each_mutable_authority(self) -> None:
        mutations = {
            "model_id": "other/model",
            "revision": "0" * 40,
            "config_sha256": "0" * 64,
            "index_sha256": "0" * 64,
            "layout_sha256": "0" * 64,
            "container_image": "other:image",
            "container_image_id": "sha256:" + "0" * 64,
            "memory_ceiling_bytes": _MEMORY_CEILING_BYTES + 1,
        }
        for field, value in mutations.items():
            binding = self._binding()
            binding[field] = value
            with (
                self.subTest(field=field),
                self.assertRaises(ResidentOperandOracleError),
            ):
                _validate_oracle_binding(**binding)

    def test_mla_mapping_freezes_pinned_native_views_and_materialization(self) -> None:
        spec = SimpleNamespace(
            attention_heads=64,
            qk_nope_head_dim=192,
            value_head_dim=256,
            kv_lora_rank=512,
        )
        self.assertEqual(
            _native_parameter_name("resident.layer.3.w_uk_t"),
            "model.layers.3.self_attn.W_UK_T",
        )
        self.assertEqual(
            _native_parameter_name("resident.layer.3.w_uv"),
            "model.layers.3.self_attn.W_UV",
        )
        self.assertEqual(_mla_native_layout("w_uk_t", spec), ([448, 1, 28672], 0))
        self.assertEqual(_mla_native_layout("w_uv", spec), ([448, 28672, 1], 192))

    def test_mla_mapping_rejects_unknown_factor_role(self) -> None:
        spec = SimpleNamespace(
            attention_heads=64,
            qk_nope_head_dim=192,
            value_head_dim=256,
            kv_lora_rank=512,
        )
        with self.assertRaisesRegex(ResidentOperandOracleError, "unknown MLA"):
            _mla_native_layout("other", spec)

    def test_rejects_nonpositive_memory_ceiling(self) -> None:
        for value in (0, -1):
            binding = self._binding()
            binding["memory_ceiling_bytes"] = value
            with (
                self.subTest(value=value),
                self.assertRaises(ResidentOperandOracleError),
            ):
                _validate_oracle_binding(**binding)


if __name__ == "__main__":
    unittest.main()
