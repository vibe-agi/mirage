"""Host-only contracts for the M=2 latent-BMM suffix observer."""

from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from target_batch_reference import latent_bmm_suffix as suffix


class _Storage:
    def __init__(self, size: int, pointer: int):
        self._size = size
        self._pointer = pointer

    def nbytes(self):
        return self._size

    def data_ptr(self):
        return self._pointer


class _Tensor:
    def __init__(self, shape, strides, storage_bytes, *, offset=0, pointer=4096):
        self.dtype = "torch.bfloat16"
        self.device = "cuda:0"
        self.shape = tuple(shape)
        self._strides = list(strides)
        self._offset = offset
        self._storage = _Storage(storage_bytes, pointer)

    def stride(self):
        return tuple(self._strides)

    def storage_offset(self):
        return self._offset

    def untyped_storage(self):
        return self._storage

    def data_ptr(self):
        return self._storage.data_ptr() + self._offset * 2

    def element_size(self):
        return 2

    def detach(self):
        return self

    def contiguous(self):
        return self

    def float(self):
        return self


def _boundary():
    values = {
        "q": _Tensor((64, 2, 192), (256, 16384, 1), 65536, pointer=4096),
        "uk": _Tensor(
            (64, 192, 512), (448, 1, 28672), 29360128, pointer=8192
        ),
        "q_output": _Tensor(
            (64, 2, 512), (1024, 512, 1), 131072, pointer=12288
        ),
        "value": _Tensor(
            (64, 2, 512), (512, 32768, 1), 131072, pointer=16384
        ),
        "uv": _Tensor(
            (64, 512, 256),
            (448, 28672, 1),
            29360128,
            offset=192,
            pointer=20480,
        ),
        "out": _Tensor(
            (64, 2, 256), (256, 16384, 1), 65536, pointer=24576
        ),
    }
    events = []

    def native(*args, **kwargs):
        events.append((args, kwargs))
        return kwargs.get("out", values["q_output"])

    torch = SimpleNamespace(
        bmm=native,
        _C=SimpleNamespace(_VariableFunctions=SimpleNamespace(bmm=native)),
        cuda=SimpleNamespace(synchronize=lambda: events.append("sync")),
    )
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(W_UK_T=values["uk"], W_UV=values["uv"])
    )
    return torch, layer, values, events


def _fake_capture(_torch, role, _value, metadata):
    logical = {
        "raw": b"logical",
        "dtype": "BF16",
        "shape": list(metadata["shape"]),
        "element_strides": suffix._contiguous_strides(list(metadata["shape"])),
        "actual_view": suffix._public_view(metadata),
    }
    storage = {
        "raw": b"storage",
        "dtype": "U8",
        "shape": [metadata["storage_bytes"]],
        "element_strides": [1],
        "actual_view": {"storage_bytes": metadata["storage_bytes"]},
    }
    return {role + "_logical": logical, role + "_storage": storage}


class LatentBmmSuffixTest(unittest.TestCase):
    def test_known_views_and_unknown_valid_output_layouts_are_bounded(self):
        _, _, values, _ = _boundary()
        q = suffix._tensor_metadata(
            values["q"],
            [64, 2, 192],
            "q",
            strides=[256, 16384, 1],
            offset=0,
            storage_bytes=65536,
        )
        self.assertEqual(q["storage_bytes"], 65536)
        output = suffix._tensor_metadata(
            values["q_output"], [64, 2, 512], "q output"
        )
        self.assertEqual(output["element_strides"], [1024, 512, 1])
        wrong_capacity = _Tensor((64, 2, 192), (256, 16384, 1), 65538)
        with self.assertRaisesRegex(suffix.LatentBmmSuffixError, "capacity"):
            suffix._tensor_metadata(
                wrong_capacity,
                [64, 2, 192],
                "q",
                strides=[256, 16384, 1],
                offset=0,
                storage_bytes=65536,
            )

        mutations = (
            ("shape", lambda value: setattr(value, "shape", (64, 1, 192))),
            ("overlaps", lambda value: setattr(value, "_strides", [1, 1, 1])),
            (
                "exceeds storage",
                lambda value: setattr(value._storage, "_size", 2),
            ),
            (
                "pointer identity",
                lambda value: setattr(value._storage, "_pointer", 0),
            ),
        )
        for label, mutate in mutations:
            with self.subTest(label=label):
                value = _Tensor((64, 2, 192), (256, 16384, 1), 65536)
                mutate(value)
                with self.assertRaisesRegex(suffix.LatentBmmSuffixError, label):
                    suffix._tensor_metadata(value, [64, 2, 192], label)

    def test_capture_pair_emits_logical_and_complete_storage_records(self):
        value = _Tensor((2, 2), (2, 1), 8)
        metadata = suffix._tensor_metadata(value, [2, 2], "small")

        class StorageView:
            device = "cuda:0"

            def set_(self, storage, offset, shape, strides):
                self.storage, self.offset = storage, offset
                self.shape, self.strides = shape, strides
                return self

        class BoolValue:
            def all(self):
                return self

            def item(self):
                return True

        torch = SimpleNamespace(
            uint8="uint8",
            empty=lambda *_args, **_kwargs: StorageView(),
            isfinite=lambda _value: BoolValue(),
        )
        with patch.object(
            suffix.norm.batch,
            "_raw",
            side_effect=lambda item: b"S" * 8
            if isinstance(item, StorageView)
            else b"L" * 8,
        ):
            result = suffix._capture_pair(torch, "bmm_small", value, metadata)
        self.assertEqual(set(result), {"bmm_small_logical", "bmm_small_storage"})
        self.assertEqual(result["bmm_small_logical"]["raw"], b"L" * 8)
        self.assertEqual(result["bmm_small_storage"]["raw"], b"S" * 8)
        self.assertEqual(result["bmm_small_storage"]["shape"], [8])

    def test_observer_keeps_original_calls_and_never_reads_value_out_before(self):
        torch, layer, value, events = _boundary()
        original = torch.bmm
        stderr = io.StringIO()
        facts = {"configured_cublas_workspace_bytes": 33554432}
        call_sites = iter(
            (
                {"function": "forward", "line": 1},
                {"function": "_sparse_indexer_and_attn", "line": 2},
            )
        )
        environment = patch.dict(os.environ, suffix._LOGGER_ENVIRONMENT, clear=True)
        with (
            environment,
            patch.object(suffix, "_capture_pair", side_effect=_fake_capture),
            patch.object(suffix, "_blas_facts", return_value=facts),
            patch.object(suffix, "_call_site", side_effect=lambda _name: next(call_sites)),
            patch.object(suffix, "_mapped_libraries", return_value={"bound": True}),
            patch.object(suffix, "_file_sha", return_value="a" * 64),
            redirect_stderr(stderr),
            suffix.observe_latent_bmms(torch, layer) as extra,
        ):
            self.assertIs(torch.bmm(value["q"], value["uk"]), value["q_output"])
            self.assertIs(
                torch.bmm(value["value"], value["uv"], out=value["out"]),
                value["out"],
            )
        self.assertIs(torch.bmm, original)
        self.assertEqual(len(extra["captures"]), 12)
        self.assertTrue(all(role.startswith("bmm_") for role in extra["captures"]))
        self.assertFalse(any("before" in role for role in extra["captures"]))
        calls = extra["evidence"]["calls"]
        self.assertEqual(
            [row["operation"] for row in calls],
            ["q_latent_bmm", "value_latent_bmm"],
        )
        self.assertIsNone(calls[0]["out_before"])
        self.assertEqual(calls[1]["out_before"]["shape"], [64, 2, 256])
        self.assertTrue(calls[1]["returned_is_out"])
        self.assertEqual(
            calls[0]["cublas_operand_mapping"],
            {"A": "weight", "B": "input", "C": "output"},
        )
        self.assertEqual(
            set(calls[0]["argument_pointers"]), {"input", "weight", "output"}
        )
        self.assertEqual(
            set(calls[0]["argument_pointers"]["input"]),
            {"device_pointer", "storage_pointer", "object_id"},
        )
        self.assertEqual(
            [event for event in events if isinstance(event, tuple)],
            [
                ((value["q"], value["uk"]), {}),
                ((value["value"], value["uv"]), {"out": value["out"]}),
            ],
        )
        self.assertEqual(
            stderr.getvalue().splitlines(),
            [
                "MIRAGE_LATENT_BMM_M2_Q_BEGIN",
                "MIRAGE_LATENT_BMM_M2_Q_END",
                "MIRAGE_LATENT_BMM_M2_VALUE_BEGIN",
                "MIRAGE_LATENT_BMM_M2_VALUE_END",
            ],
        )

    def test_wrong_out_and_failures_restore_torch_bmm(self):
        for case, expected in (
            ("missing", "out contract"),
            ("wrong-out", "out object/view identity"),
            ("body", "body"),
        ):
            with self.subTest(case=case):
                torch, layer, value, _ = _boundary()
                original = torch.bmm
                if case == "wrong-out":
                    torch.bmm = lambda *_args, **kwargs: (
                        _Tensor(
                            (64, 2, 256),
                            (256, 16384, 1),
                            65536,
                            pointer=32768,
                        )
                        if kwargs
                        else value["q_output"]
                    )
                    torch._C._VariableFunctions.bmm = torch.bmm
                    original = torch.bmm
                with (
                    patch.dict(os.environ, suffix._LOGGER_ENVIRONMENT, clear=True),
                    patch.object(suffix, "_capture_pair", side_effect=_fake_capture),
                    patch.object(suffix, "_blas_facts", return_value={}),
                    patch.object(suffix, "_call_site", return_value={}),
                    patch.object(suffix, "_mapped_libraries", return_value={}),
                    patch.object(suffix, "_file_sha", return_value="a" * 64),
                    redirect_stderr(io.StringIO()),
                    self.assertRaisesRegex(suffix.LatentBmmSuffixError, expected),
                    suffix.observe_latent_bmms(torch, layer),
                ):
                    torch.bmm(value["q"], value["uk"])
                    if case == "body":
                        raise suffix.LatentBmmSuffixError("body")
                    torch.bmm(
                        value["value"],
                        value["uv"],
                        **({} if case == "missing" else {"out": value["out"]}),
                    )
                self.assertIs(torch.bmm, original)

    def test_run_sets_logger_before_delegating_without_importing_gpu_modules(self):
        args = SimpleNamespace()
        receipt = {"status": "reference-complete", "extra_observation": {"call_count": 2}}
        imported = []
        original_import = __import__

        def guarded(name, *values, **keywords):
            imported.append(name)
            if name.split(".", 1)[0] in {"torch", "vllm"}:
                raise AssertionError("GPU module imported by thin CLI")
            return original_import(name, *values, **keywords)

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(suffix.norm, "run", return_value=receipt) as delegated,
            patch("builtins.__import__", side_effect=guarded),
        ):
            self.assertIs(suffix.run(args), receipt)
            self.assertEqual(
                {name: os.environ[name] for name in suffix._LOGGER_ENVIRONMENT},
                suffix._LOGGER_ENVIRONMENT,
            )
        delegated.assert_called_once_with(
            args, extra_observer=suffix.observe_latent_bmms
        )
        self.assertFalse(any(name.split(".", 1)[0] in {"torch", "vllm"} for name in imported))

    def test_cli_uses_the_norm_rope_arguments_and_one_status_line(self):
        receipt = {"status": "reference-complete", "extra_observation": {"call_count": 2}}
        argv = [suffix.__file__]
        for name in (
            "source",
            "vllm-source",
            "image-binding",
            "reference-a",
            "reference-b",
            "output",
        ):
            argv.extend(("--" + name, "/tmp/" + name))
        stdout = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch.object(suffix, "run", return_value=receipt) as run,
            redirect_stdout(stdout),
        ):
            self.assertEqual(suffix.main(), 0)
        self.assertEqual(stdout.getvalue(), "status=reference-complete bmm_calls=2\n")
        parsed = run.call_args.args[0]
        self.assertEqual(parsed.reference_a, Path("/tmp/reference-a"))
        self.assertEqual(parsed.vllm_source, Path("/tmp/vllm-source"))

    def test_source_does_not_import_historical_probe_stack(self):
        source = Path(suffix.__file__).read_text()
        for forbidden in (
            "import latent_bmm_probe",
            "import kw_probe",
            "import bridge_fixture",
            "import freezer",
        ):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
