"""HOST-ONLY control/file fixtures; these tests are not native CUDA evidence."""
from __future__ import annotations

import unittest
import tempfile
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from full_generation_reference.capture import generate, load_input, load_raw, save_raw, reattach_caches
from full_generation_reference.capture import validate_blas_configuration


class FrozenBlasTests(unittest.TestCase):
    def test_old_actual_policy_is_required_not_only_unchanged_initialization(self):
        # Literal copy of the authenticated ffb41 pair's actual observations,
        # not a simulated native measurement or a requested policy mutation.
        actual = {
            "allow_bf16_reduced_precision_reduction": True, "allow_tf32": False,
            "configured_cublas_workspace_bytes": 33554432,
            "configured_cublaslt_workspace_bytes": 1048576,
            "environment": dict.fromkeys(("CUBLASLT_WORKSPACE_SIZE", "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "TORCH_BLAS_PREFER_CUBLASLT", "TORCH_CUBLASLT_UNIFIED_WORKSPACE")),
            "float32_matmul_precision": "highest", "preferred_library": "_BlasBackend.Cublas",
            "workspace_values_are_not_algorithm_requirements": True,
        }
        validate_blas_configuration(actual)
        for key, replacement in (("configured_cublas_workspace_bytes", 0),
                                 ("allow_tf32", 0), ("preferred_library", "_BlasBackend.Cublaslt")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "frozen BLAS"):
                validate_blas_configuration({**actual, key: replacement})
        changed = {**actual, "environment": {**actual["environment"], "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}}
        with self.assertRaisesRegex(ValueError, "frozen BLAS"):
            validate_blas_configuration(changed)


class GenerationControlTests(unittest.TestCase):
    def test_empty_finished_or_inconsistent_boundary_never_calls_forward(self):
        request = {"prompt_ids": [5], "eos_ids": [2], "max_new_tokens": 2, "max_positions": 128}
        initial = {"generated_ids": [7], "prefill_steps": 1, "decode_steps": 0,
                   "next_position": 1, "stop_reason": "not_finished", "complete": False,
                   "steps": [{"position": 0, "input_token": 5, "phase": "prefill", "greedy": 7}]}
        calls = []
        for changed in ({**initial, "steps": []}, {**initial, "complete": True},
                        {**initial, "next_position": 2}, {**initial, "generated_ids": [8]},
                        {**initial, "prefill_steps": True},
                        {**initial, "steps": [{"position": 0, "input_token": 5, "phase": "prefill", "greedy": 2}]}):
            with self.subTest(boundary=changed), self.assertRaises(ValueError):
                generate(request, lambda *args: calls.append(args) or 8, vocab_size=16, initial=changed)
        self.assertEqual(calls, [])

    def test_resume_continues_unconsumed_prompt_without_replaying_completed_forward(self):
        request = {"prompt_ids": [5, 6], "eos_ids": [2],
                   "max_new_tokens": 2, "max_positions": 128}
        initial = {"generated_ids": [], "prefill_steps": 1, "decode_steps": 0,
                   "next_position": 1, "stop_reason": "not_finished", "complete": False,
                   "steps": [{"position": 0, "input_token": 5, "phase": "prefill", "greedy": 2}]}
        calls, answers = [], iter([7, 8])

        def external_forward(*args):
            calls.append(args)
            return next(answers)

        result = generate(request, external_forward, vocab_size=16, initial=initial)
        self.assertEqual(calls, [(1, 6, "prefill"), (2, 7, "decode")])
        self.assertEqual((result["generated_ids"], result["next_position"]), ([7, 8], 3))
        self.assertEqual(initial["next_position"], 1)

    def test_final_prompt_eos_stops_without_a_decode_forward(self):
        calls, answers = [], iter([9, 2])
        request = {"prompt_ids": [5, 6], "eos_ids": [2],
                   "max_new_tokens": 16, "max_positions": 128}

        def external_forward(*args):
            calls.append(args)
            return next(answers)

        result = generate(request, external_forward, vocab_size=16)
        self.assertEqual(calls, [(0, 5, "prefill"), (1, 6, "prefill")])
        self.assertEqual((result["generated_ids"], result["decode_steps"], result["stop_reason"]), ([2], 0, "eos"))

    def test_invalid_requests_never_call_external_forward_and_bad_greedy_is_not_completed(self):
        request = {"prompt_ids": [5], "eos_ids": [2],
                   "max_new_tokens": 1, "max_positions": 128}
        calls = []
        for changed in ({**request, "unknown": 0}, {**request, "prompt_ids": [True]},
                        {**request, "max_new_tokens": 129}, {**request, "max_positions": 129}):
            with self.subTest(request=changed), self.assertRaises(ValueError):
                generate(changed, lambda *args: calls.append(args) or 3, vocab_size=16)
        self.assertEqual(calls, [])
        for answer in (True, -1, 16, None):
            with self.subTest(answer=answer), self.assertRaisesRegex(ValueError, "native greedy"):
                generate(request, lambda *args: answer, vocab_size=16, completed=calls.append)
        self.assertEqual(calls, [])

    def test_duplicate_eos_rejects_before_any_external_forward(self):
        request = {"prompt_ids": [5], "eos_ids": [2, 2],
                   "max_new_tokens": 1, "max_positions": 128}
        called = []
        with self.assertRaisesRegex(ValueError, "duplicate EOS"):
            generate(request, lambda *args: called.append(args) or 3, vocab_size=16)
        self.assertEqual(called, [])

    def test_prompt_is_consumed_before_greedy_feedback_and_intermediate_eos_is_ignored(self):
        request = {"prompt_ids": [5, 6], "eos_ids": [2],
                   "max_new_tokens": 2, "max_positions": 128}
        calls, answers = [], iter([2, 7, 8])

        def external_forward(position, token, phase):
            calls.append((position, token, phase))
            return next(answers)

        result = generate(request, external_forward, vocab_size=16)
        self.assertEqual(calls, [(0, 5, "prefill"), (1, 6, "prefill"), (2, 7, "decode")])
        self.assertEqual(result, {
            "generated_ids": [7, 8], "prefill_steps": 2, "decode_steps": 1,
            "next_position": 3, "stop_reason": "max_new_tokens", "complete": True,
            "steps": [
                {"position": 0, "input_token": 5, "phase": "prefill", "greedy": 2},
                {"position": 1, "input_token": 6, "phase": "prefill", "greedy": 7},
                {"position": 2, "input_token": 7, "phase": "decode", "greedy": 8},
            ],
        })

    def test_failed_forward_preserves_only_completed_token_boundary(self):
        request = {"prompt_ids": [5, 6], "eos_ids": [2],
                   "max_new_tokens": 2, "max_positions": 128}
        boundaries = []

        def external_forward(position, token, phase):
            if position == 1:
                raise RuntimeError("external CUDA failed")
            return 2

        with self.assertRaisesRegex(RuntimeError, "external CUDA failed"):
            generate(request, external_forward, vocab_size=16, completed=boundaries.append)
        self.assertEqual(len(boundaries), 1)
        self.assertEqual(boundaries[0], {
            "generated_ids": [], "steps": [
                {"position": 0, "input_token": 5, "phase": "prefill", "greedy": 2}],
            "prefill_steps": 1, "decode_steps": 0, "next_position": 1,
            "stop_reason": "not_finished", "complete": False,
        })


class RawArtifactTests(unittest.TestCase):
    def test_caller_cannot_replace_admitted_hash_during_actual_file_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            record = save_raw(root, "hidden", b"\x80\x3f\x00\x40", "BF16", [1, 2], [2, 1])
            # Preserve real filesystem reads; the external syscall seam mutates
            # only the caller's descriptor after admission, not the source file.
            correct_hash, record["sha256"] = record["sha256"], "0" * 64
            actual_pread, calls = os.pread, []

            def external_pread(*args):
                data = actual_pread(*args)
                calls.append(True)
                record["sha256"] = correct_hash
                return data

            with patch("os.pread", external_pread), self.assertRaisesRegex(ValueError, "hash differ"):
                load_raw(root, record)
            self.assertTrue(calls)
            self.assertEqual(record["sha256"], hashlib.sha256(b"\x80\x3f\x00\x40").hexdigest())

    def test_main_frozen_prompt_request_is_bound_before_generation(self):
        repo = Path(__file__).resolve().parents[4]
        input_path = repo / "reports/glm53-753b-full-target-bringup/prompt16-request.json"
        digest = "8ce8dd8e6d34831a01b4380b6be3739787200b840130e45f99accbe3d7cbd32b"
        self.assertEqual(load_input(input_path, digest), {
            "prompt_ids": [9703, 11, 1879, 0], "eos_ids": [154820, 154827, 154829],
            "max_new_tokens": 16, "max_positions": 128,
        })
        with self.assertRaisesRegex(ValueError, "input SHA"):
            load_input(input_path, "0" * 64)

    def test_typed_bytes_round_trip_and_overwrite_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            record = save_raw(root, "hidden", b"\x80\x3f\x00\x40", "BF16", [1, 2], [2, 1])
            self.assertEqual(load_raw(root, record), b"\x80\x3f\x00\x40")
            self.assertEqual({key: record[key] for key in ("file", "dtype", "shape", "element_strides", "bytes")},
                             {"file": "hidden.bin", "dtype": "BF16", "shape": [1, 2],
                              "element_strides": [2, 1], "bytes": 4})
            with self.assertRaises(FileExistsError):
                save_raw(root, "hidden", b"\x00" * 4, "BF16", [1, 2], [2, 1])
            self.assertEqual(load_raw(root, record), b"\x80\x3f\x00\x40")


class CacheBindingTests(unittest.TestCase):
    def test_new_upstream_module_reuses_the_retained_cache_without_reset(self):
        # Literal external vLLM cache-spec/backend and CUDA-storage metadata,
        # not an implementation of a Mirage/reference internal model class.
        spec = SimpleNamespace(storage_block_size=4, block_size=4, dtype="U8",
                               page_size_bytes=12, head_size=3, num_kv_heads=1)
        backend = SimpleNamespace(get_supported_kernel_block_sizes=lambda: [2],
                                  get_kv_cache_shape=lambda *args: (64, 2, 3),
                                  get_name=lambda: "literal-native-cache")
        module = SimpleNamespace(get_kv_cache_spec=lambda _: spec,
                                 get_attn_backend=lambda: backend, kv_cache=None)
        cached = SimpleNamespace(shape=(64, 2, 3), dtype="U8", device=SimpleNamespace(type="cuda", index=0),
                                 numel=lambda: 384, element_size=lambda: 1,
                                 is_contiguous=lambda: True, data_ptr=lambda: 4096)
        name = "model.layers.3.self_attn.attn"
        config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={name: module}))
        layout = {"backend": "literal-native-cache", "shape": [64, 2, 3], "dtype": "U8",
                  "page_size_bytes": 12, "storage_block_size": 4, "kernel_block_size": 2,
                  "physical_blocks_per_logical_page": 2, "cache_dtype_str": "auto",
                  "logical_pages": 32, "max_positions": 128}
        reattach_caches(SimpleNamespace(layer_idx=3), config, {name: cached}, {name: layout})
        self.assertIs(module.kv_cache, cached)
        self.assertEqual(module.kv_cache.data_ptr(), 4096)


if __name__ == "__main__":
    unittest.main()
