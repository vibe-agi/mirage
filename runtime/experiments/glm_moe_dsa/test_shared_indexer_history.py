"""Offline source-selection tests, not CUDA or a synthetic reference approval."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import shared_indexer_history as shared
from shared_indexer_history import _select_shared_cases

CACHE = "model.layers.3.self_attn.attn"
POSITIONS = (0, 1, 63, 64)
GEOMETRY = {
    "backend": "FLASHINFER_MLA_SPARSE_SM120",
    "cache_dtype_str": "fp8_ds_mla",
    "dtype": "torch.uint8",
    "kernel_block_size": 64,
    "logical_pages": 2,
    "max_positions": 128,
    "page_size_bytes": 41984,
    "physical_blocks_per_logical_page": 1,
    "shape": [2, 64, 656],
    "storage_block_size": 64,
}
NORMS = [
    {
        "actual_provider": "vllm_c",
        "batch_invariant": False,
        "op": "fused_add_rms_norm",
        "pinned_implementation": True,
    }
] * 2


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def key(position, layer, role):
    return f"position.{position}.layer.{layer}.{role}"


class SelectionFixture:
    """A small real byte archive at the UNAUTHENTICATED selection seam only.

    These are literal finite bytes and causal IDs, not model-computed states.
    Unrelated prefix snapshots are deliberately absent. The public production
    reader must never admit this fixture as the original 52c/671 archive.
    """

    def __init__(self):
        first = [
            {
                "position": p,
                "token_id": p + 42,
                "layers": [
                    {
                        "layer_id": layer,
                        "is_moe": layer >= 3,
                        "indexer_source_layer": layer if layer < 3 or layer == 6 else 2,
                        "input_residual_is_none": layer == 0,
                        "norm_dispatch": copy.deepcopy(NORMS),
                        "tensors": {},
                    }
                    for layer in range(7)
                ],
            }
            for p in range(65)
        ]
        self.receipt = {
            "fixture": {
                "first": first,
                "token_ids": list(range(42, 107)),
                "max_positions": 128,
                "block_size": 64,
                "reset_count": 1,
                "reset_replay_bitwise_equal": True,
                "indexer_source_layers": [0, 1, 2, 2, 2, 2, 6],
                "cache_layouts": {CACHE: copy.deepcopy(GEOMETRY)},
            },
            "fixed_gate": {
                "completed_cache_tiles_preserved": True,
                "shared_indexer_preserves_producer_order": True,
            },
        }
        self.header = {}
        self.payloads = {}
        for p in (*POSITIONS, 62):
            topk = struct.pack("<2048i", *reversed(range(p + 1)), *([-1] * (2047 - p)))
            page = bytes([min(p, 63) + 1]) * 41984
            cache = page + (bytes([65]) * 41984 if p == 64 else bytes(41984))
            for layer in (2, 3):
                for role, marker in (
                    ("input_hidden", p + 1 if layer == 3 else p + 3),
                    ("input_residual", p + 2 if layer == 3 else p + 4),
                    ("hidden", p + 1 if layer == 2 else p + 5),
                    ("residual", p + 2 if layer == 2 else p + 6),
                ):
                    self.add(
                        p,
                        layer,
                        role,
                        "BF16",
                        [1, 6144],
                        struct.pack("<H", marker) * 6144,
                    )
                self.add(p, layer, "topk", "I32", [2048], topk)
                self.add(
                    p,
                    layer,
                    f"model.layers.{layer}.self_attn.attn",
                    "U8",
                    [2, 64, 656],
                    cache,
                )
                if layer == 2:
                    self.add(
                        p,
                        layer,
                        "model.layers.2.self_attn.indexer.k_cache",
                        "U8",
                        [2, 64, 132],
                        bytes(16896),
                    )
                else:
                    self.add(
                        p,
                        layer,
                        "route_ids",
                        "I32",
                        [1, 8],
                        struct.pack("<8i", *range(8)),
                    )

    def add(self, position, layer, role, dtype, shape, raw):
        name = key(position, layer, role)
        self.header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [0, len(raw)],
        }
        self.payloads[name] = raw
        self.receipt["fixture"]["first"][position]["layers"][layer]["tensors"][role] = {
            "dtype": {
                "BF16": "torch.bfloat16",
                "U8": "torch.uint8",
                "I32": "torch.int32",
            }[dtype],
            "shape": shape.copy(),
            "finite": True,
            "sha256": digest(raw),
        }

    def replace(self, position, layer, role, raw):
        """Alter actual source bytes AND their checksum; this is not hash corruption."""
        name = key(position, layer, role)
        self.payloads[name] = raw
        self.receipt["fixture"]["first"][position]["layers"][layer]["tensors"][role][
            "sha256"
        ] = digest(raw)

    def encoded(self, mutate_header=None):
        header, body = copy.deepcopy(self.header), bytearray()
        for name in sorted(header):
            start = len(body)
            body.extend(self.payloads[name])
            header[name]["data_offsets"] = [start, len(body)]
        if mutate_header:
            mutate_header(header)
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        return struct.pack("<Q", len(encoded)) + encoded + bytes(body)


class SharedSelectionTests(unittest.TestCase):
    def test_selects_original_inputs_same_token_producer_and_prior_cache(self):
        fixture = SelectionFixture()
        raw = fixture.encoded()
        cases = _select_shared_cases(fixture.receipt, raw)
        self.assertEqual(
            [(c.position, c.token, c.history_position) for c in cases],
            [(0, 42, None), (1, 43, 0), (63, 105, 62), (64, 106, 63)],
        )
        self.assertIsNone(cases[0].prior_cache)
        self.assertTrue(cases[0].original_reset_zero)
        for case in cases:
            p = case.position
            self.assertEqual(
                [v.role for v in case.current_inputs],
                ["input_hidden", "input_residual"],
            )
            self.assertEqual(
                [v.source_tensor for v in case.producer_carry],
                [key(p, 2, "hidden"), key(p, 2, "residual")],
            )
            self.assertEqual(
                [v.raw for v in case.current_inputs],
                [v.raw for v in case.producer_carry],
            )
            self.assertEqual(case.inherited_topk.source_tensor, key(p, 2, "topk"))
            self.assertEqual(
                case.inherited_topk.raw, fixture.payloads[key(p, 2, "topk")]
            )
            self.assertEqual(
                [v.role for v in case.expected_states],
                ["hidden", "residual", CACHE, "topk", "route_ids"],
            )
            if p:
                self.assertEqual(case.prior_cache.source_tensor, key(p - 1, 3, CACHE))
                self.assertFalse(case.original_reset_zero)
                self.assertNotEqual(case.prior_cache.raw, case.expected_states[2].raw)
            for tensor in (
                *case.current_inputs,
                *case.expected_states,
                *case.producer_carry,
                case.inherited_topk,
            ):
                self.assertIsInstance(tensor.raw, bytes)
                self.assertEqual(
                    raw[
                        tensor.source_file_offset : tensor.source_file_offset
                        + len(tensor.raw)
                    ],
                    tensor.raw,
                )
                self.assertEqual(tensor.sha256, digest(tensor.raw))

    def test_returned_source_descriptors_are_detached_and_immutable(self):
        fixture = SelectionFixture()
        case = _select_shared_cases(fixture.receipt, fixture.encoded())[0]
        state = case.current_inputs[0]
        fixture.receipt["fixture"]["first"][0]["layers"][3]["tensors"]["input_hidden"][
            "shape"
        ][1] = 1
        detached = state.receipt()
        detached["shape"][1] = 1
        detached["source_file_offset"] = 0
        self.assertEqual(state.shape, (1, 6144))
        self.assertGreater(state.source_file_offset, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            case.token = 100
        with self.assertRaises(dataclasses.FrozenInstanceError):
            state.source_file_offset = 0

    def test_inputs_must_equal_the_original_same_token_layer2_outputs(self):
        for role in ("input_hidden", "input_residual"):
            with self.subTest(role=role):
                fixture = SelectionFixture()
                original = fixture.payloads[key(63, 3, role)]
                fixture.replace(63, 3, role, b"\x01\x01" + original[2:])
                with self.assertRaisesRegex(ValueError, "same-token layer2"):
                    _select_shared_cases(fixture.receipt, fixture.encoded())

    def test_equal_causal_sets_do_not_substitute_for_exact_producer_order(self):
        fixture = SelectionFixture()
        original = fixture.payloads[key(63, 3, "topk")]
        values = list(struct.unpack("<2048i", original))
        values[0], values[1] = values[1], values[0]
        fixture.replace(63, 3, "topk", struct.pack("<2048i", *values))
        with self.assertRaisesRegex(ValueError, "TopK byte order"):
            _select_shared_cases(fixture.receipt, fixture.encoded())

    def test_invalid_ids_and_topk_padding_are_rejected_even_with_valid_hashes(self):
        for role, raw in (
            ("topk", struct.pack("<2048i", 0, 0, *([-1] * 2046))),
            ("topk", struct.pack("<2048i", 1, 0, 0, *([-1] * 2045))),
            ("topk", struct.pack("<2048i", 2, 0, *([-1] * 2046))),
            ("route_ids", struct.pack("<8i", 0, 0, 2, 3, 4, 5, 6, 7)),
            ("route_ids", struct.pack("<8i", 256, 1, 2, 3, 4, 5, 6, 7)),
        ):
            with self.subTest(role=role, raw=raw[:16]):
                fixture = SelectionFixture()
                fixture.replace(1, 3, role, raw)
                with self.assertRaises(ValueError):
                    _select_shared_cases(fixture.receipt, fixture.encoded())

    def test_current_source_contracts_and_reset_geometry_are_strict(self):
        mutations = (
            lambda r: r["fixture"].__setitem__("reset_count", True),
            lambda r: r["fixture"].__setitem__("reset_replay_bitwise_equal", False),
            lambda r: r["fixture"]["cache_layouts"][CACHE].__setitem__(
                "dtype", "torch.bfloat16"
            ),
            lambda r: r["fixture"]["cache_layouts"][CACHE].__setitem__(
                "shape", [1, 128, 656]
            ),
            lambda r: r["fixture"]["cache_layouts"].__setitem__(
                "model.layers.3.self_attn.indexer.k_cache", {}
            ),
            lambda r: r["fixture"]["first"][1].__setitem__("token_id", 42),
            lambda r: r["fixture"]["first"][63].__setitem__("position", 62),
            lambda r: r["fixture"]["first"][1]["layers"][3].__setitem__(
                "indexer_source_layer", 3
            ),
            lambda r: r["fixture"]["first"][1]["layers"][3].__setitem__(
                "input_residual_is_none", True
            ),
            lambda r: r["fixture"]["first"][1]["layers"][3]["norm_dispatch"][
                0
            ].__setitem__("actual_provider", "native"),
            lambda r: r["fixture"]["first"][1]["layers"][3]["tensors"].pop(
                "input_residual"
            ),
            lambda r: r["fixture"]["first"][1]["layers"][3]["tensors"].__setitem__(
                "unknown", {}
            ),
        )
        for i, mutate in enumerate(mutations):
            with self.subTest(mutation=i):
                fixture = SelectionFixture()
                mutate(fixture.receipt)
                with self.assertRaises(ValueError):
                    _select_shared_cases(fixture.receipt, fixture.encoded())

    def test_selected_physical_dtype_shape_hash_and_finiteness_cannot_drift(self):
        for field, value in (
            ("dtype", "torch.float16"),
            ("shape", [True, 6144]),
            ("shape", [1, 6143]),
            ("finite", 1),
            ("sha256", "0" * 64),
        ):
            with self.subTest(field=field, value=value):
                fixture = SelectionFixture()
                fixture.receipt["fixture"]["first"][1]["layers"][3]["tensors"][
                    "hidden"
                ][field] = value
                with self.assertRaises(ValueError):
                    _select_shared_cases(fixture.receipt, fixture.encoded())
        fixture = SelectionFixture()
        original = fixture.payloads[key(1, 3, "hidden")]
        fixture.replace(1, 3, "hidden", b"\x80\x7f" + original[2:])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            _select_shared_cases(fixture.receipt, fixture.encoded())

    def test_selected_actual_extent_rejects_aliases_bool_negative_and_wrapped_offsets(
        self,
    ):
        selected = key(0, 3, "input_hidden")
        alias = key(0, 2, "hidden")
        mutations = (
            lambda h: h[selected].__setitem__(
                "data_offsets", h[alias]["data_offsets"].copy()
            ),
            lambda h: h[selected].__setitem__("data_offsets", [True, 12289]),
            lambda h: h[selected].__setitem__("data_offsets", [-1, 12287]),
            lambda h: h[selected].__setitem__(
                "data_offsets", [2**64 - 1, 2**64 + 12287]
            ),
            lambda h: h[selected].__setitem__("data_offsets", [0, 12287]),
            lambda h: h[selected].__setitem__("data_offsets", [0]),
            lambda h: h[selected].__setitem__("dtype", "F16"),
            lambda h: h[selected].__setitem__("shape", [6144, 1]),
            lambda h: h[selected].__setitem__("extra", True),
            lambda h: h.pop(selected),
        )
        for i, mutate in enumerate(mutations):
            with self.subTest(mutation=i):
                fixture = SelectionFixture()
                with self.assertRaises(ValueError):
                    _select_shared_cases(fixture.receipt, fixture.encoded(mutate))

    def test_cache_future_padding_and_completed_history_are_not_synthesized(self):
        for position, byte in ((62, 41984), (63, 41984), (64, 100)):
            with self.subTest(position=position, byte=byte):
                fixture = SelectionFixture()
                raw = bytearray(fixture.payloads[key(position, 3, CACHE)])
                raw[byte] ^= 1
                fixture.replace(position, 3, CACHE, bytes(raw))
                with self.assertRaisesRegex(
                    ValueError, "future page|completed cache page"
                ):
                    _select_shared_cases(fixture.receipt, fixture.encoded())

    def test_private_selector_does_not_accept_truncated_or_mutable_archives(self):
        fixture = SelectionFixture()
        archive = fixture.encoded()
        for raw in (
            b"",
            archive[:7],
            struct.pack("<Q", 2**64 - 1),
            archive[:100],
            archive[:-1],
            bytearray(archive),
            memoryview(archive),
        ):
            with (
                self.subTest(type=type(raw), size=len(raw)),
                self.assertRaises(ValueError),
            ):
                _select_shared_cases(fixture.receipt, raw)

    def test_receipt_uses_original_array_types_not_python_lookalikes(self):
        for member in ("shape", "layers"):
            with self.subTest(member=member):
                fixture = SelectionFixture()
                if member == "shape":
                    metadata = fixture.receipt["fixture"]["first"][1]["layers"][3][
                        "tensors"
                    ]["hidden"]
                    metadata["shape"] = (1, 6144)
                else:
                    step = fixture.receipt["fixture"]["first"][1]
                    step["layers"] = dict(enumerate(step["layers"]))
                with self.assertRaises(ValueError):
                    _select_shared_cases(fixture.receipt, fixture.encoded())


OFFICIAL = Path(
    os.environ.get(
        "MIRAGE_FROZEN_WORKER_REFERENCE",
        "/private/tmp/mirage-performance.7OHfX9/worker-reference",
    )
)


class SharedReaderTests(unittest.TestCase):
    def test_production_reader_rejects_small_selector_fixture(self):
        fixture = SelectionFixture()
        with tempfile.TemporaryDirectory(prefix="mirage-shared-history-") as temporary:
            root = Path(temporary).resolve()
            (root / "receipt.json").write_bytes(json.dumps(fixture.receipt).encode())
            (root / "first.safetensors").write_bytes(fixture.encoded())
            with self.assertRaises(ValueError), shared.shared_historical_inputs(root):
                self.fail(
                    "unauthenticated selected tensors reached the production caller"
                )

    def test_production_reader_rejects_fifo_promptly_at_the_opened_fd(self):
        with tempfile.TemporaryDirectory(
            prefix="mirage-shared-history-fifo-"
        ) as temporary:
            root = Path(temporary).resolve()
            os.mkfifo(root / "receipt.json")
            child = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "from shared_indexer_history import shared_historical_inputs; import sys; "
                        "shared_historical_inputs(sys.argv[1]).__enter__()"
                    ),
                    str(root),
                ],
                capture_output=True,
                timeout=5,
                check=False,
            )
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"requires a regular file", child.stderr)

    def test_source_symlink_and_parent_traversal_are_not_resolved_into_trust(self):
        with tempfile.TemporaryDirectory(
            prefix="mirage-shared-history-path-"
        ) as temporary:
            root = Path(temporary).resolve()
            (root / "real").mkdir()
            (root / "link").symlink_to(root / "real", target_is_directory=True)
            for path in (root / "link", root / "real" / ".." / "real"):
                with (
                    self.subTest(path=path),
                    self.assertRaises(ValueError),
                    shared.shared_historical_inputs(path),
                ):
                    self.fail("untrusted source path reached caller")

    @unittest.skipUnless(
        (OFFICIAL / "first.safetensors").is_file(),
        "requires the unchanged 52c/671 archive",
    )
    def test_original_archive_has_four_immutable_isolated_cases_with_full_profile(self):
        with shared.shared_historical_inputs(OFFICIAL) as fixture:
            self.assertEqual([c.position for c in fixture.cases], list(POSITIONS))
            self.assertEqual(
                fixture.source_receipt_sha256,
                "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64",
            )
            self.assertEqual(
                fixture.source_archive_sha256,
                "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856",
            )
            self.assertEqual(
                digest(fixture.worker_profile_json),
                "03c6eb9fe2ff6cb508fcdc54c6f5845bc7afac3b67d14c1fadd4309a82c080cc",
            )
            report = fixture.receipt()
            self.assertFalse(report["mirage_input_authorized"])
            self.assertFalse(report["live_producer_lifetime_proven"])
            self.assertFalse(report["original_reference_rerun"])
            self.assertEqual(
                report["cases"][0]["reset"]["kind"], "original-allocation-zero"
            )
            self.assertNotIn("source_file_offset", report["cases"][0]["reset"])
            report["cases"][1]["prior_cache"]["source_file_offset"] = 0
            report["original_provenance"]["implementation"]["worker_reference_profile"][
                "runtime"
            ]["dtype"] = "torch.float16"
            fresh = fixture.receipt()
            self.assertGreater(
                fresh["cases"][1]["prior_cache"]["source_file_offset"], 0
            )
            self.assertEqual(
                fresh["original_provenance"]["implementation"][
                    "worker_reference_profile"
                ]["runtime"]["dtype"],
                "torch.bfloat16",
            )
            self.assertEqual(
                [c.expected_states[-1].sha256 for c in fixture.cases],
                [
                    "3c486c0aa188a142e6d89a7e95bc754c939ad6e8ff395cc035082f451fb17616",
                    "66faf7e83ad91b5f099bdd27d96e1172d42658d8a026aa291e01c8226c6cdf7b",
                    "9e01c7f4bfb4c75f46eaaf44fa37792183bad6103dd0d7d24884c41aa16e38f9",
                    "b06e464097b2a6aea544480d270e60b8fa950cfd365566ab5839fa77743c3d6b",
                ],
            )

    @unittest.skipUnless(
        (OFFICIAL / "first.safetensors").is_file(),
        "requires the unchanged 52c/671 archive",
    )
    def test_retained_copy_rejects_late_mutation_and_path_replacement(self):
        from mirage.errors import MirageError

        for replacement in (False, True):
            with (
                self.subTest(replacement=replacement),
                tempfile.TemporaryDirectory(prefix="mirage-shared-copy-") as temporary,
            ):
                root = Path(temporary).resolve()
                for name in ("receipt.json", "first.safetensors"):
                    shutil.copyfile(OFFICIAL / name, root / name)
                entered = False
                with (
                    self.assertRaises((MirageError, ValueError)),
                    shared.shared_historical_inputs(root),
                ):
                    entered = True
                    if replacement:
                        # Same bytes but a different inode must not replace the retained FD.
                        shutil.copyfile(
                            root / "first.safetensors", root / "replacement"
                        )
                        os.replace(root / "replacement", root / "first.safetensors")
                    else:
                        with (root / "first.safetensors").open("r+b") as stream:
                            stream.seek(-1, os.SEEK_END)
                            last = stream.read(1)
                            stream.seek(-1, os.SEEK_END)
                            stream.write(bytes([last[0] ^ 1]))
                self.assertTrue(entered)


if __name__ == "__main__":
    unittest.main()
