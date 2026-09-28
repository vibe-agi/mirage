"""Expected-only prefix selection; literal fixtures are not certified references."""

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

import prefix_reference as prefix


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class LiteralPosition:
    """Only one position has actual bytes, so public archive admission must fail."""

    def __init__(self, position=0):
        self.position = position
        self.header = {}
        self.payloads = {}
        self.receipt = {
            "fixture": {
                "first": [
                    {
                        "position": p,
                        "token_id": p + 42,
                        "layers": [{} for _ in range(7)],
                    }
                    for p in range(65)
                ]
            }
        }
        # Literal BF16 values 1..9 make the same-token carry independently clear.
        hidden = (0x4000, 0x4080, 0x40C0, 0x4100)
        residual = (0x4040, 0x40A0, 0x40E0, 0x4110)
        topk = struct.pack(
            "<2048i", *reversed(range(position + 1)), *([-1] * (2047 - position))
        )
        for layer in range(4):
            self.receipt["fixture"]["first"][position]["layers"][layer] = {
                "layer_id": layer,
                "is_moe": layer == 3,
                "indexer_source_layer": min(layer, 2),
                "input_residual_is_none": layer == 0,
                "tensors": {},
            }
            for role, value in (
                ("input_hidden", 0x3F80 if layer == 0 else hidden[layer - 1]),
                ("hidden", hidden[layer]),
                ("residual", residual[layer]),
            ):
                self.add(
                    layer, role, "BF16", [1, 6144], struct.pack("<H", value) * 6144
                )
            if layer:
                self.add(
                    layer,
                    "input_residual",
                    "BF16",
                    [1, 6144],
                    struct.pack("<H", residual[layer - 1]) * 6144,
                )
            self.add(
                layer,
                f"model.layers.{layer}.self_attn.attn",
                "U8",
                [2, 64, 656],
                bytes([layer + 1]) * 41984 + bytes(41984),
            )
            if layer < 3:
                self.add(
                    layer,
                    f"model.layers.{layer}.self_attn.indexer.k_cache",
                    "U8",
                    [2, 64, 132],
                    bytes([layer + 5]) * 8448 + bytes(8448),
                )
            self.add(layer, "topk", "I32", [2048], topk)
            if layer == 3:
                self.add(
                    layer,
                    "route_ids",
                    "I32",
                    [1, 8],
                    struct.pack("<8i", 7, 31, 50, 63, 80, 122, 199, 255),
                )

    def key(self, layer, role):
        return f"position.{self.position}.layer.{layer}.{role}"

    def add(self, layer, role, dtype, shape, raw):
        name = self.key(layer, role)
        self.header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [0, len(raw)],
        }
        self.payloads[name] = raw
        self.receipt["fixture"]["first"][self.position]["layers"][layer]["tensors"][
            role
        ] = {
            "dtype": {
                "BF16": "torch.bfloat16",
                "I32": "torch.int32",
                "U8": "torch.uint8",
            }[dtype],
            "shape": shape.copy(),
            "finite": True,
            "sha256": digest(raw),
        }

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

    def replace(self, layer, role, raw):
        self.payloads[self.key(layer, role)] = raw
        self.receipt["fixture"]["first"][self.position]["layers"][layer]["tensors"][
            role
        ]["sha256"] = digest(raw)


class PrefixSelectionTests(unittest.TestCase):
    def test_original_four_layers_have_only_available_expected_operands_in_source_order(
        self,
    ):
        fixture = LiteralPosition()
        raw = fixture.encoded()
        position = prefix._select_position(fixture.receipt, raw, 0)
        self.assertEqual((position.position, position.token), (0, 42))
        self.assertEqual([layer.layer_id for layer in position.layers], [0, 1, 2, 3])
        self.assertEqual(
            [len(layer.expected_inputs) for layer in position.layers], [1, 2, 2, 2]
        )
        self.assertEqual(
            [layer.indexer_source_layer for layer in position.layers], [0, 1, 2, 2]
        )
        for layer in position.layers:
            self.assertEqual(
                [v.role for v in layer.expected_inputs],
                ["input_hidden"] + (["input_residual"] if layer.layer_id else []),
            )
            expected_roles = [
                "hidden",
                "residual",
                f"model.layers.{layer.layer_id}.self_attn.attn",
            ]
            if layer.layer_id < 3:
                expected_roles.append(
                    f"model.layers.{layer.layer_id}.self_attn.indexer.k_cache"
                )
            expected_roles.append("topk")
            if layer.layer_id == 3:
                expected_roles.append("route_ids")
            self.assertEqual([v.role for v in layer.expected_states], expected_roles)
            for tensor in (*layer.expected_inputs, *layer.expected_states):
                self.assertEqual(tensor.raw, fixture.payloads[tensor.source_tensor])
                self.assertEqual(
                    raw[
                        tensor.source_file_offset : tensor.source_file_offset
                        + len(tensor.raw)
                    ],
                    tensor.raw,
                )
                self.assertEqual(tensor.sha256, digest(tensor.raw))
        self.assertEqual(position.layers[0].expected_inputs[0].raw, b"\x80\x3f" * 6144)
        self.assertEqual(position.layers[3].expected_states[0].raw, b"\x00\x41" * 6144)
        self.assertEqual(
            struct.unpack("<8i", position.layers[3].expected_states[-1].raw),
            (7, 31, 50, 63, 80, 122, 199, 255),
        )

    def test_selected_physical_metadata_and_exact_source_hash_are_required(self):
        key = "position.0.layer.3.hidden"
        for mutate in (
            lambda h: h[key].__setitem__("dtype", "F16"),
            lambda h: h[key].__setitem__("shape", [6144, 1]),
            lambda h: h[key].__setitem__("shape", [True, 6144]),
            lambda h: h[key].__setitem__("data_offsets", [-1, 12287]),
            lambda h: h[key].__setitem__("data_offsets", [0, 2**63]),
            lambda h: h[key].__setitem__("data_offsets", [0, 12288]),
            lambda h: h[key].__setitem__("extra", 1),
        ):
            with self.subTest(mutate=mutate):
                fixture = LiteralPosition()
                with self.assertRaises(ValueError):
                    prefix._select_position(fixture.receipt, fixture.encoded(mutate), 0)
        fixture = LiteralPosition()
        fixture.receipt["fixture"]["first"][0]["layers"][3]["tensors"]["hidden"][
            "sha256"
        ] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            prefix._select_position(fixture.receipt, fixture.encoded(), 0)

    def test_exact_four_layer_roles_and_original_position_contract_are_not_inferred(
        self,
    ):
        for mutate in (
            lambda s: s.__setitem__("token_id", 99),
            lambda s: s.__setitem__("position", True),
            lambda s: s.__setitem__("layers", s["layers"][:4]),
            lambda s: s["layers"][3].__setitem__("is_moe", False),
            lambda s: s["layers"][3].__setitem__("indexer_source_layer", 3),
            lambda s: s["layers"][0].__setitem__("input_residual_is_none", False),
            lambda s: s["layers"][3]["tensors"].__setitem__("route_weights", {}),
        ):
            with self.subTest(mutate=mutate):
                fixture = LiteralPosition()
                mutate(fixture.receipt["fixture"]["first"][0])
                with self.assertRaises(ValueError):
                    prefix._select_position(fixture.receipt, fixture.encoded(), 0)

    def test_malformed_or_mutable_archives_and_non_position_values_fail_closed(self):
        fixture = LiteralPosition()
        raw = fixture.encoded()
        for value in (
            b"",
            raw[:7],
            raw[:100],
            raw[:-1],
            bytearray(raw),
            memoryview(raw),
            struct.pack("<Q", 2**64 - 1),
        ):
            with (
                self.subTest(type=type(value), size=len(value)),
                self.assertRaises(ValueError),
            ):
                prefix._select_position(fixture.receipt, value, 0)
        for position in (-1, 65, True, 0.0, "0"):
            with self.subTest(position=position), self.assertRaises(ValueError):
                prefix._select_position(fixture.receipt, raw, position)

    def test_nonfinite_math_or_noncausal_and_invalid_ids_cannot_be_certified_by_a_hash(
        self,
    ):
        for word in (0x7F80, 0x7FC1, 0xFF80):
            fixture = LiteralPosition(1)
            fixture.replace(3, "hidden", struct.pack("<H", word) + bytes(12286))
            with (
                self.subTest(word=word),
                self.assertRaisesRegex(ValueError, "nonfinite"),
            ):
                prefix._select_position(fixture.receipt, fixture.encoded(), 1)
        for layer, role, raw in (
            (0, "topk", struct.pack("<2048i", 2, 0, *([-1] * 2046))),
            (1, "topk", struct.pack("<2048i", 1, 1, *([-1] * 2046))),
            (2, "topk", struct.pack("<2048i", 1, 0, 0, *([-1] * 2045))),
            (3, "route_ids", struct.pack("<8i", 0, 0, 2, 3, 4, 5, 6, 7)),
            (3, "route_ids", struct.pack("<8i", 256, 1, 2, 3, 4, 5, 6, 7)),
        ):
            fixture = LiteralPosition(1)
            fixture.replace(layer, role, raw)
            with (
                self.subTest(layer=layer, role=role),
                self.assertRaisesRegex(ValueError, "TopK|route"),
            ):
                prefix._select_position(fixture.receipt, fixture.encoded(), 1)

    def test_same_token_carry_and_shared_topk_order_must_match_the_actual_predecessor(
        self,
    ):
        for layer, role in (
            (1, "input_hidden"),
            (2, "input_residual"),
            (3, "input_hidden"),
        ):
            fixture = LiteralPosition(1)
            fixture.replace(layer, role, b"\x80\x3f" * 6144)
            with (
                self.subTest(layer=layer, role=role),
                self.assertRaisesRegex(ValueError, "carry"),
            ):
                prefix._select_position(fixture.receipt, fixture.encoded(), 1)
        fixture = LiteralPosition(1)
        fixture.replace(3, "topk", struct.pack("<2048i", 0, 1, *([-1] * 2046)))
        with self.assertRaisesRegex(ValueError, "TopK order"):
            prefix._select_position(fixture.receipt, fixture.encoded(), 1)

    def test_identical_carry_values_do_not_permit_distinct_source_tensors_to_alias(
        self,
    ):
        fixture = LiteralPosition()

        def overlap(header):
            header["position.0.layer.1.input_hidden"]["data_offsets"] = header[
                "position.0.layer.0.hidden"
            ]["data_offsets"]

        with self.assertRaisesRegex(ValueError, "overlap"):
            prefix._select_position(fixture.receipt, fixture.encoded(overlap), 0)


OFFICIAL = Path(
    os.environ.get(
        "MIRAGE_FROZEN_WORKER_REFERENCE",
        "/private/tmp/mirage-performance.7OHfX9/worker-reference",
    )
)


class PrefixReaderTests(unittest.TestCase):
    def test_public_reader_does_not_admit_the_small_selector_fixture(self):
        fixture = LiteralPosition()
        with tempfile.TemporaryDirectory(
            prefix="mirage-prefix-untrusted-"
        ) as temporary:
            root = Path(temporary).resolve()
            (root / "receipt.json").write_bytes(json.dumps(fixture.receipt).encode())
            (root / "first.safetensors").write_bytes(fixture.encoded())
            with self.assertRaises(ValueError), prefix.prefix_reference(root):
                self.fail(
                    "an unauthenticated partial archive reached the public caller"
                )

    def test_fifo_and_directory_sources_are_rejected_at_the_opened_fd_without_waiting(
        self,
    ):
        for kind in ("fifo", "directory"):
            with (
                self.subTest(kind=kind),
                tempfile.TemporaryDirectory(
                    prefix="mirage-prefix-source-"
                ) as temporary,
            ):
                root = Path(temporary).resolve()
                if kind == "fifo":
                    os.mkfifo(root / "receipt.json")
                else:
                    (root / "receipt.json").mkdir()
                child = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        (
                            "import sys; from prefix_reference import prefix_reference; "
                            "prefix_reference(sys.argv[1]).__enter__()"
                        ),
                        str(root),
                    ],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                self.assertNotEqual(child.returncode, 0)
                self.assertIn(b"requires a regular file", child.stderr)

    def test_symlink_and_traversal_cannot_be_resolved_into_reference_trust(self):
        with tempfile.TemporaryDirectory(prefix="mirage-prefix-path-") as temporary:
            root = Path(temporary).resolve()
            (root / "real").mkdir()
            (root / "link").symlink_to(root / "real", target_is_directory=True)
            for path in (root / "link", root / "real" / ".." / "real"):
                with (
                    self.subTest(path=path),
                    self.assertRaises(ValueError),
                    prefix.prefix_reference(path),
                ):
                    self.fail("an untrusted source path reached the caller")

    @unittest.skipUnless(
        (OFFICIAL / "first.safetensors").is_file(), "requires original 52c/671 archive"
    )
    def test_original_65_positions_remain_expected_only_immutable_and_explicitly_incomplete(
        self,
    ):
        with prefix.prefix_reference(OFFICIAL) as reference:
            self.assertEqual([p.position for p in reference.positions], list(range(65)))
            self.assertEqual(
                [p.token for p in reference.positions], list(range(42, 107))
            )
            self.assertTrue(all(len(p.layers) == 4 for p in reference.positions))
            self.assertEqual(
                sum(
                    len(layer.expected_inputs) + len(layer.expected_states)
                    for p in reference.positions
                    for layer in p.layers
                ),
                1755,
            )
            self.assertEqual(
                reference.source_receipt_sha256,
                "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64",
            )
            self.assertEqual(
                reference.source_archive_sha256,
                "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856",
            )
            self.assertEqual(
                digest(reference.worker_profile_json),
                "03c6eb9fe2ff6cb508fcdc54c6f5845bc7afac3b67d14c1fadd4309a82c080cc",
            )
            self.assertEqual(
                [
                    reference.positions[p].layers[3].expected_states[-1].sha256
                    for p in (0, 1, 63, 64)
                ],
                [
                    "3c486c0aa188a142e6d89a7e95bc754c939ad6e8ff395cc035082f451fb17616",
                    "66faf7e83ad91b5f099bdd27d96e1172d42658d8a026aa291e01c8226c6cdf7b",
                    "9e01c7f4bfb4c75f46eaaf44fa37792183bad6103dd0d7d24884c41aa16e38f9",
                    "b06e464097b2a6aea544480d270e60b8fa950cfd365566ab5839fa77743c3d6b",
                ],
            )
            report = reference.receipt()
            self.assertTrue(report["expected_only"])
            self.assertFalse(report["native_input_authorized"])
            self.assertFalse(report["reference_rerun"])
            self.assertFalse(report["complete_C4"])
            self.assertFalse(report["live_producer_lifetime_proven"])
            self.assertEqual(
                report["missing_scope"],
                [
                    "route_weights",
                    "shared_expert_output",
                    "routed_expert_output",
                    "model.final_norm",
                    "logits",
                    "greedy",
                ],
            )
            report["positions"][0]["layers"][0]["expected_inputs"][0]["shape"][1] = 1
            report["original_provenance"]["implementation"]["worker_reference_profile"][
                "runtime"
            ]["dtype"] = "torch.float16"
            fresh = reference.receipt()
            self.assertEqual(
                fresh["positions"][0]["layers"][0]["expected_inputs"][0]["shape"],
                [1, 6144],
            )
            self.assertEqual(
                fresh["original_provenance"]["implementation"][
                    "worker_reference_profile"
                ]["runtime"]["dtype"],
                "torch.bfloat16",
            )
            with self.assertRaises(dataclasses.FrozenInstanceError):
                reference.positions[0].layers[0].expected_inputs[
                    0
                ].source_file_offset = 0
            with self.assertRaises(dataclasses.FrozenInstanceError):
                reference.positions = ()

    @unittest.skipUnless(
        (OFFICIAL / "first.safetensors").is_file(), "requires original 52c/671 archive"
    )
    def test_retained_copies_detect_late_mutation_or_same_bytes_path_replacement_and_close(
        self,
    ):
        from mirage.errors import MirageError

        descriptors = (
            Path("/proc/self/fd") if Path("/proc/self/fd").is_dir() else Path("/dev/fd")
        )
        for replacement in (False, True):
            with (
                self.subTest(replacement=replacement),
                tempfile.TemporaryDirectory(prefix="mirage-prefix-copy-") as temporary,
            ):
                root = Path(temporary).resolve()
                for name in ("receipt.json", "first.safetensors"):
                    shutil.copyfile(OFFICIAL / name, root / name)
                before = len(list(descriptors.iterdir()))
                entered = False
                with (
                    self.assertRaises((ValueError, MirageError)),
                    prefix.prefix_reference(root) as reference,
                ):
                    entered = True
                    self.assertEqual(len(reference.positions), 65)
                    if replacement:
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
                self.assertEqual(len(list(descriptors.iterdir())), before)


if __name__ == "__main__":
    unittest.main()
