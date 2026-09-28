"""Public offline tile-transform contracts; no CUDA compilation/execution."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import tile_variant as tile

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[4]/"reports/qwen3-fully-resident-control/vllm-image/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
MARKER = b"    // CONSUMER WARP GROUPS (math warps, 232 regs)\n"


def affine_source():
    import affine_overlay
    raw = SOURCE.read_bytes()
    transformed, _, _ = affine_overlay.transform(raw)
    assert hashlib.sha256(transformed).hexdigest() == "8dc8a5c36175c06009892e179388ffc3f3903f3b21463e47ab1e79d39e5e90f6"
    return raw, transformed


def original_template(n, k):
    return ["0", str(n), str(k), "128", "128", "128", "64", "128", "128", "128", "128", "128",
            "3", "128", "256", "48", "GemmType::MGroupedContiguous", "false", "cutlass::bfloat16_t",
            "epilogue::transform::EpilogueIdentity", "false", "false", "false", "true", "false", "64", "1"]


def original_recipes(n, k, packs):
    return [((k, 64), (128, 64), k, 1, 128), ((k, n), (128, 128), k, 1, 128),
            ((64, packs), (64, 1), 256, 4, 0), ((n, packs), (128, 1), 4*n, 4, 0),
            ((n, 64), (64, 64), 2*n, 2, 128)]


class TileVariantTest(unittest.TestCase):
    def test_only_five_explicit_bounded_configs_are_available(self):
        expected = {
            "retained": (64, 128, 3, 256, 64, 92464, 92672, 384, 512),
            "m32n128s3": (32, 128, 3, 128, 32, 71600, 71680, 256, 256),
            "m32n256s2": (32, 256, 2, 128, 32, 92448, 92672, 256, 256),
            "m64n256s2e32": (64, 256, 2, 256, 32, 100896, 101120, 384, 512),
            "m64n192s2e32": (64, 192, 2, 256, 32, 79904, 80128, 384, 512),
        }
        fields = ("bm", "bn", "stages", "math_threads", "epi_sub_m", "raw_smem_bytes",
                  "smem_bytes", "threads", "virtual_rows")
        policies = {"retained": (False, False, False), "m32n128s3": (True, True, True),
                    "m32n256s2": (True, True, True), "m64n256s2e32": (True, False, False),
                    "m64n192s2e32": (True, False, False)}
        for name, values in expected.items():
            with self.subTest(tile=name):
                config = tile.tile_config(name)
                self.assertEqual(tuple(config[k] for k in fields), values)
                self.assertEqual((config["bk"], config["tma_threads"], config["physical_rows"],
                                  config["slot_stride"], config["split_k_factor"], config["multicast"]),
                                 (128, 128, 512, 64, 1, 1))
                self.assertEqual(tuple(config[k] for k in ("geometry_changed", "scheduler_modified", "full_clear_required")),
                                 policies[name])
                config["bm"] = 999
                self.assertEqual(tile.tile_config(name)["bm"], values[0], "caller mutated a future Build config")
        for invalid in ("", "auto", "M32N128S3", "m32n256s3", "m64n256s2", "m64n192s2", None, 1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                tile.tile_config(invalid)

    def test_m64_source_layout_formula_and_two_epilogue_subtiles(self):
        # Independently worked from the pinned FP8/BF16 layout and 8-byte
        # ClusterTransactionBarrier, not from any original launch receipt.
        for name, raw, allocated in (("m64n256s2e32", 16384+81920+2560+32, 101120),
                                     ("m64n192s2e32", 12288+65536+2048+32, 80128)):
            config = tile.tile_config(name)
            self.assertEqual(config["raw_smem_bytes"], raw)
            self.assertEqual(config["smem_bytes"], allocated)
            self.assertEqual(config["bm"]//config["epi_sub_m"], 2)

    def test_template_changes_only_the_five_admitted_geometry_positions(self):
        for n, k in ((1536, 2048), (2048, 768)):
            original = original_template(n, k)
            for name, changes in (("retained", {}),
                                  ("m32n128s3", {6: "32", 14: "128", 25: "32"}),
                                  ("m32n256s2", {6: "32", 7: "256", 12: "2", 14: "128", 25: "32"}),
                                  ("m64n256s2e32", {7: "256", 12: "2", 25: "32"}),
                                  ("m64n192s2e32", {7: "192", 12: "2", 25: "32"})):
                with self.subTest(projection=(n, k), tile=name):
                    expected = original.copy()
                    for index, value in changes.items():
                        expected[index] = value
                    self.assertEqual(tile.specialize_template(original, name), expected)
                    self.assertEqual(original, original_template(n, k))
            for index in range(27):
                invalid = original.copy(); invalid[index] = "999"
                with self.subTest(index=index), self.assertRaises(ValueError):
                    tile.specialize_template(invalid, "m32n128s3")
            with self.assertRaises(ValueError):
                tile.specialize_template(original+["unexpected"], "retained")

    def test_all_five_tma_boxes_change_without_repacking_or_changing_source_extent(self):
        for n, k, packs in ((1536, 2048, 4), (2048, 768, 2)):
            template = original_template(n, k)
            original = original_recipes(n, k, packs)
            for name, boxes in (
                ("retained", ((128, 64), (128, 128), (64, 1), (128, 1), (64, 64))),
                ("m32n128s3", ((128, 32), (128, 128), (32, 1), (128, 1), (64, 32))),
                ("m32n256s2", ((128, 32), (128, 256), (32, 1), (256, 1), (64, 32))),
                ("m64n256s2e32", ((128, 64), (128, 256), (64, 1), (256, 1), (64, 32))),
                ("m64n192s2e32", ((128, 64), (128, 192), (64, 1), (192, 1), (64, 32))),
            ):
                with self.subTest(projection=(n, k), tile=name):
                    result = tile.specialize_tma(template, original, name)
                    self.assertEqual([r[1] for r in result], list(boxes))
                    self.assertEqual([(r[0], *r[2:]) for r in result], [(r[0], *r[2:]) for r in original])
                    self.assertEqual(original, original_recipes(n, k, packs))
            for ordinal in range(5):
                for field in range(5):
                    changed = copy.deepcopy(original)
                    row = list(changed[ordinal]); row[field] = (1, 1) if field < 2 else 1
                    changed[ordinal] = tuple(row)
                    if changed == original:
                        continue
                    with self.subTest(ordinal=ordinal, field=field), self.assertRaises(ValueError):
                        tile.specialize_tma(template, changed, "m32n256s2")
            changed = copy.deepcopy(original)
            changed[0] = (*changed[0][:3], True, changed[0][4])
            with self.assertRaises(ValueError):
                tile.specialize_tma(template, changed, "retained")

    def test_n192_retains_real_w2_bounds_for_three_tma_store_positions(self):
        config = tile.tile_config("m64n192s2e32")
        recipes = tile.specialize_tma(original_template(2048, 768), original_recipes(2048, 768, 2), "m64n192s2e32")
        # Data-contract check only: actual OOB load/store behavior still needs
        # the unchanged native W2 Oracle and guard/memcheck qualification.
        self.assertEqual((recipes[1][0], recipes[3][0], recipes[4][0]), ((768, 2048), (2048, 2), (2048, 64)))
        n_tiles = (2048+config["bn"]-1)//config["bn"]
        self.assertEqual(n_tiles, 11)
        start = (n_tiles-1)*config["bn"]
        self.assertEqual([start+i*recipes[4][1][0] for i in range(3)], [1920, 1984, 2048])

    def test_only_selected_prefix_geometry_and_compact_scheduler_change(self):
        upstream, original = affine_source()
        consumer = upstream.split(MARKER, 1)[1]
        prior_hashes = {"retained": "8dc8a5c36175c06009892e179388ffc3f3903f3b21463e47ab1e79d39e5e90f6",
                        "m32n128s3": "b80f7ddb840cd3bbceb7405abd2326804b7361a5e8b429c359d42e11e0c2ac53",
                        "m32n256s2": "c23f2713d3809ad3d1922fb5ce6a89bf095f0cd51a0a3421690194fbb8b499e2",
                        "m64n256s2e32": "e43ccfcadfff67585ac3cd327941fa4e2c6f094bdd503b1774ef62262c57256c"}
        for name, scheduler in (("retained", False), ("m32n128s3", True),
                                ("m32n256s2", True), ("m64n256s2e32", False), ("m64n192s2e32", False)):
            with self.subTest(tile=name):
                result, record = tile.transform(original, name)
                prefix, suffix = result.split(MARKER, 1)
                self.assertEqual(suffix, consumer)
                self.assertEqual(record["affine_source_sha256"], hashlib.sha256(original).hexdigest())
                self.assertEqual(record["overlay_sha256"], hashlib.sha256(result).hexdigest())
                self.assertEqual(record["consumer_suffix_sha256"], "88c84134725bc5c64b290930bb5fed23684c0dc2a74e2bde9c0e10dc01c1723d")
                self.assertTrue(record["consumer_unchanged"])
                self.assertFalse(record["cuda_compiled"])
                self.assertFalse(record["native_numeric_passed"])
                self.assertEqual(record["scheduler_modified"], scheduler)
                self.assertEqual(record["geometry_changed"], name != "retained")
                self.assertEqual(record["geometry_guard_changed"], name != "retained")
                self.assertEqual(record["full_clear_required"], scheduler)
                if name in prior_hashes:
                    self.assertEqual(record["overlay_sha256"], prior_hashes[name], "an already frozen source changed")
                self.assertNotIn(b'asm volatile("trap;")', prefix)
                params = result.split(b"mirage_sm120_affine_fp8_gemm(", 1)[1].split(b") {", 1)[0].split(b",")
                self.assertEqual(len(params), 18)
                self.assertIn(b"__grid_constant__ MirageAffineTensorMaps block_maps", params[14])
                if name == "retained":
                    self.assertEqual(result, original)
                elif scheduler:
                    self.assertIn(b"Base(physical_m / 2, shape_n, shape_k, grouped_layout)", prefix)
                    self.assertIn(b"Base::get_next_block(m_block_idx, n_block_idx)", prefix)
                    self.assertIn(b"m_block_idx *= 2;", prefix)
                    self.assertIn(b"SHAPE_M == 0", prefix)
                    self.assertIn(b"kEpiSubM == 32 and kSplitKFactor == 1", prefix)
                    self.assertIn(b"kNumTMAThreads == 128 and kNumMathThreads == 128", prefix)
                    self.assertIn(b"kNumGroups, 1, false, kNumSMs", prefix)
                else:
                    self.assertNotIn(b"MirageTileScheduler", prefix)
                    self.assertNotIn(b"physical_m / 2", prefix)
                    self.assertIn(b"auto scheduler = sched::Scheduler<", prefix)
                    expected_bn = 192 if name == "m64n192s2e32" else 256
                    self.assertIn(f"BLOCK_M == 64 and BLOCK_N == {expected_bn} and BLOCK_K == 128".encode(), prefix)
                    self.assertIn(b"kNumStages == 2 and kNumTMAThreads == 128 and kNumMathThreads == 256", prefix)
                    self.assertIn(b"kEpiSubM == 32 and kSplitKFactor == 1", prefix)
                    self.assertIsNone(record["scheduler_wrapper"])
        for wrong in (original+b"\n", original.replace(b"kSplitKFactor == 1", b"kSplitKFactor == 2")):
            with self.assertRaises(ValueError):
                tile.transform(wrong, "m32n128s3")
        for kwargs in ({"physical_rows": 256}, {"slot_stride": 32}, {"physical_rows": 512.0}):
            with self.assertRaises(ValueError):
                tile.transform(original, "m32n256s2", **kwargs)

    def test_cli_publishes_only_a_new_hash_admitted_source_and_rejects_fifo(self):
        _, original = affine_source()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root/"affine.cuh"; source.write_bytes(original)
            out = root/"tile.cuh"
            def invoke(path=source, name="m32n128s3", output=out):
                return subprocess.run([sys.executable, "-B", str(HERE/"tile_variant.py"),
                    "--tile", name, "--source", str(path), "--output", str(output)],
                    text=True, capture_output=True, timeout=5)
            result = invoke()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(out.is_file(), "CLI did not publish the selected source")
            expected, record = tile.transform(original, "m32n128s3")
            self.assertEqual(out.read_bytes(), expected)
            self.assertEqual(json.loads(result.stdout), record)
            self.assertNotEqual(invoke().returncode, 0, "CLI overwrote an existing Build artifact")
            for name in ("m64n256s2e32", "m64n192s2e32"):
                wide = root/(name+".cuh")
                wide_result = invoke(name=name, output=wide)
                self.assertEqual(wide_result.returncode, 0, wide_result.stderr)
                self.assertEqual(wide.read_bytes(), tile.transform(original, name)[0])
            bad = root/"bad.cuh"; bad.write_bytes(b"unknown")
            rejected = root/"rejected.cuh"
            self.assertNotEqual(invoke(path=bad, output=rejected).returncode, 0)
            self.assertNotEqual(invoke(name="auto", output=rejected).returncode, 0)
            link = root/"link.cuh"; link.symlink_to(source)
            self.assertNotEqual(invoke(path=link, output=rejected).returncode, 0)
            fifo = root/"source.fifo"; os.mkfifo(fifo)
            self.assertNotEqual(invoke(path=fifo, output=rejected).returncode, 0)
            self.assertFalse(rejected.exists())
            self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
