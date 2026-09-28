"""Host protocol/filesystem tests, not CUDA or numerical Oracle evidence."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import verify_latent_bmm_native as verifier
from test_verify_resident_operand_oracle import _publish_metadata, package_fixture

REPO = Path(__file__).resolve().parents[3]
READER_SHA256 = "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49"


def fixture(root):
    """Synthetic Package/protocol bytes. The executable is NOT a numerical Oracle."""
    measurement = root / "measurement"
    measurement.mkdir()
    measured = json.loads((REPO / "reports/glm53-753b-plan-review/latent-bmm-measurement.json").read_text())
    # This temporary synthetic measurement uses the reviewed current Reader;
    # the historical capture and its producer source identities stay untouched.
    measured["helper_source_sha256"]["verify_resident_operand_oracle.py"] = READER_SHA256
    q, value = b"\x80\x3f" * 32768, b"\x00\x40" * 16384
    raw = {
        "q_latent_bmm.a.storage": b"\x80\x3f" * 16384,
        "value_latent_bmm.a.storage": value * 2,
        "q_latent_bmm.b.storage": bytes(29360128),
        "q_latent_bmm.output.logical": q,
        "value_latent_bmm.output.logical": value,
    }
    for role, payload in raw.items():
        (measurement / (role + ".bin")).write_bytes(payload)
        measured["raw_artifacts"][role].update(bytes=len(payload), sha256=verifier.digest(payload))
    measured["raw_artifacts"]["value_latent_bmm.b.storage"]["sha256"] = verifier.digest(raw["q_latent_bmm.b.storage"])
    for role, size in (("q_latent_bmm.b.logical", 12582912), ("value_latent_bmm.b.logical", 16777216)):
        measured["raw_artifacts"][role]["sha256"] = verifier.digest(bytes(size))
    measurement_sha = package_fixture._write_json(measurement / "measurement.json", measured)
    package = root / "package"
    built = package_fixture._build_package(package)
    for identity in (built["model"]["identity"], built["plan"]["identity"], built["resident"]["identity"]):
        identity.update(model_id=measured["target"]["model_id"], revision=measured["target"]["revision"])
    built["expert"].update(model_id=measured["target"]["model_id"], revision=measured["target"]["revision"])
    built["model"]["experts"][0]["index_sha256"] = package_fixture._write_json(package / "experts/node-a/index.json", built["expert"])
    sizes = (12582912, 16777216, 4, 4)
    shapes = ([64, 192, 512], [64, 512, 256], [2], [2])
    strides = ([98304, 512, 1], [131072, 256, 1], [1], [1])
    names = {"embedding": "resident.layer.0.w_uk_t", "router": "resident.layer.0.w_uv"}
    offset = 0
    for index, (operand, view) in enumerate(zip(built["plan"]["resident_operands"], built["resident"]["views"])):
        name = names.get(operand["view_id"], operand["view_id"])
        operand.update(view_id=name, shape=shapes[index], element_strides=strides[index], bytes=sizes[index])
        view.update(view_id=name, shape=shapes[index], element_strides=strides[index], offset=offset,
                    length=sizes[index], sha256=verifier.digest(bytes(sizes[index])))
        offset += sizes[index]
    for node in built["plan"]["nodes"]:
        node["resident_views"] = [names.get(name, name) for name in node["resident_views"]]
    (package / "resident/resident.pack").write_bytes(bytes(offset))
    built["resident"].update(pack_bytes=offset, data_bytes=offset, pack_sha256=verifier.digest(bytes(offset)))
    built["model"]["totals"]["resident_pack_bytes"] = offset
    package_sha = _publish_metadata(package, built)
    results = root / "fake-results.bin"
    results.write_bytes(q + value + q + value)
    native = root / "fake-native"
    native.write_text(
        f"#!{sys.executable}\nimport hashlib,json,sys\nfrom pathlib import Path\n"
        "raw=sys.stdin.buffer.read()\nassert len(raw)==58818560\n"
        f"assert hashlib.sha256(raw[:32768]).hexdigest()=={verifier.digest(raw['q_latent_bmm.a.storage'])!r}\n"
        "assert raw[98304:]==bytes(58720256)\n"
        f"source=Path({str(Path(verifier.__file__).with_name('latent_bmm_native_probe.cpp'))!r}).read_bytes()\n"
        "print(json.dumps({'protocol':'latent-bmm-native-v1','source_sha256':hashlib.sha256(source).hexdigest(),"
        "'cublas_version':130101,'driver_version':13000,'compute_capability':[12,1],'sm_count':48}),file=sys.stderr)\n"
        f"sys.stdout.buffer.write(Path({str(results)!r}).read_bytes())\n"
    )
    native.chmod(0o700)
    return measurement, package, native, root / "result", measurement_sha, package_sha


class LatentBmmNativeResultTest(unittest.TestCase):
    def test_records_layout_difference_without_requiring_bit_exact(self):
        q = b"\x80\x3f" * 32768  # BF16 1
        value = b"\x00\x40" * 16384  # BF16 2
        package_q = b"\x81\x3f" + q[2:]  # one BF16 ULP in one element
        result = verifier.check_result(q + value + package_q + value, {"q": q, "value": value})
        self.assertTrue(result["numerical_gate_passed"])
        self.assertTrue(result["comparisons"]["observed_q"]["bitwise_equal"])
        metric = result["comparisons"]["package_q"]
        self.assertFalse(metric["bitwise_equal"])
        self.assertEqual(metric["max_abs"], 0.0078125)
        self.assertGreater(metric["normalized_rmse"], 0)
        self.assertLess(metric["normalized_rmse"], 0.01)
        self.assertFalse(result["layout_comparisons"]["q"]["bitwise_equal"])

    def test_failure_diagnostics_do_not_publish_an_unbound_measurement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            measurement = root / "measurement"
            measurement.mkdir()
            (measurement / "measurement.json").write_text("{}")
            output = root / "result"
            with self.assertRaisesRegex(ValueError, "measurement root"):
                verifier.run(measurement, root / "absent-package", root / "absent-probe", output)
            self.assertFalse(output.exists())
            staging = next(root.glob(".latent-bmm-native-*"))
            self.assertFalse((staging / "receipt.json").exists())
            self.assertFalse(json.loads((staging / "failure.json").read_text())["accepted"])

    def test_runs_real_retained_package_reader_and_publishes_only_after_child_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = fixture(Path(temporary))
            verifier.run(*args[:4], expected_measurement_sha256=args[4], expected_model_root_sha256=args[5])
            report = json.loads((args[3] / "receipt.json").read_text())
            self.assertTrue(report["numerical_gate_passed"])
            self.assertFalse(report["full_layer_qualified"])
            self.assertFalse(report["plugin_qualified"])
            self.assertEqual(report["package_reader_sha256"], READER_SHA256)
            self.assertEqual(report["measurement_sha256"], args[4])
            self.assertEqual(report["package"]["model_index_sha256"], args[5])
            self.assertEqual(report["input_bytes"], 58818560)
            self.assertEqual((args[3] / "native.bin").stat().st_size, 196608)

    def test_rejects_nonfinite_truncated_and_out_of_gate_results(self):
        q, value = b"\x80\x3f" * 32768, b"\x00\x40" * 16384
        reference = {"q": q, "value": value}
        with self.assertRaisesRegex(ValueError, "length"):
            verifier.check_result((q + value) * 2 + b"x", reference)
        for package_q in (b"\x00\x40" * 32768, b"\xc0\x7f" + q[2:]):
            result = verifier.check_result(q + value + package_q + value, reference)
            self.assertFalse(result["numerical_gate_passed"])
            json.dumps(result, allow_nan=False)

    def test_failed_child_or_numerical_gate_retains_raw_without_acceptance(self):
        for failure, reason in (
            ("child", "native BMM failed with exit 9"),
            ("numbers", "native BMM numerical gate failed; raw/metrics retained"),
            ("length", "latent BMM probe/reference result length differs"),
            ("source", "latent BMM native identity differs"),
            ("late-package", "retained Resident pack identity/hash differs"),
        ):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                args = fixture(root)
                if failure == "child":
                    args[2].write_text(args[2].read_text() + "sys.exit(9)\n")
                elif failure == "numbers":
                    (root / "fake-results.bin").write_bytes(b"\x00\x40" * 98304)
                elif failure == "length":
                    (root / "fake-results.bin").write_bytes(b"short")
                elif failure == "source":
                    args[2].write_text(args[2].read_text().replace("hashlib.sha256(source).hexdigest()", "'0'*64"))
                else:
                    args[2].write_text(args[2].read_text() +
                                      f"with Path({str(args[1] / 'resident/resident.pack')!r}).open('r+b') as f: f.write(b'X')\n")
                with self.assertRaisesRegex(
                    (ValueError, verifier.operands.ResidentOperandOracleError), reason
                ) as caught:
                    verifier.run(*args[:4], expected_measurement_sha256=args[4], expected_model_root_sha256=args[5])
                self.assertFalse(args[3].exists())
                staging = next(root.glob(".latent-bmm-native-*"))
                self.assertFalse((staging / "receipt.json").exists())
                self.assertEqual((staging / "native.bin").read_bytes(), (root / "fake-results.bin").read_bytes())
                self.assertIn(b'"protocol": "latent-bmm-native-v1"', (staging / "stderr.log").read_bytes())
                diagnostic = json.loads((staging / "failure.json").read_text())
                self.assertFalse(diagnostic["accepted"])
                self.assertEqual(diagnostic["reason"], str(caught.exception))
                if failure in ("numbers", "late-package"):
                    comparison = json.loads((staging / "comparison.json").read_text())
                    self.assertEqual(comparison["numerical_gate_passed"], failure == "late-package")

    def test_raw_path_fifo_hash_and_external_package_root_fail_before_native(self):
        for failure, reason in (
            ("path", "latent BMM raw artifact path/size differs"),
            ("fifo", "not a regular non-symlink file"),
            ("hash", "latent BMM raw artifact hash differs"),
            ("package-root", "external Model root hash differs"),
            ("stride", "latent BMM observed storage differs"),
        ):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                args = list(fixture(root))
                receipt = args[0] / "measurement.json"
                if failure in ("path", "stride"):
                    measured = json.loads(receipt.read_text())
                    if failure == "path":
                        measured["raw_artifacts"]["q_latent_bmm.a.storage"]["file"] = "../input.bin"
                    else:
                        measured["calls"][0]["arguments"]["a"]["element_strides"] = [192, 12288, 1]
                    args[4] = package_fixture._write_json(receipt, measured)
                elif failure == "package-root":
                    args[5] = "0" * 64
                else:
                    path = args[0] / "q_latent_bmm.a.storage.bin"
                    if failure == "fifo":
                        path.unlink()
                        os.mkfifo(path)
                    else:
                        path.write_bytes(bytes(32768))
                with self.assertRaisesRegex(
                    (ValueError, verifier.operands.ResidentOperandOracleError), reason
                ):
                    verifier.run(*args[:4], expected_measurement_sha256=args[4], expected_model_root_sha256=args[5])
                self.assertFalse(args[3].exists())
                staging = next(root.glob(".latent-bmm-native-*"))
                self.assertFalse((staging / "native.bin").exists())


if __name__ == "__main__":
    unittest.main()
