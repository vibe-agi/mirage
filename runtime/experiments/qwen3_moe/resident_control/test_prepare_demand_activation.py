"""Offline Activation seam; tiny real Package bytes, never a CUDA qualification."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from test_model_package import _buffer, _build_package, _node, _write_json
from mirage.model_activation import load_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package
from mirage.errors import MirageError


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture(stage):
    """Two small legal domains (12 + 16), built and genuinely bound offline."""
    root = stage / "model"
    values = _build_package(root)
    plan, resident, expert, model = (values[k] for k in ("plan", "resident", "expert", "model"))
    identity = plan["identity"]
    identity.update(model_id="Qwen/Qwen3-30B-A3B-FP8",
                    revision="d206ba732169f29bb77fbf80fc2c4b81d4d30782")
    kernel = "qwen3_moe.fp8_routed_expert.v1"
    quant = "qwen3_moe.fp8_e4m3.ue8m0.v1"
    plan["nodes"][2].update(kernel_id=kernel, workspace_bytes=45920256)
    plan["nodes"][3].update(dependencies=["experts2"], inputs=["hidden2"])
    plan["nodes"][3:3] = [
        _node("router2", "router", ["experts"], ["hidden1"], ["ids2", "weights2"]),
        _node("experts2", "routed-expert", ["router2"], ["hidden1", "ids2", "weights2"],
              ["hidden2"], kernel_id=kernel),
    ]
    plan["nodes"][4]["workspace_bytes"] = 45920256
    plan["buffers"][1]["live_through"] = 5
    plan["buffers"][3:5] = [
        _buffer("route_ids", "scratch", "int32", 4, [1024, 8], 1, 2),
        _buffer("route_weights", "scratch", "fp32", 4, [1024, 8], 1, 2),
    ]
    plan["buffers"][5:] = [
        _buffer("hidden1", "scratch", "bf16", 2, [2], 2, 4),
        _buffer("ids2", "scratch", "int32", 4, [1024, 8], 3, 4),
        _buffer("weights2", "scratch", "fp32", 4, [1024, 8], 3, 4),
        _buffer("hidden2", "scratch", "bf16", 2, [2], 4, 5),
        _buffer("final_hidden", "output", "bf16", 2, [2], 5, 8),
        _buffer("logits", "output", "bf16", 2, [2], 6, 8),
        _buffer("greedy", "output", "int32", 4, [1], 7, 8),
    ]
    domain = plan["routed_domains"][0]
    domain.update(expert_count=12, top_k=8, expert_kernel_id=kernel, quantization_id=quant)
    plan["routed_domains"].append(domain | dict(domain_id="layer-2", layer_id=2,
        router_node_id="router2", expert_node_id="experts2", route_ids_buffer="ids2",
        route_weights_buffer="weights2", expert_count=16))
    plan_sha = _write_json(root / "plan.json", plan)
    resident.update(identity=identity, plan_sha256=plan_sha)
    resident_sha = _write_json(root / "resident/index.json", resident)
    prototype = deepcopy(expert["blocks"][0])
    blocks, pack = [], bytearray()
    for layer, count in ((1, 12), (2, 16)):
        for ordinal in range(count):
            payload = struct.pack("<I", layer * 1000 + ordinal)
            block = deepcopy(prototype)
            block.update(layer_id=layer, expert_id=ordinal, pack_offset=len(pack),
                         sha256=sha(payload + bytes(4)))
            tensor = block["tensors"][0]
            tensor["sha256"] = sha(payload)
            tensor["sources"][0].update(name=f"fixture.layer{layer}.expert{ordinal}",
                                        offset=len(pack), sha256=sha(payload))
            blocks.append(block)
            pack.extend(payload + bytes(4))
    expert.update(model_id=identity["model_id"], revision=identity["revision"], kernel_id=kernel,
                  quantization_id=quant, blocks=blocks, pack_bytes=224, data_bytes=112,
                  padding_bytes=112, pack_sha256=sha(pack),
                  workspace={"bytes_per_token": 44844, "max_tokens": 1024})
    (root / "experts/node-a/experts.pack").write_bytes(pack)
    expert_sha = _write_json(root / "experts/node-a/index.json", expert)
    model.update(identity=identity, plan={"relative_path": "plan.json", "index_sha256": plan_sha},
                 resident={"relative_path": "resident/index.json", "index_sha256": resident_sha})
    model["experts"][0]["index_sha256"] = expert_sha
    model["totals"].update(expert_blocks=28, expert_pack_bytes=224)
    root_sha = _write_json(root / "model.index.json", model)
    bind_model_package(root, stage / "binding.json", expected_model_index_sha256=root_sha)
    activation = {"schema_version": 1, "runtime_abi": "mirage-model-runtime-v1", "target": identity,
        "model_package_dir": "model", "binding_receipt": "binding.json", "model_index_sha256": root_sha,
        "limits": {"sessions": 1, "positions": 128, "cuda_uma_ceiling_bytes": 96 * 1024**3},
        "expert_pools": [{"pool_id": "resident-control", "kernel_id": kernel, "quantization_id": quant,
                          "slots": 28, "demand_slots": 8, "prewarm_blocks": 28}],
        "io": {"mode": "direct-pread", "queue_depth": 6144, "register_files": False,
               "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"}}
    activation_sha = _write_json(stage / "activation.json", activation)
    validate_model_activation(load_model_activation_manifest(stage / "activation.json"))
    return activation, activation_sha


class DemandActivationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="qwen-demand-activation-")
        self.addCleanup(self.temporary.cleanup)
        # macOS /var is a system symlink; test the real directory, not an alias.
        self.root = Path(self.temporary.name).resolve()
        self.source, self.output = self.root / "source", self.root / "demand"
        self.original, self.expected_sha = fixture(self.source)

    def prepare(self, slots=16, **changes):
        from prepare_demand_activation import prepare
        return prepare(**(dict(source_stage=self.source, source_activation_sha256=self.expected_sha,
                               slots=slots, output=self.output) | changes))

    def test_only_capacity_and_prewarm_change_with_empty_readonly_mountpoints(self):
        before = {p.relative_to(self.source): (p.read_bytes(), p.stat())
                  for p in self.source.rglob("*") if p.is_file()}
        receipt = self.prepare()
        actual = json.loads((self.output / "activation.json").read_bytes())
        expected = deepcopy(self.original)
        expected["expert_pools"][0].update(slots=16, prewarm_blocks=0)
        self.assertEqual(actual, expected)
        self.assertEqual((receipt["minimum_slots"], receipt["maximum_slots"]), (16, 28))
        self.assertEqual(receipt["activation_sha256"], sha((self.output / "activation.json").read_bytes()))
        self.assertEqual(json.loads((self.output / "receipt.json").read_bytes()), receipt)
        self.assertEqual(list((self.output / "model").iterdir()), [])
        self.assertEqual((self.output / "binding.json").read_bytes(), b"")
        self.assertTrue(receipt["runtime_binding_revalidation_required"])
        self.assertFalse(receipt["source_binding_revalidated"])
        self.assertEqual(receipt["package_payload_bytes_read"], 0)
        for relative, (raw, observed) in before.items():
            path = self.source / relative
            self.assertEqual(path.read_bytes(), raw)
            for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"):
                self.assertEqual(getattr(path.stat(), field), getattr(observed, field))

    def test_full_capacity_baseline_is_also_unwarmed_and_cli_requires_explicit_source_sha(self):
        script = Path(__file__).with_name("prepare_demand_activation.py")
        args = [sys.executable, str(script), "--source-stage", str(self.source),
                "--slots", "28", "--output", str(self.output)]
        missing = subprocess.run(args, capture_output=True, text=True, timeout=5)
        self.assertNotEqual(missing.returncode, 0)
        self.assertFalse(self.output.exists())
        completed = subprocess.run(args + ["--source-activation-sha256", self.expected_sha],
                                   capture_output=True, text=True, timeout=5)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        receipt = json.loads(completed.stdout)
        self.assertEqual(receipt["source_activation_sha256"], self.expected_sha)
        actual = json.loads((self.output / "activation.json").read_bytes())
        expected = deepcopy(self.original)
        expected["expert_pools"][0]["prewarm_blocks"] = 0
        self.assertEqual(actual, expected)

    def test_capacity_must_fit_largest_layer_not_just_top_k(self):
        for slots in (True, 0, -1, 8, 15, 29, 6145, 1.5):
            with self.subTest(slots=slots), self.assertRaises(MirageError):
                self.prepare(slots)
            self.assertFalse(self.output.exists())

    def test_source_sha_and_retained_policy_are_not_silently_changed(self):
        for digest in ("0" * 64, "B" * 64, "b92e148d", None):
            with self.subTest(digest=digest), self.assertRaises(MirageError):
                self.prepare(source_activation_sha256=digest)
            self.assertFalse(self.output.exists())
        changes = (
            lambda a: a["expert_pools"][0].update(demand_slots=1),
            lambda a: a["expert_pools"].append(dict(a["expert_pools"][0], pool_id="second")),
            lambda a: a["io"].update(queue_depth=28),
            lambda a: a["io"].update(mode="io-uring-direct", register_files=True),
            lambda a: a["integrity"].update(fault="sha256"),
            lambda a: a.update(model_package_dir="../source/model"),
            lambda a: a.update(binding_receipt=str(self.source / "binding.json")),
            lambda a: a["target"].update(graph_sha256="0" * 64),
        )
        for index, change in enumerate(changes):
            altered = deepcopy(self.original)
            change(altered)
            digest = _write_json(self.source / "activation.json", altered)
            with self.subTest(change=index), self.assertRaises(MirageError):
                self.prepare(source_activation_sha256=digest)
            self.assertFalse(self.output.exists())

    def test_metadata_digest_and_binding_identity_are_checked_without_opening_payloads(self):
        original_open = os.open

        def no_payload(path, *args, **kwargs):
            if os.fspath(path).endswith(".pack"):
                raise AssertionError("preparer opened a weight payload")
            return original_open(path, *args, **kwargs)

        with patch("os.open", side_effect=no_payload):
            self.prepare()
        path = self.source / "model/plan.json"
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        # Refresh only the claimed local identity, not its bound content hash.
        binding_path = self.source / "binding.json"
        binding = json.loads(binding_path.read_bytes())
        for item in binding["files"]:
            if item["relative_path"] == "plan.json":
                from dataclasses import asdict
                from mirage.io_reader import LocalFileIdentity
                item["file"] = asdict(LocalFileIdentity.from_stat(path.stat()))
                item["content_bytes"] = len(raw) + 1
        _write_json(binding_path, binding)
        rejected = self.root / "tampered"
        with self.assertRaisesRegex(MirageError, "SHA-256"):
            self.prepare(output=rejected)
        self.assertFalse(rejected.exists())

    def test_fifo_metadata_is_rejected_promptly_and_no_completion_root_appears(self):
        path = self.source / "activation.json"
        path.unlink()
        os.mkfifo(path)
        script = Path(__file__).with_name("prepare_demand_activation.py")
        result = subprocess.run([sys.executable, str(script), "--source-stage", str(self.source),
            "--source-activation-sha256", self.expected_sha, "--slots", "16", "--output", str(self.output)],
            capture_output=True, text=True, timeout=3)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("regular file", result.stderr)
        self.assertFalse(self.output.exists())

    def test_local_metadata_uses_runtime_eight_mib_limit_before_reading_or_parsing(self):
        with (self.source / "activation.json").open("r+b") as stream:
            stream.truncate(8 * 1024**2 + 1)
        with self.assertRaisesRegex(MirageError, "metadata extent"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_symlink_traversal_and_existing_output_are_never_reused(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        for source in (alias, self.source / ".." / "source"):
            with self.subTest(source=source), self.assertRaises(MirageError):
                self.prepare(source_stage=source)
        for output in (self.source / "child", self.root / "missing" / ".." / "demand", alias / "child"):
            with self.subTest(output=output), self.assertRaises(MirageError):
                self.prepare(output=output)
        self.output.mkdir()
        with self.assertRaises(MirageError):
            self.prepare()
        marker = self.output / "activation.json"
        marker.write_bytes(b"already published")
        with self.assertRaises(MirageError):
            self.prepare()
        self.assertEqual(marker.read_bytes(), b"already published")
        path = self.source / "model/plan.json"
        moved = self.source / "held-plan.json"
        path.rename(moved)
        path.symlink_to(moved)
        with self.assertRaises(MirageError):
            self.prepare(output=self.root / "symlink-plan")

    def test_source_fd_change_during_read_cannot_publish(self):
        original_pread = os.pread
        changed = False

        def mutate_after_read(fd, size, offset):
            nonlocal changed
            raw = original_pread(fd, size, offset)
            if not changed:
                changed = True
                with (self.source / "activation.json").open("ab") as stream:
                    stream.write(b" ")
            return raw

        with patch("os.pread", side_effect=mutate_after_read), self.assertRaisesRegex(MirageError, "changed"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_publish_failure_leaves_no_activation_and_refuses_retry_over_incomplete_directory(self):
        replace = Path.replace

        def fail_root(source, target, *args, **kwargs):
            if Path(target) == self.output / "activation.json":
                self.assertFalse(Path(target).exists())
                self.assertEqual((self.output / "binding.json").read_bytes(), b"")
                self.assertEqual(list((self.output / "model").iterdir()), [])
                self.assertTrue((self.output / "receipt.json").is_file())
                raise OSError("fixture root publication failure")
            return replace(source, target, *args, **kwargs)

        with patch.object(Path, "replace", fail_root), self.assertRaisesRegex(OSError, "publication failure"):
            self.prepare()
        self.assertFalse((self.output / "activation.json").exists())
        self.assertEqual({p.name for p in self.output.iterdir()}, {"receipt.json", "binding.json", "model"})
        with self.assertRaises(MirageError):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
