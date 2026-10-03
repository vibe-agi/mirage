"""Offline tiny packages; execution crosses the actual native activation seam.

The test supplies integer arithmetic only to make CUDA results independently
checkable. It does not qualify an official Target's numerical implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from test_model_package import _buffer, _identity, _node, _write_json

from mirage.errors import MirageError
from mirage.io_reader import LocalFileIdentity
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)
from mirage.model_binding import bind_model_package


def build_fixture(workspace: Path, *, sessions: int = 1, two_pools: bool = False,
                  expert_index_min_bytes: int = 0) -> Path:
    """Build and bind two complete, aligned Expert Blocks, not a mock Catalog."""
    root = workspace / "model"
    resident_root = root / "resident"
    expert_root = root / "experts" / "node-a"
    resident_root.mkdir(parents=True)
    expert_root.mkdir(parents=True)
    identity = _identity(storage_dtype="int32")
    identity.update(compute_dtype="int32", accumulation_dtype="int32")
    resident_pack = bytes(64) + struct.pack("<i", 3)
    (resident_root / "resident.pack").write_bytes(resident_pack)
    view = {"view_id": "bias", "offset": 64, "length": 4, "dtype": "int32",
            "element_bytes": 4, "shape": [1], "element_strides": [1], "alignment": 64,
            "sha256": hashlib.sha256(resident_pack[64:]).hexdigest(), "sources": [],
            "source_set_sha256": hashlib.sha256(b"[]").hexdigest()}
    resident_kernel, expert_kernel = "fixture.cuda.resident", "fixture.cuda.routed"
    quantization = "fixture.int32.block"
    nodes = [
        _node("prepare", "resident", [], ["tokens"], ["hidden"], mutable_state=["kv"],
              resident_views=["bias"], kernel_id=resident_kernel),
        _node("router", "router", ["prepare"], ["hidden"], ["route_ids", "route_weights"],
              kernel_id=resident_kernel),
        _node("experts", "routed-expert", ["router"], ["hidden", "route_ids", "route_weights"],
              ["final_hidden"], kernel_id=expert_kernel),
        _node("logits", "resident", ["experts"], ["final_hidden"], ["logits"], kernel_id=resident_kernel),
        _node("argmax", "resident", ["logits"], ["logits"], ["greedy"], kernel_id=resident_kernel),
    ]
    plan = {"schema_version": 1, "plan_kind": "mirage-model-execution-plan", "identity": identity,
            "limits": {"max_sessions": sessions, "max_positions": 8, "vocab_size": 16},
            "buffers": [
                _buffer("tokens", "input", "int32", 4, [1], 0, 0),
                _buffer("kv", "session-state", "int32", 4, [1], 0, 0),
                _buffer("hidden", "scratch", "int32", 4, [2], 0, 2),
                _buffer("route_ids", "scratch", "int32", 4, [1, 1], 1, 2),
                _buffer("route_weights", "scratch", "fp32", 4, [1, 1], 1, 2),
                _buffer("final_hidden", "output", "int32", 4, [2], 2, 5),
                _buffer("logits", "output", "int32", 4, [2], 3, 5),
                _buffer("greedy", "output", "int32", 4, [1], 4, 5),
            ],
            "resident_operands": [{**{key: view[key] for key in (
                "view_id", "dtype", "element_bytes", "shape", "element_strides")}, "bytes": 4}],
            "nodes": nodes,
            "routed_domains": [{"domain_id": "synthetic-seven", "layer_id": 7,
                "router_node_id": "router", "expert_node_id": "experts", "route_ids_buffer": "route_ids",
                "route_weights_buffer": "route_weights", "expert_id_start": 0, "expert_count": 2,
                "top_k": 1, "expert_kernel_id": expert_kernel, "expert_kernel_plugin_abi": 1,
                "quantization_id": quantization}],
            "outputs": {"final_hidden_buffer": "final_hidden", "logits_buffer": "logits",
                        "greedy_token_buffer": "greedy"}}
    if two_pools:
        # A new complete offline fixture, before any binding is published.
        # Merely adding a pool_id would still select the same native Pool key.
        plan["nodes"][2]["outputs"] = ["first_hidden"]
        second_router = _node("router-second", "router", ["experts"], ["first_hidden"],
                              ["route_ids_second", "route_weights_second"], kernel_id=resident_kernel)
        second_router["operation_id"] = "fixture.operation.router"
        second_experts = _node("experts-second", "routed-expert", ["router-second"],
                               ["first_hidden", "route_ids_second", "route_weights_second"],
                               ["final_hidden"], kernel_id="fixture.cuda.routed.second")
        second_experts["operation_id"] = "fixture.operation.experts"
        plan["nodes"][3:3] = [second_router, second_experts]
        plan["nodes"][5]["dependencies"] = ["experts-second"]
        plan["buffers"][5:] = [
            _buffer("first_hidden", "scratch", "int32", 4, [2], 2, 4),
            _buffer("route_ids_second", "scratch", "int32", 4, [1, 1], 3, 4),
            _buffer("route_weights_second", "scratch", "fp32", 4, [1, 1], 3, 4),
            _buffer("final_hidden", "output", "int32", 4, [2], 4, 7),
            _buffer("logits", "output", "int32", 4, [2], 5, 7),
            _buffer("greedy", "output", "int32", 4, [1], 6, 7),
        ]
        plan["routed_domains"].append({"domain_id": "synthetic-eight", "layer_id": 8,
            "router_node_id": "router-second", "expert_node_id": "experts-second",
            "route_ids_buffer": "route_ids_second", "route_weights_buffer": "route_weights_second",
            "expert_id_start": 0, "expert_count": 2, "top_k": 1,
            "expert_kernel_id": "fixture.cuda.routed.second", "expert_kernel_plugin_abi": 1,
            "quantization_id": quantization})
    plan_sha = _write_json(root / "plan.json", plan)
    resident = {"schema_version": 1, "package_kind": "mirage-resident-execution-package",
                "compiler_id": "native-routed-fixture", "identity": identity, "plan_sha256": plan_sha,
                "build_contract_sha256": "d" * 64, "pack_relative_path": "resident.pack",
                "pack_sha256": hashlib.sha256(resident_pack).hexdigest(), "alignment": 64,
                "data_bytes": 4, "padding_bytes": 64, "pack_bytes": len(resident_pack), "views": [view]}
    resident_sha = _write_json(resident_root / "index.json", resident)
    blocks, pack = [], bytearray()
    for expert_id, coefficients in enumerate(((2, 3), (5, -7))):
        weight = struct.pack("<2i", *coefficients)
        block = weight + bytes(4096 - len(weight))
        pack.extend(block)
        blocks.append({"layer_id": 7, "expert_id": expert_id, "owner": "node-a",
            "pack_offset": expert_id * 4096, "useful_bytes": 8, "stored_bytes": 4096, "padding_bytes": 4088,
            "sha256": hashlib.sha256(block).hexdigest(), "tensors": [{"role": "weight", "block_offset": 0,
                "length": 8, "dtype": "I32", "shape": [2], "element_strides": [1],
                "sha256": hashlib.sha256(weight).hexdigest(), "sources": [{
                    "name": f"fixture.expert.{expert_id}.weight", "shard": "offline-fixture.bin",
                    "offset": expert_id * 8, "length": 8, "sha256": hashlib.sha256(weight).hexdigest()}]}]})
    (expert_root / "experts.pack").write_bytes(pack)
    expert = {"schema_version": 1, "package_kind": "mirage-expert-execution-package", "scope": "routed-experts",
        "compiler_id": "native-routed-fixture", "model_id": identity["model_id"], "revision": identity["revision"],
        "source_layout_sha256": identity["source_layout_sha256"], "source_manifest_sha256": "d" * 64,
        "config_sha256": "e" * 64, "owner": "node-a", "target_sm": "sm_121", "kernel_id": expert_kernel,
        "kernel_plugin_abi": 1, "quantization_id": quantization, "quantization": {},
        "workspace": {"bytes_per_token": 64, "max_tokens": 1}, "alignment": 4096, "pack_gap_bytes": 0,
        "arena_slot_bytes": 4096, "data_bytes": 16, "padding_bytes": 8176, "pack_bytes": 8192,
        "pack_sha256": hashlib.sha256(pack).hexdigest(), "blocks": blocks}
    expert_sha = _write_json(expert_root / "index.json", expert)
    if expert_index_min_bytes:
        # Whitespace is valid JSON, so this exercises the real byte-capacity
        # admission without changing Expert semantics or fabricating a Binding.
        # The ordinary verified binder below authenticates these exact bytes.
        index_path = expert_root / "index.json"
        with index_path.open("ab") as stream:
            remaining = max(0, expert_index_min_bytes - stream.tell())
            while remaining:
                count = min(1024**2, remaining)
                stream.write(b" " * count)
                remaining -= count
        expert_sha = hashlib.sha256(index_path.read_bytes()).hexdigest()
    model = {"schema_version": 1, "package_kind": "mirage-model-execution-package",
        "compiler_id": "native-routed-fixture", "identity": identity,
        "plan": {"relative_path": "plan.json", "index_sha256": plan_sha},
        "resident": {"relative_path": "resident/index.json", "index_sha256": resident_sha},
        "experts": [{"owner": "node-a", "relative_path": "experts/node-a/index.json", "index_sha256": expert_sha}],
        "totals": {"resident_pack_bytes": 68, "expert_pack_bytes": 8192, "expert_blocks": 2, "expert_packages": 1}}
    if two_pools:
        second_root = root / "experts/node-b"
        second_root.mkdir()
        (second_root / "experts.pack").write_bytes(pack)
        second = deepcopy(expert)
        second.update(owner="node-b", kernel_id="fixture.cuda.routed.second")
        for block in second["blocks"]:
            block.update(layer_id=8, owner="node-b")
            source = block["tensors"][0]["sources"][0]
            source.update(name=f"fixture.layer8.expert.{block['expert_id']}.weight",
                          offset=16 + block["expert_id"] * 8)
        second_sha = _write_json(second_root / "index.json", second)
        model["experts"].append({"owner": "node-b", "relative_path": "experts/node-b/index.json",
                                 "index_sha256": second_sha})
        model["totals"].update(expert_pack_bytes=16384, expert_blocks=4, expert_packages=2)
    model_sha = _write_json(root / "model.index.json", model)
    bind_model_package(root, workspace / "binding.json", expected_model_index_sha256=model_sha)
    activation = {"schema_version": 1, "runtime_abi": "mirage-model-runtime-v1", "target": identity,
        "model_package_dir": "model", "binding_receipt": "binding.json", "model_index_sha256": model_sha,
        "limits": {"sessions": sessions, "positions": 8, "cuda_uma_ceiling_bytes": 1048576},
        "expert_pools": [{"pool_id": "primary", "kernel_id": expert_kernel, "quantization_id": quantization,
                          "slots": sessions, "demand_slots": sessions, "prewarm_blocks": 0}],
        "io": {"mode": "direct-pread", "queue_depth": 2, "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"}}
    if two_pools:
        activation["expert_pools"].append({"pool_id": "secondary", "kernel_id": "fixture.cuda.routed.second",
            "quantization_id": quantization, "slots": sessions, "demand_slots": sessions, "prewarm_blocks": 0})
    path = workspace / "activation.json"
    _write_json(path, activation)
    return path


def _reseal_metadata(workspace: Path) -> None:
    """Build an internally fingerprint-consistent *untrusted* negative input.

    Deliberately do not call the verified binder: malformed package semantics
    should be rejected natively, not hidden by a stale file SHA/stat first.
    """
    root = workspace / "model"
    plan_sha = hashlib.sha256((root / "plan.json").read_bytes()).hexdigest()
    resident_path = root / "resident/index.json"
    resident = json.loads(resident_path.read_bytes())
    resident["plan_sha256"] = plan_sha
    resident_sha = _write_json(resident_path, resident)
    model_path = root / "model.index.json"
    model = json.loads(model_path.read_bytes())
    model["plan"]["index_sha256"] = plan_sha
    model["resident"]["index_sha256"] = resident_sha
    for expert in model["experts"]:
        expert["index_sha256"] = hashlib.sha256((root / expert["relative_path"]).read_bytes()).hexdigest()
    model_sha = _write_json(model_path, model)
    activation_path = workspace / "activation.json"
    activation = json.loads(activation_path.read_bytes())
    activation["model_index_sha256"] = model_sha
    _write_json(activation_path, activation)
    binding_path = workspace / "binding.json"
    binding = json.loads(binding_path.read_bytes())
    binding["model_index_sha256"] = model_sha
    for row in binding["files"]:
        with (root / row["relative_path"]).open("rb") as stream:
            raw = stream.read()
            row["file"] = asdict(LocalFileIdentity.from_stat(os.fstat(stream.fileno())))
        row["content_bytes"] = len(raw)
        row["content_sha256"] = hashlib.sha256(raw).hexdigest()
    _write_json(binding_path, binding)


class RoutedPackageFixtureTest(unittest.TestCase):
    def test_two_pool_fixture_has_distinct_domains_and_complete_verified_binding(self):
        with tempfile.TemporaryDirectory(prefix="mirage-routed-two-pool-fixture-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace, two_pools=True)
            manifest = load_model_activation_manifest(activation)
            checked = validate_model_activation(manifest)
            keys = [(pool.kernel_id, pool.quantization_id) for pool in manifest.expert_pools]
            self.assertEqual(keys, [("fixture.cuda.routed", "fixture.int32.block"),
                                    ("fixture.cuda.routed.second", "fixture.int32.block")])
            self.assertEqual(manifest.limits.sessions, 1)
            self.assertEqual([(pool.slots, pool.demand_slots, pool.prewarm_blocks)
                              for pool in manifest.expert_pools], [(1, 1, 0), (1, 1, 0)])
            self.assertEqual(checked.package.expert_block_count, 4)
            self.assertEqual(checked.package.expert_pack_bytes, 16384)
            self.assertEqual(len(checked.package.expert_pools), 2)
            root = workspace / "model"
            plan = json.loads((root / "plan.json").read_bytes())
            self.assertEqual([node["node_id"] for node in plan["nodes"]],
                             ["prepare", "router", "experts", "router-second", "experts-second", "logits", "argmax"])
            self.assertEqual([(domain["layer_id"], domain["expert_count"], domain["top_k"])
                              for domain in plan["routed_domains"]], [(7, 2, 1), (8, 2, 1)])
            self.assertEqual([domain["expert_kernel_id"] for domain in plan["routed_domains"]],
                             [key[0] for key in keys])
            binding = json.loads((workspace / "binding.json").read_bytes())
            self.assertTrue(binding["content_verified"])
            self.assertEqual(len(binding["files"]), 8)
            for row in binding["files"]:
                with (root / row["relative_path"]).open("rb") as stream:
                    payload = stream.read()
                    observed = LocalFileIdentity.from_stat(os.fstat(stream.fileno()))
                self.assertEqual(row["file"], asdict(observed))
                self.assertEqual(row["content_sha256"], hashlib.sha256(payload).hexdigest())
                self.assertEqual(row["content_bytes"], len(payload))

    def test_two_live_sessions_use_one_valid_pool_and_leave_default_fixture_unchanged(self):
        for sessions in (1, 2):
            with self.subTest(sessions=sessions), tempfile.TemporaryDirectory(prefix="mirage-routed-fixture-") as raw:
                workspace = Path(raw)
                activation = build_fixture(workspace, sessions=sessions) if sessions == 2 else build_fixture(workspace)
                manifest = load_model_activation_manifest(activation)
                checked = validate_model_activation(manifest)
                self.assertEqual(manifest.limits.sessions, sessions)
                self.assertEqual(checked.package.plan.max_sessions, sessions)
                self.assertEqual(checked.package.expert_block_count, 2)
                self.assertEqual(len(manifest.expert_pools), 1)
                self.assertEqual(manifest.expert_pools[0].slots, sessions)
                self.assertEqual(manifest.expert_pools[0].demand_slots, sessions)
                self.assertEqual(manifest.expert_pools[0].prewarm_blocks, 0)
                self.assertEqual(manifest.io.queue_depth, 2)
                self.assertEqual(checked.budget.all_session_buffer_bytes,
                                 checked.budget.per_session_buffer_bytes * sessions)
                pack = (workspace / "model/experts/node-a/experts.pack").read_bytes()
                self.assertEqual(len(pack), 8192)
                self.assertEqual(struct.unpack_from("<2i", pack, 0), (2, 3))
                self.assertEqual(struct.unpack_from("<2i", pack, 4096), (5, -7))


@unittest.skipUnless(os.environ.get("MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"), "native CUDA routed harness not selected")
class NativeRoutedModelPackageTest(unittest.TestCase):
    def reject(self, activation: Path, expected: str | tuple[str, ...]) -> None:
        # Native program does not spawn children. Timeout is only containment:
        # being killed at this limit is a test failure, never accepted evidence.
        result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation)],
            capture_output=True, text=True, timeout=5, check=False, env={**os.environ, "LC_ALL": "C"})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        expected = (expected,) if isinstance(expected, str) else expected
        self.assertTrue(any(message in result.stderr for message in expected), result.stderr)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
        self.assertNotIn("routed-package-tracer=", result.stdout)

    def test_large_verified_expert_index_crosses_both_native_admission_readers(self):
        # The complete official index is larger than the former 64 MiB cap.
        # This is a real 112 MiB JSON file with two tiny complete Expert Blocks,
        # not a full-Target numerical test or a mocked reader/Plugin result.
        with tempfile.TemporaryDirectory(prefix="mirage-large-expert-index-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace, expert_index_min_bytes=112 * 1024**2)
            index_path = workspace / "model/experts/node-a/index.json"
            self.assertEqual(index_path.stat().st_size, 112 * 1024**2)
            checked = validate_model_activation(load_model_activation_manifest(activation))
            self.assertEqual(checked.package.expert_block_count, 2)
            result = subprocess.run(
                [os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation)],
                capture_output=True, text=True, timeout=120, check=False,
                env={**os.environ, "LC_ALL": "C"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
        rows = [line.removeprefix("routed-package-tracer=") for line in result.stdout.splitlines()
                if line.startswith("routed-package-tracer=")]
        self.assertEqual(len(rows), 1, result.stdout)
        report = json.loads(rows[0])
        self.assertEqual(report["outputs"], [[8, 12, 1], [8, 15, 1], [25, -49, 0], [25, -35, 0], [8, 15, 1]])
        self.assertEqual(report["expert_ids"], [0, 0, 1, 1, 0])
        self.assertEqual(report["successful_steps"], 5)
        self.assertEqual(report["failed_steps"], 0)
        self.assertEqual(report["router_launches"], 5)
        self.assertEqual(report["routed_launches"], 5)
        self.assertTrue(report["platform_resources_retired"])
        self.assertTrue(report["fds_retired"])
        self.assertFalse(report["official_target_numerics_qualified"])

    def test_short_io_queue_is_rejected_before_retained_catalog_admission(self):
        # A two-slot Arena with queue_depth 1 (the V4.1 io-uring sibling kept
        # 4096 slots with queue_depth 64): Python and native loader both name
        # the rule instead of the generic retained Catalog settings failure.
        with tempfile.TemporaryDirectory(prefix="mirage-routed-short-queue-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace, sessions=2)
            value = json.loads(activation.read_bytes())
            value["io"]["queue_depth"] = 1
            _write_json(activation, value)
            with self.assertRaisesRegex(MirageError, "cannot cover one demand wave"):
                validate_model_activation(load_model_activation_manifest(activation))
            self.reject(activation, "Model Activation I/O queue depth cannot cover one Arena demand wave")

    def test_model_reader_rejects_expert_index_over_512_mib_before_parsing(self):
        with tempfile.TemporaryDirectory(prefix="mirage-expert-index-over-cap-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            index = workspace / "model/experts/node-a/index.json"
            with index.open("r+b") as stream:
                stream.truncate(512 * 1024**2 + 1)
            # This negative input's metadata fingerprints are coherent; it is
            # deliberately not a verified/accepted Builder output. The size
            # bound must reject before parsing its sparse zero-filled suffix.
            _reseal_metadata(workspace)
            self.reject(activation, "Model Package metadata exceeds bounded reader")

    def test_two_pool_admission_control_and_second_create_failure_retire_owned_resources(self):
        with tempfile.TemporaryDirectory(prefix="mirage-routed-two-pool-admission-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace, two_pools=True)
            validate_model_activation(load_model_activation_manifest(activation))
            root = workspace / "model"
            binding = json.loads((workspace / "binding.json").read_bytes())
            paths = [activation, workspace / "binding.json"] + [
                root / row["relative_path"] for row in binding["files"]]
            original = {path: path.read_bytes() for path in paths}
            for mode, fails in (("two-pool-admission-control", False), ("two-pool-create2-failure", True)):
                with self.subTest(mode=mode):
                    result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"],
                                             str(activation), mode], capture_output=True, text=True,
                                            timeout=30, check=False, env={**os.environ, "LC_ALL": "C"})
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
                    self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
                    lines = [line.removeprefix("routed-package-two-pool=") for line in result.stdout.splitlines()
                             if line.startswith("routed-package-two-pool=")]
                    self.assertEqual(len(lines), 1, result.stdout)
                    self.assertNotIn("routed-package-tracer=", result.stdout)
                    report = json.loads(lines[0])
                    self.assertEqual(report["mode"], mode)
                    self.assertEqual(report["activation_returned"], not fails)
                    self.assertEqual(report["expected_create2_failure_observed"], fails)
                    self.assertEqual(report["error_code"], "unsupported_plugin" if fails else None)
                    self.assertEqual(report["error_message"],
                                     "Routed Expert Plugin activation failed: fixture second Pool create failure"
                                     if fails else None)
                    self.assertEqual(report["create_calls"], 2)
                    self.assertEqual(report["contexts_created"], 1 if fails else 2)
                    self.assertEqual(report["destroy_counts"], [1, 0] if fails else [1, 1])
                    self.assertEqual(report["live_contexts_after_admission"], 0 if fails else 2)
                    self.assertEqual(report["live_contexts_final"], 0)
                    self.assertFalse(report["unexpected_callback"])
                    self.assertEqual(report["resident_contexts"], [0, 0] if fails else [1, 1])
                    self.assertEqual(report["router_launches"], 0)
                    self.assertEqual(report["routed_launches"], 0)
                    self.assertEqual(report["direct_read_attempts"], 0)
                    self.assertEqual(report["direct_read_calls"], 0)
                    self.assertEqual(report["direct_read_bytes"], 0)
                    self.assertEqual(len(report["creates"]), 2)
                    kernels = ["fixture.cuda.routed", "fixture.cuda.routed.second"]
                    for index, row in enumerate(report["creates"]):
                        self.assertEqual(row["attempt"], index + 1)
                        self.assertEqual(row["first_context_alive"], index == 1)
                        self.assertEqual(row["live_contexts_before"], index)
                        self.assertEqual(row["returned_context"], not (fails and index == 1))
                        self.assertGreater(row["fd_count"], report["initial_fd_count"])
                        # Only ResidentOwner has used this platform yet. The
                        # real PackageRuntime Arenas/Page Tables are not part
                        # of this public platform's allocation counters.
                        self.assertEqual(row["platform"], {
                            "active_device_allocations": 0, "active_host_allocations": 1,
                            "active_device_bytes": 0, "active_host_bytes": 68,
                            "active_streams": 0, "active_events": 0,
                        })
                        self.assertEqual(row["package"], {
                            "kernel_id": kernels[index], "target_sm": "sm_121",
                            "quantization_id": "fixture.int32.block", "slot_bytes": 4096,
                            "block_alignment": 4096, "workspace_bytes_per_token": 64,
                            "workspace_max_tokens": 1, "views": [{"role": "weight", "offset": 0,
                                "bytes": 8, "dtype": "int32", "shape": [2], "element_strides": [1]}],
                        })
                    self.assertEqual(report["retired_fd_count"], report["initial_fd_count"])
                    self.assertTrue(report["fds_retired"])
                    self.assertTrue(report["platform_resources_retired"])
                    self.assertEqual(report["retired_platform"], {
                        "active_device_allocations": 0, "active_host_allocations": 0,
                        "active_device_bytes": 0, "active_host_bytes": 0,
                        "active_streams": 0, "active_events": 0,
                    })
                    if fails:
                        self.assertIsNone(report["admission_snapshot"])
                    else:
                        self.assertEqual(report["admission_snapshot"], {
                            "max_sessions": 1, "active_sessions": 0, "successful_steps": 0,
                            "failed_steps": 0, "cancellations": 0,
                        })
                    self.assertEqual(report["scope"], {
                        "admission_only": True, "model_session_opened": False,
                        "official_target_numerics_qualified": False,
                        "platform_snapshot": "CudaExecutionPlatform-only",
                        "pool_allocator_ledger_exposed": False,
                        "second_pool_post_create_failure_cleanup_qualified": False,
                    })
                    self.assertEqual({path: path.read_bytes() for path in paths}, original)
                    validate_model_activation(load_model_activation_manifest(activation))

    def test_actual_package_cuda_routes_eviction_warm_reuse_and_reset(self):
        with tempfile.TemporaryDirectory(prefix="mirage-native-routed-") as raw:
            activation = build_fixture(Path(raw))
            result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation)],
                                    capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        lines = [line.removeprefix("routed-package-tracer=") for line in result.stdout.splitlines()
                 if line.startswith("routed-package-tracer=")]
        self.assertEqual(len(lines), 1, result.stdout)
        report = json.loads(lines[0])
        self.assertEqual(report["outputs"], [[8, 12, 1], [8, 15, 1], [25, -49, 0], [25, -35, 0], [8, 15, 1]])
        self.assertEqual(report["expert_ids"], [0, 0, 1, 1, 0])
        self.assertEqual(report["positions"], [0, 1, 2, 0, 1])
        self.assertEqual(report["successful_steps"], 5)
        self.assertEqual(report["failed_steps"], 0)
        self.assertEqual(report["resets"], 1)
        self.assertEqual(report["router_launches"], 5)
        self.assertEqual(report["routed_launches"], 5)
        self.assertEqual(report["resident_contexts"], [1, 1])
        self.assertEqual(report["routed_contexts"], [1, 1])
        self.assertEqual(report["io_mode"], "direct-pread")
        self.assertEqual(report["direct_read_calls_after_step"], [1, 1, 2, 2, 3])
        self.assertEqual(report["direct_read_bytes_after_step"], [4096, 4096, 8192, 8192, 12288])
        self.assertEqual(report["direct_read_offsets"], [0, 4096, 0])
        self.assertEqual(report["direct_read_bytes"], [4096, 4096, 4096])
        self.assertEqual(len(set(report["direct_read_fds"])), 1)
        self.assertTrue(report["last_session_retained_owners"])
        self.assertTrue(report["platform_resources_retired"])
        self.assertTrue(report["fds_retired"])
        self.assertEqual(len(report["generations"]), 5)
        self.assertGreater(report["generations"][0], 0)
        self.assertEqual(report["generations"][0], report["generations"][1])
        self.assertGreater(report["generations"][2], 0)
        self.assertEqual(report["generations"][2], report["generations"][3])
        self.assertGreater(report["generations"][4], report["generations"][1])
        self.assertEqual(len(set(report["block_addresses"])), 1)
        self.assertNotEqual(report["block_addresses"][0], 0)
        self.assertEqual(report["page_indices"], [0, 0, 1, 1, 0])
        self.assertFalse(report["official_target_numerics_qualified"])

    def test_retained_expert_fd_survives_path_replacement_and_old_binding_is_rejected(self):
        def opened_identity(path: Path) -> dict[str, int]:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
            return {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size}

        with tempfile.TemporaryDirectory(prefix="mirage-routed-retained-fd-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            manifest = json.loads(activation.read_bytes())
            self.assertEqual(manifest["expert_pools"][0]["prewarm_blocks"], 0)
            pack = workspace / "model/experts/node-a/experts.pack"
            old_identity = opened_identity(pack)
            replacement = workspace / "replacement.pack"
            changed = bytearray(pack.read_bytes())
            # Both Experts differ, including Expert 0's first cold demand.
            # Expected CUDA outputs below remain the original literal Oracle.
            struct.pack_into("<2i", changed, 0, 101, 103)
            struct.pack_into("<2i", changed, 4096, 107, 109)
            replacement.write_bytes(changed)
            replacement_identity = opened_identity(replacement)
            self.assertEqual(old_identity["size"], replacement_identity["size"])
            self.assertNotEqual(old_identity["inode"], replacement_identity["inode"])
            result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation),
                                     "retained-fd-replacement"], capture_output=True, text=True,
                                    timeout=30, check=False, env={**os.environ, "LC_ALL": "C"})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(replacement.exists(), "the native fixture did not rename the replacement")
            self.assertEqual(pack.read_bytes(), bytes(changed))
            self.assertEqual(opened_identity(pack), replacement_identity)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
        lines = [line.removeprefix("routed-package-tracer=") for line in result.stdout.splitlines()
                 if line.startswith("routed-package-tracer=")]
        self.assertEqual(len(lines), 1, result.stdout)
        report = json.loads(lines[0])
        self.assertEqual(report["outputs"], [[8, 12, 1], [8, 15, 1], [25, -49, 0], [25, -35, 0], [8, 15, 1]])
        self.assertEqual(report["expert_ids"], [0, 0, 1, 1, 0])
        self.assertEqual(report["positions"], [0, 1, 2, 0, 1])
        self.assertEqual(report["successful_steps"], 5)
        self.assertEqual(report["failed_steps"], 0)
        self.assertEqual(report["resets"], 1)
        self.assertEqual(report["router_launches"], 5)
        self.assertEqual(report["routed_launches"], 5)
        self.assertEqual(report["resident_contexts"], [1, 1])
        self.assertEqual(report["routed_contexts"], [1, 1])
        self.assertEqual(report["direct_read_calls_after_step"], [1, 1, 2, 2, 3])
        self.assertEqual(report["direct_read_bytes_after_step"], [4096, 4096, 8192, 8192, 12288])
        self.assertEqual(report["direct_read_offsets"], [0, 4096, 0])
        self.assertEqual(report["direct_read_bytes"], [4096, 4096, 4096])
        self.assertEqual(report["direct_read_identities"], [old_identity, old_identity, old_identity])
        details = report["replacement"]
        self.assertEqual(details["old_identity"], old_identity)
        self.assertEqual(details["new_path_identity"], replacement_identity)
        self.assertEqual(details["direct_read_calls_before_replacement"], 0)
        self.assertEqual(details["successful_steps_before_replacement"], 0)
        self.assertEqual(details["routed_launches_before_replacement"], 0)
        self.assertTrue(details["second_activation_rejected"])
        self.assertEqual(details["second_activation_error"], "stale Model Binding file identity")
        self.assertEqual(details["second_activation_error_code"], "invalid_plan")
        self.assertTrue(details["second_activation_cleanup"])
        self.assertTrue(report["last_session_retained_owners"])
        self.assertTrue(report["platform_resources_retired"])
        self.assertTrue(report["fds_retired"])
        self.assertFalse(report["official_target_numerics_qualified"])

    def test_32_session_cycles_reset_state_and_retire_without_resource_growth(self):
        with tempfile.TemporaryDirectory(prefix="mirage-routed-session-cycles-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            with (workspace / "model/experts/node-a/experts.pack").open("rb") as stream:
                stat = os.fstat(stream.fileno())
            pack_identity = {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size}
            result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation),
                                     "session-cycles"], capture_output=True, text=True,
                                    timeout=30, check=False, env={**os.environ, "LC_ALL": "C"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
        lines = [line.removeprefix("routed-package-tracer=") for line in result.stdout.splitlines()
                 if line.startswith("routed-package-tracer=")]
        self.assertEqual(len(lines), 1, result.stdout)
        report = json.loads(lines[0])
        # Worked integer examples, not outputs generated by the tested kernel:
        # token 1 -> Expert 0; token 2 -> Expert 1; reset clears state.
        pair = [[8, 12, 1], [8, 15, 1], [8, 12, 1], [25, -35, 0], [25, -42, 0], [25, -35, 0]]
        self.assertEqual(report["outputs"], pair * 16)
        self.assertEqual(report["expert_ids"], [0, 0, 0, 1, 1, 1] * 16)
        self.assertEqual(report["positions"], [0, 1, 0] * 32)
        self.assertEqual(report["page_indices"], [0, 0, 0, 1, 1, 1] * 16)
        self.assertEqual(report["sessions_created"], 32)
        self.assertEqual(report["sessions_closed"], 32)
        self.assertEqual(report["successful_steps"], 96)
        self.assertEqual(report["failed_steps"], 0)
        self.assertEqual(report["resets"], 32)
        self.assertEqual(report["router_launches"], 96)
        self.assertEqual(report["routed_launches"], 96)
        self.assertEqual(report["resident_contexts"], [1, 1])
        self.assertEqual(report["routed_contexts"], [1, 1])
        self.assertEqual(report["io_mode"], "direct-pread")
        self.assertEqual(report["direct_read_offsets"], [0, 4096] * 16)
        self.assertEqual(report["direct_read_bytes"], [4096] * 32)
        self.assertEqual(report["direct_read_identities"], [pack_identity] * 32)
        self.assertEqual(len(set(report["direct_read_fds"])), 1)
        self.assertEqual(len(report["block_addresses"]), 96)
        self.assertEqual(len(set(report["block_addresses"])), 1)
        self.assertGreater(report["block_addresses"][0], 0)
        self.assertEqual(len(report["generations"]), 96)
        platform_fields = {"active_device_allocations", "active_host_allocations", "active_device_bytes",
                           "active_host_bytes", "active_streams", "active_events"}
        active_platform = report["activation_platform"]
        self.assertEqual(set(active_platform), platform_fields)
        self.assertTrue(all(type(value) is int and value >= 0 for value in active_platform.values()))
        self.assertGreater(active_platform["active_device_allocations"], 0)
        self.assertGreater(active_platform["active_streams"], 0)
        self.assertGreater(active_platform["active_events"], 0)
        self.assertGreater(report["activation_fd_count"], report["initial_fd_count"])
        self.assertGreater(report["activation_reserved_session_bytes"], 0)
        self.assertEqual(len(report["cycles"]), 32)
        for cycle, row in enumerate(report["cycles"]):
            with self.subTest(cycle=cycle):
                self.assertEqual(row["cycle"], cycle)
                samples = row["samples"]
                self.assertEqual([sample["stage"] for sample in samples],
                                 ["opened", "run1", "run2", "reset", "run3", "closed"])
                self.assertEqual([sample["active_sessions"] for sample in samples], [1, 1, 1, 1, 1, 0])
                self.assertEqual([sample["session_position"] for sample in samples], [0, 1, 2, 0, 1, 0])
                self.assertEqual([sample["successful_steps"] - cycle * 3 for sample in samples], [0, 1, 2, 2, 3, 3])
                self.assertEqual([sample["direct_read_calls"] - cycle for sample in samples], [0, 1, 1, 1, 1, 1])
                for sample in samples:
                    self.assertEqual(sample["fd_count"], report["activation_fd_count"])
                    # The live Runtime retains preallocated storage/cache even
                    # at "closed"; this is not counted as a Session leak.
                    self.assertEqual(sample["platform"], active_platform)
                    self.assertEqual(sample["direct_read_bytes"], sample["direct_read_calls"] * 4096)
                    self.assertEqual(sample["failed_steps"], 0)
                    self.assertEqual(sample["cancellations"], 0)
                    self.assertFalse(sample["session_cancelled"])
                    self.assertFalse(sample["session_poisoned"])
                    self.assertEqual(sample["session_reserved_bytes"],
                                     0 if sample["stage"] == "closed" else report["activation_reserved_session_bytes"])
                generations = report["generations"][cycle * 3:cycle * 3 + 3]
                self.assertGreater(generations[0], 0)
                self.assertEqual(generations, [generations[0]] * 3)
                if cycle >= 2:
                    self.assertGreater(generations[0], report["generations"][(cycle - 2) * 3])
        self.assertEqual(report["retired_platform"], dict.fromkeys(platform_fields, 0))
        self.assertEqual(report["retired_fd_count"], report["initial_fd_count"])
        self.assertTrue(report["platform_resources_retired"])
        self.assertTrue(report["fds_retired"])
        self.assertFalse(report["official_target_numerics_qualified"])

    def test_two_live_sessions_keep_independent_state_across_peer_reset_and_close(self):
        with tempfile.TemporaryDirectory(prefix="mirage-routed-two-live-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace, sessions=2)
            # Exercise the ordinary binder/validator, not a resealed negative
            # fixture. Both Session demand slots belong to the same pool.
            validate_model_activation(load_model_activation_manifest(activation))
            with (workspace / "model/experts/node-a/experts.pack").open("rb") as stream:
                stat = os.fstat(stream.fileno())
            pack_identity = {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size}
            result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation),
                                     "two-live-sessions"], capture_output=True, text=True,
                                    timeout=30, check=False, env={**os.environ, "LC_ALL": "C"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
        lines = [line.removeprefix("routed-package-tracer=") for line in result.stdout.splitlines()
                 if line.startswith("routed-package-tracer=")]
        self.assertEqual(len(lines), 1, result.stdout)
        report = json.loads(lines[0])
        # A always requests Expert 0, B Expert 1. Each Session owns its own
        # incrementing KV scalar. These are worked literals, not a CPU model.
        self.assertEqual(report["outputs"], [
            [8, 12, 1], [25, -35, 0], [8, 15, 1], [25, -42, 0],
            [25, -49, 0], [8, 12, 1], [8, 15, 1], [25, -35, 0], [25, -42, 0],
        ])
        self.assertEqual(report["expert_ids"], [0, 1, 0, 1, 1, 0, 0, 1, 1])
        self.assertEqual(report["page_indices"], [0, 1, 0, 1, 1, 0, 0, 1, 1])
        self.assertEqual(report["positions"], [0, 0, 1, 1, 2, 0, 1, 0, 1])
        self.assertEqual(report["successful_steps"], 9)
        self.assertEqual(report["failed_steps"], 0)
        self.assertEqual(report["resets"], 2)
        self.assertEqual(report["router_launches"], 9)
        self.assertEqual(report["routed_launches"], 9)
        self.assertEqual(report["resident_contexts"], [1, 1])
        self.assertEqual(report["routed_contexts"], [1, 1])
        self.assertEqual(report["direct_read_calls_after_step"], [1, 2, 2, 2, 2, 2, 2, 2, 2])
        self.assertEqual(report["direct_read_bytes_after_step"], [4096] + [8192] * 8)
        self.assertEqual(report["direct_read_offsets"], [0, 4096])
        self.assertEqual(report["direct_read_bytes"], [4096, 4096])
        self.assertEqual(report["direct_read_identities"], [pack_identity, pack_identity])
        self.assertEqual(len(set(report["direct_read_fds"])), 1)
        details = report["two_live_sessions"]
        self.assertEqual(details["sessions_created"], 2)
        self.assertEqual(details["sessions_closed"], 2)
        self.assertEqual(details["maximum_live_sessions_observed"], 2)
        self.assertEqual(details["actual_read_attempts"], 2)
        self.assertFalse(details["overlapping_gpu_execution_qualified"])
        self.assertFalse(details["lease_counter_exposed"])
        tags = ["A", "B", "A", "B", "B", "A", "A", "B", "B"]
        self.assertEqual(details["step_sessions"], tags)
        self.assertEqual(details["step_tokens"], [1, 2, 1, 2, 2, 1, 1, 2, 2])
        for field in ("session_ids", "streams", "workspaces", "hidden_inputs", "routed_outputs"):
            values = details[field]
            self.assertEqual(len(values), 9)
            self.assertTrue(all(type(value) is int and value > 0 for value in values))
            self.assertNotEqual(values[0], values[1])
            self.assertEqual(values, [values[0] if tag == "A" else values[1] for tag in tags])
        self.assertEqual(len(report["block_addresses"]), 9)
        self.assertEqual(len(set(report["block_addresses"])), 2)
        self.assertEqual(len(report["generations"]), 9)
        for expert_id in (0, 1):
            positions = [index for index, value in enumerate(report["expert_ids"]) if value == expert_id]
            addresses = [report["block_addresses"][index] for index in positions]
            generations = [report["generations"][index] for index in positions]
            self.assertGreater(addresses[0], 0)
            self.assertEqual(addresses[0] % 4096, 0)
            self.assertEqual(addresses, [addresses[0]] * len(positions))
            self.assertGreater(generations[0], 0)
            self.assertEqual(generations, [generations[0]] * len(positions))
        ports = details["ports"]
        self.assertEqual(set(ports), {"A", "B"})
        for tag in ("A", "B"):
            self.assertEqual([port["bytes"] for port in ports[tag]], [4, 8, 8, 4])
        for a in ports["A"]:
            for b in ports["B"]:
                self.assertGreater(a["device"], 0)
                self.assertGreater(b["device"], 0)
                self.assertTrue(a["device"] + a["bytes"] <= b["device"] or
                                b["device"] + b["bytes"] <= a["device"])
        self.assertEqual(details["routed_outputs"][0], ports["A"][1]["device"])
        self.assertEqual(details["routed_outputs"][1], ports["B"][1]["device"])
        expected_samples = [
            ("opened-a", 1, 0, 0, 0, 0, 0), ("opened-b", 2, 0, 0, 0, 0, 0),
            ("step-a0", 2, 1, 0, 1, 0, 1), ("step-b0", 2, 1, 1, 2, 0, 2),
            ("step-a1", 2, 2, 1, 3, 0, 2), ("step-b1", 2, 2, 2, 4, 0, 2),
            ("reset-a", 2, 0, 2, 4, 1, 2), ("step-b2", 2, 0, 3, 5, 1, 2),
            ("step-a0-after-reset", 2, 1, 3, 6, 1, 2), ("reset-b", 2, 1, 0, 6, 2, 2),
            ("step-a1-after-peer-reset", 2, 2, 0, 7, 2, 2),
            ("step-b0-after-reset", 2, 2, 1, 8, 2, 2),
            ("closed-a", 1, 0, 1, 8, 2, 2), ("step-b1-after-peer-close", 1, 0, 2, 9, 2, 2),
        ]
        samples = details["samples"]
        self.assertEqual(len(samples), len(expected_samples))
        active_platform = report["activation_platform"]
        self.assertGreater(active_platform["active_device_allocations"], 0)
        self.assertGreaterEqual(active_platform["active_streams"], 2)
        self.assertGreater(report["activation_fd_count"], report["initial_fd_count"])
        reserved = details["reserved_bytes_per_session"]
        self.assertGreater(reserved, 0)
        self.assertEqual(report["activation_reserved_session_bytes"], reserved * 2)
        for sample, (stage, live, a, b, steps, resets, reads) in zip(samples, expected_samples):
            with self.subTest(stage=stage):
                self.assertEqual(sample["stage"], stage)
                self.assertEqual(sample["active_sessions"], live)
                self.assertEqual(sample["max_sessions"], 2)
                self.assertEqual(sample["positions"], [a, b])
                self.assertEqual(sample["successful_steps"], steps)
                self.assertEqual(sample["router_launches"], steps)
                self.assertEqual(sample["routed_launches"], steps)
                self.assertEqual(sample["failed_steps"], 0)
                self.assertEqual(sample["cancellations"], 0)
                self.assertEqual(sample["resets"], resets)
                self.assertEqual(sample["direct_read_calls"], reads)
                self.assertEqual(sample["direct_read_bytes"], reads * 4096)
                self.assertEqual(sample["platform"], active_platform)
                self.assertEqual(sample["fd_count"], report["activation_fd_count"])
                self.assertEqual(sample["cancelled"], [False, False])
                self.assertEqual(sample["poisoned"], [False, False])
                self.assertEqual(sample["reserved_bytes"], [
                    0 if stage in ("closed-a", "step-b1-after-peer-close") else reserved,
                    0 if stage == "opened-a" else reserved,
                ])
        self.assertEqual(details["survivor_position_after_runtime_owner_closed"], 2)
        self.assertTrue(report["last_session_retained_owners"])
        self.assertTrue(report["platform_resources_retired"])
        self.assertTrue(report["fds_retired"])
        self.assertEqual(report["retired_platform"], dict.fromkeys(active_platform, 0))
        self.assertEqual(report["retired_fd_count"], report["initial_fd_count"])
        self.assertFalse(report["official_target_numerics_qualified"])

    def test_actual_short_read_never_becomes_warm_and_reset_recovers_the_single_slot(self):
        with tempfile.TemporaryDirectory(prefix="mirage-routed-short-read-") as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            manifest_before = activation.read_bytes()
            binding = workspace / "binding.json"
            binding_before = binding.read_bytes()
            pack = workspace / "model/experts/node-a/experts.pack"
            with pack.open("rb") as stream:
                original = stream.read()
                stat = os.fstat(stream.fileno())
            original_identity = {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size}
            result = subprocess.run([os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_ROUTED_TEST"], str(activation),
                                     "short-read-recovery"], capture_output=True, text=True,
                                    timeout=30, check=False, env={**os.environ, "LC_ALL": "C"})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with pack.open("rb") as stream:
                after = stream.read()
                after_stat = os.fstat(stream.fileno())
            truncated_identity = {"device": after_stat.st_dev, "inode": after_stat.st_ino, "size": after_stat.st_size}
            self.assertEqual(original_identity["size"], 8192)
            self.assertEqual(truncated_identity, {**original_identity, "size": 4096})
            self.assertEqual(after, original[:4096])
            self.assertEqual(activation.read_bytes(), manifest_before)
            self.assertEqual(binding.read_bytes(), binding_before)
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertNotRegex(result.stderr, r"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:")
        lines = [line.removeprefix("routed-package-tracer=") for line in result.stdout.splitlines()
                 if line.startswith("routed-package-tracer=")]
        self.assertEqual(len(lines), 1, result.stdout)
        report = json.loads(lines[0])
        self.assertEqual(report["outputs"], [[8, 12, 1]])
        self.assertEqual(report["expert_ids"], [0])
        self.assertEqual(report["positions"], [0])
        self.assertEqual(report["page_indices"], [0])
        self.assertEqual(report["successful_steps"], 1)
        self.assertEqual(report["failed_steps"], 2)
        self.assertEqual(report["resets"], 2)
        self.assertEqual(report["router_launches"], 3)
        self.assertEqual(report["routed_launches"], 1)
        self.assertEqual(report["resident_contexts"], [1, 1])
        self.assertEqual(report["routed_contexts"], [1, 1])
        self.assertEqual(report["io_mode"], "direct-pread")
        attempts = report["direct_read_attempts"]
        self.assertEqual([row["offset"] for row in attempts], [4096, 4096, 0])
        self.assertEqual([row["requested_bytes"] for row in attempts], [4096, 4096, 4096])
        self.assertEqual([row["result_bytes"] for row in attempts], [0, 0, 4096])
        self.assertEqual([row["error_number"] for row in attempts], [0, 0, 0])
        self.assertEqual([row["identity"] for row in attempts], [truncated_identity] * 3)
        self.assertEqual(len({row["fd"] for row in attempts}), 1)
        for attempt in attempts:
            self.assertGreaterEqual(attempt["fd"], 0)
            self.assertEqual(attempt["fd_flags"] & os.O_DIRECT, os.O_DIRECT)
        self.assertEqual(report["direct_read_offsets"], [0])
        self.assertEqual(report["direct_read_bytes"], [4096])
        self.assertEqual(report["direct_read_identities"], [truncated_identity])
        self.assertEqual(report["direct_read_fds"], [attempts[2]["fd"]])
        details = report["short_read_recovery"]
        self.assertEqual(details["old_identity"], original_identity)
        self.assertEqual(details["truncated_identity"], truncated_identity)
        self.assertEqual(details["truncate_calls"], 1)
        self.assertEqual(details["direct_read_attempts_before_truncate"], 0)
        self.assertEqual(details["successful_steps_before_truncate"], 0)
        self.assertEqual(details["routed_launches_before_truncate"], 0)
        samples = details["samples"]
        self.assertEqual([row["stage"] for row in samples], ["failure1", "reset1", "failure2", "reset2", "recovered"])
        self.assertEqual([row["session_position"] for row in samples], [0, 0, 0, 0, 1])
        self.assertEqual([row["session_poisoned"] for row in samples], [True, False, True, False, False])
        self.assertEqual([row["successful_steps"] for row in samples], [0, 0, 0, 0, 1])
        self.assertEqual([row["failed_steps"] for row in samples], [1, 1, 2, 2, 2])
        self.assertEqual([row["router_launches"] for row in samples], [1, 1, 2, 2, 3])
        self.assertEqual([row["routed_launches"] for row in samples], [0, 0, 0, 0, 1])
        self.assertEqual([row["direct_read_attempts"] for row in samples], [1, 1, 2, 2, 3])
        self.assertEqual([row["direct_read_calls"] for row in samples], [0, 0, 0, 0, 1])
        self.assertEqual([row["direct_read_bytes"] for row in samples], [0, 0, 0, 0, 4096])
        active_platform = report["activation_platform"]
        platform_fields = {"active_device_allocations", "active_host_allocations", "active_device_bytes",
                           "active_host_bytes", "active_streams", "active_events"}
        self.assertEqual(set(active_platform), platform_fields)
        self.assertGreater(active_platform["active_device_allocations"], 0)
        self.assertGreater(report["activation_fd_count"], report["initial_fd_count"])
        self.assertGreater(report["activation_reserved_session_bytes"], 0)
        expected_error = "Expert Fault read 0 failed: errno=0 returned=0 expected=4096"
        for sample in samples:
            with self.subTest(stage=sample["stage"]):
                is_failure = sample["stage"] in ("failure1", "failure2")
                self.assertEqual(sample["error_code"], "io_failure" if is_failure else None)
                self.assertEqual(sample["error_message"], expected_error if is_failure else None)
                self.assertEqual(sample["active_sessions"], 1)
                self.assertFalse(sample["session_cancelled"])
                self.assertEqual(sample["session_reserved_bytes"], report["activation_reserved_session_bytes"])
                self.assertEqual(sample["cancellations"], 0)
                self.assertEqual(sample["fd_count"], report["activation_fd_count"])
                self.assertEqual(sample["platform"], active_platform)
        self.assertEqual(len(report["generations"]), 1)
        self.assertGreater(report["generations"][0], 0)
        self.assertEqual(len(report["block_addresses"]), 1)
        self.assertGreater(report["block_addresses"][0], 0)
        self.assertEqual(report["block_addresses"][0] % 4096, 0)
        self.assertEqual(report["retired_platform"], dict.fromkeys(platform_fields, 0))
        self.assertEqual(report["retired_fd_count"], report["initial_fd_count"])
        self.assertTrue(report["last_session_retained_owners"])
        self.assertTrue(report["platform_resources_retired"])
        self.assertTrue(report["fds_retired"])
        self.assertFalse(report["official_target_numerics_qualified"])

    def test_nonregular_expert_index_and_pack_are_rejected_without_blocking(self):
        regular = "Model Package file is not regular or cannot be stat'ed"
        # O_DIRECT may itself reject an unsupported FIFO/directory before
        # fstat; both are precise native admission failures, not stale binding.
        invalid_direct = "cannot open Model Package file: Invalid argument"
        for name in ("index.json", "experts.pack"):
            for kind in ("fifo", "directory", "symlink"):
                with self.subTest(name=name, kind=kind), tempfile.TemporaryDirectory(prefix="mirage-routed-nonregular-") as raw:
                    workspace = Path(raw)
                    activation = build_fixture(workspace)
                    path = workspace / "model/experts/node-a" / name
                    held = workspace / "held-original"
                    path.rename(held)
                    if kind == "fifo":
                        os.mkfifo(path)
                    elif kind == "directory":
                        path.mkdir()
                    else:
                        path.symlink_to(held)
                    expected = ("cannot open Model Package file: Too many levels of symbolic links" if kind == "symlink"
                                else (regular, invalid_direct) if name == "experts.pack" else regular)
                    self.reject(activation, expected)

    def test_same_bytes_at_new_expert_inode_do_not_satisfy_old_binding(self):
        for name in ("index.json", "experts.pack"):
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix="mirage-routed-stale-") as raw:
                workspace = Path(raw)
                activation = build_fixture(workspace)
                path = workspace / "model/experts/node-a" / name
                original = path.read_bytes()
                original_inode = path.stat().st_ino
                replacement = workspace / "replacement"
                replacement.write_bytes(original)
                replacement.replace(path)
                self.assertEqual(path.read_bytes(), original)
                self.assertNotEqual(path.stat().st_ino, original_inode)
                self.reject(activation, "stale Model Binding file identity")

    def test_coherently_resealed_pool_domain_totals_and_expert_keys_still_fail_admission(self):
        cases = (
            ("unconfigured-pool", "Model Package has unconfigured Expert pools"),
            ("unbacked-pool", "Model Expert pool closure differs"),
            ("duplicate-pool-id", "duplicate Model Expert pool ID"),
            ("duplicate-pool-contract", "Model Expert pool closure differs"),
            ("zero-demand-slots", "Model Expert pool capacity is invalid"),
            ("unused-domain", "Model Package has an unused Expert pool"),
            ("domain-cardinality", "Model Expert domain cardinality differs"),
            ("wrong-router-node", "Model Package routed node/domain closure differs"),
            ("total-expert_pack_bytes", "Model Expert totals differ"),
            ("total-expert_blocks", "Model Expert totals differ"),
            ("total-expert_packages", "Model Expert totals differ"),
            ("equal-count-wrong-id", "Model Expert key is outside its Plan domain"),
            ("equal-count-wrong-layer", "Model Expert key is outside its Plan domain"),
            ("duplicate-expert-key", "duplicate Expert Key across Execution Packages"),
        )
        for case, expected in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory(prefix="mirage-routed-contract-") as raw:
                workspace = Path(raw)
                activation = build_fixture(workspace)
                root = workspace / "model"
                if case in ("unconfigured-pool", "unbacked-pool", "duplicate-pool-id", "duplicate-pool-contract", "zero-demand-slots"):
                    value = json.loads(activation.read_bytes())
                    pool = value["expert_pools"][0]
                    if case == "unconfigured-pool":
                        value["expert_pools"] = []
                    elif case == "zero-demand-slots":
                        pool["demand_slots"] = 0
                    else:
                        extra = dict(pool)
                        if case != "duplicate-pool-id":
                            extra["pool_id"] = "second"
                        if case == "unbacked-pool":
                            extra["kernel_id"] = "fixture.no-package"
                        value["expert_pools"].append(extra)
                    _write_json(activation, value)
                elif case in ("unused-domain", "domain-cardinality", "wrong-router-node"):
                    path = root / "plan.json"
                    value = json.loads(path.read_bytes())
                    if case == "unused-domain":
                        value["routed_domains"] = []
                    elif case == "domain-cardinality":
                        value["routed_domains"][0]["expert_count"] = 3
                    else:
                        value["routed_domains"][0]["router_node_id"] = "prepare"
                    _write_json(path, value)
                elif case.startswith("total-"):
                    path = root / "model.index.json"
                    value = json.loads(path.read_bytes())
                    value["totals"][case.removeprefix("total-")] += 1
                    _write_json(path, value)
                else:
                    path = root / "experts/node-a/index.json"
                    value = json.loads(path.read_bytes())
                    if case == "equal-count-wrong-id":
                        value["blocks"][1]["expert_id"] = 2
                    elif case == "equal-count-wrong-layer":
                        value["blocks"][1]["layer_id"] = 8
                    else:
                        value["blocks"][1]["expert_id"] = 0
                    self.assertEqual(len(value["blocks"]), 2)
                    self.assertEqual(value["pack_bytes"], 8192)
                    _write_json(path, value)
                _reseal_metadata(workspace)
                # Independently read the produced files/stat, not the resealer's
                # return value. Native rejection must concern semantics only.
                binding = json.loads((workspace / "binding.json").read_bytes())
                for row in binding["files"]:
                    path = root / row["relative_path"]
                    payload = path.read_bytes()
                    observed = path.stat()
                    self.assertEqual(row["file"], {"device": observed.st_dev, "inode": observed.st_ino,
                        "size": observed.st_size, "mtime_ns": observed.st_mtime_ns, "ctime_ns": observed.st_ctime_ns})
                    self.assertEqual(row["content_bytes"], len(payload))
                    self.assertEqual(row["content_sha256"], hashlib.sha256(payload).hexdigest())
                model = json.loads((root / "model.index.json").read_bytes())
                model_sha = hashlib.sha256((root / "model.index.json").read_bytes()).hexdigest()
                self.assertEqual(binding["model_index_sha256"], model_sha)
                self.assertEqual(json.loads(activation.read_bytes())["model_index_sha256"], model_sha)
                self.assertEqual(model["plan"]["index_sha256"], hashlib.sha256((root / "plan.json").read_bytes()).hexdigest())
                self.assertEqual(json.loads((root / "resident/index.json").read_bytes())["plan_sha256"], model["plan"]["index_sha256"])
                self.assertEqual(model["resident"]["index_sha256"], hashlib.sha256((root / "resident/index.json").read_bytes()).hexdigest())
                self.assertEqual(model["experts"][0]["index_sha256"], hashlib.sha256((root / "experts/node-a/index.json").read_bytes()).hexdigest())
                self.reject(activation, expected)


if __name__ == "__main__":
    unittest.main()
