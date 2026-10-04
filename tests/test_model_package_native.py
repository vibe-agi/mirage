"""Cross-process native activation of a real, tiny v1 Model Package.

Build/Binding uses Python; the launched Runtime uses only native code and a
test-only host Plugin. These are lifecycle/serialization tests, not CUDA or
official model numerical evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from test_model_package import _buffer, _identity, _node, _write_activation, _write_json

from mirage.io_reader import LocalFileIdentity
from mirage.model_binding import bind_model_package


def build_fixture(
    workspace: Path, *, state_alignment: int = 4, ceiling: int = 4096,
    bias_offset: int = 64, max_sessions: int = 2,
    workspace_alignment: int = 64, activation_sessions: int = 1,
    state_elements: int = 1,
) -> Path:
    root = workspace / "model"
    resident_root = root / "resident"
    resident_root.mkdir(parents=True)
    pack = struct.pack("<i", 11) + bytes(bias_offset - 4) + struct.pack("<i", 3)
    (resident_root / "resident.pack").write_bytes(pack)
    views = []
    for view_id, offset in (("noise", 0), ("bias", bias_offset)):
        views.append(
            {
                "view_id": view_id,
                "offset": offset,
                "length": 4,
                "dtype": "int32",
                "element_bytes": 4,
                "shape": [1],
                "element_strides": [1],
                "alignment": 4,
                "sha256": hashlib.sha256(pack[offset : offset + 4]).hexdigest(),
                "sources": [],
                "source_set_sha256": hashlib.sha256(b"[]").hexdigest(),
            }
        )
    operands = [
        {
            **{
                key: view[key]
                for key in (
                    "view_id",
                    "dtype",
                    "element_bytes",
                    "shape",
                    "element_strides",
                )
            },
            "bytes": view["length"],
        }
        for view in reversed(views)
    ]
    nodes = [
        _node(
            "dense",
            "resident",
            [],
            ["tokens"],
            ["hidden"],
            mutable_state=["kv"],
            resident_views=["bias", "noise"],
        ),
        _node("logits", "resident", ["dense"], ["hidden"], ["logits"]),
        _node("argmax", "resident", ["logits"], ["logits"], ["greedy"]),
    ]
    for node in nodes:
        node["kernel_id"] = "fixture.native.resident"
        node["workspace_alignment"] = workspace_alignment
    plan = {
        "schema_version": 1,
        "plan_kind": "mirage-model-execution-plan",
        "identity": _identity(),
        "limits": {"max_sessions": max_sessions, "max_positions": 128, "vocab_size": 16},
        "buffers": [
            _buffer("tokens", "input", "int32", 4, [1], 0, 0),
            _buffer("kv", "session-state", "int32", 4, [state_elements], 0, 0),
            _buffer("hidden", "output", "int32", 4, [1], 0, 3),
            _buffer("logits", "output", "int32", 4, [1], 1, 3),
            _buffer("greedy", "output", "int32", 4, [1], 2, 3),
        ],
        "resident_operands": operands,
        "nodes": nodes,
        "routed_domains": [],
        "outputs": {
            "final_hidden_buffer": "hidden",
            "logits_buffer": "logits",
            "greedy_token_buffer": "greedy",
        },
    }
    plan["buffers"][1]["alignment"] = state_alignment
    plan_sha = _write_json(root / "plan.json", plan)
    resident = {
        "schema_version": 1,
        "package_kind": "mirage-resident-execution-package",
        "compiler_id": "fixture",
        "identity": _identity(),
        "plan_sha256": plan_sha,
        "build_contract_sha256": "d" * 64,
        "pack_relative_path": "resident.pack",
        "pack_sha256": hashlib.sha256(pack).hexdigest(),
        "alignment": 64,
        "data_bytes": 8,
        "padding_bytes": len(pack) - 8,
        "pack_bytes": len(pack),
        "views": views,
    }
    resident_sha = _write_json(resident_root / "index.json", resident)
    model = {
        "schema_version": 1,
        "package_kind": "mirage-model-execution-package",
        "compiler_id": "fixture",
        "identity": _identity(),
        "plan": {"relative_path": "plan.json", "index_sha256": plan_sha},
        "resident": {
            "relative_path": "resident/index.json",
            "index_sha256": resident_sha,
        },
        "experts": [],
        "totals": {
            "resident_pack_bytes": len(pack),
            "expert_pack_bytes": 0,
            "expert_blocks": 0,
            "expert_packages": 0,
        },
    }
    model_sha = _write_json(root / "model.index.json", model)
    binding = workspace / "binding.json"
    bind_model_package(root, binding, expected_model_index_sha256=model_sha)
    return _write_activation(
        workspace,
        root,
        binding,
        model_sha,
        updates={
            "expert_pools": [],
            "limits": {
                "sessions": activation_sessions,
                "positions": 4,
                "cuda_uma_ceiling_bytes": ceiling,
            },
        },
    )


@unittest.skipUnless(
    os.environ.get("MIRAGE_NATIVE_MODEL_PACKAGE_TEST"),
    "native Model Package harness not selected",
)
class NativeModelPackageTest(unittest.TestCase):
    def invoke(
        self, activation: Path, *, success: bool, mode: str | None = None
    ) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [os.environ["MIRAGE_NATIVE_MODEL_PACKAGE_TEST"], str(activation)]
            + ([] if mode is None else [mode]),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertNotIn("PARTIAL ACTIVATION RESOURCE LEAK", result.stderr)
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        return result

    def test_real_package_offsets_state_reset_and_last_owner(self):
        with tempfile.TemporaryDirectory() as raw:
            activation = build_fixture(Path(raw))
            result = self.invoke(activation, success=True)
            self.assertIn("native-resident-package-session: pass", result.stdout)

    def test_resident_bank_package_activation(self):
        with tempfile.TemporaryDirectory() as raw:
            activation = build_fixture(Path(raw), max_sessions=1)
            result = self.invoke(activation, success=True, mode="bank")
            self.assertIn("native-resident-bank: pass", result.stdout)

    def test_resident_bank_admission_before_allocation(self):
        cases = (
            ("bank-disabled-lane", {}), ("bank-disabled-ceiling", {}),
            ("bank", {"max_sessions": 2, "activation_sessions": 2}), ("bank-duplicate", {}),
            ("bank-unknown", {}), ("bank-nonstate", {}),
            ("bank-zero", {}), ("bank-small", {}),
            ("bank", {"state_elements": 256}),
            ("bank-overflow-count", {}), ("bank-overflow-padding", {}),
            ("bank-overflow-workspace", {"workspace_alignment": 2**63}),
            ("bank", {"ceiling": 1024}),
        )
        for mode, changes in cases:
            with self.subTest(mode=mode, changes=changes), tempfile.TemporaryDirectory() as raw:
                options = dict(max_sessions=1)
                options.update(changes)
                activation = build_fixture(Path(raw), **options)
                result = self.invoke(activation, success=False, mode=mode)
                self.assertIn("allocation_attempts=0", result.stderr)

    @unittest.skipUnless(
        os.environ.get("MIRAGE_NATIVE_RESIDENT_CACHE_TEST") == "1",
        "Linux Resident cache syscall tracer not selected",
    )
    def test_resident_streaming_advises_only_consumed_pack_pages_before_eof(self):
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            activation = build_fixture(
                workspace, ceiling=32 * 1024**2, bias_offset=16 * 1024**2 + 64,
            )
            pack = workspace / "model/resident/resident.pack"
            self.assertEqual(pack.stat().st_size, 16 * 1024**2 + 68)
            # The verified fixture keeps nonzero operands at the first and last
            # four bytes; the ordinary native Plugin still produces -3/-2/-3.
            before = {
                path: (hashlib.sha256(path.read_bytes()).hexdigest(), LocalFileIdentity.from_stat(path.stat()))
                for path in workspace.rglob("*") if path.is_file()
            }
            result = self.invoke(activation, success=True, mode="resident-cache-advice")
            self.assertIn("native-resident-package-session: pass", result.stdout)
            self.assertIn("resident-streaming-cache-advice: pass", result.stdout)
            self.assertIn("cache_eviction_proven=false", result.stdout)
            for path, (digest, identity) in before.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                self.assertEqual(LocalFileIdentity.from_stat(path.stat()), identity)

    @unittest.skipUnless(
        os.environ.get("MIRAGE_NATIVE_RESIDENT_CACHE_TEST") == "1",
        "Linux Resident cache syscall tracer not selected",
    )
    def test_resident_eintr_and_cross_page_short_reads_preserve_bytes_and_advice_prefix(self):
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            activation = build_fixture(
                workspace, ceiling=32 * 1024**2, bias_offset=16 * 1024**2 + 64,
            )
            before = {
                path: (hashlib.sha256(path.read_bytes()).hexdigest(), LocalFileIdentity.from_stat(path.stat()))
                for path in workspace.rglob("*") if path.is_file()
            }
            result = self.invoke(activation, success=True, mode="resident-cache-short-read")
            self.assertIn("native-resident-package-session: pass", result.stdout)
            self.assertIn("resident-streaming-cache-advice: pass cache_eviction_proven=false", result.stdout)
            self.assertIn("resident-streaming-short-read: pass eintr=1 cross_page_short_reads=2", result.stdout)
            for path, (digest, identity) in before.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                self.assertEqual(LocalFileIdentity.from_stat(path.stat()), identity)

    @unittest.skipUnless(
        os.environ.get("MIRAGE_NATIVE_RESIDENT_CACHE_TEST") == "1",
        "Linux Resident cache syscall tracer not selected",
    )
    def test_partial_resident_activation_fails_closed_after_real_read_and_advice(self):
        for mode in ("resident-cache-eof", "resident-cache-eio", "resident-cache-advice-error"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                workspace = Path(raw)
                activation = build_fixture(
                    workspace, ceiling=32 * 1024**2, bias_offset=16 * 1024**2 + 64,
                )
                before = {
                    path: (hashlib.sha256(path.read_bytes()).hexdigest(), LocalFileIdentity.from_stat(path.stat()))
                    for path in workspace.rglob("*") if path.is_file()
                }
                result = self.invoke(activation, success=False, mode=mode)
                self.assertIn(
                    "partial-resident-cache-activation: pass native_plugin_create_attempts=0 post_failure_io=0",
                    result.stderr,
                )
                self.assertIn("allocation_attempts=1", result.stderr)
                self.assertNotIn("native-resident-package-session: pass", result.stdout)
                if mode == "resident-cache-advice-error":
                    self.assertIn("advice_return_code_checked=true", result.stderr)
                for path, (digest, identity) in before.items():
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                    self.assertEqual(LocalFileIdentity.from_stat(path.stat()), identity)

    def test_stale_file_identity_and_child_content_are_rejected(self):
        for relative in ("plan.json", "resident/index.json", "resident/resident.pack"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as raw:
                workspace = Path(raw)
                activation = build_fixture(workspace)
                path = workspace / "model" / relative
                payload = bytearray(path.read_bytes())
                payload[-1] ^= 1
                path.write_bytes(payload)
                self.invoke(activation, success=False)

    def test_new_inode_requires_fresh_binding(self):
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            path = workspace / "model/resident/resident.pack"
            replacement = path.with_name("replacement.pack")
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
            self.invoke(activation, success=False)
            value = json.loads(activation.read_bytes())
            bind_model_package(
                workspace / "model",
                workspace / "binding.json",
                expected_model_index_sha256=value["model_index_sha256"],
            )
            self.invoke(activation, success=True)

    def test_manifest_validation_and_known_budget_fail_closed(self):
        for mutation in (
            "unknown",
            "limit",
            "budget",
            "root",
            "pool",
            "duplicate",
            "target-type",
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                activation = build_fixture(Path(raw))
                value = json.loads(activation.read_bytes())
                if mutation == "unknown":
                    value["surprise"] = True
                if mutation == "limit":
                    value["limits"]["positions"] = 129
                if mutation == "budget":
                    value["limits"]["cuda_uma_ceiling_bytes"] = 1
                if mutation == "root":
                    value["model_index_sha256"] = "0" * 64
                if mutation == "pool":
                    value["expert_pools"] = [{}]
                if mutation == "target-type":
                    value["target"]["kernel_plugin_abi"] = 1.0
                if mutation == "duplicate":
                    activation.write_text(
                        '{"schema_version":1,' + activation.read_text()[1:]
                    )
                else:
                    _write_json(activation, value)
                self.invoke(activation, success=False)

    def test_arena_base_alignment_slack_is_in_known_budget(self):
        for ceiling in (5000, 9000):
            with self.subTest(ceiling=ceiling), tempfile.TemporaryDirectory() as raw:
                activation = build_fixture(
                    Path(raw), state_alignment=4096, ceiling=ceiling
                )
                result = self.invoke(
                    activation,
                    success=ceiling == 9000,
                    mode="reject-before-allocation" if ceiling == 5000 else None,
                )
                if ceiling == 5000:
                    self.assertIn(
                        "known Model Package allocations exceed ceiling", result.stderr
                    )

    def test_node_local_launch_storage_is_budgeted_before_allocation(self):
        # This fits the old one-node pointer scratch, but not three persistent
        # ResidentLaunchV1 records plus all three nodes' pointer slices.
        with tempfile.TemporaryDirectory() as raw:
            activation = build_fixture(Path(raw), ceiling=450)
            result = self.invoke(activation, success=False, mode="reject-before-allocation")
            self.assertIn("known Model Package allocations exceed ceiling", result.stderr)
            self.assertIn("allocation_attempts=0", result.stderr)

    def test_verified_resident_can_use_owned_alternative_storage(self):
        with tempfile.TemporaryDirectory() as raw:
            self.invoke(build_fixture(Path(raw)), success=True, mode="copy-resident")

    def test_resident_placement_budget_and_failures_retire_all_storage(self):
        for mode in ("copy-budget", "copy-short", "copy-unowned", "copy-misaligned", "copy-null", "copy-throw"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                result = self.invoke(build_fixture(Path(raw)), success=False, mode=mode)
                if mode == "copy-budget":
                    self.assertIn("known Model Package allocations exceed ceiling", result.stderr)
                    self.assertIn("allocation_attempts=0", result.stderr)

    def test_resident_and_session_allocation_failures_retire_partial_owners(self):
        for mode in ("fail-resident", "fail-session"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                activation = build_fixture(Path(raw))
                result = self.invoke(activation, success=False, mode=mode)
                self.assertIn("injected allocation failure", result.stderr)

    def test_payload_hash_rejection_releases_allocated_resident(self):
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            path = workspace / "model/resident/resident.pack"
            payload = bytearray(path.read_bytes())
            payload[0] ^= 1
            path.write_bytes(payload)
            binding_path = workspace / "binding.json"
            binding = json.loads(binding_path.read_bytes())
            row = next(
                row for row in binding["files"] if row["file_id"] == "resident-pack"
            )
            # Untrusted receipt has current stat identity but the original
            # declared hash. Native activation must hash the bytes it loaded.
            row["file"] = asdict(LocalFileIdentity.from_stat(path.stat()))
            _write_json(binding_path, binding)
            result = self.invoke(activation, success=False)
            self.assertIn("Resident payload SHA differs", result.stderr)
            self.assertIn("allocation_attempts=1", result.stderr)

    def test_binding_closure_and_package_symlink_rejected(self):
        for mutation in ("extra", "missing", "unverified", "symlink"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                workspace = Path(raw)
                activation = build_fixture(workspace)
                binding = workspace / "binding.json"
                value = json.loads(binding.read_bytes())
                if mutation == "extra":
                    value["files"].append(value["files"][0])
                if mutation == "missing":
                    value["files"].pop()
                if mutation == "unverified":
                    value["content_verified"] = False
                if mutation == "symlink":
                    path = workspace / "model/resident/resident.pack"
                    alternate = workspace / "held.pack"
                    path.rename(alternate)
                    path.symlink_to(alternate)
                _write_json(binding, value)
                self.invoke(activation, success=False)

    def test_replaced_bound_file_cannot_block_open(self):
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            activation = build_fixture(workspace)
            path = workspace / "model/resident/resident.pack"
            path.rename(workspace / "held.pack")
            os.mkfifo(path)
            self.invoke(activation, success=False)


if __name__ == "__main__":
    unittest.main()
