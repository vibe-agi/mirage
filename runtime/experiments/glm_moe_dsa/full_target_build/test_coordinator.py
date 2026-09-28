"""Host-only coordinator tests; fixtures are not official or CUDA evidence."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from full_target_build.coordinator import (derive_full_plan, encoded, plan_budget,
                                          PreparedBuild, run_phase, read_regular, official_admission,
                                          disk_budget, file_record)


REPO = Path(__file__).resolve().parents[4]


class FullPlanTest(unittest.TestCase):
    def test_actual_frozen_full_graph_and_physical_output_budget(self):
        graph = (REPO / "reports/glm53-753b-fp8-native-graph.json").read_bytes()
        plan = derive_full_plan(graph)
        self.assertEqual(hashlib.sha256(encoded(plan)).hexdigest(),
                         "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7")
        budget = plan_budget(plan, expert_block_bytes=38_043_648)
        self.assertEqual((len(plan["nodes"]), len(plan["resident_operands"]),
                          len(plan["routed_domains"])), (1150, 1507, 75))
        self.assertEqual(budget["expert_blocks"], 19_200)
        self.assertEqual(budget["expert_pack_bytes"], 730_438_041_600)
        self.assertEqual(budget["resident_operand_bytes"], 21_909_778_432)
        self.assertGreater(budget["resident_pack_bytes"], budget["resident_operand_bytes"])
        self.assertFalse(budget["native_plugin_validation"])
        self.assertFalse(budget["actual_activation"])
        self.assertGreater(budget["unmeasured_runtime_reserve_bytes"], 0)

    def test_official_entry_cannot_accept_tiny_fixture_as_an_official_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "source"
            source.mkdir()
            (source / "config.json").write_bytes(encoded({"model_type":"fixture"}))
            graph = REPO / "reports/glm53-753b-fp8-native-graph.json"
            with self.assertRaisesRegex(ValueError, "official config"):
                official_admission(source, graph, root / "missing-rope")
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["source"])

    def test_space_budget_counts_new_bytes_not_source_already_charged_to_statvfs(self):
        gib = 1024**3
        budget = {"resident_pack_bytes":2*gib, "expert_pack_bytes":10*gib,
                  "source_file_bytes":200*gib}
        fs = SimpleNamespace(f_blocks=100*gib, f_frsize=1, f_bavail=80*gib, f_favail=1000)
        with patch("os.statvfs", return_value=fs):  # External filesystem boundary only.
            actual = disk_budget(Path("/"), budget, existing_pack_bytes=6*gib)
            self.assertEqual(actual["new_peak_bytes"], 8*gib)
            self.assertEqual(actual["required_free_reserve_bytes"], 15*gib)
            fs.f_bavail = 23*gib-1
            with self.assertRaisesRegex(ValueError, "disk/inode"):
                disk_budget(Path("/"), budget, existing_pack_bytes=6*gib)
            fs.f_bavail, fs.f_favail = 80*gib, 299
            with self.assertRaisesRegex(ValueError, "disk/inode"):
                disk_budget(Path("/"), budget, existing_pack_bytes=6*gib)

    def test_cli_requires_main_authorization_without_admitting_any_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(Path(__file__).with_name("coordinator.py")),
                       "--phase", "experts", "--source", tmp, "--graph", tmp,
                       "--rope", tmp, "--stage", str(Path(tmp)/"full-target-not-created")]
            child = subprocess.run(command, capture_output=True, timeout=10,
                                   env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1"})
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"static preflight is not F4 authorization", child.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_actual_fd_metadata_snapshot_changes_for_replaced_file_and_limits_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "regular"
            path.write_bytes(b"unchanged bytes")
            before = file_record(path)
            replacement = root / "replacement"
            replacement.write_bytes(b"unchanged bytes")
            replacement.replace(path)
            after = file_record(path)
            self.assertEqual(before["sha256"], after["sha256"])
            self.assertNotEqual(before["identity"], after["identity"])
            with self.assertRaisesRegex(ValueError, "budget"):
                read_regular(path, 1)


def tiny_build(root):
    """Approved private Adapter seam, backed by both real crash-safe builders."""
    from test_resident_build import _fixture, _contract
    from mirage.execution_build import (CompiledExpertPayload, ExecutionBuildContract,
                                        compile_execution_package)
    from mirage.inspection import TensorRecord
    from mirage.model import ExpertKey
    from mirage.ownership import plan_expert_ownership
    from mirage.package import ExecutionTensorView
    from mirage.physical import build_physical_manifest
    from mirage.resident_build import CompiledResidentView, compile_resident_package

    plan_path, source, inspection, recipes, _ = _fixture(root)
    plan = json.loads(plan_path.read_bytes())
    keys = (ExpertKey(1, 0), ExpertKey(1, 1))
    records = tuple(TensorRecord(f"fixture.expert.{i}", "weights.bin", 16+i*4,
                                4, "U8", (4,), "routed_expert", key)
                    for i, key in enumerate(keys))
    (source / "weights.bin").write_bytes(b"AAAABBBBCCCCDDDDEEEEFFFF")
    inspection = replace(inspection, expert_resident_bytes={k:4 for k in keys},
                         shard_file_bytes={"weights.bin":24},
                         tensor_records=inspection.tensor_records+records,
                         indexed_tensors=6, indexed_storage_bytes=24, observed_storage_bytes=24)
    manifest = build_physical_manifest(inspection, plan_expert_ownership(inspection, ("node-a",)))
    calls = {"resident": [], "experts": []}
    fail = {"resident": None, "experts": None}

    def resident_recipe(recipe, sources):
        calls["resident"].append(recipe.recipe_id)
        if recipe.recipe_id == fail["resident"]:
            if "signal" in fail:
                os.kill(os.getpid(), fail["signal"])
            raise InterruptedError("fixture external compiler interrupted")
        return tuple(CompiledResidentView(view, loaded.payload)
                     for view, loaded in zip(recipe.view_ids, sources))

    def expert_block(block, reader):
        calls["experts"].append(block.expert)
        if block.expert == fail["experts"]:
            if "signal" in fail:
                os.kill(os.getpid(), fail["signal"])
            raise InterruptedError("fixture external compiler interrupted")
        loaded = reader.read(block.tensors[0])
        return CompiledExpertPayload(loaded.payload, (ExecutionTensorView(
            "weight", 0, 4, "U8", (4,), (1,), hashlib.sha256(loaded.payload).hexdigest(),
            (loaded.identity,)),))

    def resident(plan_file, out):
        return compile_resident_package(plan_file, inspection, source, out,
            contract=_contract(alignment=4096), recipes=recipes,
            compile_recipe=resident_recipe, checkpoint_recipes=1)

    def experts(out):
        return compile_execution_package(manifest, source, out, owner="node-a", experts=keys,
            contract=ExecutionBuildContract("fixture", "mirage-expert-execution-package",
                "fixture", "c"*64, "sm_121", "fixture.expert.fp8", 1, "fixture.fp8.block",
                {"method":"fixture"}, {"bytes_per_token":0,"max_tokens":1}),
            compile_block=expert_block, checkpoint_blocks=1)

    original = (source / "weights.bin").read_bytes()
    def recheck():
        if (source / "weights.bin").read_bytes() != original:
            raise ValueError("fixture source changed")

    build = PreparedBuild(encoded(plan), encoded({"fixture": "HOST ONLY", "source_sha256":
        hashlib.sha256(original).hexdigest()}), encoded(plan_budget(plan, expert_block_bytes=4)),
        resident, experts, recheck)
    return build, calls, fail, source


class PhasesTest(unittest.TestCase):
    def test_real_builders_resident_and_expert_publish_then_real_activation_validation(self):
        from mirage.model_activation import load_model_activation_manifest, validate_model_activation
        from mirage.model_package import verify_model_package
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build, calls, _, _ = tiny_build(root)
            stage, final = root / "full-target-tiny-stage", root / "accepted"
            run_phase(build, stage, "preflight")
            self.assertFalse((stage / "activation.json").exists())
            self.assertFalse((stage / "model/model.index.json").exists())
            run_phase(build, stage, "resident")
            run_phase(build, stage, "experts")
            result = run_phase(build, stage, "publish", final)
            self.assertFalse(stage.exists())
            self.assertFalse(result["native_execution"])
            self.assertFalse(result["numerical_oracle"])
            self.assertFalse(result["actual_activation"])
            self.assertEqual(verify_model_package(final / "model").expert_block_count, 2)
            validate_model_activation(load_model_activation_manifest(final / "activation.json"))
            self.assertEqual(len(calls["resident"]), 3)
            self.assertEqual(len(calls["experts"]), 2)

    def test_durable_prefix_resumes_both_real_builders_after_sigint_and_sigkill(self):
        from mirage.model import ExpertKey
        for phase in ("resident", "experts"):
            for sig in (signal.SIGINT, signal.SIGKILL):
                with self.subTest(phase=phase, signal=sig), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    build, calls, fail, _ = tiny_build(root)
                    stage = root / "full-target-interrupted"
                    run_phase(build, stage, "preflight")
                    fail[phase] = "third" if phase == "resident" else ExpertKey(1, 1)
                    fail["signal"] = sig
                    child = os.fork()
                    if child == 0:
                        try:
                            run_phase(build, stage, phase)
                        except KeyboardInterrupt:
                            os._exit(130)
                        except BaseException:
                            os._exit(99)
                        os._exit(0)
                    deadline = time.monotonic() + 15
                    while True:
                        done, status = os.waitpid(child, os.WNOHANG)
                        if done:
                            break
                        if time.monotonic() > deadline:
                            os.kill(child, signal.SIGKILL)
                            os.waitpid(child, 0)
                            self.fail("host fixture child exceeded 15-second watchdog")
                        time.sleep(.01)
                    self.assertEqual(os.waitstatus_to_exitcode(status), 130 if sig == signal.SIGINT else -9)
                    directory = stage / "model" / ("resident" if phase == "resident" else "experts/node-a")
                    receipt = json.loads((directory / "receipt.json").read_bytes())
                    self.assertEqual(receipt["completed_recipes" if phase == "resident" else "completed_blocks"], 1)
                    self.assertFalse((directory / "index.json").exists())
                    self.assertFalse((stage / "model/model.index.json").exists())
                    fail[phase] = None
                    run_phase(build, stage, phase)
                    self.assertEqual(calls[phase], ["third", "fourth"] if phase == "resident"
                                     else [ExpertKey(1, 1)])

    def test_missing_or_corrupted_child_never_publishes_and_retry_preserves_verified_data(self):
        from mirage.errors import MirageError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build, calls, _, _ = tiny_build(root)
            stage, final = root / "full-target-failure", root / "accepted"
            run_phase(build, stage, "preflight")
            run_phase(build, stage, "resident")
            with self.assertRaises((FileNotFoundError, MirageError)):
                run_phase(build, stage, "publish", final)
            self.assertFalse(final.exists())
            self.assertFalse((stage / "model/model.index.json").exists())
            run_phase(build, stage, "experts")
            # Completed builders must be idempotent; no compiled prefix is revisited.
            calls["resident"].clear()
            calls["experts"].clear()
            run_phase(build, stage, "resident")
            run_phase(build, stage, "experts")
            self.assertEqual(calls, {"resident":[], "experts":[]})
            pack = stage / "model/experts/node-a/experts.pack"
            original = pack.read_bytes()
            pack.write_bytes(b"!" + original[1:])
            with self.assertRaises(MirageError):
                run_phase(build, stage, "publish", final)
            self.assertFalse(final.exists())

    def test_plan_provenance_source_and_nonregular_paths_fail_closed(self):
        from mirage.errors import MirageError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build, _, _, source = tiny_build(root)
            stage = root / "full-target-mutated"
            run_phase(build, stage, "preflight")
            plan_path = stage / "model/plan.json"
            original = plan_path.read_bytes()
            plan_path.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError, "Plan mutated"):
                run_phase(build, stage, "resident")
            plan_path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                run_phase(replace(build, provenance_json=encoded({"fixture":"different"})), stage, "resident")
            (source / "weights.bin").write_bytes(b"!"*24)
            with self.assertRaisesRegex(ValueError, "source changed"):
                run_phase(build, stage, "resident")
            fifo = root / "fifo"
            os.mkfifo(fifo)
            started = time.monotonic()
            with self.assertRaisesRegex(MirageError, "regular"):
                read_regular(fifo)
            self.assertLess(time.monotonic()-started, 1)
            linked = root / "full-target-linked"
            linked.symlink_to(stage, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                run_phase(build, linked, "resident")

    def test_existing_publish_destination_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build, _, _, _ = tiny_build(root)
            stage, final = root / "full-target-stage", root / "accepted"
            run_phase(build, stage, "preflight")
            run_phase(build, stage, "resident")
            run_phase(build, stage, "experts")
            final.mkdir()
            (final / "keep").write_bytes(b"old evidence")
            with self.assertRaisesRegex(ValueError, "fresh"):
                run_phase(build, stage, "publish", final)
            self.assertEqual((final / "keep").read_bytes(), b"old evidence")
            self.assertTrue(stage.exists())

    def test_real_source_recheck_after_validation_rejects_before_root_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build, _, _, source = tiny_build(root)
            stage, final = root / "full-target-prepublish", root / "accepted"
            for phase in ("preflight", "resident", "experts"):
                run_phase(build, stage, phase)
            original_fsync = os.fsync
            changed = False

            def fsync_and_change_source(fd):
                nonlocal changed
                result = original_fsync(fd)
                # External durability call occurs during staged root metadata
                # writes, after initial admission and before final recheck.
                if not changed:
                    changed = True
                    (source / "weights.bin").write_bytes(b"!"*24)
                return result

            with patch("os.fsync", side_effect=fsync_and_change_source), self.assertRaisesRegex(ValueError, "source changed"):
                run_phase(build, stage, "publish", final)
            self.assertTrue(changed)
            self.assertTrue(stage.exists())
            self.assertFalse(final.exists())


if __name__ == "__main__":
    unittest.main()
