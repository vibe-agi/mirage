import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from runtime.experiments.deepseek_v41.full_target_build import build_package
from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    _definition,
    _prior_records,
    bind_with_inheritance,
)
from runtime.experiments.deepseek_v41.full_target_build.plan_build import make_plan

REPO = Path(__file__).resolve().parents[4]
EVIDENCE = REPO / "reports/deepseek-v41-flash-admission-20260919"
sys.path.insert(0, str(REPO / "tests"))


class RankPackageBuilderContractTest(unittest.TestCase):
    def test_builder_never_rebuilds_or_links_existing_payloads(self):
        source = Path(build_package.__file__).read_text()
        for forbidden in ("compile_execution_package", "os.link", "shutil.copy",
                          "DeepseekV41Fp4ExpertBlockCompiler"):
            self.assertNotIn(forbidden, source)

    def test_binding_inherits_only_the_previously_verified_inode(self):
        from mirage.errors import MirageError
        from mirage.model_binding import bind_model_package
        from test_model_package import _build_package
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            package = workspace / "model"
            _build_package(package)
            root_sha = hashlib.sha256((package / "model.index.json").read_bytes()).hexdigest()
            prior_path = workspace / "prior.json"
            bind_model_package(package, prior_path, expected_model_index_sha256=root_sha)
            prior = _prior_records([prior_path])
            with patch.object(build_package, "SMALL_FILE_BYTES", 8):
                with self.assertRaisesRegex(ValueError, "previously verified inode"):
                    bind_with_inheritance(package, workspace / "a.json", root_sha, [])
                receipt = bind_with_inheritance(package, workspace / "b.json", root_sha, prior)
                self.assertTrue(receipt.content_verified)
                pack = package / "experts/node-a/experts.pack"
                os.chmod(pack, 0o600)  # same bytes, new ctime: no longer that inode state
                with self.assertRaisesRegex(ValueError, "previously verified inode"):
                    bind_with_inheritance(package, workspace / "c.json", root_sha, prior)
            (package / "resident/resident.pack").write_bytes(b"X" * 16)
            with self.assertRaises((ValueError, MirageError)):
                bind_with_inheritance(package, workspace / "d.json", root_sha, prior)


@unittest.skipUnless(EVIDENCE.is_dir(), "official V4.1 evidence is not present")
class RankPackageDefinitionTest(unittest.TestCase):
    def test_frozen_build_plan_closes_each_rank_definition(self):
        plan = make_plan(EVIDENCE)
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "plan.json"
            path.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
            for rank in (0, 1):
                (_raw, build, _inspection, _contract, rank_plan,
                 recipes) = _definition(EVIDENCE, path, rank)
                self.assertEqual((len(rank_plan["nodes"]), len(rank_plan["routed_domains"]),
                                  len(rank_plan["resident_operands"]), len(recipes)),
                                 (247, 40, 1219, 1219))
                self.assertEqual(build["ranks"][rank]["tp_rank"], rank)
            plan["ranks"][1]["plan_sha256"] = "0" * 64
            path.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
            with self.assertRaisesRegex(ValueError, "compiled rank Plan differ"):
                _definition(EVIDENCE, path, 1)


if __name__ == "__main__":
    unittest.main()
