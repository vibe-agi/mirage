"""Bounded build driver delegates model behavior to the existing Adapter."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import build_prefix3 as build


class Prefix3ScopeTest(unittest.TestCase):
    def test_resume_rejects_external_child_directory_and_nonregular_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stage = root/'prefix3-stage'
            (stage/'model').mkdir(parents=True)
            external = root/'unrelated'
            external.mkdir()
            (stage/'model/resident').symlink_to(external, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                build.validate_stage_tree(stage)
            self.assertEqual(list(external.iterdir()), [])
            (stage/'model/resident').unlink()
            os.mkfifo(stage/'model/receipt.json')
            with self.assertRaisesRegex(ValueError, 'nonregular'):
                build.validate_stage_tree(stage)

    def test_source_change_is_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root/'src/mirage/example.py'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'original')
            frozen = build.source_snapshot(root)
            build.require_source_snapshot(root,frozen)
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'source snapshot changed'):
                build.require_source_snapshot(root,frozen)

    def test_generated_activation_covers_the_actual_pool_demand_wave(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tests'))
        from test_model_package_native_routed import build_fixture

        from mirage.model_activation import (
            load_model_activation_manifest,
            validate_model_activation,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            activation_path = build_fixture(root, sessions=2)
            original = json.loads(activation_path.read_bytes())
            plan = json.loads((root/'model/plan.json').read_bytes())
            pool = original['expert_pools'][0]
            actual = build.activation_manifest(plan, original['model_index_sha256'],
                                               pool['kernel_id'],pool['quantization_id'])
            self.assertGreaterEqual(actual['io']['queue_depth'],actual['expert_pools'][0]['demand_slots'])
            activation_path.write_bytes(build.encoded(actual))
            validate_model_activation(load_model_activation_manifest(activation_path))

    def test_official_plan_is_derived_without_touching_source_graph(self):
        path = Path(__file__).resolve().parents[3] / 'reports/glm53-753b-fp8-native-graph.json'
        raw = path.read_bytes()
        graph, plan = build.derive_plan(raw)
        self.assertEqual((len(plan['nodes']), len(plan['resident_operands'])), (60, 85))
        self.assertEqual(plan['limits']['max_sessions'], 2)
        self.assertEqual(plan['limits']['max_positions'], 128)
        self.assertEqual([(d['layer_id'],d['expert_count'],d['top_k']) for d in plan['routed_domains']], [(3,256,8)])
        self.assertEqual(graph['topology']['hidden_layers'], 4)
        self.assertEqual(json.loads(raw)['topology']['hidden_layers'], 78)
        self.assertEqual(hashlib.sha256(build.encoded(plan)).hexdigest(),
                         '256540f4ca3a6285445f76d41824431927509cdfd15c381e0d2707b5fd13e810')
        self.assertEqual(path.read_bytes(), raw)

    def test_unpinned_graph_is_rejected_before_deriving_plan(self):
        with self.assertRaisesRegex(ValueError, 'graph'):
            build.derive_plan(b'{}')


if __name__ == '__main__':
    unittest.main()
