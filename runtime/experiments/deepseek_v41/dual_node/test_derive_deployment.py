import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from runtime.experiments.deepseek_v41.dual_node import derive_deployment as d


def _base() -> dict:
    # RFC 5737 documentation addresses; never real hosts.
    return {
        "schema_version": 1,
        "kind": d.KIND,
        "model_id": d.MODEL,
        "revision": d.REVISION,
        "connection": "1" * 64,
        "key_sha256": "2" * 64,
        "owners": [
            {
                "rank": 0,
                "ip": "192.0.2.10",
                "port": 0,
                "activation_sha256": "3" * 64,
                "gpu_uuid_hex": "a" * 32,
                "expert_begin": 0,
                "expert_count": 192,
            },
            {
                "rank": 1,
                "ip": "192.0.2.20",
                "port": 29641,
                "activation_sha256": "4" * 64,
                "gpu_uuid_hex": "b" * 32,
                "expert_begin": 192,
                "expert_count": 192,
            },
        ],
        "domains": [{"layer": layer, "node": 5 + 7 * layer} for layer in range(40)],
        "positions": 4096,
        "sessions": 1,
        "timeout_ms": 600000,
    }


class DeriveDeploymentTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.base = self.root / "deployment.json"
        self.base.write_text(json.dumps(_base(), indent=1) + "\n")
        self.head = self.root / "activation-head.json"
        self.head.write_bytes(b'{"head": "uring"}\n')
        self.worker = self.root / "activation-worker.json"
        self.worker.write_bytes(b'{"worker": "uring"}\n')

    def tearDown(self):
        self.temporary.cleanup()

    def test_replaces_only_owner_activation_digests_deterministically(self):
        before = self.base.read_bytes()
        first = d.main(
            [
                str(self.base),
                str(self.root / "a.json"),
                "--head-activation",
                str(self.head),
                "--worker-activation",
                str(self.worker),
            ]
        )
        head_sha = hashlib.sha256(self.head.read_bytes()).hexdigest()
        worker_sha = hashlib.sha256(self.worker.read_bytes()).hexdigest()
        second = d.derive(self.base, self.root / "b.json", head_sha, worker_sha)
        self.assertEqual(
            (self.root / "a.json").read_bytes(), (self.root / "b.json").read_bytes()
        )
        self.assertEqual(first["deployment_sha256"], second["deployment_sha256"])
        self.assertEqual(self.base.read_bytes(), before)
        self.assertFalse(first["peer_key_opened"])
        derived = json.loads((self.root / "a.json").read_bytes())
        expected = _base()
        expected["owners"][0]["activation_sha256"] = head_sha
        expected["owners"][1]["activation_sha256"] = worker_sha
        self.assertEqual(derived, expected)
        self.assertEqual(
            [row["previous"] for row in first["owners"]], ["3" * 64, "4" * 64]
        )
        with self.assertRaises(FileExistsError):
            d.derive(self.base, self.root / "a.json", head_sha, worker_sha)
        checked = d.main(
            [
                "--check",
                str(self.root / "a.json"),
                "--head-activation",
                str(self.head),
                "--worker-activation",
                str(self.worker),
            ]
        )
        self.assertEqual(checked["activation_matches"], {"0": True, "1": True})
        with self.assertRaisesRegex(ValueError, "owner 1 Activation SHA-256 differs"):
            d.main(
                [
                    "--check",
                    str(self.root / "a.json"),
                    "--worker-activation",
                    str(self.head),
                ]
            )

    def test_digest_arguments_are_canonical(self):
        for bad in ("A" * 64, "0" * 64, "5" * 63, "g" * 64):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "lowercase hex digest"),
            ):
                d.derive(self.base, self.root / "out.json", bad, "5" * 64)
            self.assertFalse((self.root / "out.json").exists())
        with self.assertRaisesRegex(ValueError, "one Head and one Worker"):
            d.main(
                [
                    str(self.base),
                    str(self.root / "out.json"),
                    "--head-activation",
                    str(self.head),
                ]
            )

    def test_base_must_match_the_native_configuration_schema(self):
        cases = {
            "three owners": lambda v: v["owners"].append(copy.deepcopy(v["owners"][1])),
            "rank order": lambda v: v["owners"].reverse(),
            "worker port zero": lambda v: v["owners"][1].update(port=0),
            "head port": lambda v: v["owners"][0].update(port=29641),
            "same gpu": lambda v: v["owners"][1].update(gpu_uuid_hex="a" * 32),
            "same ip": lambda v: v["owners"][1].update(ip="192.0.2.10"),
            "uppercase uuid": lambda v: v["owners"][0].update(gpu_uuid_hex="A" * 32),
            "expert split": lambda v: v["owners"][1].update(expert_begin=191),
            "extra field": lambda v: v.update(extra=1),
            "boolean sessions": lambda v: v.update(sessions=True),
            "two sessions": lambda v: v.update(sessions=2),
            "short timeout": lambda v: v.update(timeout_ms=999),
            "duplicate node": lambda v: v["domains"][1].update(node=5),
            "layer order": lambda v: v["domains"].reverse(),
            "39 domains": lambda v: v["domains"].pop(),
            "wrong kind": lambda v: v.update(kind="deepseek-v4-dual-node-v1"),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                value = _base()
                mutate(value)
                self.base.unlink()
                self.base.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    d.derive(self.base, self.root / "out.json", "5" * 64, "6" * 64)
                self.assertFalse((self.root / "out.json").exists())
        self.base.unlink()
        self.base.write_text('{"schema_version": 1, "schema_version": 1}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            d.load(self.base)
        link = self.root / "link.json"
        link.symlink_to(self.head.name)
        with self.assertRaises(OSError):
            d.activation_sha256(link)


if __name__ == "__main__":
    unittest.main()
