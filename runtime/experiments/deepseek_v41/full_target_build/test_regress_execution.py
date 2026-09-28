"""Host check for the cross-shape hardware gate's fail-closed comparison."""

from pathlib import Path
import json
import tempfile
import unittest

from check_continuation import check, schedule
from regress_execution import CASES, expected_outputs, file_record, verify_outputs


class ExecutionRegressionTest(unittest.TestCase):
    def test_frozen_matrix_and_corruption(self):
        expected = expected_outputs()
        self.assertEqual({name: len(outputs) for name, outputs in expected.items()},
                         {"c1": 3, "c2": 6, "c16": 24, "generation16": 1})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "gate.bin"
            target.write_bytes(b"correct gate")
            record = {"gate.bin": file_record(target)}
            self.assertEqual(verify_outputs(root, record), record)
            target.write_bytes(b"changed gate")
            with self.assertRaisesRegex(ValueError, "differs from frozen reference"):
                verify_outputs(root, record)
            target.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_outputs(root, record)

    def test_continuation_rejects_wrong_schedule_and_new_reset_io(self):
        execution = {"tokens": list(map(int, CASES["c16"][1:])) + [1, 16],
                     "steps": [], "reset_expert_io_bytes": 0, "numeric_qualified": False}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "execution.json"
            path.write_text(json.dumps(execution))
            with self.assertRaisesRegex(ValueError, "execution schedule differs"):
                check(root)
            execution["steps"] = [
                {"pass": p, "position": pos, "tokens": count,
                 "faults": 100 + p, "filesystem_bytes": 4096 * (1 + p)}
                for p in range(2) for pos, count in ((0, 16), (16, 1), (17, 1))]
            path.write_text(json.dumps(execution))
            with self.assertRaisesRegex(ValueError, "new Expert I/O"):
                check(root)

    def test_second_chunk_schedule_and_boundaries(self):
        tokens, steps = schedule(32)
        self.assertEqual(tokens, list(map(int, CASES["c16"][1:])) * 2 + [1, 16])
        self.assertEqual(steps, [(0, 16), (16, 16), (32, 1), (33, 1)])
        with self.assertRaisesRegex(ValueError, "only 16/32"):
            schedule(48)
        execution = {"tokens": tokens, "reset_expert_io_bytes": 0, "numeric_qualified": False,
                     "steps": [{"pass": p, "position": pos, "tokens": count,
                                "faults": 100, "filesystem_bytes": 4096}
                               for p in range(2) for pos, count in steps]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "execution.json"
            path.write_text(json.dumps(execution))
            with self.assertRaisesRegex(ValueError, "token schedule differs"):
                check(root)  # Never infer a new schedule from untrusted output.
            execution["steps"][1]["tokens"] = 1
            path.write_text(json.dumps(execution))
            with self.assertRaisesRegex(ValueError, "execution schedule differs"):
                check(root, 32)
            execution["steps"][1]["tokens"] = 16
            execution["steps"][4]["faults"] += 1
            path.write_text(json.dumps(execution))
            with self.assertRaisesRegex(ValueError, "new Expert I/O"):
                check(root, 32)


if __name__ == "__main__":
    unittest.main()
