"""Exercise the real paired shell runner with local stand-ins for SSH/native."""
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

OPS = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/nvfp4/ops/ab"


class PrefillGateRunnerTest(unittest.TestCase):
    def run_pair(self, root, failure="", extra=()):
        root = Path(root)
        # Run the exact remote shell locally, replacing only its working directory.
        ssh = root / "ssh"
        ssh.write_text(f"#!{sys.executable}\n" + '''import os, subprocess, sys
command = sys.argv[-1].replace("cd '/home/mirage/claude-perf-20261011/prof'", "cd '" + os.environ['FAKE_ROOT'] + "'")
sys.exit(subprocess.call(['bash', '-c', command]))
''')
        native = root / "python3"
        native.write_text(f"#!{sys.executable}\n" + '''import json, os, pathlib, sys
rank = sys.argv[sys.argv.index('--rank') + 1]
pathlib.Path('argv' + rank + '.json').write_text(json.dumps(sys.argv[1:]))
failure = os.environ.get('FAKE_FAILURE')
if failure == 'exit' + rank: sys.exit(4)
print('v41_prefill_gate prefix=0 length=16384 mode=layer logits=abcdef match=yes tokens=223')
if failure != 'terminal' + rank: print('v41_prefill_gate_result=PASS runs=1 mismatches=0')
print('V4.1 TP2 rank ' + rank + ' closed: proof=0 successful_steps=2 failed_steps=0')
''')
        for path in (ssh, native):
            path.chmod(0o755)
        env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'],
                   FAKE_ROOT=str(root), FAKE_FAILURE=failure)
        return subprocess.run(['bash', str(OPS / 'prefill_gate.sh'), 'ca84312ca2e7', 'cs', 'TEST', *extra],
                              env=env, text=True, capture_output=True, timeout=10)

    def test_both_ranks_and_literal_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            value = 'MIRAGE_V41_EXAMPLE=a b;$(touch injected)'
            result = self.run_pair(temp, extra=('--env', value))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('rank0_exit=0 rank1_exit=0', result.stdout)
            for rank in (0, 1):
                argv = json.loads((Path(temp) / f'argv{rank}.json').read_text())
                self.assertIn(value, argv)
                self.assertIn('--stage-root', argv)
            self.assertFalse((Path(temp) / 'injected').exists())

    def test_either_rank_failure_or_missing_terminal_fails_pair(self):
        for failure in ('exit0', 'exit1', 'terminal0', 'terminal1'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temp:
                result = self.run_pair(temp, failure)
                self.assertNotEqual(result.returncode, 0, result.stdout)


class ProfileIntervalsTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('prefill_profile', OPS / 'prefill_profile.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_overlapping_streams_are_not_counted_twice(self):
        self.assertEqual(self.module.union_ns([(0, 10), (2, 5), (8, 12), (15, 20)]), 17)
        self.assertEqual(self.module.union_ns([]), 0)

    def test_entry_wait_and_generated_token_are_outside_the_window(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'trace.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE StringIds(id INTEGER, value TEXT);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER,
                        shortName INTEGER, streamId INTEGER);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER,
                        bytes INTEGER, copyKind INTEGER);
                ''')
                names = ['startup', 'embed_rows', 'nccl_entry', 'expand_rows',
                         'compute', 'deepseek_v41_greedy_argmax', 'generated']
                db.executemany('INSERT INTO StringIds VALUES (?,?)', enumerate(names))
                db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?)', [
                    (0, 100, 0, 0), (110, 120, 1, 0), (120, 5000, 2, 0),
                    (5000, 5020, 3, 0), (5010, 5100, 4, 1),
                    (5200, 5210, 5, 0), (5300, 5400, 6, 0)])
                db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (5100,5150,128,1)')
            result = self.module.summarize(path)
            self.assertEqual(result['window_start_ns'], 5000)
            self.assertEqual(result['window_end_ns'], 5210)
            self.assertAlmostEqual(result['entry_collective_ms'], 4880 / 1e6)
            self.assertAlmostEqual(result['gpu_busy_ms'], 160 / 1e6)
            self.assertAlmostEqual(result['gpu_idle_ms'], 50 / 1e6)
            self.assertEqual({r['name'] for r in result['kernels']},
                             {'expand_rows', 'compute', 'deepseek_v41_greedy_argmax'})
            with sqlite3.connect(path) as db:
                db.execute('DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE shortName=5')
            with self.assertRaisesRegex(ValueError, 'incomplete GPU trace'):
                self.module.summarize(path)


if __name__ == '__main__':
    unittest.main()
