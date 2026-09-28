"""CPU-only Bridge fixture test entrypoint; zero discovered tests is an error."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path


def main() -> int:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[3] / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-directory", type=Path, default=here)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(
        str(args.start_directory), pattern="test_*.py"
    )
    count = suite.countTestCases()
    if count == 0:
        print("bridge fixture test discovery found zero tests", file=sys.stderr)
        return 2
    print(f"bridge_fixture_tests={count}", flush=True)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
