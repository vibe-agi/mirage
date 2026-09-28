"""Main-only offline build/CTest runner, preserving previous binaries/evidence."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[4]
    prior = source / "reports/glm53-753b-plan-review/integrated-layer0-build-commands.json"
    records = json.loads(prior.read_bytes())
    if [row["mode"] for row in records] != ["release", "sanitized"]:
        raise RuntimeError("prior build modes differ")
    args.build_root.mkdir(exist_ok=args.resume)
    if (args.build_root / "build.json").exists():
        raise RuntimeError("completed build evidence cannot be overwritten")
    logs = Path(tempfile.mkdtemp(prefix="retry-", dir=args.build_root)) if args.resume else args.build_root
    paths = sorted(path for name in ("runtime", "tests")
                   for path in (source / name).rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts)
    paths += [source / "src/mirage/io_reader.py", source / "pyproject.toml", prior]
    identities = {str(path.relative_to(source)): sha(path) for path in paths}
    # Check the actual offline gate entry before spending time compiling CUDA.
    # This caught an otherwise buildable snapshot missing run_sequence.py.
    with (logs / "gate-entry-preflight.log").open("xb") as stream:
        for name in ("qualify.py", "qualify_negatives.py"):
            entry = source / "runtime/experiments/glm_moe_dsa/nonzero_intermediates" / name
            subprocess.run([sys.executable, "-B", str(entry), "--help"],
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=30)
    rows = []
    for record in records:
        mode = record["mode"]
        build = args.build_root / mode
        configure = list(record["commands"][0])
        configure[configure.index("-S") + 1] = str(source / "runtime")
        configure[configure.index("-B") + 1] = str(build)
        commands = [configure,
                    [configure[0], "--build", str(build), "--parallel", "4"],
                    ["/cmake-tool/cmake/data/bin/ctest", "--test-dir", str(build),
                     "--output-on-failure", "--no-tests=error", "--output-junit",
                     str(logs / (mode + "-ctest.xml"))]]
        for phase, command in zip(("configure", "build", "ctest"), commands):
            print("START", mode, phase, flush=True)
            log = logs / (mode + "-" + phase + ".log")
            with log.open("xb") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        check=False, timeout=1800)
            text = log.read_text(errors="replace")
            if result.returncode or (phase == "ctest" and not re.search(
                    r"(?m)^100% tests passed(?:, 0 tests failed)? out of 44\s*$", text)):
                print(text[-10000:], flush=True)
                raise RuntimeError("build/44-test gate failed: " + mode + "/" + phase)
            print("PASS", mode, phase, flush=True)
        rows.append({"mode": mode, "commands": commands,
                     "ctest_junit_path": str(logs / (mode + "-ctest.xml")),
                     "ctest_junit_sha256": sha(logs / (mode + "-ctest.xml")),
                     "binaries": {name: sha(build / "experiments/glm_moe_dsa/layer0_runtime" / name)
                                  for name in ("mirage_glm_moe_dsa_layer0_native",
                                               "mirage_glm_moe_dsa_layer0_state_probe",
                                               "mirage_glm_moe_dsa_layer0_sequence_probe",
                                               "mirage_glm_moe_dsa_layer0_intermediate_probe",
                                               "mirage_glm_moe_dsa_layer0_producer_negative")}})
    if identities != {str(path.relative_to(source)): sha(path) for path in paths}:
        raise RuntimeError("source snapshot changed during build")
    report = {"schema_version": 1, "kind": "layer0-intermediate-probe-build", "completed": True,
              "resumed_partial_build": args.resume, "log_root": str(logs),
              "seed_build_sha256": (sha(args.build_root / "seed-build.json")
                                    if (args.build_root / "seed-build.json").exists() else None),
              "source_sha256": identities, "rows": rows, "numerical_gate_passed": False}
    (args.build_root / "build.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
