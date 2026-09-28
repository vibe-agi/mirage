"""Main-only offline build/CTest runner, preserving previous binaries/evidence."""
import argparse
import hashlib
import json
import re
import subprocess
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
                     "--output-on-failure", "--no-tests=error"]]
        for phase, command in zip(("configure", "build", "ctest"), commands):
            print("START", mode, phase, flush=True)
            log = logs / (mode + "-" + phase + ".log")
            with log.open("xb") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        check=False, timeout=1800)
            text = log.read_text(errors="replace")
            if result.returncode or (phase == "ctest" and not re.search(
                    r"(?m)^100% tests passed(?:, 0 tests failed)? out of 41\s*$", text)):
                print(text[-10000:], flush=True)
                raise RuntimeError("build/41-test gate failed: " + mode + "/" + phase)
            print("PASS", mode, phase, flush=True)
        rows.append({"mode": mode, "commands": commands,
                     "binaries": {name: sha(build / "experiments/glm_moe_dsa/layer0_runtime" / name)
                                  for name in ("mirage_glm_moe_dsa_layer0_native",
                                               "mirage_glm_moe_dsa_layer0_state_probe",
                                               "mirage_glm_moe_dsa_layer0_sequence_probe")}})
    if identities != {str(path.relative_to(source)): sha(path) for path in paths}:
        raise RuntimeError("source snapshot changed during build")
    report = {"schema_version": 1, "kind": "layer0-sequence-probe-build", "completed": True,
              "resumed_partial_build": args.resume, "log_root": str(logs),
              "source_sha256": identities, "rows": rows, "numerical_gate_passed": False}
    (args.build_root / "build.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
