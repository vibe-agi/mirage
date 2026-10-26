#!/usr/bin/python3
"""Runs ON a TP4 host: docker-creates container d1-gate-r<rank> = the live release's rank argv
(launch-r<rank>.json) with the release dir -> /home/null/tp4-agents/d1/rel (d1 serve + its own
target.json), --serve-session -> --resident-gate, the deployment hash -> the d1 target's sha,
plus extra envs. Prints the container name. Never touches the live release or its containers.

usage: make_gate.py RANK TAG [ENV=VALUE | --mount=SPEC ...]
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

LIVE = "/home/null/mirage-tp4/tp4-20261022-v1"
REL = "/home/null/tp4-agents/d1/rel"


def main():
    rank, tag = int(sys.argv[1]), sys.argv[2]
    # ENV=VALUE overrides (replacing the live value) and --mount=... docker arguments (D4 H8 tree).
    args = [a.replace("{rank}", str(rank)) for a in sys.argv[3:]]  # the launcher's per-rank template
    mounts = [a for a in args if a.startswith("--mount=")]
    extra = [a for a in args if not a.startswith("--mount=")]
    for f in ("peer.key", "operator-nonce", "seccomp.json", "tp4-ring.env"):
        src, dst = os.path.join(LIVE, f), os.path.join(REL, f)
        if os.path.exists(src):
            shutil.copy2(src, dst)
    old_deploy = hashlib.sha256(open(os.path.join(LIVE, "target.json"), "rb").read()).hexdigest()
    new_deploy = hashlib.sha256(open(os.path.join(REL, "target.json"), "rb").read()).hexdigest()
    open(os.path.join(REL, "deployment"), "w").write(new_deploy + "\n")
    argv = json.load(open(os.path.join(LIVE, f"launch-r{rank}.json")))["argv"]
    name = f"d1-gate-{tag}-r{rank}"
    # the resident gate is not cursor serving: drop MIRAGE_V41_CURSOR_STDIO
    clean = []
    override = {e.split("=", 1)[0] for e in extra}
    for a in argv:
        key = a.split("=", 1)[0]
        if clean and clean[-1] == "--env" and (key in override or key.endswith("_TRACE") or "_TRACE_" in key):
            clean.pop()
            continue
        if a == "MIRAGE_V41_CURSOR_STDIO=1" and clean and clean[-1] == "--env":
            clean.pop()
            continue
        if a in ("--env=MIRAGE_V41_CURSOR_STDIO=1",):
            continue
        clean.append(a)
    out, seen_deploy = [], False
    for a in clean:
        if a.startswith("--name="):
            a = "--name=" + name
        elif a.startswith("--label="):
            a = "--label=mirage.d1=gate"
        elif a.startswith("--restart"):
            continue
        elif a == "--serve-session":
            a = "--prefill-gate" if tag.startswith("bench") else "--resident-gate"
        elif a == old_deploy:
            a, seen_deploy = new_deploy, True
        a = a.replace(LIVE, REL)
        out.append(a)
    if not seen_deploy:
        raise SystemExit("deployment hash not found in the launch argv")
    if any("tp4-20261022-v1" in a for a in out):
        raise SystemExit("a live release path survived the rewrite")
    i = out.index("--entrypoint=" + REL + "/serve")
    env = list(mounts)
    for e in extra:
        env += ["--env", e]
    out = out[:i] + env + out[i:]
    if out[0:2] != ["docker", "create"]:
        raise SystemExit("unexpected launch argv")
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(out, check=True, capture_output=True)
    json.dump({"rank": rank, "argv": out}, open(os.path.join(REL, f"gate-{tag}-r{rank}.json"), "w"), indent=1)
    print(name)


if __name__ == "__main__":
    main()
