#!/usr/bin/env python3
"""Run one native V4.1 rank in --generate mode for profiling, reproducing the
production guard's container from this host's own intent.json.

Deliberate differences from production: no guard entry; bounded --generate
instead of --serve-session (so no frontend, HTTP listener or API key); cursor
stdio, metrics and joint rows off as generate mode requires; a fresh
generation/connection id pair; writable /tmp and output mounts; optionally
nsys profile around rank 0."""
import argparse
import json
import os
import sys

STATE = ("/home/mirage/mirage-nvfp4-20261008/first-model-perf-owners-v2/"
         "9beacb98f247573e1ea572d90d667bcd27ce2527b892bb85116b7408fccf4301")
OUT = "/home/mirage/claude-perf-20261011/prof"
NSYS_ROOT = "/opt/nvidia/nsight-systems"
NSYS = NSYS_ROOT + "/2025.3.2/target-linux-sbsa-armv8/nsys"


def build(rank, run, generation, connection, tokens, prompt, repeats, nsys, extra_env=(), binary_root=None, cpuset=None, stage_root=None, prefill_gate=False):
    intent = json.load(open(os.path.join(STATE, "intent.json")))
    assert intent["rank"] == rank, "intent rank mismatch"
    native = list(intent["native_argv"])
    if binary_root:  # same container, packages and env; a different build tree's binary
        old_root = native[0].split("/native/")[0]
        native[0] = native[0].replace(old_root, binary_root)
        # The override replaces the intent's build tree (which may be deleted), not joins it.
        intent["mounts"] = [dict(m) for m in intent["mounts"] if m["source"] != old_root] + \
            [dict(source=binary_root, target=binary_root, readonly=True)]
    assert len(native) == 10 and native[2:4] == ["--serve-session", "--cluster"]
    if stage_root:  # same container and env; a different stage (e.g. the colsplit2 packages)
        old_stage = os.path.dirname(native[1])
        assert native[1] == os.path.join(old_stage, "activation.json"), "activation path differs"
        native[1] = os.path.join(stage_root, "activation.json")
        mounts = []
        for m in intent["mounts"]:
            m = dict(m)
            if m["source"] == old_stage: m.update(source=stage_root, target=stage_root)
            mounts.append(m)
        assert any(m["source"] == stage_root for m in mounts), "stage mount not found"
        intent["mounts"] = mounts
    output = os.path.join(OUT, "out", "%s-r%d" % (run, rank))
    cluster = native[3:8] + [generation, connection]
    if prefill_gate:  # the native prefill probe (MIRAGE_V41_PREFILL_GATE_CASES / _MODES)
        argv_native = native[:2] + ["--prefill-gate"] + cluster
    else:
        argv_native = native[:2] + ["--generate", str(tokens), output] + [str(t) for t in prompt] + cluster
    env = dict(intent["native_env"], HOME="/tmp", TMPDIR="/tmp",
               MIRAGE_V41_JOINT_ROWS="0", MIRAGE_SESSION_RESIDENT_STATES="0",
               MIRAGE_V41_GENERATE_REPEATS=str(repeats))
    for key in ("MIRAGE_V41_CURSOR_STDIO", "MIRAGE_V41_RESIDENT_METRICS_DIR"):
        env.pop(key)
    for item in extra_env:  # explicit diagnostic overrides, e.g. MIRAGE_V41_NVFP4_PROFILE=1
        key, value = item.split("=", 1)
        assert key.startswith(("MIRAGE_V41_", "MIRAGE_RUNTIME_", "NCCL_")) or key == "MIRAGE_TARGET_MANIFEST", "only MIRAGE_V41_*, MIRAGE_RUNTIME_*, NCCL_* or MIRAGE_TARGET_MANIFEST"
        env[key] = value
    tmp = os.path.join(OUT, "tmp-r%d" % rank)
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(os.path.join(OUT, "out"), exist_ok=True)
    argv = ["docker", "run", "--rm", "--pull", "never", "--name", "claude-prof-r%d" % rank,
            "--network", "host", "--gpus", "all", "--read-only", "--user", "1000:1000",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--restart", "no",
            "--ipc", "private", "--shm-size", "256m", "--ulimit", "memlock=-1:-1"]
    if cpuset:
        argv += ["--cpuset-cpus", cpuset]
    # Always keep production's seccomp policy (it admits io_uring, which
    # Docker's default profile blocks), including under nsys.
    seccomp = [a for a in intent["create_argv"] if a.startswith("seccomp=")]
    argv += ["--security-opt", seccomp[0]]
    for m in intent["mounts"]:
        argv += ["--mount", "type=bind,src=%s,dst=%s%s" % (m["source"], m["target"],
                                                          ",readonly" if m["readonly"] else "")]
    argv += ["--mount", "type=bind,src=%s,dst=%s" % (OUT, OUT),
             "--mount", "type=bind,src=%s,dst=/tmp" % tmp]
    if nsys:
        argv += ["--mount", "type=bind,src=%s,dst=%s,readonly" % (NSYS_ROOT, NSYS_ROOT)]
    for d in intent["container_security"]["device_nodes"]:
        argv += ["--device", "%s:%s:%s" % (d["PathOnHost"], d["PathInContainer"], d["CgroupPermissions"])]
    for k, v in sorted(env.items()):
        argv += ["-e", "%s=%s" % (k, v)]
    if nsys:
        argv += ["--entrypoint", NSYS, intent["image"], "profile",
                 "--output=" + os.path.join(OUT, "out", "%s-r%d" % (run, rank) + "-nsys"),
                 "--force-overwrite=true", "--trace=cuda,nvtx,osrt", "--sample=none",
                 "--cpuctxsw=none", "--cuda-graph-trace=node"] + argv_native
    else:
        argv += ["--entrypoint", argv_native[0], intent["image"]] + argv_native[1:]
    return argv


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--ids", required=True, help="file with GEN= and CONN= lines")
    p.add_argument("--prompt", required=True, help="JSON list of prompt token ids")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--nsys", action="store_true")
    p.add_argument("--env", action="append", default=[], help="MIRAGE_V41_*=VALUE override")
    p.add_argument("--binary-root", default=None)
    p.add_argument("--cpuset", default=None)
    p.add_argument("--stage-root", default=None, help="replace the intent's stage directory")
    p.add_argument("--prefill-gate", action="store_true", help="run --prefill-gate instead of --generate")
    p.add_argument("--exec", action="store_true")
    a = p.parse_args()
    ids = dict(line.strip().split("=", 1) for line in open(a.ids) if "=" in line)
    argv = build(a.rank, a.run, ids["GEN"], ids["CONN"], a.tokens, json.load(open(a.prompt)),
                 a.repeats, a.nsys, a.env, a.binary_root, a.cpuset, a.stage_root, a.prefill_gate)
    if a.exec:
        os.execvp(argv[0], argv)
    json.dump(argv, sys.stdout, indent=1)
