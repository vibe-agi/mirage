"""Stage K3.1 as a switchable Mirage recipe using the existing four-rank runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import socket
import subprocess
import urllib.request
from pathlib import Path

from fetch import REPO, REVISION, digest, plan, verified
from pipeline import CUTS, DRAFT

RID = "kimi-k31-jangt"
MODEL = "kimi-k3.1-pro-jangt"
SERVICE = "mirage-k31.service"
WORKERS = [f"mirage-k31-r{i}" for i in range(4)]
CONTEXT = 1 << 20
SNAPS = 4


def weights(root, rank):
    raw = root / "raw"
    info = json.loads((raw / "hf-manifest.json").read_bytes())
    if info["sha"] != REVISION or info["id"] != REPO:
        raise ValueError("wrong model or revision")
    files = {v["rfilename"]: v for v in info["siblings"]}
    receipts = {}
    for name in plan(rank):
        meta = files[name]
        if not verified(raw / name, meta):
            raise ValueError(f"missing or unverified file {name} on rank {rank}")
        receipts[name] = [
            meta["size"],
            meta["lfs"]["sha256"] if meta.get("lfs") else meta["blobId"],
        ]
    return receipts


def worker(root, rank, image):
    # The parent opens stdin after Docker starts the followers. Check the
    # geometry before sending binary frames over this log-free private pipe.
    geometry = (
        f"{CUTS[rank]} {CUTS[rank + 1]} {CONTEXT} {SNAPS + DRAFT} {int(rank == 3)} 1"
    )
    name = WORKERS[rank]
    cmd = [
        "docker",
        "create",
        "--name",
        name,
        "--pull=never",
        "--init",
        "--gpus",
        "all",
        "-i",
        "--read-only",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--network",
        "none",
        "--log-driver",
        "none",
        "-v",
        f"{root}/raw:/raw:ro",
        "-v",
        f"{root}/experiments/kimi_k31:/worker:ro",
        "-v",
        "/usr/local/cuda/targets/sbsa-linux/lib:/cuda:ro",
        "-e",
        "LD_LIBRARY_PATH=/cuda",
        "-e",
        "CUDA_CACHE_DISABLE=1",
        "--entrypoint",
        "/bin/sh",
        image,
        "-ec",
        f'IFS= read -r init; test "$init" = "{geometry}"; exec /worker/k31_stage /raw {geometry}',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def unit(root, hosts, listen, key):
    # Keep service credentials and SSH on the frontend host, outside the workers.
    if not key.is_file() or not key.stat().st_size:
        raise ValueError("missing frontend API key")
    cmd = [
        "/usr/bin/python3",
        "-u",
        str(root / "experiments/kimi_k31/serve.py"),
        "--root",
        str(root),
        "--hosts",
        "-",
        *hosts[1:],
        "--listen",
        listen,
        "--key-file",
        str(key),
        "--context",
        str(CONTEXT),
        "--snapshots",
        str(SNAPS),
        "--containers",
        *WORKERS,
        "--dflash",
    ]
    text = (
        "[Unit]\nDescription=Mirage Kimi K3.1 pipeline\nAfter=network-online.target\n"
        "[Service]\nType=simple\nKillMode=mixed\nTimeoutStopSec=60\n"
        "Environment=PYTHONDONTWRITEBYTECODE=1\n"
        "ExecStart=" + shlex.join(cmd).replace("%", "%%").replace("$", "$$") + "\n"
    )
    dest = Path.home() / ".config/systemd/user" / SERVICE
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        f.write(text)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)


def recipe(hosts):
    return {
        "recipe_id": RID,
        "label": "Kimi K3.1 Pro · CYBER-JANGT (1×1M)",
        "model_family": "kimi_k31",
        "served_model": MODEL,
        "base_artifact_id": "art-k31-jangt",
        "drafter_artifact_id": "art-k31-dflash2",
        "status": "active",
        "deploy": {
            "kind": "systemd_containers",
            "hosts": hosts,
            "containers": WORKERS,
            "unit": SERVICE,
            "health_mode": "prometheus",
            "health_path": "/health",
            "metrics_path": "/metrics",
            "stop_timeout_s": 30,
            "start_timeout_s": 600,
            "typical_start_s": 120,
        },
        # Rule-H has one scalar per component. Bound each by its
        # largest partition, even though draft and vision are disjoint.
        "runtime_profile": {
            "world_size": 4,
            "format": "jangt_l12_v2_ragged",
            "max_context": CONTEXT,
            "slots": 1,
            "weights_per_rank_gib": 97.01,
            "kv_gib_override": 9.30,
            "drafter_gib": 5.20,
            "adapter_bank_gib": 0,
            "workspace_gib": 1.5,
            "rank0_extra_gib": 4.3,
            "os_baseline_gib": 6,
            "mem_floor_gib": 4,
            "vision": True,
            "anthropic_compat": "native",
            "pipeline_cuts": list(CUTS),
        },
    }


def register(url, hosts, reports):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path, data):
        req = urllib.request.Request(
            url.rstrip("/") + "/api/" + path,
            json.dumps(data).encode(),
            {"Content-Type": "application/json", "X-Mirage-Control": "1"},
        )
        return json.load(opener.open(req, timeout=30))

    files = {}
    for rank, r in enumerate(reports):
        if set(r["weights"]) != set(plan(rank)):
            raise ValueError(f"wrong partition on rank {rank}")
        for key, entry in r["weights"].items():
            if key in files and entry != files[key]:
                raise ValueError(f"inconsistent {key}")
            files[key] = entry
    for draft in (False, True):
        entries = {k: v for k, v in files.items() if k.startswith("dflash2/") == draft}
        manifest = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        post(
            "artifacts",
            {
                "artifact_id": "art-k31-dflash2" if draft else "art-k31-jangt",
                "kind": "drafter" if draft else "base_weights",
                "name": "Kimi K3.1 DFlash2" if draft else "Kimi K3.1 Pro CYBER-JANGT",
                "source_uri": f"hf://{REPO}" + ("/dflash2" if draft else ""),
                "revision": REVISION,
                "sha256": hashlib.sha256(manifest).hexdigest(),
                "size_bytes": sum(e[0] for e in entries.values()),
                "hosts": hosts[-1:] if draft else hosts,
                "acceptance_status": "verified",
                "provenance": {
                    "digest": "canonical sorted {file:[size,LFS SHA256 or git blob id]}",
                    "manifest": entries,
                },
            },
        )
    result = post("recipes", recipe(hosts))["recipe"]
    if not result["admission"]["admitted"]:
        raise RuntimeError(result["admission"]["reason"])
    post(
        "aliases",
        {
            "alias": "kimi-k3.1-pro",
            "recipe_id": RID,
            "description": "Local Kimi K3.1 Pro CYBER-JANGT",
        },
    )
    print(result["admission"]["reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "worker", "unit", "register"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("--image")
    parser.add_argument("--hosts", nargs=4)
    parser.add_argument("--listen")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--control")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action in ("check", "worker"):
        if args.rank is None:
            parser.error("supply --rank")
        report = {"weights": weights(root, args.rank)}
        for name in ["k31_stage"] + (["k31_vision"] if args.rank == 0 else []):
            report[name] = digest(root / "experiments/kimi_k31" / name, True)
        if args.action == "worker":
            if not args.image:
                parser.error("supply --image")
            worker(root, args.rank, args.image)
        print(json.dumps(report))
    elif args.action == "unit":
        if not args.hosts or not args.listen or not args.key_file:
            parser.error("supply --hosts, --listen and --key-file")
        unit(root, args.hosts, args.listen, args.key_file.resolve())
    else:
        if not args.control or not args.hosts:
            parser.error("supply --hosts and --control")
        reports = []
        for i, host in enumerate(args.hosts):
            cmd = [
                "python3",
                str(root / "experiments/kimi_k31/deploy.py"),
                "check",
                "--root",
                str(root),
                "--rank",
                str(i),
            ]
            if host != socket.gethostname():
                cmd = ["ssh", "-T", "-oBatchMode=yes", "--", host, shlex.join(cmd)]
            reports.append(json.loads(subprocess.check_output(cmd)))
        register(args.control, args.hosts, reports)


if __name__ == "__main__":
    main()
