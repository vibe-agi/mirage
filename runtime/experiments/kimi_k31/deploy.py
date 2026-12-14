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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch import (
    MANIFEST_SHA256,
    REPO,
    REVISION,
    checked_manifest,
    digest,
    manifest_hash,
    plan,
    verified,
)
from pipeline import CUTS, DRAFT, remote_cmd

RID = "kimi-k31-jangt"
MODEL = "kimi-k3.1-pro-jangt"
SERVICE = "mirage-k31.service"
WORKERS = [f"mirage-k31-r{i}" for i in range(4)]
CONTEXT = 1 << 20
SNAPS = 4
TP_CONTEXT = 32768
TP_SNAPS = 3
V2_RID = "kimi-k31-v2"
V2_MODEL = "kimi-k3.1-pro-v2"
V2_CONTEXT = 1 << 20
V2_SNAPS = 3


def worker_names(tensor, tp4=False, v2=False):
    if v2:
        return [f"mirage-k31-v2-r{i}" for i in range(4)]
    if tp4:
        return [f"mirage-k31-tp4-r{i}" for i in range(4)]
    return [f"mirage-k31-tensor-r{i}" for i in range(4)] if tensor else WORKERS


def service_name(tensor, tp4=False, v2=False):
    if v2:
        return "mirage-k31-v2.service"
    if tp4:
        return "mirage-k31-tp4.service"
    return "mirage-k31-tensor.service" if tensor else SERVICE


def stage_name(tensor, roce=False, tp4=False, v2=False):
    if v2:
        return "k31_v2"
    if tp4:
        return "k31_tp"
    if roce:
        return "k31_stage_roce"
    return "k31_stage_tensor" if tensor else "k31_stage"


def weights(root, rank):
    raw = root / "raw"
    info = json.loads((raw / "hf-manifest.json").read_bytes())
    files = checked_manifest(info)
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


def worker(root, rank, image, tensor=False, roce=False, tp4=False, v2=False):
    # The parent opens stdin after Docker starts the followers. Check the
    # geometry before sending binary frames over this log-free private pipe.
    geometry = (
        f"{CUTS[rank]} {CUTS[rank + 1]} {CONTEXT} {SNAPS + DRAFT} {int(rank == 3)} 1"
    )
    if v2:
        geometry = f"{rank} {V2_CONTEXT} {V2_SNAPS} 1"
    elif tp4:
        geometry = f"{rank} {TP_CONTEXT} {TP_SNAPS} 1"
    name = worker_names(tensor, tp4, v2)[rank]
    prefix = root / ("prefix-cache-tensor" if tensor else "prefix-cache")
    if v2:
        prefix = root / "prefix-cache-v2"
    elif tp4:
        prefix = root / "prefix-cache-tp4"
    prefix.mkdir(mode=0o700, exist_ok=True)
    options = []
    if v2:
        options.extend(
            [
                "-v",
                f"{root}/tp4/rank{rank}:/shard:ro",
                "-v",
                f"{root}/tp4_v2_col/rank{rank}:/col:ro",
                "-v",
                f"{root}/tp4_v2_exp/rank{rank}:/exp:ro",
            ]
        )
    elif tp4:
        options.extend(["-v", f"{root}/tp4/rank{rank}:/shard:ro"])
    if roce or tp4 or v2:
        devices = sorted(Path("/dev/infiniband").glob("uverbs*"))
        if not devices:
            raise ValueError("missing RoCE userspace devices")
        options.extend(["--ulimit", "memlock=-1:-1", "--cap-drop", "ALL"])
        for device in devices:
            options.extend(["--device", str(device)])
    weights_path = "/shard /col /exp" if v2 else "/shard /raw" if tp4 else "/raw"
    cmd = [
        "docker",
        "create",
        *options,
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
        f"{prefix}:/prefix:rw",
        "-e",
        "MIRAGE_K31_PREFIX_DIR=/prefix",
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
        f'IFS= read -r init; test "$init" = "{geometry}"; exec /worker/{stage_name(tensor, roce, tp4, v2)} {weights_path} {geometry}',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def systemd_args(argv):
    def quote(s):
        if any(ord(c) < 32 or ord(c) == 127 for c in s):
            raise ValueError("control character in systemd argument")
        return (
            '"'
            + s.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("%", "%%")
            .replace("$", "$$")
            + '"'
        )

    return " ".join(quote(s) for s in argv)


def stop_workers(root, hosts, tensor=False, tp4=False, v2=False):
    names_by_rank = worker_names(tensor, tp4, v2)

    def stop(rank):
        names = [names_by_rank[rank]]
        if rank == 0:
            names.append(names_by_rank[0] + "-vision")
        host = "-" if rank == 0 else hosts[rank]
        cmd = remote_cmd(host, root, ["docker", "stop", "-t", "5", *names])
        subprocess.run(cmd, timeout=20, check=False, stdout=subprocess.DEVNULL)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(stop, range(4)))


def unit(root, hosts, listen, key, tensor=False, roce=False, tp4=False, v2=False):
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
        str(V2_CONTEXT if v2 else TP_CONTEXT if tp4 else CONTEXT),
        "--snapshots",
        str(V2_SNAPS if v2 else TP_SNAPS if tp4 else SNAPS),
        "--containers",
        *worker_names(tensor, tp4, v2),
        "--dflash",
        "--prefix-cache",
        *(["--v2"] if v2 else ["--tp4"] if tp4 else []),
    ]
    text = (
        "[Unit]\nDescription=Mirage Kimi K3.1 pipeline\nAfter=network-online.target\n"
        "[Service]\nType=simple\nKillMode=mixed\nTimeoutStopSec=60\n"
        "Environment=PYTHONDONTWRITEBYTECODE=1\n"
        f"Environment=MIRAGE_K31_TENSOR={int(tensor)}\n"
        f"Environment=MIRAGE_K31_ROCE={int(roce)}\n"
        "ExecStart=" + systemd_args(cmd) + "\n"
        "ExecStopPost="
        + systemd_args(
            [
                "/usr/bin/python3",
                str(root / "experiments/kimi_k31/deploy.py"),
                "stop",
                *(["--tensor"] if tensor else []),
                *(["--tp4"] if tp4 else []),
                *(["--v2"] if v2 else []),
                "--root",
                str(root),
                "--hosts",
                *hosts,
            ]
        )
        + "\n"
    )
    dest = Path.home() / ".config/systemd/user" / service_name(tensor, tp4, v2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        f.write(text)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)


def recipe(hosts, tensor=False, roce=False, tp4=False, v2=False):
    if v2:
        parts = [(95.50, 0.55)] * 4
        return {
            "recipe_id": V2_RID,
            "label": "Kimi K3.1 Pro · V2 Turbo TP4+DCP4 (1×1M)",
            "model_family": "kimi_k31",
            "served_model": V2_MODEL,
            "base_artifact_id": "art-k31-jangt",
            "drafter_artifact_id": "art-k31-dflash2",
            "status": "active",
            "deploy": {
                "kind": "systemd_containers",
                "hosts": hosts,
                "containers": worker_names(False, False, True),
                "unit": service_name(False, False, True),
                "health_mode": "prometheus",
                "health_path": "/health",
                "metrics_path": "/metrics",
                "attached_workers": True,
                "stop_timeout_s": 30,
                "start_timeout_s": 600,
                "typical_start_s": 100,
            },
            "runtime_profile": {
                "world_size": 4,
                "format": "jangt_l12_v2_ragged",
                "max_context": V2_CONTEXT,
                "slots": 1,
                "weights_per_rank_gib": max(w for w, _ in parts),
                "kv_gib_override": 4.54,
                "drafter_gib": 0.55,
                "adapter_bank_gib": 0,
                "rank_memory_gib": [{"weights": w, "drafter": d} for w, d in parts],
                "workspace_gib": 2.00,
                "rank0_extra_gib": 3.00,
                "os_baseline_gib": 11.25,
                "mem_floor_gib": 8,
                "mem_crit_gib": 8,
                "vision": True,
                "anthropic_compat": "native",
                "tensor_parallel_size": 4,
                "expert_parallel_size": 4,
                "dcp_parallel_size": 4,
                "prefill_transport": "roce",
                "prefill_math": "lossless-bf16",
            },
        }
    suffix = "-tp4" if tp4 else "-tensor" if tensor else ""
    label = (
        "TP4 + EP4 (1×32K)"
        if tp4
        else ("Tensor Core" if tensor else "FP32") + " (1×1M)"
    )
    # TP holds every layer's KV locally. Rank 3 owns both vocabulary
    # matrices and DFlash2. The scratch budget includes the RoCE rings.
    parts = (
        [(93.68, 0), (93.64, 0), (94.02, 0), (98.34, 5.20)]
        if tp4
        else [(94.32, 0), (95.55, 0), (97.01, 0), (90.35, 5.20)]
    )
    return {
        "recipe_id": RID + suffix,
        "label": "Kimi K3.1 Pro · CYBER-JANGT " + label,
        "model_family": "kimi_k31",
        "served_model": MODEL + suffix,
        "base_artifact_id": "art-k31-jangt",
        "drafter_artifact_id": "art-k31-dflash2",
        "status": "active",
        "deploy": {
            "kind": "systemd_containers",
            "hosts": hosts,
            "containers": worker_names(tensor, tp4),
            "unit": service_name(tensor, tp4),
            "health_mode": "prometheus",
            "health_path": "/health",
            "metrics_path": "/metrics",
            "attached_workers": True,
            "stop_timeout_s": 30,
            "start_timeout_s": 600,
            "typical_start_s": 120,
        },
        # Per-rank weights include the shared vocabulary on the final rank.
        # 117 GiB was available on an idle board out of the nominal 128 GiB.
        "runtime_profile": {
            "world_size": 4,
            "format": "jangt_l12_v2_ragged",
            "max_context": TP_CONTEXT if tp4 else CONTEXT,
            "slots": 1,
            "weights_per_rank_gib": max(w for w, _ in parts),
            "kv_gib_override": 1.65 if tp4 else 9.30,
            "drafter_gib": 5.20,
            "adapter_bank_gib": 0,
            "rank_memory_gib": [{"weights": w, "drafter": d} for w, d in parts],
            "workspace_gib": 2.60 if tp4 else 1.75,
            "rank0_extra_gib": 3.0,
            "os_baseline_gib": 11.25,
            "mem_floor_gib": 8,
            "mem_crit_gib": 8,
            "vision": True,
            "anthropic_compat": "native",
            **(
                {"tensor_parallel_size": 4, "expert_parallel_size": 4}
                if tp4
                else {"pipeline_cuts": list(CUTS)}
            ),
            **({"prefill_transport": "roce"} if roce or tp4 else {}),
            "prefill_math": "compensated-bf16" if tensor or tp4 else "ordered-fp32",
        },
    }


def register(url, hosts, reports, tensor=False, roce=False, tp4=False, v2=False):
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
    if (
        len(reports) != 4
        or len(hosts) != 4
        or len({r["k31_stage"] for r in reports}) != 1
    ):
        raise ValueError("deploy the same verified k31_stage to all four ranks")
    if manifest_hash(files) != MANIFEST_SHA256:
        raise ValueError("inconsistent partition manifest")
    artifacts = []
    for draft in (False, True):
        entries = {k: v for k, v in files.items() if k.startswith("dflash2/") == draft}
        manifest = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        artifacts.append(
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
    config = recipe(hosts, tensor, roce, tp4, v2)
    if tp4 or v2:
        if [r["tp_rank"] for r in reports] != list(range(4)):
            raise ValueError("wrong TP rank order")
        if tp4:
            config["deploy"]["partition_sha256"] = [r["tp_digest"] for r in reports]
        else:
            config["deploy"]["v2_pack_sha256"] = [r["v2_digest"] for r in reports]
    config["deploy"].update(
        stage_sha256=reports[0]["k31_stage"], vision_sha256=reports[0]["k31_vision"]
    )
    result = post(
        "recipes/register-bundle",
        {
            "artifacts": artifacts,
            "recipe": config,
            "alias": "kimi-k3.1-pro"
            if v2
            else "kimi-k3.1-pro-tp4"
            if tp4
            else "kimi-k3.1-pro-fast"
            if tensor
            else "kimi-k3.1-pro",
            "description": "Local Kimi K3.1 Pro CYBER-JANGT",
        },
    )["recipe"]
    print(result["admission"]["reason"])


def check_v2_layout(root, rank):
    h = hashlib.sha256()
    for sub in (f"tp4/rank{rank}", f"tp4_v2_col/rank{rank}", f"tp4_v2_exp/rank{rank}"):
        d = root / sub
        if not d.is_dir():
            raise ValueError(f"missing V2 weight directory: {d}")
        entries = sorted(p for p in d.iterdir() if p.is_file())
        if not entries:
            raise ValueError(f"empty V2 weight directory: {d}")
        for p in entries:
            h.update(f"{sub}/{p.name}:{p.stat().st_size}\n".encode("utf-8"))
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["check", "worker", "unit", "register", "stop"]
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--tensor",
        action="store_true",
        help="Use the separate compensated Tensor Core worker set",
    )
    parser.add_argument(
        "--roce", action="store_true", help="Use RoCE transfers for Tensor Core prefill"
    )
    parser.add_argument(
        "--tp4", action="store_true", help="Separate 32K TP4/EP4 workers with RoCE"
    )
    parser.add_argument(
        "--v2", action="store_true", help="V2 Turbo 1M TP4+DCP4 workers with dual RoCE rings"
    )
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("--image")
    parser.add_argument("--hosts", nargs=4)
    parser.add_argument("--listen")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--control")
    args = parser.parse_args()
    if args.v2 and (args.tp4 or args.roce or args.tensor):
        parser.error("--v2 selects its own engine and transport")
    if args.tp4 and (args.roce or args.tensor):
        parser.error("--tp4 selects its own engine and transport")
    if args.roce and not args.tensor:
        parser.error("--roce requires --tensor")
    root = args.root.resolve()
    if args.action in ("check", "worker"):
        if args.rank is None:
            parser.error("supply --rank")
        report = {"weights": weights(root, args.rank)}
        if args.v2:
            report.update(tp_rank=args.rank, v2_digest=check_v2_layout(root, args.rank))
        elif args.tp4:
            from tp_pack import check_partition

            report.update(tp_rank=args.rank, tp_digest=check_partition(root, args.rank))
        for name in ["k31_stage"] + (["k31_vision"] if args.rank == 0 else []):
            report[name] = digest(
                root
                / "experiments/kimi_k31"
                / (
                    stage_name(args.tensor, args.roce, args.tp4, args.v2)
                    if name == "k31_stage"
                    else name
                ),
                True,
            )
        if args.action == "worker":
            if not args.image:
                parser.error("supply --image")
            worker(root, args.rank, args.image, args.tensor, args.roce, args.tp4, args.v2)
        print(json.dumps(report))
    elif args.action == "stop":
        if not args.hosts:
            parser.error("supply --hosts")
        stop_workers(root, args.hosts, args.tensor, args.tp4, args.v2)
    elif args.action == "unit":
        if not args.hosts or not args.listen or not args.key_file:
            parser.error("supply --hosts, --listen and --key-file")
        unit(
            root,
            args.hosts,
            args.listen,
            args.key_file.resolve(),
            args.tensor,
            args.roce,
            args.tp4,
            args.v2,
        )
    else:
        if not args.control or not args.hosts:
            parser.error("supply --hosts and --control")
        reports = []
        for i, host in enumerate(args.hosts):
            cmd = [
                "python3",
                str(root / "experiments/kimi_k31/deploy.py"),
                "check",
                *(["--tensor"] if args.tensor else []),
                *(["--roce"] if args.roce else []),
                *(["--tp4"] if args.tp4 else []),
                *(["--v2"] if args.v2 else []),
                "--root",
                str(root),
                "--rank",
                str(i),
            ]
            if host != socket.gethostname():
                cmd = remote_cmd(host, root, cmd)
            reports.append(json.loads(subprocess.check_output(cmd)))
        register(args.control, args.hosts, reports, args.tensor, args.roce, args.tp4, args.v2)


if __name__ == "__main__":
    main()
