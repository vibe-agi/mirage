"""Cluster topology & seed configuration loader for `miraged`."""
from __future__ import annotations

import json
import os
import shlex
from typing import Any


def load_cluster(path: str) -> dict[str, Any]:
    """Load `cluster.json` (mirage.cluster.v1) into a normalized cluster descriptor."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    machines = list(raw.get("machines") or [])
    if not machines:
        raise ValueError(f"{path}: cluster has no machines")

    peer_ip: dict[tuple[str, str], str] = {}
    for m in machines:
        for port in m.get("ports") or []:
            addr = (port.get("address") or "").split("/")[0]
            if addr and port.get("peer"):
                peer_ip[(m["host"], port["peer"])] = addr

    hosts: list[dict[str, Any]] = []
    for rank, m in enumerate(machines):
        peers = []
        for port in m.get("ports") or []:
            remote_addr = peer_ip.get((port.get("peer", ""), m["host"]))
            if remote_addr:
                peers.append({"peer": port["peer"], "addr": remote_addr, "iface": port.get("iface", "")})
        hosts.append({"host": m["host"], "rank": rank, "peers": peers})

    name = raw.get("name") or "mirage-tp4"
    frontend_listen = (raw.get("frontend") or {}).get("listen") or ""
    frontend_port = int(frontend_listen.rsplit(":", 1)[1]) if ":" in frontend_listen else 18971

    return {
        "name": name,
        "ssh_user": raw.get("ssh_user") or "null",
        "image": raw.get("image") or "",
        "machines": machines,
        "hosts": hosts,
        "host_names": [h["host"] for h in hosts],
        "frontend": frontend_listen,
        "frontend_port": frontend_port,
        "frontend_host": hosts[0]["host"],
        "wifi": (raw.get("network") or {}).get("nccl_bootstrap_iface") or "wlP9s9",
        "unit": f"mirage-tp4-{name}.service",
        "container_prefix": f"mirage-{name}-r",
        "overlay": raw.get("overlay") or {},
        "paths": raw.get("paths") or {},
        "serve": raw.get("serve") or {},
        "raw": raw,
    }


def load_seed_catalog(path: str | None) -> list[dict[str, Any]]:
    """Optionally load a legacy `backends.example.json` or `recipes.json` seed file."""
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "recipes" in data and isinstance(data["recipes"], list):
            return data["recipes"]
        if "backends" in data and isinstance(data["backends"], list):
            return data["backends"]
    return []


def remote_argv(cluster: dict[str, Any], host: str, argv: list[str], local_host: str) -> list[str]:
    """Return `argv` directly for local execution, or wrapped in batch-mode SSH for a remote Spark."""
    if host == local_host:
        return list(argv)
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        f"{cluster['ssh_user']}@{host}",
        " ".join(shlex.quote(a) for a in argv),
    ]
