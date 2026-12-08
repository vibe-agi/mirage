#!/usr/bin/env python3
"""One cluster file -> the confs the TP4 launcher and the ops scripts consume.

A Mirage DeepSeek-V4.1 cluster is described by ONE JSON file (schema mirage.cluster.v1,
documented in CLUSTER.md next to this file). Nothing in tp4.sh, autoresearch/redeploy.sh,
ops/*.sh or gates/ names a host, a user, a path or an address: they read the conf this tool
renders from that file.

  mirage_cluster.py validate CLUSTER.json            schema + topology only (no host access)
  mirage_cluster.py topology M                       (hosts per stage, stages) for M machines, or why not
  mirage_cluster.py render CLUSTER.json --out DIR    DIR/topology.json + DIR/tp4.conf (the tp4.sh conf)
  mirage_cluster.py check CLUSTER.json               validate, then read-only ssh probes of every machine:
                                                     GPU, MemTotal, disk free, docker, image, running rank
                                                     containers, ring links, RDMA devices and nccl_ib_hca
                                                     names, NCCL library, the checkpoint files it needs
  mirage_cluster.py status CLUSTER.json              per machine: this generation's containers, MemAvailable;
                                                     rank 0's unit and /healthz
  mirage_cluster.py persist CLUSTER.json --out DIR   the rank-0 autostart script + systemd user unit
                    [--install [--apply [--replace]]]  print (or run) the install commands
  mirage_cluster.py build-packages CLUSTER.json      the official checkpoint -> every rank stage of the
                    [--dry-run] [--commands] ...      topology on its hosts, verified and bound
                                                     (mirage_packages.py; PACKAGES.md)

Python >= 3.9, standard library only (pyproject: no dependencies), hence JSON rather than TOML.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "mirage.cluster.v1"
RANKS = 4  # every stage computes the TP4 arithmetic (docs/plans/2026-10-27-tp-world-n.md)
# The profiles pin TP4_MEM_TOTAL_BYTES; admission needs host MemTotal >= it (OPERATIONS.md "Persistence").
DEFAULT_MIN_MEM_TOTAL = 130_560_000_000
HERE = Path(__file__).resolve().parent

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,62}$")
HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
IFACE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,15}$")
HCA_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
IMAGE_RE = re.compile(r"^\S+$")
# The example's values that bootstrap prints (cluster_config of WORK/toolchain-manifest.json): never valid.
PLACEHOLDER_RE = re.compile(r"FILL|REPLACE", re.IGNORECASE)

PATH_KEYS = ("checkpoint", "work_root", "release_dir", "stage_dir", "snapshot_dir", "build_tree", "gpu_lock",
             "gates_dir", "persist_dir", "target_stages", "target_work_dir", "nccl_lib_dir",
             "frontend_runtime_dir", "tokenizer", "package_work", "bootstrap_work")
# Defaults under work_root ({generation} is the stage's generation; {rank} only in stage_dir).
PATH_DEFAULTS = {
    "release_dir": "{work_root}/release/{generation}",
    "stage_dir": "{work_root}/stages/{generation}/rank{rank}",
    "snapshot_dir": "{work_root}/snapshots",
    "build_tree": "{work_root}/build/mirage",
    "gpu_lock": "{work_root}/gpu.lock",
    "gates_dir": "{work_root}/gates",
    "persist_dir": "{work_root}/persist",
    "target_stages": "{work_root}/target-stages/{generation}",
    "target_work_dir": "{work_root}/target/{generation}",
    "nccl_lib_dir": "{work_root}/nccl/lib",
    "frontend_runtime_dir": "{release_dir}/frontend-runtime",
    "tokenizer": "{release_dir}/tokenizer.json",
    "package_work": "{work_root}/packages",
    "bootstrap_work": "{work_root}",
}
PACKAGE_KEYS = ("dspark", "dspark_head_numerics", "tools_image", "literals_dir", "overlay", "port",
                "container_memory")
SERVE_INT_KEYS = ("resident_states", "cursor_quantum", "cursor_duty_percent", "prefill_contended_quantum", "queue_s")
SERVE_CONF = {"resident_states": "RESIDENT_STATES", "cursor_quantum": "CURSOR_QUANTUM",
              "cursor_duty_percent": "CURSOR_DUTY_PERCENT", "prefill_scheduling": "PREFILL_SCHEDULING",
              "prefill_contended_quantum": "PREFILL_CONTENDED_QUANTUM", "queue_s": "QUEUE_S"}
SERVE_DEFAULTS = {"cursor_quantum": 32768, "cursor_duty_percent": 100}


class ClusterError(Exception):
    """A cluster file that cannot describe a deployment; the message lists every problem."""


# ---- topology --------------------------------------------------------------------------------------
def topology(machines: int) -> Tuple[int, int]:
    """(hosts per stage m, pipeline stages P) for M machines (plan 2026-10-27-tp-world-n, section 1)."""
    if isinstance(machines, bool) or not isinstance(machines, int) or machines < 1:
        raise ClusterError("machine count must be a positive integer, got %r" % (machines,))
    fixed = {1: (1, 1), 2: (2, 1), 4: (RANKS, 1), 8: (RANKS, 2)}
    if machines in fixed:
        return fixed[machines]
    raise ClusterError(
        "%d machines: not supported. Every stage runs the TP4 arithmetic (4 ranks) so the output bits equal the "
        "4-Spark reference; a stage spans 1, 2 or 4 machines, and the model has one legal pipeline boundary "
        "(layer 20: layer 20's compressed KV, index keys and candidates feed layers 21-39), so at most 2 stages. "
        "Supported counts are 1, 2, 4 and 8. A tensor-parallel group wider than 4 would need the deferred TP8 "
        "kernels (track B), and TP worlds must divide the 8 wo_a output groups." % machines)


# The public suite's reference for the deployment's weights (gates/reference/): the official checkpoint, or the
# official checkpoint + a patch whose sha256 has a recorded reference. Another patch needs --reference FILE.
PUBLIC_REFERENCES = {
    None: "reference/public-official-1017.json",
    "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864": "reference/public-overlay-1017-abliterated.json",
}


def public_reference(cluster: dict, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    patch = (cluster.get("overlay") or {}).get("sha256")
    if patch not in PUBLIC_REFERENCES:
        raise ClusterError("overlay %s has no recorded public reference: record one on a trusted deployment "
                           "(gates/public_suite.py record) and pass it with gate --reference FILE" % patch)
    return PUBLIC_REFERENCES[patch]


def placement(machines: int) -> List[List[int]]:
    """Per stage, the machine index hosting each of the four TP4 ranks (virtual ranks when m < 4)."""
    m, p = topology(machines)
    return [[s * m + (r * m) // RANKS for r in range(RANKS)] for s in range(p)]


# ---- loading and validation --------------------------------------------------------------------------
def _strip_comments(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_comments(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [_strip_comments(v) for v in value]
    return value


class _Problems:
    def __init__(self) -> None:
        self.items: List[str] = []

    def add(self, where: str, message: str) -> None:
        self.items.append("%s: %s" % (where, message))

    def unknown(self, where: str, obj: dict, allowed: Sequence[str]) -> None:
        for key in obj:
            if key not in allowed:
                self.add(where, "unknown key %r (allowed: %s)" % (key, ", ".join(allowed)))


def _obj(problems: _Problems, where: str, value: Any, required: bool = True) -> dict:
    if value is None and not required:
        return {}
    if not isinstance(value, dict):
        problems.add(where, "must be an object")
        return {}
    return value


def _str(problems: _Problems, where: str, value: Any, regex: Optional[re.Pattern] = None,
         required: bool = True) -> Optional[str]:
    if value is None:
        if required:
            problems.add(where, "is required")
        return None
    if not isinstance(value, str) or not value:
        problems.add(where, "must be a non-empty string")
        return None
    if regex is not None and not regex.match(value):
        problems.add(where, "%r does not match %s" % (value, regex.pattern))
        return None
    return value


def _int(problems: _Problems, where: str, value: Any, lo: int, hi: int) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        problems.add(where, "must be an integer in [%d, %d], got %r" % (lo, hi, value))
        return None
    return value


def load(path: os.PathLike) -> dict:
    """Read and validate a cluster file; returns the normalized cluster (raises ClusterError)."""
    try:
        raw = json.loads(Path(path).read_text())
    except OSError as e:
        raise ClusterError("%s: cannot read: %s" % (path, e))
    except json.JSONDecodeError as e:
        raise ClusterError("%s: not JSON: %s" % (path, e))
    cluster = validate(raw)
    cluster["source"] = Path(path).name
    return cluster


def validate(raw: Any) -> dict:
    p = _Problems()
    doc = _strip_comments(_obj(p, "cluster", raw))
    if p.items:
        raise ClusterError("\n".join(p.items))
    p.unknown("cluster", doc, ("schema", "name", "ssh_user", "image", "machines", "network", "paths", "nccl",
                               "frontend", "build", "serve", "previous", "overlay", "requirements", "packages"))
    if doc.get("schema") != SCHEMA:
        p.add("schema", "must be %r, got %r" % (SCHEMA, doc.get("schema")))
    name = _str(p, "name", doc.get("name"), NAME_RE)
    user = _str(p, "ssh_user", doc.get("ssh_user"), USER_RE)
    image = _str(p, "image", doc.get("image"), IMAGE_RE)
    if isinstance(image, str) and PLACEHOLDER_RE.search(image):
        p.add("image", "%r is a placeholder: fill from bootstrap manifest (`bootstrap.py all` prints it; "
              "WORK/toolchain-manifest.json cluster_config.image)" % image)

    # machines and their ring ports
    machines = doc.get("machines")
    if not isinstance(machines, list) or not machines:
        p.add("machines", "must be a non-empty list, in rank order")
        machines = []
    out_machines: List[dict] = []
    for i, m in enumerate(machines):
        where = "machines[%d]" % i
        m = _obj(p, where, m)
        p.unknown(where, m, ("name", "host", "ports", "stage_link"))
        host = _str(p, where + ".host", m.get("host"), HOST_RE)
        mname = _str(p, where + ".name", m.get("name", host), HOST_RE)
        lane = None
        if "stage_link" in m:
            try:
                lane = ipaddress.IPv4Address(m["stage_link"])
            except (ValueError, TypeError):
                p.add(where + ".stage_link", "%r is not an IPv4 address" % (m["stage_link"],))
        ports = []
        for j, port in enumerate(m.get("ports", [])):
            pw = "%s.ports[%d]" % (where, j)
            port = _obj(p, pw, port)
            p.unknown(pw, port, ("iface", "address", "peer"))
            iface = _str(p, pw + ".iface", port.get("iface"), IFACE_RE)
            peer = _str(p, pw + ".peer", port.get("peer"), HOST_RE)
            addr = _str(p, pw + ".address", port.get("address"))
            iface_addr = None
            if addr is not None:
                try:
                    iface_addr = ipaddress.IPv4Interface(addr)
                    if "/" not in addr:
                        raise ValueError("needs a prefix length, e.g. 198.51.100.11/24")
                except ValueError as e:
                    p.add(pw + ".address", "%r is not IPv4 address/prefix: %s" % (addr, e))
                    iface_addr = None
            ports.append({"iface": iface, "address": iface_addr, "peer": peer})
        out_machines.append({"name": mname, "host": host, "ports": ports, "stage_link": lane})
    names = [m["name"] for m in out_machines]
    for n in sorted({n for n in names if n is not None and names.count(n) > 1}):
        p.add("machines", "name %r appears more than once (give each machine a distinct name)" % n)
    by_name = {m["name"]: i for i, m in enumerate(out_machines) if m["name"] is not None}
    for i, m in enumerate(out_machines):
        for j, port in enumerate(m["ports"]):
            pw = "machines[%d].ports[%d]" % (i, j)
            if port["peer"] is None or port["address"] is None:
                continue
            if port["peer"] not in by_name:
                p.add(pw + ".peer", "%r is not a machine name" % port["peer"])
                continue
            back = [q for q in out_machines[by_name[port["peer"]]]["ports"]
                    if q["peer"] == m["name"] and q["address"] is not None]
            if not back:
                p.add(pw, "%s lists no port back to %s (a ring cable has two ends)" % (port["peer"], m["name"]))
            elif not any(q["address"].network == port["address"].network and q["address"].ip != port["address"].ip
                         for q in back):
                p.add(pw, "%s and %s have no port pair on one subnet (%s)" % (m["name"], port["peer"],
                                                                              port["address"].network))

    topo = None
    if out_machines:
        try:
            topo = topology(len(out_machines))
        except ClusterError as e:
            p.add("machines", str(e))
    places = placement(len(out_machines)) if topo else []
    for s, ranks in enumerate(places):
        hosts = [out_machines[i]["host"] for i in sorted(set(ranks))]
        for h in sorted({h for h in hosts if hosts.count(h) > 1}):
            p.add("machines", "stage %d uses host %r for two machines; a stage's machines must be distinct hosts" % (s, h))

    # network
    net = _obj(p, "network", doc.get("network"))
    p.unknown("network", net, ("session_port", "nccl_bootstrap_iface", "nccl_ib_hca", "relays", "serve_copy"))
    session_port = _int(p, "network.session_port", net.get("session_port"), 1024, 65000)
    boot_iface = _str(p, "network.nccl_bootstrap_iface", net.get("nccl_bootstrap_iface"), IFACE_RE)
    hcas = net.get("nccl_ib_hca")
    if not isinstance(hcas, list) or not hcas or not all(isinstance(h, str) and HCA_RE.match(h) for h in hcas):
        p.add("network.nccl_ib_hca", "must be a non-empty list of RDMA device names (ibv_devices)")
        hcas = []
    relays = _obj(p, "network.relays", net.get("relays"), required=False)
    for k, v in relays.items():
        if k not in by_name or v not in by_name:
            p.add("network.relays", "%r -> %r: both must be machine names" % (k, v))
    prefixes = {port["address"].network.prefixlen for m in out_machines for port in m["ports"]
                if port["address"] is not None}
    if len(prefixes) > 1:
        p.add("machines", "ring ports use different prefix lengths %s; NCCL_IB_SUBNET_PREFIX_LEN is one value"
              % sorted(prefixes))

    # paths
    paths_in = _obj(p, "paths", doc.get("paths"))
    p.unknown("paths", paths_in, PATH_KEYS)
    for key in ("checkpoint", "work_root"):
        if key not in paths_in:
            p.add("paths." + key, "is required")
    for key, value in paths_in.items():
        if key in PATH_KEYS and not (isinstance(value, str) and re.match(r"^(/|\{(work_root|checkpoint|release_dir)\})", value)):
            p.add("paths." + key, "must be an absolute host path (or start with {work_root}), got %r" % (value,))
    for key in ("checkpoint", "work_root"):
        if key in paths_in and isinstance(paths_in[key], str) and not paths_in[key].startswith("/"):
            p.add("paths." + key, "must be an absolute host path, no placeholders")

    nccl = _obj(p, "nccl", doc.get("nccl"))
    p.unknown("nccl", nccl, ("lib_sha256",))
    if isinstance(nccl.get("lib_sha256"), str) and PLACEHOLDER_RE.search(nccl["lib_sha256"]):
        p.add("nccl.lib_sha256", "%r is a placeholder: fill from bootstrap manifest (`bootstrap.py all` prints it; "
              "WORK/toolchain-manifest.json cluster_config.nccl.lib_sha256)" % nccl["lib_sha256"])
        nccl_sha = None
    else:
        nccl_sha = _str(p, "nccl.lib_sha256", nccl.get("lib_sha256"), SHA_RE)

    fe = _obj(p, "frontend", doc.get("frontend"))
    p.unknown("frontend", fe, ("listen", "api_key_file"))
    listen = _str(p, "frontend.listen", fe.get("listen"))
    if listen is not None:
        host_part, _, port_part = listen.rpartition(":")
        if not host_part or not port_part.isdigit() or not 0 < int(port_part) < 65536:
            p.add("frontend.listen", "must be ADDRESS:PORT, got %r" % listen)
    api_key = _str(p, "frontend.api_key_file", fe.get("api_key_file"))
    if api_key is not None and not api_key.startswith("/"):
        p.add("frontend.api_key_file", "must be an absolute host path")

    build = _obj(p, "build", doc.get("build"), required=False)
    p.unknown("build", build, ("machine",))
    build_machine = build.get("machine", names[0] if names else None)
    if build_machine not in by_name:
        p.add("build.machine", "%r is not a machine name" % (build_machine,))

    serve = _obj(p, "serve", doc.get("serve"), required=False)
    p.unknown("serve", serve, tuple(SERVE_CONF) + ("extra_rank_env", "extra_rank_mounts", "collective"))
    if serve.get("collective", "socket") not in ("socket", "shm", "stream"):
        p.add("serve.collective", "socket, shm or stream (the collective of ranks that share a machine; S2, S4)")
    for key in SERVE_INT_KEYS:
        if key in serve:
            _int(p, "serve." + key, serve[key], 0, 1 << 40)
    if "prefill_scheduling" in serve and serve["prefill_scheduling"] not in ("adaptive", "fixed"):
        p.add("serve.prefill_scheduling", "must be 'adaptive' or 'fixed'")
    for key in ("extra_rank_env", "extra_rank_mounts"):
        v = serve.get(key, [])
        if not isinstance(v, list) or not all(isinstance(x, str) and x and "\n" not in x for x in v):
            p.add("serve." + key, "must be a list of non-empty one-line strings")
    for i, env in enumerate(serve.get("extra_rank_env", []) if isinstance(serve.get("extra_rank_env"), list) else []):
        if isinstance(env, str) and not re.match(r"^[A-Z_][A-Z0-9_]*=", env):
            p.add("serve.extra_rank_env[%d]" % i, "must be NAME=VALUE, got %r" % env)

    prev = _obj(p, "previous", doc.get("previous"), required=False)
    p.unknown("previous", prev, ("unit", "frontend", "containers"))
    for i, item in enumerate(prev.get("containers", [])):
        if not isinstance(item, str) or ":" not in item:
            p.add("previous.containers[%d]" % i, "must be HOST:CONTAINER")

    overlay = doc.get("overlay")
    if overlay is not None:
        overlay = _obj(p, "overlay", overlay)
        p.unknown("overlay", overlay, ("patch", "sha256"))
        patch = _str(p, "overlay.patch", overlay.get("patch"), required=False)
        if patch is not None and not patch.startswith("/"):
            p.add("overlay.patch", "must be an absolute host path")
        _str(p, "overlay.sha256", overlay.get("sha256"), SHA_RE)

    pk = _obj(p, "packages", doc.get("packages"), required=False)
    p.unknown("packages", pk, PACKAGE_KEYS)
    for key in ("dspark", "overlay"):
        if key in pk and not isinstance(pk[key], bool):
            p.add("packages." + key, "must be true or false")
    if pk.get("dspark_head_numerics", "fp8") not in ("bf16", "fp8"):
        p.add("packages.dspark_head_numerics", "must be 'fp8' (H8, production) or 'bf16' (M12)")
    if "tools_image" in pk:
        _str(p, "packages.tools_image", pk["tools_image"], IMAGE_RE)
    if "literals_dir" in pk and not (isinstance(pk["literals_dir"], str) and pk["literals_dir"].startswith("/")):
        p.add("packages.literals_dir", "must be an absolute path on the build machine")
    if "port" in pk:
        _int(p, "packages.port", pk["port"], 1024, 65000)
    if "container_memory" in pk and not (isinstance(pk["container_memory"], str) and
                                         re.match(r"^[0-9]+[kmg]$", pk["container_memory"])):
        p.add("packages.container_memory", "must be a docker --memory value such as '48g'")
    if pk.get("overlay") and not (isinstance(overlay, dict) and overlay.get("patch")):
        p.add("packages.overlay", "needs overlay.patch (the patch file on the build machine)")

    req = _obj(p, "requirements", doc.get("requirements"), required=False)
    p.unknown("requirements", req, ("min_mem_total_bytes", "min_disk_free_bytes"))
    for key in req:
        _int(p, "requirements." + key, req[key], 0, 1 << 50)

    if p.items:
        raise ClusterError("\n".join(p.items))
    cluster = {
        "name": name, "ssh_user": user, "image": image, "machines": out_machines, "topology": topo,
        "placement": places, "session_port": session_port, "nccl_bootstrap_iface": boot_iface, "nccl_ib_hca": hcas,
        "nccl_ib_subnet_prefix_len": prefixes.pop() if prefixes else 24, "relays": relays,
        "serve_copy_explicit": net.get("serve_copy"), "paths_in": paths_in, "nccl_lib_sha256": nccl_sha,
        "listen": listen, "api_key_file": api_key, "build_machine": build_machine, "serve": serve,
        "previous": prev, "overlay": overlay, "requirements": req, "packages": pk,
    }
    # Derivations that can fail on a well-formed file (missing link, bad template, bad copy plan).
    cluster["stages"] = [_stage(cluster, s) for s in range(topo[1])]
    cluster["lanes"] = _lanes(cluster)
    cluster["serve_copy"] = _serve_copy(cluster)
    return cluster


# ---- derivations ------------------------------------------------------------------------------------------
def _expand(template: str, values: Dict[str, str], where: str, allow: Sequence[str] = ()) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{%s}" % key, value)
    left = [k for k in re.findall(r"\{([a-z_]+)\}", out) if k not in allow]
    if left:
        raise ClusterError("%s: unknown placeholder(s) %s in %r (known: %s)" % (
            where, ", ".join("{%s}" % k for k in left), template, ", ".join("{%s}" % k for k in values)))
    return out


def stage_generation(cluster: dict, stage: int) -> str:
    return cluster["name"] if cluster["topology"][1] == 1 else "%s-s%d" % (cluster["name"], stage)


def stage_paths(cluster: dict, stage: int) -> Dict[str, Any]:
    pin = cluster["paths_in"]
    base = {"work_root": pin["work_root"].rstrip("/") or "/", "generation": stage_generation(cluster, stage),
            "checkpoint": pin["checkpoint"]}
    out: Dict[str, Any] = {"work_root": base["work_root"], "checkpoint": base["checkpoint"]}
    # {generation} is the deployment name everywhere except stage_dir, where it is the stage's (NAME-s<s> when
    # P = 2): one release dir (serve, peer.key, nonce, per-stage targets) serves every stage.
    deployment = dict(base, generation=cluster["name"])
    for key in ("release_dir", "stage_dir", "snapshot_dir", "build_tree", "gpu_lock", "gates_dir", "persist_dir",
                "target_stages", "target_work_dir", "nccl_lib_dir", "package_work", "bootstrap_work"):
        allow = ("rank",) if key == "stage_dir" else ()
        out[key] = _expand(pin.get(key, PATH_DEFAULTS[key]), base if key == "stage_dir" else deployment,
                           "paths." + key, allow)
    for key in ("tokenizer", "frontend_runtime_dir"):
        out[key] = _expand(pin.get(key, PATH_DEFAULTS[key]), dict(deployment, release_dir=out["release_dir"]),
                           "paths." + key)
    if "{rank}" not in out["stage_dir"]:
        raise ClusterError("paths.stage_dir: must contain {rank} (one stage directory per rank)")
    for key, value in out.items():
        if not value.startswith("/") or "/../" in value + "/" or "//" in value:
            raise ClusterError("paths.%s: expands to %r, not a normalized absolute path" % (key, value))
    out["stages"] = [out["stage_dir"].replace("{rank}", str(r)) for r in range(RANKS)]
    return out


def _port_toward(cluster: dict, a: int, b: int) -> Optional[ipaddress.IPv4Interface]:
    """Machine a's ring address on its cable to machine b (None if not adjacent)."""
    ma, mb = cluster["machines"][a], cluster["machines"][b]
    theirs = [q["address"] for q in mb["ports"] if q["peer"] == ma["name"]]
    for port in ma["ports"]:
        if port["peer"] == mb["name"] and any(t.network == port["address"].network for t in theirs):
            return port["address"]
    return None


def _stage(cluster: dict, s: int) -> dict:
    ranks = cluster["placement"][s]
    machines = cluster["machines"]
    index = {m["name"]: i for i, m in enumerate(machines)}
    leader, follower = ["-"], ["-"]
    for r in range(1, RANKS):
        a, b = ranks[0], ranks[r]
        if a == b:  # a virtual rank on rank 0's machine (A3): a distinct loopback pair
            leader.append("127.0.0.1"); follower.append("127.0.0.%d" % (r + 1))
            continue
        la, fa = _port_toward(cluster, a, b), _port_toward(cluster, b, a)
        if la is None:
            via = cluster["relays"].get(machines[b]["name"])
            if via is None:
                raise ClusterError(
                    "stage %d rank %d: %s has no ring cable to rank 0's %s; add network.relays {%r: MACHINE} naming "
                    "a machine cabled to both (it forwards the session link; routes are the operator's, see "
                    "CLUSTER.md)" % (s, r, machines[b]["name"], machines[a]["name"], machines[b]["name"]))
            v = index[via]
            la, fa = _port_toward(cluster, a, v), _port_toward(cluster, b, v)
            if la is None or fa is None:
                raise ClusterError("network.relays: %s is not cabled to both %s and %s" % (
                    via, machines[a]["name"], machines[b]["name"]))
        leader.append(str(la.ip)); follower.append(str(fa.ip))
    paths = stage_paths(cluster, s)
    return {"index": s, "generation": stage_generation(cluster, s), "ranks": ranks,
            "hosts": [machines[i]["host"] for i in ranks], "leader_addr": leader, "follower_addr": follower,
            "port": cluster["session_port"] + STAGE_PORT_STEP * s, "paths": paths,
            "virtual": len(set(ranks)) < RANKS}


STAGE_PORT_STEP = 10   # stage s's star: session_port + 10 s (and + 1); the lanes: session_port + 20
LANE_PORT_OFFSET = 20


def _lanes(cluster: dict) -> Optional[dict]:
    """(4, 2): rank r of stage 0 -> rank r of stage 1, one TCP lane each (A2). Per stage, the four addresses
    each rank uses for its lane: 127.0.0.1 (stage 0) <-> 127.0.0.2 (stage 1) when both ends share a host (8
    processes on 4 Sparks; the transport refuses local == peer), else the
    machines' `stage_link` addresses or, when the two are cabled, their addresses on that cable."""
    m, p = cluster["topology"]
    if p == 1:
        return None
    machines = cluster["machines"]
    s0, s1 = cluster["stages"][0]["ranks"], cluster["stages"][1]["ranks"]
    shared = [machines[a]["host"] == machines[b]["host"] for a, b in zip(s0, s1)]
    if any(shared) and not all(shared):
        raise ClusterError("machines: a (4, 2) cluster runs either every stage-1 rank on its stage-0 rank's host "
                           "(8 processes on 4 machines, one resident bank each) or none; the lane banks must agree")
    addrs: List[List[str]] = [[], []]
    for r, (a, b) in enumerate(zip(s0, s1)):
        if shared[r]:
            for i in (a, b):
                if machines[i]["stage_link"] is not None:
                    raise ClusterError("machines[%d].stage_link: unused, stage 0 and stage 1 rank %d share host %s "
                                       "(the lane is 127.0.0.1 <-> 127.0.0.2)" % (i, r, machines[a]["host"]))
            addrs[0].append("127.0.0.1"); addrs[1].append("127.0.0.2")
            continue
        for side, (i, j) in enumerate(((a, b), (b, a))):
            if machines[i]["stage_link"] is not None:
                addrs[side].append(str(machines[i]["stage_link"]))
                continue
            cable = _port_toward(cluster, i, j)
            if cable is None:
                raise ClusterError(
                    "machines[%d].stage_link: required: rank %d of stage %d (%s) and its stage partner %s share no "
                    "cable; give the address of %s that %s reaches (the lane carries the hidden state)" % (
                        i, r, side, machines[i]["name"], machines[j]["name"], machines[i]["name"],
                        machines[j]["name"]))
            addrs[side].append(str(cable.ip))
    return {"port": cluster["session_port"] + LANE_PORT_OFFSET, "addr": addrs, "colocated": all(shared)}


def _serve_copy(cluster: dict) -> List[Tuple[str, str, str]]:
    """Ring hops that carry a new serve from the build machine to every other host: (from, address, to)."""
    machines = cluster["machines"]
    index = {m["name"]: i for i, m in enumerate(machines)}
    start = index[cluster["build_machine"]]
    hosts = {m["host"] for m in machines}
    explicit = cluster["serve_copy_explicit"]
    hops: List[Tuple[int, int]] = []
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ClusterError("network.serve_copy: must be a list of [FROM, TO] machine names")
        have = {start}
        for k, hop in enumerate(explicit):
            if not (isinstance(hop, list) and len(hop) == 2 and all(h in index for h in hop)):
                raise ClusterError("network.serve_copy[%d]: must be [FROM, TO] machine names, got %r" % (k, hop))
            a, b = index[hop[0]], index[hop[1]]
            if a not in have:
                raise ClusterError("network.serve_copy[%d]: %s has no copy yet" % (k, hop[0]))
            if _port_toward(cluster, a, b) is None:
                raise ClusterError("network.serve_copy[%d]: %s and %s share no ring cable" % (k, hop[0], hop[1]))
            hops.append((a, b)); have.add(b)
        missing = {machines[i]["host"] for i in range(len(machines))} - {machines[i]["host"] for i in have}
        if missing:
            raise ClusterError("network.serve_copy: never reaches %s" % ", ".join(sorted(missing)))
    else:  # breadth-first over the ring cables, machine order breaking ties
        have, queue = {start}, [start]
        while queue:
            a = queue.pop(0)
            for b in range(len(machines)):
                if b not in have and machines[b]["host"] not in {machines[i]["host"] for i in have} \
                        and _port_toward(cluster, a, b) is not None:
                    hops.append((a, b)); have.add(b); queue.append(b)
        reached = {machines[i]["host"] for i in have}
        if reached != hosts and len(hosts) > 1:
            raise ClusterError("ring cables do not connect %s to %s; set network.serve_copy or fix machines[].ports"
                               % (cluster["build_machine"], ", ".join(sorted(hosts - reached))))
    return [(machines[a]["host"], str(_port_toward(cluster, a, b).ip), machines[b]["host"]) for a, b in hops]


# ---- rendering ----------------------------------------------------------------------------------------------
def _q(value: Any) -> str:
    return shlex.quote(str(value))


def _arr(values: Sequence[Any]) -> str:
    return "(" + " ".join(_q(v) for v in values) + ")"


REFUSED_ON_PIPELINE = ("MIRAGE_V41_SPECULATE", "MIRAGE_V41_DSPARK", "MIRAGE_V41_JOINT_VERIFY", "MIRAGE_V41_JOINT_ROWS",
                       "MIRAGE_CURSOR_JOINT_ROWS", "MIRAGE_V41_GO_WORD", "MIRAGE_V41_RDMA_GATHER",
                       "MIRAGE_V41_MAIN_HIDDEN_TRACE", "MIRAGE_V41_DSPARK_REPLAY")
# A2: refused on a pipeline stage (speculation/DSpark/joint/go-word until A6); the RDMA gather is bit-neutral but
# stays off until two gathers per host are checked.
PIPELINE_OFF = ("MIRAGE_V41_SPECULATE=0", "MIRAGE_V41_DSPARK=0", "MIRAGE_V41_JOINT_VERIFY=0", "MIRAGE_V41_GO_WORD=0",
                "MIRAGE_V41_RDMA_GATHER=0")


def _pipeline_env(values: List[str]) -> Tuple[List[str], List[str]]:
    """(kept, dropped): the extra rank env of a pipeline deployment, refused switches replaced by PIPELINE_OFF."""
    def name(v: str) -> str:
        return v.split("=", 1)[0]
    dropped = [v for v in values if name(v) in REFUSED_ON_PIPELINE or name(v).startswith("MIRAGE_V41_DSPARK_")]
    return [v for v in values if v not in dropped] + list(PIPELINE_OFF), dropped


# A3 (plan section 4): every rank of a virtual-rank group (a machine hosts several TP4 ranks; paged pools, A4). The
# serve cannot detect co-location, so the launcher sets the socket collective. MIRAGE_V41_SHARED_SPLIT is the side
# gathers switch (not MIRAGE_V41_COLSPLIT4_SHARED_SPLIT, the shared-expert row split, which A3 does not name).
REFUSED_ON_SOCKET = REFUSED_ON_PIPELINE + ("MIRAGE_V41_FOLLOWER_AHEAD", "MIRAGE_V41_SPAN_WINDOWS",
                                           "MIRAGE_V41_WINDOW_GRAPH", "MIRAGE_V41_SHARED_SPLIT",
                                           "MIRAGE_V41_COLLECTIVE")
SOCKET_ENV = ("MIRAGE_V41_COLLECTIVE=socket", "MIRAGE_V41_SPAN_WINDOWS=0", "MIRAGE_V41_SPECULATE=0",
              "MIRAGE_V41_DSPARK=0", "MIRAGE_V41_JOINT_VERIFY=0", "MIRAGE_V41_GO_WORD=0",
              "MIRAGE_V41_FOLLOWER_AHEAD=0", "MIRAGE_V41_RDMA_GATHER=0", "MIRAGE_V41_SHARED_SPLIT=0")
# Banks that fit beside the paged pools (plan section 4 table): M = 1 up to 2, M = 2 up to 3.
VIRTUAL_BANKS = {1: (1, 2), 2: (2, 3)}  # machines -> (default, maximum)


def _socket_env(values: List[str], collective: str = "socket") -> Tuple[List[str], List[str]]:
    def name(v: str) -> str:
        return v.split("=", 1)[0]
    dropped = [v for v in values if name(v) in REFUSED_ON_SOCKET or name(v).startswith("MIRAGE_V41_DSPARK_")]
    forced = ["MIRAGE_V41_COLLECTIVE=" + collective if v == "MIRAGE_V41_COLLECTIVE=socket" else v for v in SOCKET_ENV]
    return [v for v in values if v not in dropped] + forced, dropped


def virtual_collective(cluster: dict) -> str:
    """The collective of machines hosting several ranks: serve.collective, else by measurement (window 8,
    2026-10-28): stream on one machine (+25 % decode over socket), socket on two (stream within noise)."""
    chosen = (cluster.get("serve") or {}).get("collective")
    if chosen:
        return chosen
    return "stream" if len(cluster["machines"]) == 1 else "socket"


def socket_collective(cluster: dict) -> bool:
    """True when a stage repeats a machine (virtual ranks): every rank then runs MIRAGE_V41_COLLECTIVE=socket."""
    return any(st["virtual"] for st in cluster["stages"])


def resident_states(cluster: dict) -> Optional[int]:
    """Resident banks per process: the serve's value (default 3); 1 when two stage processes share a host
    (build-packages derives those stages with --resident-states 1; the lane identity binds the count); virtual
    ranks: serve.resident_states, default 1 at M = 1 and 2 at M = 2 (paged_stage.py apply-host derives the pools
    for that count)."""
    lanes = cluster.get("lanes")
    if lanes and lanes["colocated"]:
        return 1
    if socket_collective(cluster):
        default, most = VIRTUAL_BANKS[len(cluster["machines"])]
        banks = cluster["serve"].get("resident_states", default)
        if not 1 <= banks <= most:
            raise ClusterError("serve.resident_states: %d machine(s) hold 1..%d resident banks beside the paged pools "
                               "(plan section 4), got %d" % (len(cluster["machines"]), most, banks))
        return banks
    return cluster["serve"].get("resident_states", 3 if lanes else None)


def render_conf(cluster: dict) -> str:
    """The deployment's conf (bash, sourced by tp4.sh, redeploy.sh, gate.sh, harness.py, ...). Per-process arrays
    (HOSTS, STAGES, LEADER_ADDR, FOLLOWER_ADDR, LANE_ADDR) are indexed 4 s + r (stage s, rank r)."""
    m, p = cluster["topology"]
    stages = cluster["stages"]
    socket = socket_collective(cluster)
    st = stages[0]
    paths, serve, prev = st["paths"], cluster["serve"], cluster["previous"]
    lanes = cluster["lanes"]
    env = _expand_list(serve.get("extra_rank_env", []), paths, cluster["name"])
    dropped: List[str] = []
    if lanes:
        env, dropped = _pipeline_env(env)
    elif socket:
        collective = virtual_collective(cluster)
        env, dropped = _socket_env(env, collective)
        if collective == "stream":  # window 8: a lazily loaded kernel's first launch can block behind a peer's wait
            env.append("CUDA_MODULE_LOADING=EAGER")
    lines = [
        "# Rendered by mirage_cluster.py from %s (%s); do not edit: change the cluster file and" % (
            cluster.get("source", "the cluster file"), SCHEMA),
        "# re-render. Sourced by tp4.sh, autoresearch/redeploy.sh, autoresearch/harness.py and ops/*.sh.",
        "# Topology: %d host(s) per stage x %d stage(s)%s." % (
            m, p, "" if p == 1 else "; arrays are indexed 4*stage+rank; stage s's star port PORT+%d*s, lanes "
            "LANE_PORT" % STAGE_PORT_STEP),
        "GENERATION=" + _q(cluster["name"]),
        "PIPELINE_STAGES=%d" % p,
        "SSH_USER=" + _q(cluster["ssh_user"]),
        "RELEASE_DIR=" + _q(paths["release_dir"]),
        "IMAGE=" + _q(cluster["image"]),
        "NCCL_LIB_DIR=" + _q(paths["nccl_lib_dir"]),
        "NCCL_LIB_SHA256=" + cluster["nccl_lib_sha256"],
        "NCCL_SOCKET_IFNAME=" + _q(cluster["nccl_bootstrap_iface"]),
        "NCCL_IB_HCA=" + _q("=" + ",".join(cluster["nccl_ib_hca"])),
        "NCCL_IB_SUBNET_PREFIX_LEN=%d" % cluster["nccl_ib_subnet_prefix_len"],
        "HOSTS=" + _arr(h for s in stages for h in s["hosts"]),
        "STAGES=" + _arr(d for s in stages for d in s["paths"]["stages"]),
        "PORT=%d" % st["port"],
        "LEADER_ADDR=" + _arr(a for s in stages for a in s["leader_addr"]),
        "FOLLOWER_ADDR=" + _arr(a for s in stages for a in s["follower_addr"]),
    ]
    if lanes:
        lines += ["LANE_PORT=%d" % lanes["port"], "LANE_ADDR=" + _arr(a for side in lanes["addr"] for a in side)]
    if socket:  # A3: follower f's ports PORT + 4 (f - 1) + {0 bootstrap, 1 session, 2 data}; ordered starts
        lines.append("COLLECTIVE=" + virtual_collective(cluster))
    lines += [
        "SERVER_ADDR=" + _q(cluster["listen"]),
        "FRONTEND_RUNTIME_DIR=" + _q(paths["frontend_runtime_dir"]),
        "TOKENIZER=" + _q(paths["tokenizer"]),
        "API_KEY_FILE=" + _q(cluster["api_key_file"]),
        "UNIT=" + _q("mirage-%s.service" % cluster["name"]),
    ]
    banks = resident_states(cluster)
    for key, conf_key in SERVE_CONF.items():
        value = banks if key == "resident_states" else serve.get(key, SERVE_DEFAULTS.get(key))
        if value is not None:
            lines.append("%s=%s" % (conf_key, _q(value)))
    if dropped:
        lines.append("# %s, dropped from serve.extra_rank_env: %s" % (
            "Pipeline: refused on a stage (A2)" if lanes else "Virtual ranks: refused or set by A3", " ".join(dropped)))
    lines += [
        "CURRENT_UNIT=" + _q(prev.get("unit", "")),
        "CURRENT_FRONTEND=" + _q(prev.get("frontend", "")),
        "CURRENT_CONTAINERS=" + _arr(prev.get("containers", [])),
        "EXTRA_RANK_ENV=" + _arr(env),
        "EXTRA_RANK_MOUNTS=" + _arr(_expand_list(serve.get("extra_rank_mounts", []), paths, cluster["name"])),
        "# Operations: build machine and tree, locks, gate and snapshot dirs, the serve copy over the ring.",
        "BUILD_HOST=" + _q(cluster["machines"][[m_["name"] for m_ in cluster["machines"]].index(
            cluster["build_machine"])]["host"]),
        "BUILD_TREE=" + _q(paths["build_tree"]),
        "BOOTSTRAP_WORK=" + _q(paths["bootstrap_work"]),
        "CHECKPOINT=" + _q(paths["checkpoint"]),
        "GPU_LOCK=" + _q(paths["gpu_lock"]),
        "GATES_DIR=" + _q(paths["gates_dir"]),
        "SNAPSHOT_DIR=" + _q(paths["snapshot_dir"]),
        "PERSIST_DIR=" + _q(paths["persist_dir"]),
        "TARGET_STAGES=" + _q(paths["target_stages"]),
        "TARGET_WORK_DIR=" + _q(paths["target_work_dir"]),
        "SERVE_COPY=" + _arr(" ".join(h) for h in cluster["serve_copy"]),
    ]
    return "\n".join(lines) + "\n"


def _expand_list(values: Sequence[str], paths: dict, generation: str) -> List[str]:
    # {work_root} and {generation} only: a literal {rank} stays for the serve to expand per rank.
    keep = ("rank",)
    return [_expand(v, {"work_root": paths["work_root"], "generation": generation}, "serve", keep) for v in values]


def container_name(cluster: dict, stage: int, rank: int) -> str:
    """mirage-NAME-r<r> (one stage), mirage-NAME-s<s>-r<r> (a pipeline; two per host on 4 Sparks)."""
    if cluster["topology"][1] == 1:
        return "mirage-%s-r%d" % (cluster["name"], rank)
    return "mirage-%s-s%d-r%d" % (cluster["name"], stage, rank)


def topology_doc(cluster: dict) -> dict:
    m, p = cluster["topology"]
    lanes = cluster["lanes"]
    return {
        "schema": "mirage.cluster.topology.v1", "name": cluster["name"], "machines": len(cluster["machines"]),
        "hosts_per_stage": m, "stages": p, "virtual_ranks_per_host": RANKS // m,
        "checkpoint": cluster["paths_in"]["checkpoint"], "overlay": cluster["overlay"],
        "launchable_by_tp4_sh": True, "collective": virtual_collective(cluster) if socket_collective(cluster) else "nccl",
        "resident_states": resident_states(cluster),
        "lanes": None if not lanes else {"port": lanes["port"], "colocated": lanes["colocated"],
                                         "stage0": lanes["addr"][0], "stage1": lanes["addr"][1]},
        "pipeline": [{"stage": s["index"], "generation": s["generation"], "port": s["port"],
                      "target": "target.json" if p == 1 else "target-s%d.json" % s["index"],
                      "ranks": [{"rank": r, "machine": cluster["machines"][i]["name"], "host": s["hosts"][r],
                                 "container": container_name(cluster, s["index"], r),
                                 "stage_dir": s["paths"]["stages"][r]} for r, i in enumerate(s["ranks"])]}
                     for s in cluster["stages"]],
        "serve_copy": [list(h) for h in cluster["serve_copy"]],
    }


def render(cluster: dict, out: Path) -> List[Path]:
    """DIR/topology.json and DIR/tp4.conf (the launch conf)."""
    out.mkdir(parents=True, exist_ok=True)
    written = [out / "topology.json"]
    written[0].write_text(json.dumps(topology_doc(cluster), indent=1) + "\n")
    (out / "tp4.conf").write_text(render_conf(cluster))
    written.append(out / "tp4.conf")
    return written


RING_ENV_KEYS = ("NCCL_IB_HCA", "NCCL_SOCKET_IFNAME", "NCCL_IB_SUBNET_PREFIX_LEN")


def render_ring_env(template: str, values: Dict[str, str]) -> str:
    """tp4-ring.env with the cluster's NCCL interface lines (the same substitution tp4.sh prepare does)."""
    out = template
    for key in RING_ENV_KEYS:
        out, n = re.subn(r"(?m)^%s=.*$" % key, lambda _m, k=key: "%s=%s" % (k, values[k]), out)
        if n != 1:
            raise ClusterError("tp4-ring.env: expected one %s= line, found %d" % (key, n))
    return out


SECCOMP_BASE = HERE.parent / "nvfp4/seccomp/moby-default.json"
SECCOMP_BASE_SHA256 = "6416b47770785a41ac59073cdc77d9fe98517df2799dc83ef207e622de3053f6"


def seccomp_bytes() -> bytes:
    """The rank containers' syscall policy: the pinned Moby default + io_uring (nvfp4/seccomp/README.md)."""
    import hashlib
    raw = SECCOMP_BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SECCOMP_BASE_SHA256:
        raise ClusterError("%s differs from its pin" % SECCOMP_BASE)
    policy = json.loads(raw)
    added = ["io_uring_setup", "io_uring_enter", "io_uring_register"]
    if any(set(row["names"]) & set(added) for row in policy["syscalls"]):
        raise ClusterError("the seccomp base already declares io_uring")
    policy["syscalls"].append({"names": added, "action": "SCMP_ACT_ALLOW"})
    return (json.dumps(policy, sort_keys=True, separators=(",", ":")) + "\n").encode()


# Waits on a process's log line; only this run's log counts (--since its StartedAt). Shared by tp4.sh start and
# the ordered autostart. A2: a stage-1 process logs `listening for` after its activation and Rule H. A3: a virtual
# rank logs `Rule H collectives: measured=` before it connects; the next process on that host starts only then.
LISTENING_SH = r"""logged() {  # HOST-PREFIX CONTAINER PATTERN: >0 once this run of CONTAINER logged PATTERN
  local cmd="docker logs --since \"\$(docker inspect -f '{{.State.StartedAt}}' $2)\" $2 2>&1 | grep -c '$3'"
  if [ -z "$1" ]; then sh -c "$cmd"; else $1 "$cmd"; fi
}
wait_log() {  # HOST-PREFIX CONTAINER PATTERN
  local until=$(( $(date +%s) + 1800 ))
  until [ "$(logged "$1" "$2" "$3")" -gt 0 ] 2>/dev/null; do
    [ "$(date +%s)" -lt "$until" ] || { echo "tp4: $2 did not log '$3' within 1800 s" >&2; exit 1; }
    sleep 10
  done
  echo "tp4: $2 logged '$3'"
}
wait_listening() { wait_log "$1" "$2" 'listening for'; }
wait_measured() { wait_log "$1" "$2" 'Rule H collectives: measured='; }
"""


# ---- persistence --------------------------------------------------------------------------------------------
_AUTOSTART_HEAD = """#!/bin/bash
# Rendered by mirage_cluster.py from {source}: the boot path of rank 0 + the frontend ({generation}).
# Run by the user unit {unit} (Restart=on-failure). {followers}
#  1. wait until every session-star link answers (direct cables and relayed routes come up late)
#  2. drop the page cache and compact memory (a big cache makes Rule H admission fail)
#  3. exec the frontend, which attaches rank 0's container
set -u
LINKS="{links}"
deadline=$(( $(date +%s) + 900 ))
for link in $LINKS; do
  from=${{link%%>*}} to=${{link#*>}}
  until ping -c 1 -W 2 -I "$from" "$to" >/dev/null 2>&1; do
    [ "$(date +%s)" -lt "$deadline" ] || {{ echo "tp4-autostart: $from -> $to unreachable after 900 s" >&2; exit 1; }}
    sleep 5
  done
  echo "tp4-autostart: link $from -> $to up"
done
"""
_DROPCACHE = ("docker run --rm --privileged --network none --user 0:0 --entrypoint /bin/sh {image} -c \\\n"
              "  'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory; "
              "grep MemAvailable /proc/meminfo'")


def render_persist(cluster: dict) -> Dict[str, str]:
    """Rank 0's autostart script and systemd user unit. One stage: followers restart through docker. A pipeline:
    the script starts every process in A2's order over ssh (stage 1, each until `listening for`, then stage 0's
    followers): no restart policies, since siblings activating together break Rule H's collectives check."""
    st = cluster["stages"][0]
    paths = st["paths"]
    unit = "mirage-%s.service" % cluster["name"]
    links = " ".join("%s>%s" % (a, b) for a, b in zip(st["leader_addr"][1:], st["follower_addr"][1:])
                     if a != "-" and not a.startswith("127."))
    p = cluster["topology"][1]
    socket = socket_collective(cluster)
    followers = ("Followers restart on their own\n# (docker --restart unless-stopped, set by autoresearch/redeploy.sh)."
                 if p == 1 and not socket else "Every other process is started from here,\n# in the %s order "
                 "(ssh %s@HOST from this host: keys must be set up)." % (
                     "pipeline" if p == 2 else "virtual-rank", cluster["ssh_user"]))
    script = _AUTOSTART_HEAD.format(source=cluster.get("source", "the cluster file"), generation=cluster["name"],
                                    unit=unit, links=links, followers=followers)
    image = _q(cluster["image"])
    if p == 1 and not socket:
        script += _DROPCACHE.format(image=image) + "\n"
    elif socket:  # A3: ranks 3, 2, 1 one at a time per host, each until `Rule H collectives: measured=`
        rank0 = st["hosts"][0]

        def on_(host: str, command: str) -> str:
            return command if host == rank0 else "ssh -n -o BatchMode=yes %s %s" % (
                _q("%s@%s" % (cluster["ssh_user"], host)), _q(command))
        for h in [h for i, h in enumerate(st["hosts"]) if h not in st["hosts"][:i]]:
            script += on_(h, _DROPCACHE.format(image=image).replace(" \\\n  ", " ")) + "\n"
        script += LISTENING_SH.replace("tp4:", "tp4-autostart:")
        for r in (3, 2, 1):
            host = st["hosts"][r]
            prefix = "" if host == rank0 else "ssh -n -o BatchMode=yes %s" % _q("%s@%s" % (cluster["ssh_user"], host))
            script += on_(host, "docker start %s" % container_name(cluster, 0, r)) + "\n"
            script += "wait_measured %s %s\n" % (_q(prefix), container_name(cluster, 0, r))
    else:
        rank0 = st["hosts"][0]
        hosts = []
        for s in cluster["stages"]:
            hosts += [h for h in s["hosts"] if h not in hosts]

        def on(host: str, command: str) -> str:
            if host == rank0:
                return command
            return "ssh -n -o BatchMode=yes %s %s" % (_q("%s@%s" % (cluster["ssh_user"], host)), _q(command))
        for h in hosts:
            script += on(h, _DROPCACHE.format(image=image).replace(" \\\n  ", " ")) + "\n"
        script += LISTENING_SH.replace("tp4:", "tp4-autostart:")
        last = cluster["stages"][1]
        waits = []
        for r in range(RANKS):  # the stage-1 group activates together (its star), then each lane listens
            name = container_name(cluster, 1, r)
            host = last["hosts"][r]
            prefix = "" if host == rank0 else "ssh -n -o BatchMode=yes %s" % _q("%s@%s" % (cluster["ssh_user"], host))
            script += on(host, "docker start %s" % name) + "\n"
            waits.append("wait_listening %s %s\n" % (_q(prefix), name))
        script += "".join(waits)
        for r in (3, 2, 1):
            script += on(st["hosts"][r], "docker start %s" % container_name(cluster, 0, r)) + "\n"
    script += "exec /usr/bin/python3 -B %s\n" % _q(paths["release_dir"] + "/frontend.py")
    unit_text = """# Rendered by mirage_cluster.py from {source}.
[Unit]
Description=Mirage DeepSeek-V4.1 rank 0 + frontend ({generation})
After=default.target

[Service]
Type=simple
ExecStart=/bin/bash {script}
Restart=on-failure
RestartSec=30
TimeoutStopSec=15

[Install]
WantedBy=default.target
""".format(source=cluster.get("source", "the cluster file"), generation=cluster["name"],
           script=paths["persist_dir"] + "/tp4-autostart.sh")
    return {"tp4-autostart.sh": script, unit: unit_text}


def persist_commands(cluster: dict, files_dir: Path) -> List[List[str]]:
    """(argv, stdin file or '') pairs installing the persistence files on rank 0's host."""
    st = cluster["stages"][0]
    dest = "%s@%s" % (cluster["ssh_user"], st["hosts"][0])
    persist = st["paths"]["persist_dir"]
    unit = "mirage-%s.service" % cluster["name"]
    ssh = ["ssh", "-o", "BatchMode=yes", dest]
    return [
        ssh + ["mkdir -p %s ~/.config/systemd/user && cat > %s && chmod 755 %s" % (
            _q(persist), _q(persist + "/tp4-autostart.sh"), _q(persist + "/tp4-autostart.sh"))],
        [str(files_dir / "tp4-autostart.sh")],
        ssh + ["cat > ~/.config/systemd/user/%s" % _q(unit)], [str(files_dir / unit)],
        ssh + ["systemctl --user daemon-reload && systemctl --user enable %s && loginctl enable-linger" % _q(unit)],
        [""],
    ]


# ---- host probes (read-only) --------------------------------------------------------------------------------
CHECK_PY = r"""
import json, os, subprocess, sys
a = json.loads(sys.argv[1])
res = {"problems": [], "notes": []}
def run(*argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return p.returncode, p.stdout.strip()
    except Exception as e:
        return 127, str(e)
rc, out = run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
res["gpu"] = out if rc == 0 else None
if rc != 0: res["problems"].append("nvidia-smi failed (no GPU or driver)")
mem = dict(l.split(":", 1) for l in open("/proc/meminfo"))
res["mem_total"] = int(mem["MemTotal"].split()[0]) * 1024
res["mem_available"] = int(mem["MemAvailable"].split()[0]) * 1024
if res["mem_total"] < a["min_mem_total"]:
    res["problems"].append("MemTotal %d < %d (the profiles' TP4_MEM_TOTAL_BYTES)" % (res["mem_total"], a["min_mem_total"]))
root = a["work_root"]
probe = root
while not os.path.exists(probe): probe = os.path.dirname(probe)
st = os.statvfs(probe)
res["disk_free"] = st.f_bavail * st.f_frsize
if res["disk_free"] < a["min_disk_free"]:
    res["problems"].append("free space under %s %d < %d" % (probe, res["disk_free"], a["min_disk_free"]))
if not os.path.isdir(root): res["notes"].append("work_root %s does not exist yet" % root)
rc, out = run("docker", "version", "--format", "{{.Server.Version}}")
res["docker"] = out if rc == 0 else None
res["ok"] = []
if rc != 0: res["problems"].append("docker unusable by this user: " + out[-200:])
else:
    if run("docker", "image", "inspect", "--format", "{{.Id}}", a["image"])[0] != 0:
        res["problems"].append("image %s missing (distribute-toolchain loads it)" % a["image"])
    else: res["ok"].append("image " + a["image"])
    # Running Mirage rank containers (the test of build-packages' and distribute-toolchain's preflights):
    # informational here; builds and distribution refuse to run beside one.
    rc, out = run("docker", "ps", "--format", '{{.Names}} {{.Label "mirage.tp4"}}')
    ranks = [l.split()[0] for l in out.splitlines() if l.strip() and (l.startswith("mirage-") or len(l.split()) > 1)]
    res["containers"] = ranks
    if ranks: res["notes"].append("running Mirage rank containers: %s (stop them before build-packages, "
                                  "distribute-toolchain or deploy)" % " ".join(ranks))
    else: res["ok"].append("no running Mirage rank container")
devs = ["rdma_cm"] + ["uverbs%d" % i for i in range(4)]
missing = [d for d in devs if not os.path.exists("/dev/infiniband/" + d)]
for dev in missing: res["problems"].append("missing /dev/infiniband/" + dev)
if not missing: res["ok"].append("/dev/infiniband: " + " ".join(devs))
hca_missing = [h for h in a["hcas"] if not os.path.isdir("/sys/class/infiniband/" + h)]
if hca_missing:
    try: present = " ".join(sorted(os.listdir("/sys/class/infiniband"))) or "none"
    except OSError: present = "none"
    res["problems"].append("network.nccl_ib_hca %s not in /sys/class/infiniband (present: %s)" % (" ".join(hca_missing), present))
else: res["ok"].append("nccl_ib_hca " + " ".join(a["hcas"]))
for port in a["ports"]:
    iface = port["iface"]
    try: state = open("/sys/class/net/%s/operstate" % iface).read().strip()
    except OSError: state = "absent"
    rc, out = run("ip", "-o", "-4", "addr", "show", "dev", iface)
    good = True
    if state != "up":
        res["problems"].append("ring port %s is %s" % (iface, state)); good = False
    if (" %s " % port["address"]) not in (out + " "):
        res["problems"].append("ring port %s lacks %s" % (iface, port["address"])); good = False
    rc, _ = run("ping", "-c", "2", "-W", "2", "-I", port["address"].split("/")[0], port["peer_address"])
    if rc != 0:
        res["problems"].append("ring %s -> %s (%s) does not answer" % (iface, port["peer"], port["peer_address"])); good = False
    if good: res["ok"].append("ring %s %s up, %s (%s) answers" % (iface, port["address"], port["peer"], port["peer_address"]))
lib = os.path.join(a["nccl_lib_dir"], "libnccl.so.2.30.7")
if not os.path.isfile(lib): res["problems"].append("patched NCCL missing: %s (distribute-toolchain places it)" % lib)
else: res["ok"].append("patched NCCL " + lib)
# The checkpoint files this host needs: the build machine the whole manifest, rank 0's host the Engram shards and
# tokenizer.json (build-packages ships them). A present file must have the manifest's size; a missing one is a
# note naming what provides it.
want = a.get("checkpoint_files") or {}
if want:
    wrong, absent = [], []
    for rel, size in sorted(want.items()):
        try: got = os.stat(os.path.join(a["checkpoint"], rel)).st_size
        except OSError: absent.append(rel); continue
        if got != size: wrong.append("%s (%d B, manifest %d B)" % (rel, got, size))
    for w in wrong: res["problems"].append("checkpoint file differs from the pinned manifest: " + w)
    if absent:
        res["notes"].append("checkpoint: %d of %d files this host needs (%s) are not under %s yet; %s: %s" % (
            len(absent), len(want), a["checkpoint_role"], a["checkpoint"], a["checkpoint_source"],
            " ".join(absent[:4]) + (" ..." if len(absent) > 4 else "")))
    elif not wrong:
        res["ok"].append("checkpoint: all %d files this host needs (%s), manifest sizes" % (len(want), a["checkpoint_role"]))
print(json.dumps(res))
"""


def _ssh(cluster: dict, host: str, command: str, stdin: Optional[str] = None, timeout: int = 120):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                           "%s@%s" % (cluster["ssh_user"], host), command],
                          input=stdin, capture_output=True, text=True, timeout=timeout)


def checkpoint_needs(cluster: dict, host: str) -> Tuple[Dict[str, int], str, str]:
    """The checkpoint files HOST needs ({path: manifest size}), its role, and what provides missing ones."""
    try:  # a sibling that imports this module: loaded only here
        from . import mirage_packages as mp
    except ImportError:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import mirage_packages as mp  # type: ignore[no-redef]
    man = mp.manifest()
    build = next(m["host"] for m in cluster["machines"] if m["name"] == cluster["build_machine"])
    if host == build:
        return ({rel: e["size"] for rel, e in man.items()}, "build machine: the whole pinned manifest",
                "build-packages --download fetches them")
    if host == cluster["stages"][0]["hosts"][0]:
        return ({rel: man[rel]["size"] for rel in mp.engram_files(man)}, "rank 0: Engram shards + tokenizer.json",
                "build-packages ships them from the build machine")
    return {}, "", ""


def check(cluster: dict, out=sys.stdout) -> int:
    machines = cluster["machines"]
    req = cluster["requirements"]
    paths = cluster["stages"][0]["paths"]
    index = {m["name"]: i for i, m in enumerate(machines)}
    bad = 0
    m, p = cluster["topology"]
    print("topology: %d machine(s) -> %d host(s) per stage x %d stage(s)" % (len(machines), m, p), file=out)
    if socket_collective(cluster):
        print("NOTE virtual ranks: %d per host, socket collective, paged pools (A3/A4)" % (RANKS // m), file=out)
    done = set()
    for i, mach in enumerate(machines):
        if mach["host"] in done:
            continue
        done.add(mach["host"])
        ports = []
        for port in mach["ports"]:
            peer = machines[index[port["peer"]]]
            peer_addr = next(str(q["address"].ip) for q in peer["ports"]
                             if q["peer"] == mach["name"] and q["address"].network == port["address"].network)
            ports.append({"iface": port["iface"], "address": str(port["address"]), "peer": port["peer"],
                          "peer_address": peer_addr})
        files, role, source = checkpoint_needs(cluster, mach["host"])
        args = {"min_mem_total": req.get("min_mem_total_bytes", DEFAULT_MIN_MEM_TOTAL),
                "min_disk_free": req.get("min_disk_free_bytes", 0), "work_root": paths["work_root"],
                "image": cluster["image"], "ports": ports, "nccl_lib_dir": paths["nccl_lib_dir"],
                "hcas": cluster["nccl_ib_hca"], "checkpoint": paths["checkpoint"], "checkpoint_files": files,
                "checkpoint_role": role, "checkpoint_source": source,
                "needs_checkpoint": mach["name"] == cluster["build_machine"]}
        try:
            r = _ssh(cluster, mach["host"], "python3 - %s" % _q(json.dumps(args)), stdin=CHECK_PY)
            res = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            r, res = None, None
        if res is None:
            bad = 1
            print("== %s (%s): UNREACHABLE or probe failed: %s" % (
                mach["name"], mach["host"], (r.stderr.strip()[-300:] if r is not None else "timeout")), file=out)
            continue
        print("== %s (%s): gpu=%s mem_total=%.1fGiB mem_available=%.1fGiB disk_free=%.0fGiB docker=%s" % (
            mach["name"], mach["host"], res.get("gpu"), res["mem_total"] / 2**30, res["mem_available"] / 2**30,
            res["disk_free"] / 2**30, res.get("docker")), file=out)
        for line in res.get("ok", []):
            print("  OK " + line, file=out)
        for note in res["notes"]:
            print("  note: " + note, file=out)
        for problem in res["problems"]:
            print("  PROBLEM " + problem, file=out)
            bad = 1
    print("check %s" % ("FAIL" if bad else "PASS"), file=out)
    return bad


def status(cluster: dict, out=sys.stdout) -> int:
    gen = cluster["name"]
    for st in cluster["stages"]:
        print("== stage %d %s" % (st["index"], st["generation"]), file=out)
        for r, host in enumerate(st["hosts"]):
            name = container_name(cluster, st["index"], r)
            r_ = _ssh(cluster, host, "docker ps -a --filter %s --format '{{.Names}} {{.Status}}'; "
                                     "grep MemAvailable /proc/meminfo" % _q("name=^%s$" % name), timeout=60)
            print("rank %d %s: %s" % (r, host, " | ".join(r_.stdout.split("\n")).strip(" |") or r_.stderr.strip()),
                  file=out)
    r_ = _ssh(cluster, cluster["stages"][0]["hosts"][0], "systemctl --user is-active %s; curl --noproxy '*' -s -m 5 %s"
              % (_q("mirage-%s.service" % gen), _q("http://%s/healthz" % cluster["listen"])), timeout=60)
    print("unit + healthz: " + " ".join(r_.stdout.split()), file=out)
    return 0


# ---- bash conf reader (for harness.py and tests) ---------------------------------------------------------------
def conf_values(conf: os.PathLike, names: Sequence[str]) -> Dict[str, Any]:
    """Source a bash conf and return the named variables (arrays as lists, unset as None)."""
    script = 'source "$1"; shift; for n in "$@"; do declare -p "$n" 2>/dev/null || echo "unset $n"; done'
    r = subprocess.run(["bash", "-c", script, "conf", str(conf), *names], capture_output=True, text=True,
                       check=True)
    out: Dict[str, Any] = {}
    for line in r.stdout.splitlines():
        if line.startswith("unset "):
            out[line[6:]] = None
            continue
        m = re.match(r"^declare -(\S+) ([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if not m:
            continue
        flags, name, value = m.groups()
        if "a" in flags:
            body = value[1:-1] if value.startswith("(") else ""
            items = re.findall(r'\[\d+\]="((?:[^"\\]|\\.)*)"', body)
            out[name] = [re.sub(r'\\(.)', r'\1', x) for x in items]
        else:
            out[name] = shlex.split(value)[0] if value else ""
    return out


# ---- CLI ---------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate").add_argument("cluster")
    sub.add_parser("topology").add_argument("machines", type=int)
    r = sub.add_parser("render"); r.add_argument("cluster"); r.add_argument("--out", required=True)
    sub.add_parser("check").add_argument("cluster")
    sub.add_parser("status").add_argument("cluster")
    sub.add_parser("build-packages", help="checkpoint -> rank stages on their hosts (mirage_packages.py --help)",
                   add_help=False)
    sub.add_parser("distribute-toolchain", help="bootstrap's image, NCCL, frontend -> every machine over the ring "
                                                "(bootstrap/toolchain_dist.py --help)", add_help=False)
    re_ = sub.add_parser("ring-env", help="tp4-ring.env TEMPLATE with a conf's cluster lines (used by tp4.sh)")
    re_.add_argument("template")
    for key in RING_ENV_KEYS:
        re_.add_argument("--" + key.lower().replace("_", "-"), required=True)
    sub.add_parser("seccomp", help="the rank containers' seccomp.json (pinned Moby default + io_uring)")
    dp = sub.add_parser("deploy", help="render, then redeploy.sh install: release dirs, serve, targets, "
                                       "tp4.sh prepare/create/start, wait for /healthz")
    dp.add_argument("cluster"); dp.add_argument("--out", required=True, help="where the conf is rendered (kept)")
    dp.add_argument("--dry-run", action="store_true", help="print every state change instead (DRY_RUN=1)")
    gp = sub.add_parser("gate", help="render, then ops/gate.sh LABEL (private replay suite when GATES_DIR/ref "
                                     "exists on rank 0, else the public suite)")
    gp.add_argument("cluster"); gp.add_argument("label"); gp.add_argument("--out", required=True)
    gp.add_argument("--public", action="store_true", help="the public suite even when private references exist")
    gp.add_argument("--reference", help="public suite reference JSON relative to gates/ (default: by the "
                    "deployment's weights: official, or a patch with a recorded reference)")
    ps = sub.add_parser("persist"); ps.add_argument("cluster"); ps.add_argument("--out", required=True)
    ps.add_argument("--install", action="store_true", help="print the install commands")
    ps.add_argument("--apply", action="store_true", help="with --install: run them (refuses to overwrite)")
    ps.add_argument("--replace", action="store_true", help="with --apply: overwrite differing installed files")
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "build-packages":  # its own options (mirage_packages.py)
        import mirage_packages  # noqa: E402  (a sibling module; it loads the cluster file itself)
        return mirage_packages.main(argv[1:])
    if argv and argv[0] == "distribute-toolchain":  # its own options (bootstrap/toolchain_dist.py)
        sys.path.insert(0, str(Path(__file__).resolve().parent / "bootstrap"))
        import toolchain_dist  # noqa: E402
        return toolchain_dist.main(argv[1:])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "topology":
            m, p = topology(a.machines)
            print(json.dumps({"machines": a.machines, "hosts_per_stage": m, "stages": p,
                              "virtual_ranks_per_host": RANKS // m}))
            return 0
        if a.cmd == "ring-env":
            values = {k: getattr(a, k.lower()) for k in RING_ENV_KEYS}
            sys.stdout.write(render_ring_env(Path(a.template).read_text(), values))
            return 0
        if a.cmd == "seccomp":
            sys.stdout.buffer.write(seccomp_bytes())
            return 0
        cluster = load(a.cluster)
        if a.cmd in ("deploy", "gate"):
            render(cluster, Path(a.out))
            conf = Path(a.out) / "tp4.conf"
            env = dict(os.environ, CONF=str(conf))
            if a.cmd == "deploy":
                env["DRY_RUN"] = "1" if a.dry_run else env.get("DRY_RUN", "0")
                argv_ = ["bash", str(HERE / "autoresearch/redeploy.sh"), "install"]
            else:
                if a.public:
                    env["GATE_SUITE"] = "public"
                reference = public_reference(cluster, a.reference)
                env["PUBLIC_REFERENCE"] = reference
                print("gate: public reference %s" % reference, file=sys.stderr)
                argv_ = ["bash", str(HERE / "ops/gate.sh"), a.label]
            print("+ CONF=%s %s%s" % (conf, "DRY_RUN=1 " if env.get("DRY_RUN") == "1" else "", " ".join(argv_)),
                  file=sys.stderr)
            return subprocess.run(argv_, env=env).returncode
        if a.cmd == "validate":
            print("%s: valid; topology %s" % (a.cluster, cluster["topology"]))
            return 0
        if a.cmd == "render":
            for path in render(cluster, Path(a.out)):
                print(path)
            return 0
        if a.cmd == "check":
            return check(cluster)
        if a.cmd == "status":
            return status(cluster)
        if a.cmd == "persist":
            out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
            files = render_persist(cluster)
            for name, text in files.items():
                (out / name).write_text(text)
                print(out / name)
            if not a.install:
                return 0
            cmds = persist_commands(cluster, out)
            for argv_, stdin in zip(cmds[0::2], cmds[1::2]):
                print(" ".join(_q(x) for x in argv_) + (" < " + _q(stdin[0]) if stdin[0] else ""))
            if not a.apply:
                return 0
            return _persist_apply(cluster, out, files, cmds, a.replace)
    except ClusterError as e:
        print("mirage_cluster: " + str(e).replace("\n", "\nmirage_cluster: "), file=sys.stderr)
        return 2
    return 2


def _persist_apply(cluster: dict, out: Path, files: Dict[str, str], cmds, replace: bool) -> int:
    st = cluster["stages"][0]
    installed = {"tp4-autostart.sh": st["paths"]["persist_dir"] + "/tp4-autostart.sh"}
    unit = [n for n in files if n.endswith(".service")][0]
    installed[unit] = "~/.config/systemd/user/" + unit
    for name, path in installed.items():
        r = _ssh(cluster, st["hosts"][0], "cat %s 2>/dev/null || true" % (
            path if path.startswith("~/") else _q(path)))
        if r.stdout and r.stdout != files[name] and not replace:
            print("persist: %s on %s differs from the rendered file; diff it, then rerun with --replace"
                  % (path, st["hosts"][0]), file=sys.stderr)
            return 1
    for argv_, stdin in zip(cmds[0::2], cmds[1::2]):
        with open(stdin[0], "rb") if stdin[0] else open(os.devnull, "rb") as f:
            if subprocess.run(argv_, stdin=f).returncode:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
