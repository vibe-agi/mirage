#!/usr/bin/env python3
"""`mirage_cluster.py distribute-toolchain CLUSTER`: bootstrap's outputs from the build machine to every machine.

From the operator's machine, with the cluster file only (bootstrap/README.md):

  mirage_cluster.py distribute-toolchain CLUSTER.json --dry-run     the plan: hosts, ring hops, actions
  mirage_cluster.py distribute-toolchain CLUSTER.json --commands    + every host script (nothing runs)
  mirage_cluster.py distribute-toolchain CLUSTER.json               run it (idempotent; rerun = continue)

What it moves: the image (`docker save` to a file on the build machine, `docker load` on arrival, the loaded ID
must equal the manifest's), the patched NCCL (into `paths.nccl_lib_dir`, with its `libnccl.so.2` / `libnccl.so`
links), the frontend and its runtime closure and `toolchain-manifest.json` (into `paths.bootstrap_work`, where
`deploy` reads them). The build machine first places its own copies at those cluster paths, then every other
machine receives over the cluster's ring routes with Q2's mechanism (mirage_packages.route, ringcopy.py: the
operator starts serve/fetch/stop per hop, every file sha256-checked on arrival, relays store and forward, then
clean up). Machines never ssh each other.

Idempotent: each destination first reports what it already holds (the image ID present, files with equal
digests); only the rest is sent, so an up-to-date machine moves no bytes. A file at a destination path that differs
is refused (NCCL: never replaced) or, for bootstrap's own outputs under `bootstrap_work`, kept as `NAME.prev-<sha12>`
before the new one lands. Every step refuses while a Mirage rank container runs on its machine.

The same file is the host tool the plan's scripts run (`prepare`, `have`, `ship-manifest`, `install`; stdlib
only), from the source tree the plan unpacks on every machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
TOOL_REL = "runtime/experiments/deepseek_v41/tp4/bootstrap/toolchain_dist.py"
DEFAULT_PORT = 47821  # build-packages uses 47820
NCCL_LIB = "libnccl.so.2.30.7"
NCCL_LINKS = (("libnccl.so.2", NCCL_LIB), ("libnccl.so", "libnccl.so.2"))


class DistError(Exception):
    """Distribution cannot proceed as asked; the message says why."""


# ---- host tool (stdlib only: runs on every machine) ---------------------------------------------------------
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def rows(man: dict, nccl_dir: str, bw: str) -> List[dict]:
    """Every file distribution places, at its cluster path: {path, bytes, sha256, src (the manifest's path)}."""
    out = [dict(path="%s/%s" % (nccl_dir.rstrip("/"), NCCL_LIB), bytes=man["nccl"]["lib"]["bytes"],
                sha256=man["nccl"]["lib"]["sha256"], src=man["nccl"]["lib"]["path"], mode=0o755),
           dict(path="%s/frontend/mirage-model-server" % bw.rstrip("/"), bytes=man["frontend"]["binary"]["bytes"],
                sha256=man["frontend"]["binary"]["sha256"], src=man["frontend"]["binary"]["path"], mode=0o755)]
    for name in sorted(man["frontend"]["runtime"]):
        r = man["frontend"]["runtime"][name]
        out.append(dict(path="%s/frontend-runtime/%s" % (bw.rstrip("/"), name), bytes=r["bytes"], sha256=r["sha256"],
                        src=r["path"], mode=0o555))  # the loader is executed (tp4.sh prepare's argv[0])
    return out


def image_file(man: dict, dist: str) -> str:
    return "%s/image-%s.tar" % (dist.rstrip("/"), man["image"]["id"][7:19])


class Host:
    """File operations under ROOT (/ on a machine; a directory in tests)."""

    def __init__(self, root: str, docker: str = "docker"):
        self.root, self.docker = root, docker

    def p(self, path: str) -> Path:
        return Path(self.root) / path.lstrip("/")

    def equal(self, path: str, size: int, sha: str) -> bool:
        q = self.p(path)
        return q.is_file() and not q.is_symlink() and q.stat().st_size == size and _sha(q) == sha

    def aside_or_refuse(self, path: str, bw: str, what: str) -> None:
        """A differing file at a destination path: bootstrap's own output is kept aside, anything else refused."""
        q = self.p(path)
        if not os.path.lexists(q):
            return
        if not _under(path, bw) or q.is_symlink() or not q.is_file():
            raise DistError("%s: %s exists and differs from the build's %s; never replaced (point the cluster "
                            "path elsewhere or remove it)" % (path, "it" if q.is_file() else "an entry", what))
        old = q.with_name("%s.prev-%s" % (q.name, _sha(q)[:12]))
        if os.path.lexists(old):
            q.unlink()
        else:
            os.replace(q, old)
        print("kept the previous %s as %s" % (path, old.name), file=sys.stderr)

    def place(self, src: str, row: dict, bw: str) -> bool:
        """Copy src (a local file equal to row) to row's path unless equal there. True when it copied."""
        if src == row["path"] or self.equal(row["path"], row["bytes"], row["sha256"]):
            return False
        self.aside_or_refuse(row["path"], bw, Path(row["path"]).name)
        dst = self.p(row["path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name("." + dst.name + ".part")
        shutil.copyfile(self.p(src), tmp)
        os.chmod(tmp, os.stat(self.p(src)).st_mode & 0o777)
        os.replace(tmp, dst)
        return True

    def links(self, nccl_dir: str) -> None:
        for link, target in NCCL_LINKS:
            q = self.p("%s/%s" % (nccl_dir.rstrip("/"), link))
            if os.path.lexists(q):
                if not q.is_symlink() or os.readlink(q) != target:
                    raise DistError("%s exists and is not a link to %s; never replaced" % (q, target))
            else:
                q.symlink_to(target)

    def image_present(self, image: str) -> bool:
        got = subprocess.run([self.docker, "image", "inspect", "--format", "{{.Id}}", image], capture_output=True,
                             text=True)
        return got.returncode == 0 and got.stdout.strip() == image


def cmd_prepare(a, host: Host) -> dict:
    """Build machine: verify bootstrap's outputs, place them at the cluster paths, save the image to a file."""
    man = json.loads(host.p(a.manifest).read_text())
    copied = []
    for row in rows(man, a.nccl_dir, a.bootstrap_work):
        if not host.equal(row["src"], row["bytes"], row["sha256"]):
            raise DistError("%s differs from %s: rerun bootstrap.py (frontend/nccl, then manifest)" % (row["src"], a.manifest))
        if host.place(row["src"], row, a.bootstrap_work):
            copied.append(row["path"])
    host.links(a.nccl_dir)
    final = "%s/toolchain-manifest.json" % a.bootstrap_work.rstrip("/")
    if a.manifest != final:
        raw = host.p(a.manifest).read_bytes()
        if not host.equal(final, len(raw), hashlib.sha256(raw).hexdigest()):
            host.aside_or_refuse(final, a.bootstrap_work, "manifest")
            host.p(final).parent.mkdir(parents=True, exist_ok=True)
            host.p(final).write_bytes(raw)
            copied.append(final)
    image = man["image"]["id"]
    if not host.image_present(image):
        raise DistError("image %s (the manifest's) is not on this machine" % image)
    tar = image_file(man, a.dist)
    meta = host.p(tar + ".json")
    if not (meta.is_file() and host.p(tar).is_file()
            and json.loads(meta.read_text()).get("bytes") == host.p(tar).stat().st_size):
        host.p(tar).parent.mkdir(parents=True, exist_ok=True)
        part = str(host.p(tar)) + ".part"
        subprocess.run([host.docker, "save", "-o", part, image], check=True)
        os.replace(part, host.p(tar))
        meta.write_text(json.dumps({"path": tar, "bytes": host.p(tar).stat().st_size, "sha256": _sha(host.p(tar)),
                                    "image": image}) + "\n")
    warnings = []
    if a.cluster_image and a.cluster_image != image:
        warnings.append("the cluster file names image %s; this build is %s: set \"image\" to it" % (a.cluster_image, image))
    if a.cluster_nccl_sha and a.cluster_nccl_sha != man["nccl"]["lib"]["sha256"]:
        warnings.append("the cluster file pins nccl.lib_sha256 %s; this build is %s: set it" % (
            a.cluster_nccl_sha, man["nccl"]["lib"]["sha256"]))
    for w in warnings:
        print("WARNING: " + w, file=sys.stderr)
    return {"placed": copied, "image": image, "image_file": tar, "warnings": warnings}


def cmd_have(a, host: Host) -> dict:
    """Destination: which of the build's artifacts it already holds (differing bootstrap outputs moved aside)."""
    man = json.loads(host.p(a.manifest).read_text())
    present = []
    for row in rows(man, a.nccl_dir, a.bootstrap_work):
        if host.equal(row["path"], row["bytes"], row["sha256"]):
            present.append(row["path"])
        else:
            host.aside_or_refuse(row["path"], a.bootstrap_work, Path(row["path"]).name)
    out = {"present": present, "image": host.image_present(man["image"]["id"])}
    host.p(a.out).parent.mkdir(parents=True, exist_ok=True)
    host.p(a.out).write_text(json.dumps(out, sort_keys=True) + "\n")
    return out


def cmd_ship_manifest(a, host: Host) -> dict:
    """Build machine: the ringcopy manifest of what one destination lacks (relative to /)."""
    man = json.loads(host.p(a.manifest).read_text())
    have = json.loads(host.p(a.have).read_text())
    ship: Dict[str, dict] = {}
    for row in rows(man, a.nccl_dir, a.bootstrap_work):
        if row["path"] not in have["present"]:
            ship[row["path"].lstrip("/")] = {"size": row["bytes"], "sha256": row["sha256"]}
    if not have["image"]:
        meta = json.loads(host.p(image_file(man, a.dist) + ".json").read_text())
        ship[meta["path"].lstrip("/")] = {"size": meta["bytes"], "sha256": meta["sha256"]}
    host.p(a.out).parent.mkdir(parents=True, exist_ok=True)
    host.p(a.out).write_text(json.dumps(ship, indent=1, sort_keys=True) + "\n")
    return {"files": len(ship), "bytes": sum(v["size"] for v in ship.values())}


def cmd_install(a, host: Host) -> dict:
    """Destination: every file equal to the manifest, the NCCL links, the image loaded with the same ID."""
    man = json.loads(host.p(a.manifest).read_text())
    bad = [r["path"] for r in rows(man, a.nccl_dir, a.bootstrap_work) if not host.equal(r["path"], r["bytes"], r["sha256"])]
    if bad:
        raise DistError("not equal to the manifest after the copy: " + ", ".join(bad))
    for r in rows(man, a.nccl_dir, a.bootstrap_work):  # ringcopy writes 0644; restore the build's modes
        os.chmod(host.p(r["path"]), r["mode"])
    host.links(a.nccl_dir)
    image, loaded = man["image"]["id"], False
    if not host.image_present(image):
        tar = host.p(image_file(man, a.dist))
        subprocess.run([host.docker, "load", "-i", str(tar)], check=True, stdout=subprocess.DEVNULL)
        if not host.image_present(image):
            raise DistError("docker load of %s did not produce image %s" % (tar, image))
        loaded = True
    subprocess.run([host.docker, "tag", image, man["image"]["tag"]], check=True)
    tar = host.p(image_file(man, a.dist))
    if tar.exists():
        tar.unlink()
    final = "%s/toolchain-manifest.json" % a.bootstrap_work.rstrip("/")
    raw = host.p(a.manifest).read_bytes()
    if not host.equal(final, len(raw), hashlib.sha256(raw).hexdigest()):
        host.aside_or_refuse(final, a.bootstrap_work, "manifest")
        host.p(final).parent.mkdir(parents=True, exist_ok=True)
        host.p(final).write_bytes(raw)
    return {"image": image, "loaded": loaded, "verified_files": len(rows(man, a.nccl_dir, a.bootstrap_work))}


def host_main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="toolchain_dist.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "have", "ship-manifest", "install"):
        s = sub.add_parser(name)
        s.add_argument("--manifest", required=True)
        s.add_argument("--nccl-dir", required=True)
        s.add_argument("--bootstrap-work", required=True)
        s.add_argument("--dist", required=True)
        s.add_argument("--root", default="/")
        s.add_argument("--docker", default="docker")
        if name in ("have", "ship-manifest"):
            s.add_argument("--out", required=True)
        if name == "ship-manifest":
            s.add_argument("--have", required=True)
        if name == "prepare":
            s.add_argument("--cluster-image", default="")
            s.add_argument("--cluster-nccl-sha", default="")
    a = ap.parse_args(argv)
    host = Host(a.root, a.docker)
    try:
        fn = {"prepare": cmd_prepare, "have": cmd_have, "ship-manifest": cmd_ship_manifest, "install": cmd_install}
        print(json.dumps(fn[a.cmd](a, host), sort_keys=True))
        return 0
    except (DistError, OSError, KeyError, subprocess.CalledProcessError) as e:
        print("toolchain_dist %s: %s" % (a.cmd, e), file=sys.stderr)
        return 1


# ---- the plan (operator side; reuses build-packages' routing, runner and ring copy) ------------------------
def _mp():
    if __package__:
        from .. import mirage_packages as mp  # type: ignore
    else:
        sys.path.insert(0, str(HERE.parent))
        import mirage_packages as mp  # type: ignore[no-redef]
    return mp


PRELUDE = r'''set -euo pipefail
DW=%(dist)s; SRC=%(src)s; ACTION=%(action)s
mkdir -p "$DW/logs"
say() { echo "[toolchain $ACTION $(hostname -s)] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
no_ranks() {
  if docker ps --format '{{.Names}} {{.Label "mirage.tp4"}}' | grep -Eq '^mirage-|[[:space:]][^[:space:]]+$'; then
    die "a Mirage rank container runs here: stop the service first (distribution never runs beside a live rank)"
  fi
}
tool() { python3 "$SRC/%(tool)s" "$1" --manifest "$2" --nccl-dir %(nccl)s --bootstrap-work %(bw)s --dist "$DW" "${@:3}"; }
'''


def plan(cluster: dict, *, work: Optional[str] = None, port: int = DEFAULT_PORT, tree: str = "HEAD") -> dict:
    """Every action, in order (pure: no host access)."""
    mp = _mp()
    q = shlex.quote
    b = mp._host_of(cluster, cluster["build_machine"])
    hosts = [b] + [h for h in dict.fromkeys(m["host"] for m in cluster["machines"]) if h != b]
    paths = cluster["stages"][0]["paths"]
    bw, nccl = paths["bootstrap_work"].rstrip("/") or "/", paths["nccl_lib_dir"].rstrip("/")
    work = (work or bw).rstrip("/")
    dist = "%s/toolchain/dist" % bw
    src = "%s/src-%s" % (dist, tree[:12])
    incoming = "%s/incoming-manifest.json" % dist

    def common(action: str) -> str:
        return PRELUDE % {"dist": q(dist), "src": q(src), "action": q(action), "tool": TOOL_REL, "nccl": q(nccl),
                          "bw": q(bw)}

    A = mp._action
    actions: List[dict] = []
    for h in hosts:
        actions.append(A("preflight@" + h, h, 0, "no rank container, docker and python3 present", common("preflight") +
                         "no_ranks\ndocker info >/dev/null || die \"docker unavailable\"\ncommand -v python3 >/dev/null || "
                         "die \"python3 missing\"\nsay \"preflight ok\"\n"))
    for h in hosts:
        actions.append(A("src@" + h, h, 1, "unpack the source tree %s at %s (ringcopy.py, this tool)" % (tree[:12], src),
                         kind="stream", extra={"remote": (
                             "set -e; S=%s; if [ -f \"$S/.tree\" ] && [ \"$(cat \"$S/.tree\")\" = %s ]; then "
                             "cat >/dev/null; echo \"src $S kept\"; exit 0; fi; [ ! -e \"$S\" ] || "
                             "{ echo \"$S exists with another tree\" >&2; exit 1; }; mkdir -p \"$S.part\" && "
                             "tar xzf - -C \"$S.part\" && printf %%s %s > \"$S.part/.tree\" && mv \"$S.part\" \"$S\""
                             " && echo \"src $S unpacked\"" % (q(src), q(tree), q(tree)))}))
    actions.append(A("prepare@" + b, b, 2, "verify %s/toolchain-manifest.json's outputs, place them at the cluster paths "
                     "(%s, %s), docker save the image to %s" % (work, nccl, bw, dist), common("prepare") +
                     "no_ranks\ntool prepare %s --cluster-image %s --cluster-nccl-sha %s\n" % (
                         q(work + "/toolchain-manifest.json"), q(cluster["image"]), q(cluster["nccl_lib_sha256"]))))
    dests = hosts[1:]
    for d in dests:
        actions.append(A("manifest-in-%s" % d, d, 3, "the build's manifest -> %s (via the operator)" % d, kind="relay",
                         extra={"from_host": b, "path": bw + "/toolchain-manifest.json", "to_path": incoming}))
    for d in dests:
        actions.append(A("have@" + d, d, 4, "what %s already holds (image ID, file digests)" % d, common("have") +
                         "no_ranks\ntool have \"$DW/incoming-manifest.json\" --out \"$DW/have.json\"\n"))
        actions.append(A("have-out-%s" % d, b, 5, "%s's inventory -> %s (via the operator)" % (d, b), kind="relay",
                         extra={"from_host": d, "path": dist + "/have.json", "to_path": "%s/have-%s.json" % (dist, d)}))
    for d in dests:
        mf = "%s/ship/%s.json" % (dist, d)
        actions.append(A("ship-manifest-%s@%s" % (d, b), b, 6, "the files %s lacks (empty when up to date)" % d,
                         common("ship-manifest-" + d) + "tool ship-manifest %s --have %s --out %s\n" % (
                             q(bw + "/toolchain-manifest.json"), q("%s/have-%s.json" % (dist, d)), q(mf))))
    pk = mp._pkill_pattern(port)
    for d in dests:
        mf = "%s/ship/%s.json" % (dist, d)
        hops = mp.route(cluster, b, d)
        for i, (src_host, addr, to) in enumerate(hops):
            last = i == len(hops) - 1
            root_from = "/" if src_host == b else "%s/relay/%s" % (dist, d)
            root_to = "/" if last else "%s/relay/%s" % (dist, d)
            actions.append(A("ship-%s-%d-manifest" % (d, i), to, 7, "copy %s's ship manifest to %s (via the operator)"
                             % (d, to), kind="relay", extra={"from_host": b, "path": mf}))
            actions.append(A("serve-%s-%d@%s" % (d, i, src_host), src_host, 7, "ringcopy serve on %s:%d (root %s)"
                             % (addr, port, root_from), common("serve-%s-%d" % (d, i)) + (
                                 "pkill -f %s || true\nnohup timeout 7200 python3 \"$SRC/%s\" serve --root %s --bind %s:%d "
                                 "--allow %s --lifetime 7200 >> \"$DW/logs/ringcopy-serve-%s.log\" 2>&1 < /dev/null &\n"
                                 "sleep 2\nsay \"serving %s on %s:%d\"\n" % (q(pk), mp.RINGCOPY, q(root_from), addr, port,
                                                                             q(mf), d, root_from, addr, port))))
            actions.append(A("fetch-%s-%d@%s" % (d, i, to), to, 7, "fetch %s's files from %s:%d%s" % (
                d, addr, port, "" if last else " (relay)"), common("fetch-%s-%d" % (d, i)) + (
                    "%spython3 \"$SRC/%s\" fetch --manifest %s --dest %s --server %s:%d --streams 4 "
                    "--state \"$DW/ship-%s.%d.verified.json\"\n" % ("no_ranks\n" if last else "", mp.RINGCOPY, q(mf),
                                                                   q(root_to), addr, port, d, i))))
            actions.append(A("stop-%s-%d@%s" % (d, i, src_host), src_host, 7, "stop that server",
                             common("stop-%s-%d" % (d, i)) + "pkill -f %s || true\n" % q(pk)))
        for _s, _a, to in hops[:-1]:
            actions.append(A("relay-clean-%s@%s" % (d, to), to, 7, "remove the relayed copy for %s" % d,
                             common("relay-clean-" + d) + "rm -rf -- \"$DW/relay/%s\"\n" % d))
    for d in dests:
        actions.append(A("install@" + d, d, 8, "verify every file, NCCL links, docker load (same ID), manifest",
                         common("install") + "no_ranks\ntool install \"$DW/incoming-manifest.json\"\n"))
    actions.sort(key=lambda a: a["wave"])  # stable: the ring wave keeps its hop order
    return {"cluster": cluster["name"], "tree": tree, "build_host": b, "hosts": hosts, "work": work,
            "bootstrap_work": bw, "nccl_lib_dir": nccl, "dist": dist, "port": port, "actions": actions,
            "routes": {d: mp.route(cluster, b, d) for d in dests}}


def render(pl: dict, commands: bool = False) -> str:
    out = ["distribute-toolchain %s: build machine %s (bootstrap WORK %s); tree %s" % (
               pl["cluster"], pl["build_host"], pl["work"], pl["tree"][:12]),
           "destinations: image (docker save/load, same ID), %s/%s (+ links), %s/frontend, %s/frontend-runtime, "
           "%s/toolchain-manifest.json" % (pl["nccl_lib_dir"], NCCL_LIB, pl["bootstrap_work"], pl["bootstrap_work"],
                                           pl["bootstrap_work"]),
           "", "ring routes (only what a machine lacks is sent; relays clean up):"]
    for d, hops in pl["routes"].items():
        out.append("  %-12s %s" % (d, " -> ".join([pl["build_host"]] + ["%s (via %s)" % (to, addr) for _s, addr, to in hops])))
    if not pl["routes"]:
        out.append("  (one machine: the build machine only places its own copies)")
    out += ["", "actions (in order; waves run their hosts in parallel, the ring wave strictly in order):"]
    for a in pl["actions"]:
        out.append("  [%d] %-30s %-12s %s" % (a["wave"], a["id"], a["host"], a["title"]))
        if commands and a["kind"] == "script":
            out += ["      | " + line for line in a["script"].rstrip("\n").split("\n")]
        elif commands and a["kind"] == "stream":
            out.append("      | git archive %s | gzip | ssh HOST %s" % (pl["tree"][:12], a["remote"]))
        elif commands and a["kind"] == "relay":
            out.append("      | ssh %s cat %s | ssh %s 'cat > %s'" % (a["from_host"], a["path"], a["host"],
                                                                       a.get("to_path", a["path"])))
    return "\n".join(out) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    mp = _mp()
    mc = mp.mc
    ap = argparse.ArgumentParser(prog="mirage_cluster.py distribute-toolchain", description=__doc__.split("\n", 1)[0])
    ap.add_argument("cluster")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no host access")
    ap.add_argument("--commands", action="store_true", help="with the plan, print every host script")
    ap.add_argument("--work", help="bootstrap's WORK on the build machine (default paths.bootstrap_work)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="ringcopy port on the ring (default %d)" % DEFAULT_PORT)
    ap.add_argument("--tree", default="HEAD", help="git tree-ish to unpack on the machines (default HEAD)")
    ap.add_argument("--only", action="append", help="run only actions whose id starts with this (repeatable)")
    ap.add_argument("--from", dest="start_at", help="start at this action id")
    ap.add_argument("--log-dir", default=".", help="where distribute-toolchain.log goes")
    a = ap.parse_args(argv)
    try:
        cluster = mc.load(a.cluster)
        tree = a.tree
        if not (a.dry_run or a.commands):
            tree = subprocess.run(["git", "-C", str(mp.REPO), "rev-parse", tree + "^{tree}"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        pl = plan(cluster, work=a.work, port=a.port, tree=tree)
        sys.stdout.write(render(pl, commands=a.commands))
        if a.dry_run or a.commands:
            return 0
        log_dir = Path(a.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        return mp.Runner(cluster, pl, log_dir / "distribute-toolchain.log").execute(a.only, a.start_at)
    except (mc.ClusterError, mp.PackagesError, DistError) as e:
        print("distribute-toolchain: " + str(e), file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print("distribute-toolchain: %s failed: %s" % (" ".join(e.cmd), (e.stderr or "")[-300:]), file=sys.stderr)
        return 2


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("prepare", "have", "ship-manifest", "install"):
        sys.exit(host_main(sys.argv[1:]))
    sys.exit(main())
