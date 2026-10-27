#!/usr/bin/env python3
"""`mirage_cluster.py build-packages`: the official checkpoint -> every rank stage of the cluster.

From the operator's machine, with the cluster file only (PACKAGES.md next to this file):

  mirage_cluster.py build-packages CLUSTER.json --dry-run     the plan: hosts, bytes, disk, time
  mirage_cluster.py build-packages CLUSTER.json --commands    + every host script (nothing runs)
  mirage_cluster.py build-packages CLUSTER.json               run it (resumable; rerun = continue)
  mirage_cluster.py build-packages CLUSTER.json --download    + fetch the checkpoint from the hub first

What runs where (one central build, then the ring):

* the source tree (`git archive` of the tree) leaves the operator's machine once, to the build machine; every
  other host fetches it over the ring (src_actions), and each host's src-<tree12>/.tree must equal the tree.

* the build machine (`build.machine`) holds the official checkpoint. It verifies it against the
  committed manifest (packages/official-1017-manifest.json, every file's sha256 or git blob id),
  writes the TP4 Build plan, the five literals, the four colsplit4 Expert packs in ONE pass over
  the checkpoint, and per rank the prepared/resident/assembled stage plus the DSpark drafter
  (tp4-dspark, tp4-dspark-adopt, its reserve terms). For 8 machines it derives the (4, 2)
  layer-range stages from those four full stages (A1's tp4-layer-range: byte copies).
* every other host receives only what its ranks need, over the ring (ringcopy.py, sha256 per
  file on arrival; relayed along the cluster's serve-copy tree, hosts never ssh each other):
  its rank stages, their Expert packs and, on stage 0 rank 0's host, the two Engram shards and
  tokenizer.json at their checkpoint paths.
* every host binds its own stages (tp4-bind in the image with mounts.json applied, every payload
  hashed; the drafter adopted from the shipped Plan and bound with its derived ceiling), then
  the build machine writes the target-stage views tp4_target.py reads, and a digest report
  compares every payload with the 4-Spark reference (packages/reference-payloads.json).

Model phases run only in docker, in the cluster's `image` (`packages.tools_image` for the two
phases that need numpy/torch: tp4-literals and the FP8 drafter head), `--network none`. A host
refuses to build while a Mirage rank container runs on it. Nothing is ever hard-linked or
overwritten: a stage directory not produced by this build is an error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence

if __package__:
    from . import mirage_cluster as mc
else:  # run as a script next to mirage_cluster.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mirage_cluster as mc  # type: ignore[no-redef]

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PKG = HERE / "packages"
MANIFEST = PKG / "official-1017-manifest.json"
MANIFEST_SHA256 = "a834158bf50d0832c7e551a5ec40760e64ce6792aff804e2719809a75934247e"
REFERENCE = PKG / "reference-payloads.json"
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
REL = "runtime/experiments/deepseek_v41"
BP = REL + "/full_target_build/build_package.py"
TOOLS = REL + "/tp4/packages/host_tools.py"
RINGCOPY = REL + "/tp4/packages/ringcopy.py"
MANIFEST_REL = REL + "/tp4/packages/official-1017-manifest.json"
REFERENCE_REL = REL + "/tp4/packages/reference-payloads.json"
RANKS = mc.RANKS
LAYERS, BOUNDARY = 40, 20

# Sizes (bytes) of what a stage holds, from the 4-Spark build (reference-payloads.json, live stages).
EXPERT_PACK = 77_573_652_480                 # 15,360 colsplit4 blocks x 5,050,368 B
LAYER_EXPERT_PACK = 20 * 384 * 5_050_368     # a 20-layer stage: 38,786,826,240 B
EXPERT_INDEX = 71_199_148
RESIDENT_PACK = 4_967_370_752                # layer-range stages hold a subset (bounded by this)
STAGE_DOCS = 4_000_000                       # plan, profile, resident index, control, mounts, ...
DSPARK_PACKAGE = 2_698_489_804               # model/dspark of the H8 drafter (the adoption links it)
LITERALS = 268_953_408
PROGRESS_EVERY = 512                         # log every Nth per-block progress line

DEFAULT_RATES = {  # bytes/s or seconds; basis in PACKAGES.md "Time estimates" (override with --rate K=V)
    "hash": 2.0e9,              # assumed: sha256 of local NVMe files (verify, bind, ship digests)
    "ring": 4.18e9,             # measured: ringcopy, 443.7 GB in 106 s between ring neighbours
    "copy": 1.5e9,              # assumed: local byte copies (layer-range stages, literals)
    "download": 1.0e8,          # assumed: hub download (your uplink)
    "experts_s": 330.0,         # measured: derive-colsplit4, four ranks in one pass, 318 s
    "resident_s": 40.0,         # measured: tp4-prepare + tp4-resident, ~35 s per rank
    "literals_s": 100.0,        # measured: tp4-literals incl. the CUDA RoPE table
    "dspark_s": 180.0,          # assumed: tp4-dspark (~10 GB of mtp/head shards) + adopt + terms
    "plan_s": 60.0,             # assumed: header scan + Build plan
}


class PackagesError(Exception):
    """A cluster whose packages cannot be built as asked; the message says why."""


def _q(value: Any) -> str:
    return shlex.quote(str(value))


def manifest() -> dict:
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise PackagesError("%s differs from its pin %s" % (MANIFEST, MANIFEST_SHA256))
    return json.loads(raw)


def reference() -> dict:
    return json.loads(REFERENCE.read_bytes())


BOOTSTRAP_PINS = HERE / "bootstrap" / "pins.json"


def tools_pins() -> dict:
    """The packages tools image and wheels (bootstrap/pins.json `packages_tools`, fetched by bootstrap.py fetch)."""
    return json.loads(BOOTSTRAP_PINS.read_bytes())["packages_tools"]


# ---- step keys: each step's own inputs ---------------------------------------------------------------------------
# A step's key (its PW/state/<step>.done) hashes only what that step reads and runs (PACKAGES.md "Resume and
# safety"): its definition (the step line + its function body: paths, flags, options as they reach the command),
# the images it runs in, the manifest pin, the runners (dk/dkt), the keys of the steps whose outputs it reads, and
# the code it executes: the files its definition names ($BP, `tools`, `-m MODULE`, runtime/... paths), their
# Python import closure (every import statement, lazy ones included, + package __init__s) in the shipped tree,
# and the data files those modules read by path (DATA_READS). A docs or test edit changes no step key.
SRC_ROOTS = ("src/", "")      # PYTHONPATH=/src/src:/src in dk/dkt
IMPORT_ROOTS = ("mirage", "runtime")
# Non-Python files a module of a step's closure reads by its own path (Path(__file__) / REPO). Every closure
# module that mentions __file__ must be listed (tests/test_deepseek_v41_tp4_packages.py checks it); [] = it only
# sets sys.path or hashes itself. A directory entry covers its files except *.md.
DATA_READS: Dict[str, List[str]] = {
    BP: ["tests/fixtures/deepseek_v41_engram_hash"],
    REL + "/full_target_build/plan_build.py": [],
    REL + "/layer0_ffn/build_package.py": [],
    REL + "/tp4/paged_stage.py": [],
    REL + "/nvfp4/acquire.py": [REL + "/nvfp4/source_authority"],
    REL + "/nvfp4/build.py": ["runtime/backends/deepseek_v41_ffn"],
    REL + "/nvfp4/deploy.py": [REL + "/nvfp4/seccomp"],
    REL + "/nvfp4/literals.py": [REL + "/nvfp4/literal_wheels.json", REL + "/nvfp4/probe.cu",
                                 "tests/fixtures/deepseek_v41_engram_hash", "tests/fixtures/deepseek_v41_rope"],
    "runtime/backends/deepseek_v41_ffn/aot/generate.py": [],
    "src/mirage/adapters/deepseek_v41_composition_profile.py": ["src/mirage/adapters/profiles"],
    "src/mirage/adapters/deepseek_v41_nvfp4.py": ["src/mirage/adapters/profiles"],
}


def blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class SourceFiles:
    """The files of one source tree: the shipped git tree (a run), or the working tree (dry run, tests)."""

    def __init__(self, label: str, oids: Optional[Dict[str, str]], read, root: Optional[Path] = None,
                 overrides: Optional[Dict[str, Optional[bytes]]] = None):
        self.label, self._oids, self._read, self.root = label, oids, read, root
        self.overrides = dict(overrides or {})
        self._cache: Dict[str, Optional[bytes]] = {}

    @classmethod
    def git(cls, tree: str) -> "SourceFiles":
        raw = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "-z", "--full-tree", tree], capture_output=True,
                             check=True).stdout
        oids = {}
        for row in raw.split(b"\0"):
            if row:
                meta, path = row.split(b"\t", 1)
                _mode, kind, oid = meta.split()
                if kind == b"blob":
                    oids[path.decode()] = oid.decode()
        return cls("tree %s" % tree[:12], oids, lambda p: _tree_file(tree, p))

    @classmethod
    def worktree(cls, root: Path = REPO, overrides: Optional[Dict[str, Optional[bytes]]] = None) -> "SourceFiles":
        """``overrides``: path -> bytes (an edited file) or None (a removed one), for tests."""
        def read(path: str) -> Optional[bytes]:
            f = root / path
            return f.read_bytes() if f.is_file() else None
        return cls("working tree %s" % root, None, read, root, overrides)

    def read(self, path: str) -> Optional[bytes]:
        if path in self.overrides:
            return self.overrides[path]
        if self._oids is not None and path not in self._oids:
            return None
        if path not in self._cache:
            self._cache[path] = self._read(path)
        return self._cache[path]

    def exists(self, path: str) -> bool:
        if path in self.overrides:
            return self.overrides[path] is not None
        if self._oids is not None:
            return path in self._oids
        if path not in self._cache:
            self._cache[path] = self._read(path)
        return self._cache[path] is not None

    def oid(self, path: str) -> Optional[str]:
        if self._oids is not None and path not in self.overrides:
            return self._oids.get(path)
        data = self.read(path)
        return None if data is None else blob_oid(data)

    def files(self, prefix: str) -> List[str]:
        """``prefix`` itself if it is a file, else every file under the directory ``prefix``."""
        if self.exists(prefix):
            return [prefix]
        if self._oids is not None:
            got = {p for p in self._oids if p.startswith(prefix + "/")}
        else:
            got = set()
            base = self.root / prefix
            for dirpath, dirnames, names in os.walk(base):
                dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                for n in names:
                    if not n.endswith(".pyc"):
                        got.add(str(Path(dirpath, n).relative_to(self.root)))
        got |= {p for p, v in self.overrides.items() if p.startswith(prefix + "/") and v is not None}
        got -= {p for p, v in self.overrides.items() if v is None}
        return sorted(got)


def _module_file(src: SourceFiles, module: str) -> Optional[str]:
    if module.split(".")[0] not in IMPORT_ROOTS:
        return None
    rel = module.replace(".", "/")
    for root in SRC_ROOTS:
        for cand in (root + rel + ".py", root + rel + "/__init__.py"):
            if src.exists(cand):
                return cand
    return None


def _package_parts(path: str) -> List[str]:
    rel = path[len("src/"):] if path.startswith("src/") else path
    return rel.split("/")[:-1]


_IMPORTS: Dict[tuple, List[str]] = {}  # (path, blob id) -> its imports


def _imports(path: str, data: bytes) -> List[str]:
    k = (path, blob_oid(data))
    if k not in _IMPORTS:
        _IMPORTS[k] = _parse_imports(path, data)
    return _IMPORTS[k]


def _parse_imports(path: str, data: bytes) -> List[str]:
    import ast
    try:
        tree = ast.parse(data, filename=path)
    except SyntaxError as e:
        raise PackagesError("step code %s does not parse: %s" % (path, e))
    out: List[str] = []
    for node in ast.walk(tree):  # every import statement, the lazy ones in functions included
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                pkg = _package_parts(path)
                pkg = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                base = ".".join(pkg + ([base] if base else []))
            out += [base] + ["%s.%s" % (base, a.name) for a in node.names if a.name != "*"]
    return [m for m in out if m]


def code_files(src: SourceFiles, entries: Sequence[str]) -> Dict[str, str]:
    """path -> git blob id of everything ``entries`` execute: the import closure + DATA_READS (fails closed)."""
    seen: Dict[str, str] = {}
    todo = list(entries)
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        data = src.read(path)
        if data is None:
            raise PackagesError("step code %s is not in the %s" % (path, src.label))
        seen[path] = src.oid(path) or blob_oid(data)
        if not path.endswith(".py"):
            continue
        parts = _package_parts(path)
        prefix = "src/" if path.startswith("src/") else ""
        for i in range(1, len(parts) + 1):
            init = prefix + "/".join(parts[:i]) + "/__init__.py"
            if src.exists(init):
                todo.append(init)
        for module in _imports(path, data):
            f = _module_file(src, module)
            if f:
                todo.append(f)
        for d in DATA_READS.get(path, ()):
            rows = [p for p in src.files(d) if not p.endswith(".md")]
            if not rows:
                raise PackagesError("%s reads %s, which is not in the %s" % (path, d, src.label))
            for p in rows:
                if p not in seen:
                    seen[p] = src.oid(p) or ""
    return dict(sorted(seen.items()))


_ENTRY_PATH = re.compile(r"(?:\$SRC/|/src/|\$1/)((?:runtime|src/mirage)/[\w./-]+\.(?:py|json))")
_ENTRY_MODULE = re.compile(r"(?:-m |from )((?:runtime|mirage)\.[\w.]+)")
_ENTRY_TOOLS = re.compile(r"(?:^|[\s;(])tools\s")


def step_entries(src: SourceFiles, definition: str) -> List[str]:
    """The source files a step definition runs: $BP, `tools` (host_tools.py), `-m MODULE`, runtime/... paths."""
    out = set(_ENTRY_PATH.findall(definition))
    if "$BP" in definition:
        out.add(BP)
    if _ENTRY_TOOLS.search(definition):
        out.add(TOOLS)
    if "$MAN" in definition:
        out.add(MANIFEST_REL)
    if "$REF" in definition:
        out.add(REFERENCE_REL)
    for module in _ENTRY_MODULE.findall(definition):
        f = _module_file(src, module)
        if f is None:
            raise PackagesError("step module %s is not in the %s" % (module, src.label))
        out.add(f)
    return sorted(out)


# ---- what to build, where ------------------------------------------------------------------------------------
def options(cluster: dict, overrides: Optional[dict] = None) -> dict:
    pk = dict(cluster.get("packages") or {}, **(overrides or {}))
    tools = tools_pins()
    downloads = "%s/toolchain/downloads/packages-tools" % cluster["paths_in"]["work_root"].rstrip("/")
    # The drafter serves only one TP4 group (speculation is refused on pipeline stages and on paged ranks):
    # built by default for 4 machines only; `packages.dspark: true` still forces it.
    one_group = tuple(cluster.get("topology") or (RANKS, 1)) == (RANKS, 1)
    opts = {"dspark": pk.get("dspark", one_group), "head": pk.get("dspark_head_numerics", "fp8"),
            "tools_image": pk.get("tools_image", tools["image"]["ref"]), "literals_dir": pk.get("literals_dir"),
            "overlay": bool(pk.get("overlay", False)), "port": pk.get("port", 47820),
            "memory": pk.get("container_memory", "48g"),
            # tp4-literals' tokenizer: bootstrap.py fetch puts the pinned wheels here (WORK = work_root)
            "wheels": [{"path": "%s/%s" % (downloads, w["file"]), "sha256": w["sha256"], "name": w["name"],
                        "version": w["version"]} for w in tools["wheels"]]}
    if opts["overlay"]:
        opts["patch"] = cluster["overlay"]["patch"]
        opts["patch_sha256"] = cluster["overlay"].get("sha256")
    return opts


def _host_of(cluster: dict, name: str) -> str:
    return next(m["host"] for m in cluster["machines"] if m["name"] == name)


def layout(cluster: dict, opts: dict) -> dict:
    """Every rank stage (unit), the four full parents built on the build machine, their paths."""
    m, p = cluster["topology"]
    build = _host_of(cluster, cluster["build_machine"])
    paths0 = cluster["stages"][0]["paths"]
    work = "%s/%s" % (paths0["package_work"], cluster["name"])
    units = []
    for st in cluster["stages"]:
        s = st["index"]
        dirs = st["paths"]["stages"]
        if len({str(PurePosixPath(d).parent) for d in dirs}) != 1:
            raise PackagesError("paths.stage_dir: put {rank} in the last path component (the four rank stages "
                                "of a stage share one parent, which also holds their Expert packs)")
        for r in range(RANKS):
            machine = cluster["machines"][st["ranks"][r]]
            begin, end = (0, LAYERS) if p == 1 else ((0, BOUNDARY) if s == 0 else (BOUNDARY, LAYERS))
            units.append({
                "id": "s%dr%d" % (s, r), "stage": s, "rank": r, "machine": machine["name"], "host": machine["host"],
                "generation": st["generation"], "dir": dirs[r], "layers": [begin, end],
                "kind": "full" if p == 1 else "layer-range", "engram": s == 0 and r == 0,
                # Paged (virtual-rank) stages refuse DSpark (A3/A4): no drafter for m < 4.
                "dspark": bool(opts["dspark"]) and s == p - 1 and m == RANKS,
                "view": "%s/%srank%d" % (paths0["target_stages"], "" if p == 1 else "s%d/" % s, r),
            })
    parents = []
    for r in range(RANKS):
        if p == 1:
            final = units[r]["dir"]
            experts = str(PurePosixPath(final).parent / "experts")
        else:
            final, experts = "%s/parents/rank%d" % (work, r), "%s/parents/experts" % work
        parents.append({"rank": r, "dir": final, "base": ("%s/base/rank%d" % (work, r)) if opts["overlay"] else final,
                        "experts_root": experts, "expert_pack": "%s/rank%d/experts.pack" % (experts, r)})
    # Two stage processes on one host (8 machines on 4 Sparks): one resident bank each + co-tenant charge.
    shared = {}
    for u in units:
        shared.setdefault(u["host"], []).append(u["id"])
    for u in units:
        u["co_tenants"] = [x for x in shared[u["host"]] if x != u["id"]]
    return {"build_host": build, "work": work, "checkpoint": paths0["checkpoint"], "units": units,
            "stage_template": cluster["stages"][-1]["paths"]["stage_dir"],
            "parents": parents, "topology": [m, p], "hosts": _hosts_in_order(cluster, units, build)}


def _hosts_in_order(cluster: dict, units: List[dict], build: str) -> List[str]:
    out = [build]
    for u in units:
        if u["host"] not in out:
            out.append(u["host"])
    return out


def route(cluster: dict, build: str, dest: str) -> List[tuple]:
    """Ring hops (from host, its address toward the next, next host) carrying files build -> dest."""
    parent = {}
    for src, addr, dst in cluster["serve_copy"]:
        parent.setdefault(dst, (src, addr))
    hops, here = [], dest
    while here != build:
        if here not in parent:
            raise PackagesError("no serve-copy path from %s to %s (network.serve_copy / ring cables)" % (build, dest))
        src, addr = parent[here]
        hops.append((src, addr, here))
        here = src
    return list(reversed(hops))


# ---- the source tree: one upload from this machine, then the ring ------------------------------------------------
# The operator's link can be slow (minutes per host for the ~15 MB archive) while the hosts share a fast ring: the
# archive goes once to the build machine (`src@BUILD`, sha256-checked on arrival), then every other host fetches the
# same bytes from its serve-copy parent with ringcopy.py (`src-serve-H@PARENT`, `src@H`, `src-stop-H@PARENT`; hosts
# in route order, so a parent holds the archive before its children ask). `git archive` of a tree stamps the time,
# so the archive's bytes (and sha256) differ per run: the Runner substitutes them for these placeholders, and the
# archive file is named by its sha12 (an older one, its manifest and ledger are removed). Identity is the tree:
# src-<tree12>/.tree holds the full tree hash, and a host whose tree matches is skipped (unless it serves children:
# then it only fetches this run's archive, never re-unpacks).
ARCHIVE_SHA256, ARCHIVE_SHA12, ARCHIVE_BYTES = "@ARCHIVE_SHA256@", "@ARCHIVE_SHA12@", "@ARCHIVE_BYTES@"
ARCHIVE_FIELDS = (ARCHIVE_SHA256, ARCHIVE_SHA12, ARCHIVE_BYTES)
SRC_LIFETIME = 1800


def _src_head(src: str, tree: str) -> str:
    q = _q
    return ("set -e; S=%s; R=$(dirname \"$S\"); want=%s; bytes=%s; T=\"$S-%s.tar.gz\"; "
            "M=\"$S-%s.json\"; L=\"$S-%s.verified.json\"; mkdir -p \"$R\"; "
            "tree_ok() { [ -f \"$S/.tree\" ] && [ \"$(cat \"$S/.tree\")\" = %s ]; }; "
            "tar_ok() { [ -f \"$T\" ] && [ \"$(sha256sum \"$T\" | cut -d' ' -f1)\" = \"$want\" ]; }; "
            "if [ -e \"$S\" ] && ! tree_ok; then cat >/dev/null; echo \"$S exists with another tree\" >&2; exit 1; fi; "
            "for f in \"$S\"-*.tar.gz \"$S\"-*.json; do case \"$f\" in \"$S-%s\".*|*'*'*) ;; *) rm -f \"$f\";; "
            "esac; done; "
            "printf '{\"%%s\": {\"size\": %%d, \"oid\": \"\", \"sha256\": \"%%s\"}}\\n' \"$(basename \"$T\")\" \"$bytes\" "
            "\"$want\" > \"$M\"; " % (q(src), ARCHIVE_SHA256, ARCHIVE_BYTES, ARCHIVE_SHA12, ARCHIVE_SHA12, ARCHIVE_SHA12,
                                         q(tree), ARCHIVE_SHA12))


def _src_tail(tree: str) -> str:
    return ("if tree_ok; then echo \"src $S kept (tree %s)\"; else rm -rf \"$S.part\"; mkdir -p \"$S.part\"; "
            "tar xzf \"$T\" -C \"$S.part\"; printf %%s %s > \"$S.part/.tree\"; mv \"$S.part\" \"$S\"; "
            "echo \"src $S unpacked (tree %s, archive sha256 $want)\"; fi" % (tree, _q(tree), tree))


def src_actions(cluster: dict, build: str, hosts: Sequence[str], src: str, tree: str, port: int,
                wave: int = 1) -> List[dict]:
    """The source tree at ``src`` on every host: one upload to ``build``, then ring hops (pure: no host access)."""
    order = [h for h in hosts if h != build]
    routes = {h: route(cluster, build, h) for h in order}
    for h in list(order):  # a relay-only host on a route receives the archive too (it serves the next hop)
        for _s, _a, mid in routes[h][:-1]:
            if mid not in routes:
                routes[mid] = route(cluster, build, mid)
                order.append(mid)
    order.sort(key=lambda h: len(routes[h]))  # stable: parents before children
    parents = {routes[h][-1][0] for h in order}
    acts = [_action("src@" + build, build, wave, "the source tree %s at %s: the one upload from this machine "
                    "(sha256-checked on arrival)%s" % (tree[:12], src, "; the ring carries it on" if order else ""),
                    kind="stream", extra={"serial": True, "payload": "archive", "remote": _src_head(src, tree) + (
                        "if tar_ok; then cat >/dev/null; else cat > \"$T.part\"; got=$(sha256sum \"$T.part\" | cut -d' ' -f1); "
                        "[ \"$got\" = \"$want\" ] || { rm -f \"$T.part\"; echo \"archive differs in transit ($got)\" >&2; "
                        "exit 1; }; mv \"$T.part\" \"$T\"; fi; ") + _src_tail(tree)})]
    pk = _q(_pkill_pattern(port))
    for h in order:
        parent, addr, _to = routes[h][-1]
        serves = h in parents
        acts.append(_action("src-serve-%s@%s" % (h, parent), parent, wave, "ringcopy serve of the source archive on "
                            "%s:%d" % (addr, port), (
                                "set -euo pipefail\nS=%s; R=$(dirname \"$S\"); M=\"$S-%s.json\"\n"
                                "[ -f \"$M\" ] || { echo \"$M missing: run src@%s first\" >&2; exit 1; }\n"
                                "mkdir -p \"$R/logs\"\npkill -f %s || true\n"
                                "nohup timeout %d python3 \"$S/%s\" serve --root \"$R\" --bind %s:%d --allow \"$M\" "
                                "--lifetime %d >> \"$R/logs/ringcopy-src.log\" 2>&1 < /dev/null &\nsleep 2\n"
                                "echo \"serving $M on %s:%d\"\n" % (_q(src), ARCHIVE_SHA12, parent, pk, SRC_LIFETIME,
                                                                     RINGCOPY, addr, port, SRC_LIFETIME, addr, port)),
                            extra={"serial": True}))
        keep = "tree_ok && tar_ok" if serves else "tree_ok"
        acts.append(_action("src@" + h, h, wave, "the source tree %s from %s over the ring (%s:%d; sha256 checked)%s"
                            % (tree[:12], parent, addr, port, "; kept to serve the next hop" if serves else ""),
                            kind="stream", extra={"serial": True, "payload": RINGCOPY, "remote": _src_head(src, tree) + (
                                "if %s; then cat >/dev/null; echo \"src $S kept (tree %s)\"; exit 0; fi; "
                                "[ ! -e \"$T\" ] || tar_ok || rm -f \"$T\" \"$L\"; "
                                "python3 - fetch --manifest \"$M\" --dest \"$R\" --server %s:%d --streams 1 --state \"$L\" "
                                "--wait 300; tar_ok || { echo \"$T differs from the archive\" >&2; exit 1; }; "
                                % (keep, tree, addr, port)) + _src_tail(tree)}))
        acts.append(_action("src-stop-%s@%s" % (h, parent), parent, wave, "stop that server",
                            "pkill -f %s || true\n" % pk, extra={"serial": True}))
    return acts


def host_files(lay: dict, opts: dict, man: dict) -> Dict[str, List[tuple]]:
    """Per host, (path, bytes, what) of every file it ends up holding (the dry-run's disk column)."""
    out: Dict[str, List[tuple]] = {h: [] for h in lay["hosts"]}
    b = lay["build_host"]
    m, p = lay["topology"]
    out[b].append((lay["work"], LITERALS + 120_000_000, "work: literals, Build plan, shard receipt, src"))
    for parent in lay["parents"]:
        out[b].append((parent["expert_pack"], EXPERT_PACK, "rank %d Expert pack (full)" % parent["rank"]))
        out[b].append((parent["dir"], RESIDENT_PACK + EXPERT_INDEX + STAGE_DOCS + (DSPARK_PACKAGE if opts["dspark"] else 0),
                       "rank %d full stage%s" % (parent["rank"], " + drafter" if opts["dspark"] else "")))
        if opts["overlay"]:
            out[b].append((parent["base"], RESIDENT_PACK + EXPERT_INDEX + STAGE_DOCS, "rank %d pre-overlay base"
                           % parent["rank"]))
    for u in lay["units"]:
        if p == 1:
            if u["host"] != b:
                out[u["host"]].append((u["dir"], RESIDENT_PACK + EXPERT_INDEX + STAGE_DOCS
                                       + (DSPARK_PACKAGE if u["dspark"] else 0), "rank %d stage" % u["rank"]))
                out[u["host"]].append((lay["parents"][u["rank"]]["expert_pack"], EXPERT_PACK,
                                       "rank %d Expert pack" % u["rank"]))
        else:
            size = LAYER_EXPERT_PACK + RESIDENT_PACK + EXPERT_INDEX + STAGE_DOCS + (DSPARK_PACKAGE if u["dspark"] else 0)
            out[b].append((u["dir"], size, "stage %d rank %d (layers %d-%d) derived" % (u["stage"], u["rank"], *u["layers"])))
            if u["host"] != b:
                out[u["host"]].append((u["dir"], size, "stage %d rank %d (layers %d-%d)" % (u["stage"], u["rank"], *u["layers"])))
        if u["engram"] and u["host"] != b:
            for rel in engram_files(man):
                out[u["host"]].append(("%s/%s" % (lay["checkpoint"], rel), man[rel]["size"], "checkpoint " + rel))
    return out


def engram_files(man: dict) -> List[str]:
    ref = reference()
    return [row["path"] for row in ref["engram_shards"]] + ["tokenizer.json"]


def ship_sets(lay: dict, opts: dict, man: dict) -> Dict[str, dict]:
    """Per destination host: the units it receives, the bytes, and whether it gets the Engram subset."""
    b, (_, p) = lay["build_host"], lay["topology"]
    out: Dict[str, dict] = {}
    for u in lay["units"]:
        if u["host"] == b:
            continue
        entry = out.setdefault(u["host"], {"units": [], "bytes": 0, "engram": False})
        entry["units"].append(u["id"])
        if p == 1:
            entry["bytes"] += EXPERT_PACK + RESIDENT_PACK + EXPERT_INDEX + STAGE_DOCS + (DSPARK_PACKAGE if u["dspark"] else 0)
        else:
            entry["bytes"] += LAYER_EXPERT_PACK + RESIDENT_PACK + EXPERT_INDEX + STAGE_DOCS + (DSPARK_PACKAGE if u["dspark"] else 0)
        if u["engram"]:
            entry["engram"] = True
            entry["bytes"] += sum(man[rel]["size"] for rel in engram_files(man))
    return out


# ---- host scripts ------------------------------------------------------------------------------------------------
LEDGER = r'''set -euo pipefail
PW=%(work)s; SRC=%(src)s; IMAGE=%(image)s; TOOLS_IMAGE=%(tools_image)s; KEY=%(key)s; MEM=%(memory)s
ACTION=%(action)s
mkdir -p "$PW/state" "$PW/logs"
say() { echo "[packages $ACTION $(hostname -s)] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
no_ranks() {
  if docker ps --format '{{.Names}} {{.Label "mirage.tp4"}}' | grep -Eq '^mirage-|[[:space:]][^[:space:]]+$'; then
    die "a Mirage rank container runs here: stop the service first (builds and binds never run beside a live rank)"
  fi
}
# One step = one directory or file it creates. KEY (set on the line before each step) is that step's own
# key: its inputs only (PACKAGES.md "Resume and safety"). Done -> kept; done with another key -> refuse;
# started but not done -> its partial output (created by this build: the started marker proves it) is
# removed and the step redone; an output that exists without a marker was not made by this build -> refuse.
step() {
  local name=$1 out=$2; shift 2
  local done_f="$PW/state/$name.done" started="$PW/state/$name.started"
  [ -n "$KEY" ] || die "$name: no step key"
  if [ -f "$done_f" ]; then
    [ "$(cat "$done_f")" = "$KEY" ] || die "$name was built with other inputs ($done_f); keep or remove its output $out and the marker (or rerun with --rebuild $name)"
    say "$name: done (kept)"; return 0
  fi
  local outs=() o; IFS='|' read -r -a outs <<<"$out"
  if [ -f "$started" ]; then
    say "$name: resuming after an interruption"
    [ "$(cat "$started")" = "$out" ] || die "$started names another output"
    if [ "${RESUMABLE:-0}" != 1 ]; then
      for o in "${outs[@]}"; do
        if [ -e "$o" ]; then say "$name: removing its partial output $o"; rm -rf -- "$o"; fi
      done
    fi
  else
    for o in "${outs[@]}"; do
      [ ! -e "$o" ] || die "$name: $o exists but was not made by this build; choose another path (cluster file) or remove it"
    done
  fi
  printf '%%s' "$out" > "$started"
  say "$name: start"; local t0; t0=$(date +%%s)
  "$@"
  printf '%%s' "$KEY" > "$done_f.part" && mv "$done_f.part" "$done_f" && rm -f "$started"
  say "$name: done in $(( $(date +%%s) - t0 )) s"
}
# --rebuild: forget NAME OUT drops a step's marker and the output it created (only with a marker: it proves that).
forget() {
  local name=$1 out=$2 o outs=()
  local done_f="$PW/state/$name.done" started="$PW/state/$name.started"
  if [ ! -f "$done_f" ] && [ ! -f "$started" ]; then say "$name: not built here (nothing to forget)"; return 0; fi
  IFS='|' read -r -a outs <<<"$out"
  for o in "${outs[@]}"; do
    if [ -n "$o" ] && [ -e "$o" ]; then say "$name: removing its output $o"; rm -rf -- "$o"; fi
  done
  rm -f "$done_f" "$started"; say "$name: forgotten (this run rebuilds it)"
}
'''

# The runners every step command goes through (docker flags, mounts, BP): hashed into every step key.
RUNNERS = r'''DOCKER_MOUNTS=(-v "$SRC:/src:ro")
for d in %(rw_dirs)s; do mkdir -p "$d"; DOCKER_MOUNTS+=(-v "$d:$d"); done
for d in %(ro_dirs)s; do DOCKER_MOUNTS+=(-v "$d:$d:ro"); done
dk() {  # dk IMAGE [docker args --] python args...
  local image=$1; shift; local extra=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do extra+=("$1"); shift; done; [ "${1:-}" = -- ] && shift
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e LANG=C -e PYTHONPATH=/src/src:/src \
    --memory="$MEM" "${DOCKER_MOUNTS[@]}" "${extra[@]}" -w /src --entrypoint python3 "$image" "$@"
}
# dkt OUT [docker args --] python args...: the tools image (numpy/torch phases) with the narrowest view:
# the source tree, the checkpoint, the unpacked wheels and the shard receipt read-only, OUT writable.
CKPT=%(checkpoint)s; PYDEPS="$PW/pydeps"
dkt() {
  local out=$1; shift; local extra=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do extra+=("$1"); shift; done; [ "${1:-}" = -- ] && shift
  local m=(-v "$SRC:/src:ro" -v "$CKPT:$CKPT:ro" -v "$out:$out")
  [ ! -d "$PYDEPS" ] || m+=(-v "$PYDEPS:/pydeps:ro")
  [ ! -f "$PW/shards.json" ] || m+=(-v "$PW/shards.json:$PW/shards.json:ro")
  docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e LANG=C \
    -e PYTHONPATH=/pydeps:/src/src:/src -e PYTHONDONTWRITEBYTECODE=1 --memory="$MEM" "${m[@]}" "${extra[@]}" \
    -w /src --entrypoint python3 "$TOOLS_IMAGE" "$@"
}
dropcache() {
  docker run --rm --privileged --network none --user 0:0 --entrypoint /bin/sh "$IMAGE" -c \
    'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory' || say "drop caches failed (continuing)"
}
tools() { python3 "$SRC/%(tools)s" "$@"; }
MAN=/src/%(manifest_rel)s; REF="$SRC/%(reference_rel)s"; BP=%(bp)s
'''
PRELUDE = LEDGER + RUNNERS
RUNNERS_SHA256 = hashlib.sha256(RUNNERS.encode()).hexdigest()


def _common(cluster: dict, lay: dict, opts: dict, key: str, src: str, action: str, host: str) -> str:
    rw = {lay["work"]}
    ro = set()
    if host == lay["build_host"]:
        rw |= {p["dir"].rsplit("/", 1)[0] for p in lay["parents"]} | {p["experts_root"] for p in lay["parents"]}
        rw |= {u["dir"].rsplit("/", 1)[0] for u in lay["units"]}
        rw |= {u["view"].rsplit("/", 1)[0] for u in lay["units"]}
        if opts["overlay"]:
            rw |= {p["base"].rsplit("/", 1)[0] for p in lay["parents"]}
            ro.add(opts["patch"].rsplit("/", 1)[0])
        ro.add(lay["checkpoint"])
    else:
        mine = [u for u in lay["units"] if u["host"] == host]
        rw |= {u["dir"].rsplit("/", 1)[0] for u in mine}
    rw_min = sorted(d for d in rw if not any(d != o and d.startswith(o + "/") for o in rw))
    ro_min = sorted(ro)
    return PRELUDE % {
        "work": _q(lay["work"]), "src": _q(src), "image": _q(cluster["image"]),
        "tools_image": _q(opts["tools_image"] or cluster["image"]), "key": _q(key), "memory": _q(opts["memory"]),
        "checkpoint": _q(lay["checkpoint"]),
        "action": _q(action), "rw_dirs": " ".join(_q(d) for d in rw_min) or "''",
        "ro_dirs": " ".join(_q(d) for d in ro_min) or "", "tools": TOOLS, "manifest_rel": MANIFEST_REL,
        "reference_rel": REFERENCE_REL, "bp": BP,
    }


PAGED_STAGE = "runtime/experiments/deepseek_v41/tp4/paged_stage.py"


def paged_resident_states(cluster: dict) -> int:
    """Resident banks of a virtual-rank (paged) deployment: serve.resident_states, default 1 at M = 1, 2 at M = 2."""
    return mc.resident_states(cluster)


def _action(aid: str, host: str, wave: int, title: str, script: str = "", *, kind: str = "script",
            seconds: float = 0.0, extra: Optional[dict] = None) -> dict:
    a = {"id": aid, "host": host, "wave": wave, "title": title, "kind": kind, "script": script, "seconds": seconds}
    a.update(extra or {})
    return a


def plan(cluster: dict, opts: dict, *, tree: str = "HEAD", download: bool = False,
         rates: Optional[dict] = None, source: Optional[SourceFiles] = None,
         rebuild: Sequence[str] = ()) -> dict:
    """The whole build as ordered actions (pure: no host access). ``tree`` names the source tree, ``source`` its
    files (the step keys' code digests; default: the working tree), ``rebuild`` steps (name prefixes) to redo."""
    rates = dict(DEFAULT_RATES, **(rates or {}))
    man = manifest()
    lay = layout(cluster, opts)
    m, p = lay["topology"]
    b, work, ckpt = lay["build_host"], lay["work"], lay["checkpoint"]
    src = "%s/src-%s" % (work, tree[:12])
    source = source or SourceFiles.worktree()
    notes: List[str] = []
    actions: List[dict] = []
    ckpt_bytes = sum(e["size"] for e in man.values())
    shipped = ship_sets(lay, opts, man)
    steps: Dict[str, dict] = {}
    closures: Dict[str, Dict[str, str]] = {}  # entry file -> its code files (shared by the steps that run it)

    def common(aid: str, host: str) -> str:
        return _common(cluster, lay, opts, "", src, aid, host)

    def step(name: str, host: str, out: str, cmd: str, *, func: str = "", upstream: Sequence[str] = (),
             resumable: bool = False, code: Sequence[str] = (), forget: Optional[str] = None,
             marker: bool = False) -> str:
        """Register one ledger step and return its bash (``func`` = the function the command calls)."""
        assert name not in steps, name
        line = "" if marker else "%sstep %s %s %s\n" % ("RESUMABLE=1 " if resumable else "", name, out, cmd)
        definition = func + line
        entries = tuple(sorted(set(step_entries(source, definition)) | set(code)))
        code_map: Dict[str, str] = {}
        for e in entries:
            if e not in closures:
                closures[e] = code_files(source, [e])
            code_map.update(closures[e])
        images = {}
        if "\"$IMAGE\"" in definition:
            images["image"] = cluster["image"]
        if re.search(r"(?:^|[\s(])dkt\s", definition):
            images["tools_image"] = opts["tools_image"] or cluster["image"]
        missing = [u for u in upstream if u not in steps]
        assert not missing, (name, missing)
        inputs = {"schema": "mirage.v41.tp4-packages-step.v1", "step": name, "definition": definition,
                  "manifest": MANIFEST_SHA256, "runners": RUNNERS_SHA256, "images": images,
                  "code": hashlib.sha256(json.dumps(code_map, sort_keys=True).encode()).hexdigest(),
                  "upstream": {u: steps[u]["key"] for u in upstream}}
        if opts["overlay"] and opts["patch"] in definition:
            inputs["overlay_sha256"] = opts.get("patch_sha256")
        key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:32]
        steps[name] = {"name": name, "host": host, "key": key, "upstream": list(upstream), "entries": list(entries),
                       "code_files": sorted(code_map), "forget": out if forget is None else forget,
                       "marker": marker}
        return func + "KEY=%s\n" % key + line

    # 0. preflight (read-only) and 1. the source tree, on every host involved.
    disk = {h: sum(f[1] for f in fs) for h, fs in host_files(lay, opts, man).items()}
    relay = {h: 0 for h in lay["hosts"]}
    for dest, entry in shipped.items():
        for _src, _addr, to in route(cluster, b, dest)[:-1]:
            relay[to] = relay.get(to, 0) + entry["bytes"]
    for h in lay["hosts"]:
        need = disk[h] + relay.get(h, 0) + (0 if h != b or not download else ckpt_bytes)
        lines = ["no_ranks", "docker image inspect \"$IMAGE\" >/dev/null || die \"image $IMAGE missing\"",
                 "probe=%s; while [ ! -e \"$probe\" ]; do probe=$(dirname \"$probe\"); done" % _q(work),
                 "free=$(df -B1 --output=avail \"$probe\" | tail -1)",
                 "[ \"$free\" -ge %d ] || die \"needs %d free bytes under $probe, has $free\"" % (need, need)]
        if h == b:
            lines.append("docker image inspect \"$TOOLS_IMAGE\" >/dev/null || die \"tools image $TOOLS_IMAGE missing\"")
            if not download:
                lines.append("[ -f %s/config.json ] || die \"the official checkpoint is not at %s (or run with "
                             "--download)\"" % (_q(ckpt), ckpt))
            if opts["literals_dir"]:
                lines.append("[ -f %s/literals.json ] || die \"packages.literals_dir %s has no literals.json\""
                             % (_q(opts["literals_dir"]), opts["literals_dir"]))
            if opts["overlay"]:
                lines.append("[ -f %s ] || die \"overlay patch %s missing\"" % (_q(opts["patch"]), opts["patch"]))
            gen_literals = not opts["literals_dir"]
            if gen_literals:
                for w in opts["wheels"]:
                    lines.append("[ \"$(sha256sum %s 2>/dev/null | cut -d' ' -f1)\" = %s ] || die \"%s %s missing or "
                                 "differs at %s: run bootstrap.py fetch --work WORK_ROOT on this machine\""
                                 % (_q(w["path"]), w["sha256"], w["name"], w["version"], w["path"]))
            imports = (["numpy"] if opts["dspark"] and opts["head"] == "fp8" else []) + \
                (["numpy", "sympy", "torch"] if gen_literals else [])
            if imports:
                mods = sorted(set(imports))
                check = "import %s" % ", ".join(mods) + ("; assert torch.cuda.is_available(), 'no CUDA'"
                                                          if gen_literals else "")
                lines.append("docker run --rm --pull=never --network none %s--user \"$(id -u):$(id -g)\" --entrypoint "
                             "python3 \"$TOOLS_IMAGE\" -c %s >/dev/null 2>&1 || die \"the tools image $TOOLS_IMAGE "
                             "lacks %s%s (packages.tools_image)\"" % (
                                 "--gpus all " if gen_literals else "", _q(check), "/".join(mods),
                                 " or the GPU" if gen_literals else ""))
        for u in lay["units"]:
            if u["host"] == h:
                lines.append("[ ! -e %s ] || [ -f \"$PW/state/stage-%s.done\" ] || [ -f \"$PW/state/stage-%s.started\" ] "
                             "|| [ -f \"$PW/state/layer-%s.started\" ] || [ -f \"$PW/state/layer-%s.done\" ] || "
                             "[ -f \"$PW/state/ship-%s.done\" ] || ls \"$PW\"/state/ship-%s-*.started >/dev/null 2>&1 || die \"%s exists and was not built by this build: "
                             "choose another paths.stage_dir or name\"" % (_q(u["dir"]), "r%d" % u["rank"],
                                                                        "r%d" % u["rank"], u["id"], u["id"], h, h,
                                                                        u["dir"]))
        lines.append("say \"preflight ok: $free bytes free under $probe (needs %d)\"" % need)
        actions.append(_action("preflight@" + h, h, 0, "read-only checks: no rank container, image, %s free%s"
                               % (_gb(need), ", checkpoint" if h == b else ""),
                               common("preflight", h) + "\n".join(lines) + "\n"))
    actions += src_actions(cluster, b, lay["hosts"], src, tree, opts["port"])

    # 2. checkpoint on the build machine
    cb = common("checkpoint", b) + "no_ranks\n"  # every container step re-checks: a unit may restart a rank
    s = cb
    if download:
        s += step("checkpoint-download", b, "''", "python3 \"$SRC/%s\" download --checkpoint %s --manifest "
                  "\"$SRC/%s\" --repo %s --revision %s" % (TOOLS, _q(ckpt), MANIFEST_REL, MODEL_ID, REVISION),
                  resumable=True)
    s += step("checkpoint-small", b, "\"$PW/checkpoint-small.json\"", "sh -c 'python3 \"$1/%s\" verify-checkpoint "
              "--checkpoint \"$2\" --manifest \"$1/%s\" > \"$3.part\" || { cat \"$3.part\" >&2; exit 1; }; "
              "mv \"$3.part\" \"$3\"' _ \"$SRC\" %s \"$PW/checkpoint-small.json\"" % (TOOLS, MANIFEST_REL, _q(ckpt)))
    s += ("if [ -f \"$PW/shards.json\" ]; then dk \"$IMAGE\" -- -c 'import json,sys; from pathlib import Path; "
          "from mirage.adapters.deepseek_v41_tp4_experts import check_shard_receipt as c; r=json.load(open(sys.argv[2])); "
          "c(Path(sys.argv[1]), r, sorted(r[\"files\"]))' %s \"$PW/shards.json\" || die \"the checkpoint changed since "
          "$PW/shards.json was written (inode, size or time): remove that receipt and its marker to re-verify\"; fi\n"
          % _q(ckpt))
    s += step("checkpoint-shards", b, "\"$PW/shards.json\"", "dk \"$IMAGE\" -- -m runtime.experiments.deepseek_v41.nvfp4."
              "colsplit verify-official-shards --source %s --manifest \"$MAN\" --all-shards --output \"$PW/shards.json\" "
              "--workers 4" % _q(ckpt)) + "dropcache\n"
    t = (ckpt_bytes / rates["download"] if download else 0) + ckpt_bytes / rates["hash"]
    actions.append(_action("checkpoint@" + b, b, 2, "%sverify the official checkpoint (%s: manifest sizes, git ids, "
                           "sha256 of every shard -> shard receipt)" % ("download + " if download else "", _gb(ckpt_bytes)),
                           s, seconds=t))

    # 3. Build plan + literals
    s = common("plan", b) + "no_ranks\n"
    s += step("build-plan", b, "\"$PW/tp4-build-plan.json\"", "dk \"$IMAGE\" -- -m runtime.experiments.deepseek_v41."
              "full_target_build.plan_build --tp-world 4 --source %s --manifest \"$MAN\" --output "
              "\"$PW/tp4-build-plan.json\"" % _q(ckpt))
    if opts["literals_dir"]:
        s += step("literals", b, "\"$PW/literals\"", "sh -c 'mkdir \"$2.part\" && cp -p \"$1\"/literals.json \"$1\"/*.i32 "
                  "\"$1\"/*.i64 \"$1\"/*.f32 \"$2.part\"/ && mv \"$2.part\" \"$2\"' _ %s \"$PW/literals\""
                  % _q(opts["literals_dir"]))
        lit_t = LITERALS / rates["copy"]
    else:
        # The pinned wheels (tokenizers) unpacked once, mounted read-only on the tools image's PYTHONPATH.
        s += step("pydeps", b, "\"$PYDEPS\"", "tools unpack-wheels --out \"$PYDEPS\" %s" % " ".join(
            "--wheel %s=%s" % (_q(w["path"]), w["sha256"]) for w in opts["wheels"]))
        s += step("literals", b, "\"$PW/literals\"", "make_literals", upstream=["pydeps"], func=(
            "make_literals() {\n  rm -rf \"$PW/literals.build\"; mkdir \"$PW/literals.build\"\n"
            "  dkt \"$PW/literals.build\" --gpus all -- $BP --phase tp4-literals --source \"$CKPT\" "
            "--literals \"$PW/literals.build/literals\"\n"
            "  mv \"$PW/literals.build/literals\" \"$PW/literals\" && rmdir \"$PW/literals.build\"\n}\n"))
        lit_t = rates["literals_s"]
    # The literals are checked against their pins here as well (load_tp4_literals re-checks in tp4-resident).
    s += ("python3 - \"$PW/literals\" \"$REF\" <<'PY' || die \"literals differ from their pins\"\n"
          "import hashlib, json, sys\nfrom pathlib import Path\nd, ref = Path(sys.argv[1]), json.load(open(sys.argv[2]))\n"
          "for view, pin in ref['literals'].items():\n    b = (d / pin['file']).read_bytes()\n"
          "    assert len(b) == pin['bytes'] and hashlib.sha256(b).hexdigest() == pin['sha256'], view\n"
          "print('literals: five files equal their pins', file=sys.stderr)\nPY\n")
    actions.append(_action("plan@" + b, b, 3, "TP4 Build plan + the five literals", s,
                           seconds=rates["plan_s"] + lit_t))

    # 4. Expert packs, four ranks in one pass
    roots = sorted({x["experts_root"] for x in lay["parents"]})
    assert len(roots) == 1
    s = common("experts", b) + "no_ranks\n"
    s += step("experts", b, _q("|".join("%s/rank%d" % (roots[0], r) for r in range(RANKS))),
              "dk \"$IMAGE\" -- -m runtime.experiments.deepseek_v41.nvfp4.colsplit derive-colsplit4 "
              "--source %s --manifest \"$MAN\" --shard-receipt \"$PW/shards.json\" --rank 0 --rank 1 --rank 2 --rank 3 "
              "--output-root %s --workers 8" % (_q(ckpt), _q(roots[0])), resumable=True, upstream=["checkpoint-shards"])
    for r in range(RANKS):
        s += ("tools check-reference --reference \"$REF\" --rank %d --experts %s/rank%d/index.json >&2\n" % (r, _q(roots[0]), r))
    s += "dropcache\n"
    actions.append(_action("experts@" + b, b, 4, "four colsplit4 Expert packs in one pass (4 x %s), checked against the "
                           "reference" % _gb(EXPERT_PACK), s, seconds=rates["experts_s"]))

    # 5. Rank stages (full) on the build machine
    for parent in lay["parents"]:
        r = parent["rank"]
        base, final = parent["base"], parent["dir"]
        body = ["set -e"] + (["mkdir -p %s" % _q(os.path.dirname(base))] if base != final else []) + [
                "dk \"$IMAGE\" -- $BP --phase tp4-prepare --build-plan \"$PW/tp4-build-plan.json\" --rank %d --source %s "
                "--output %s" % (r, _q(ckpt), _q(base)),
                "dk \"$IMAGE\" -- $BP --phase tp4-resident --build-plan \"$PW/tp4-build-plan.json\" --rank %d --source %s "
                "--output %s --literals \"$PW/literals\" --shard-receipt \"$PW/shards.json\"" % (r, _q(ckpt), _q(base)),
                "tools check-reference --reference \"$REF\" --rank %d --resident %s/model/resident/index.json >&2"
                % (r, _q(base)),
                "dk \"$IMAGE\" -- $BP --phase tp4-assemble --build-plan \"$PW/tp4-build-plan.json\" --rank %d --source %s "
                "--output %s --expert-index %s/rank%d/index.json --expert-pack %s%s"
                % (r, _q(ckpt), _q(base), _q(parent["experts_root"]), r, _q(parent["expert_pack"]),
                   (" --shard-receipt \"$PW/shards.json\" --engram-host-dir %s" % _q(ckpt)) if r == 0 else "")]
        if opts["overlay"]:
            body.append("dk \"$IMAGE\" -- -m mirage.adapters.deepseek_v41_tp4_overlay --stage %s --output %s --patch %s "
                        "--rank %d" % (_q(base), _q(final), _q(opts["patch"]), r))
        if opts["dspark"]:
            body += [
                # FP8 head (H8): numpy, so the tools image, writing only this stage; BF16: the build image.
                "%s -- $BP --phase tp4-dspark --rank %d --source %s --output %s --shard-receipt "
                "\"$PW/shards.json\" --manifest \"$MAN\" --workers 4 --dspark-head-numerics %s" % (
                    ("dkt %s" % _q(final)) if opts["head"] == "fp8" else "dk \"$IMAGE\"", r, _q(ckpt), _q(final),
                    opts["head"]),
                ("tools check-reference --reference \"$REF\" --rank %d --dspark %s/model/dspark >&2" % (r, _q(final)))
                if opts["head"] == "fp8" else "true",
                "dk \"$IMAGE\" -- $BP --phase tp4-dspark-adopt --rank %d --output %s --source %s --manifest \"$MAN\" "
                "--dspark-head-numerics %s" % (r, _q(final), _q(ckpt), opts["head"]),
                "dk \"$IMAGE\" -i -- - %s %d %s 3 %s < \"$SRC/%s/tp4/packages/dspark_terms.py\" > %s/dspark/m9a-terms.json.part"
                % (_q(final), r, _q(ckpt), opts["head"], REL, _q(final)),
                "mv %s/dspark/m9a-terms.json.part %s/dspark/m9a-terms.json" % (_q(final), _q(final)),
                "mkdir -p \"$PW/dspark-plan/s0r%d\" && cp %s/dspark/model/plan.json %s/dspark/m9a-terms.json "
                "\"$PW/dspark-plan/s0r%d/\"" % (r, _q(final), _q(final), r)]
        fn = "build_rank_%d" % r
        outs = _q(final) if not opts["overlay"] else _q(base + "|" + final)
        s = common("stage-r%d" % r, b) + "no_ranks\n" + step(
            "stage-r%d" % r, b, outs, fn, func="%s() {\n  %s\n}\n" % (fn, "\n  ".join(body)),
            upstream=["checkpoint-shards", "build-plan", "literals", "experts"])
        if opts["overlay"]:
            s += ("[ -f %s/overlay.json ] || die \"overlay output missing\"\n" % _q(final))
        s += "dropcache\n"
        t = rates["resident_s"] + (rates["dspark_s"] if opts["dspark"] else 0) + 20
        actions.append(_action("stage-r%d@%s" % (r, b), b, 5, "rank %d full stage%s%s at %s" % (
            r, " + overlay" if opts["overlay"] else "", " + DSpark drafter (%s head)" % opts["head"] if opts["dspark"] else "",
            final), s, seconds=t))

    # 6. Layer-range stages (8 machines): derived on the build machine from the full parents.
    if p == 2:
        for u in lay["units"]:
            parent = lay["parents"][u["rank"]]
            sib = [x for x in lay["units"] if x["id"] in u["co_tenants"]]
            states = "--resident-states 1" if sib else ""
            lines = []
            if sib:
                o = sib[0]
                lines.append("co=$(dk \"$IMAGE\" -- $BP --phase tp4-layer-range --rank %d --parent-stage %s --stages 2 "
                             "--stage %d --layer-begin %d --layer-end %d --output %s --expert-pack %s %s%s --dry-run | "
                             "python3 -c 'import json,sys; print(json.loads(sys.stdin.read().strip().splitlines()[-1])"
                             "[\"footprint_bytes\"])')"
                             % (o["rank"], _q(lay["parents"][o["rank"]]["dir"]), o["stage"], o["layers"][0],
                                o["layers"][1], _q(o["dir"]), _q(lay["parents"][o["rank"]]["expert_pack"]), states,
                                " --dspark" if o["dspark"] else ""))
                lines.append("say \"co-tenant %s on this host: footprint $co B\"" % o["id"])
            fn = "derive_%s" % u["id"]
            reads = ["stage-r%d" % u["rank"]] + ["stage-r%d" % o["rank"] for o in sib if o["rank"] != u["rank"]]
            body = "\n  ".join(lines + [
                "dk \"$IMAGE\" -- $BP --phase tp4-layer-range --rank %d --parent-stage %s --stages 2 --stage %d "
                "--layer-begin %d --layer-end %d --output %s --expert-pack %s %s%s%s"
                % (u["rank"], _q(parent["dir"]), u["stage"], u["layers"][0], u["layers"][1], _q(u["dir"]),
                   _q(parent["expert_pack"]), states, " --co-tenant-bytes \"$co\"" if sib else "",
                   " --dspark" if u["dspark"] else "")])
            s = common("layer-" + u["id"], b) + "no_ranks\n" + step(
                "layer-" + u["id"], b, _q(u["dir"]), fn, func="%s() {\n  %s\n}\n" % (fn, body),
                upstream=reads) + "dropcache\n"
            size = LAYER_EXPERT_PACK + RESIDENT_PACK + (DSPARK_PACKAGE if u["dspark"] else 0)
            actions.append(_action("layer-%s@%s" % (u["id"], b), b, 6, "stage %d rank %d = layers [%d, %d) of rank %d's "
                                   "full stage (byte copies, %s)%s%s" % (
                                       u["stage"], u["rank"], u["layers"][0], u["layers"][1], u["rank"], _gb(size),
                                       " + drafter copy" if u["dspark"] else "",
                                       "; shares %s with %s: 1 resident bank + co-tenant charge" % (
                                           u["host"], ",".join(u["co_tenants"])) if sib else ""),
                                   s, seconds=size / rates["copy"]))
        if opts["dspark"]:
            notes.append("8 machines: the drafter is copied into the last stage (A1 --dspark), but the serve refuses "
                         "speculation under the pipeline until A6; disable with packages.dspark = false")

    # 7. Ship: per destination host, along the serve-copy tree (relays store and forward, then clean up).
    port = opts["port"]
    for dest, entry in shipped.items():
        hops = route(cluster, b, dest)
        units_d = [u for u in lay["units"] if u["id"] in entry["units"]]
        args = []
        for u in units_d:
            if u["kind"] == "full":
                args.append("--adopted-stage %s" % _q(u["dir"]) if u["dspark"] else "--stage %s" % _q(u["dir"]))
                args.append("--file %s" % _q(lay["parents"][u["rank"]]["expert_pack"]))
                if u["dspark"]:
                    args += ["--file \"$PW/dspark-plan/%s/plan.json\"" % u["id"],
                             "--file \"$PW/dspark-plan/%s/m9a-terms.json\"" % u["id"]]
            else:
                args.append("--stage %s" % _q(u["dir"]))
            if u["engram"]:
                args += ["--file %s/%s" % (_q(lay["checkpoint"]), rel) for rel in engram_files(man)]
        mf = "%s/ship/%s.json" % (work, dest)
        made = [("stage-r%d" % u["rank"]) if u["kind"] == "full" else "layer-" + u["id"] for u in units_d]
        made += ["experts"] if any(u["kind"] == "full" for u in units_d) else []
        s = common("ship-manifest-" + dest, b) + step(
            "ship-manifest-" + dest, b, _q(mf), "tools ship-manifest --out %s %s --known-manifest \"$SRC/%s\" "
            "--known-root %s" % (_q(mf), " ".join(args), MANIFEST_REL, _q(lay["checkpoint"])),
            upstream=list(dict.fromkeys(made)))
        # What a fetch leaves on its host (a --rebuild removes it; ringcopy never overwrites a differing file):
        # the relayed copy, or on the destination its stages, their Expert packs and drafter Plans (not the
        # checkpoint's Engram files: pinned by the manifest, accepted when equal).
        delivered = [u["dir"] for u in units_d]
        for u in units_d:
            if u["kind"] == "full":
                delivered.append(lay["parents"][u["rank"]]["expert_pack"])
                if u["dspark"]:
                    delivered.append("%s/dspark-plan/%s" % (work, u["id"]))
        actions.append(_action("ship-manifest-%s@%s" % (dest, b), b, 7, "the file list + digests %s receives (%s)"
                               % (dest, _gb(entry["bytes"])), s, seconds=STAGE_DOCS * len(units_d) / rates["hash"]))
        for i, (src_host, addr, to) in enumerate(hops):
            last = i == len(hops) - 1
            root_from = "/" if src_host == b else "%s/relay/%s" % (work, dest)
            root_to = "/" if last else "%s/relay/%s" % (work, dest)
            actions.append(_action("ship-%s-%d-manifest" % (dest, i), to, 7, "copy %s's manifest to %s (via the operator)"
                                   % (dest, to), kind="relay", extra={"from_host": b, "path": mf}))
            serve = common("serve-%s-%d" % (dest, i), src_host) + (
                "pkill -f %s || true\n"
                "nohup timeout 21600 python3 \"$SRC/%s\" serve --root %s --bind %s:%d --allow %s --lifetime 21600 "
                ">> \"$PW/logs/ringcopy-serve-%s.log\" 2>&1 < /dev/null &\nsleep 2\nsay \"serving %s on %s:%d\"\n"
                % (_q(_pkill_pattern(port)), RINGCOPY, _q(root_from), addr, port, _q(mf), dest, root_from, addr, port))
            ledger = "%s/ship/%s.%s.verified.json" % (work, dest, to)
            fetch = common("fetch-%s-%d" % (dest, i), to) + ("no_ranks\n" if last else "") + step(
                "ship-%s-%d" % (dest, i), to, "''", "python3 \"$SRC/%s\" fetch --manifest %s --dest %s --server %s:%d "
                "--streams 8 --state \"$PW/ship/%s.%s.verified.json\"" % (RINGCOPY, _q(mf), _q(root_to), addr, port,
                                                                          dest, to),
                resumable=True, upstream=["ship-manifest-" + dest] + (["ship-%s-%d" % (dest, i - 1)] if i else []),
                forget=_q("|".join((delivered if last else ["%s/relay/%s" % (work, dest)]) + [ledger])))
            if last:
                fetch += step("ship-" + dest, to, "''", "", upstream=["ship-%s-%d" % (dest, i)], marker=True)
                fetch += "printf %%s \"$KEY\" > \"$PW/state/ship-%s.done\"\ndropcache\n" % dest
            stop = common("stop-%s-%d" % (dest, i), src_host) + "pkill -f %s || true\n" % _q(_pkill_pattern(port))
            actions.append(_action("serve-%s-%d@%s" % (dest, i, src_host), src_host, 7, "ringcopy serve on %s:%d (root %s)"
                                   % (addr, port, root_from), serve))
            actions.append(_action("fetch-%s-%d@%s" % (dest, i, to), to, 7, "fetch %s from %s:%d%s" % (
                _gb(entry["bytes"]), addr, port, " (relay for %s)" % dest if not last else ""), fetch,
                seconds=entry["bytes"] / rates["ring"]))
            actions.append(_action("stop-%s-%d@%s" % (dest, i, src_host), src_host, 7, "stop that server", stop))
        for src_host, _addr, to in hops[:-1]:
            clean = common("relay-clean-%s" % dest, to) + "rm -rf -- \"$PW/relay/%s\"\n" % dest
            actions.append(_action("relay-clean-%s@%s" % (dest, to), to, 7, "remove the relayed copy for %s" % dest, clean))
        if entry["engram"]:
            ver = common("engram-verify", dest) + "".join(
                "test -f %s/%s || die \"%s missing\"\n" % (_q(lay["checkpoint"]), rel, rel) for rel in engram_files(man))
            actions.append(_action("engram-%s@%s" % (dest, dest), dest, 7, "rank 0's Engram shards + tokenizer.json at %s "
                                   "(sha256-checked on arrival)" % lay["checkpoint"], ver))

    # 8. Bind on every host (its own stages), then (m < 4) page them, 9. views + report.
    paged_actions = []
    if True:
        for u in lay["units"]:
            h = u["host"]
            lines = ["no_ranks"]
            if h != b:
                made = ["ship-" + h]
            else:
                made = ["stage-r%d" % u["rank"] if u["kind"] == "full" else "layer-" + u["id"]]
            if u["dspark"] and u["kind"] == "full" and h != b:
                lines.append(step("adopt-" + u["id"], h, "%s/dspark" % _q(u["dir"]), "dk \"$IMAGE\" -- $BP --phase "
                                  "tp4-dspark-adopt --rank %d --output %s --plan \"$PW/dspark-plan/%s/plan.json\""
                                  % (u["rank"], _q(u["dir"]), u["id"]), upstream=made).rstrip("\n"))
                made = made + ["adopt-" + u["id"]]
                lines.append("[ -f %s/dspark/m9a-terms.json ] || cp \"$PW/dspark-plan/%s/m9a-terms.json\" %s/dspark/"
                             % (_q(u["dir"]), u["id"], _q(u["dir"])))
            lines.append("mounts=$(tools mounts --stage %s) || die \"mounts.json of %s\"" % (_q(u["dir"]), u["id"]))
            lines.append("margs=(); while IFS= read -r x; do [ -z \"$x\" ] || margs+=(--mount \"$x\"); done <<<\"$mounts\"")
            # `tools mounts` (host_tools.py) derives the bind's --mount arguments: its code is the bind's too.
            lines.append(step("bind-" + u["id"], h, "%s/binding.json" % _q(u["dir"]), "dk \"$IMAGE\" \"${margs[@]}\" -- "
                              "$BP --phase tp4-bind --rank %d --build-plan %s/control.json --output %s "
                              "--hash-large-payloads" % (u["rank"], _q(u["dir"]), _q(u["dir"])),
                              upstream=made, code=[TOOLS]).rstrip("\n"))
            if u["dspark"]:
                lines.append("ceiling=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"ceiling_bytes\"])' "
                             "%s/dspark/m9a-terms.json)" % _q(u["dir"]))
                lines.append(step("dspark-bind-" + u["id"], h, "%s/dspark/binding.json" % _q(u["dir"]),
                                  "dk \"$IMAGE\" -- $BP --phase tp4-dspark-bind --rank %d --output %s --ceiling "
                                  "\"$ceiling\"" % (u["rank"], _q(u["dir"])),
                                  upstream=["bind-" + u["id"]]).rstrip("\n"))
            lines.append("dropcache")
            size = (EXPERT_PACK if u["kind"] == "full" else LAYER_EXPERT_PACK) + RESIDENT_PACK + \
                (DSPARK_PACKAGE if u["dspark"] else 0) + (sum(man[x]["size"] for x in engram_files(man)[:2]) if u["engram"] else 0)
            actions.append(_action("bind-%s@%s" % (u["id"], h), h, 8, "bind stage %d rank %d (hash %s%s)" % (
                u["stage"], u["rank"], _gb(size), "; adopt the shipped drafter Plan" if u["dspark"] and u["kind"] == "full"
                and h != b else ""), common("bind-" + u["id"], h) + "\n".join(lines) + "\n", seconds=size / rates["hash"]))
        if m < RANKS:
            # A3/A4: after binding, the k = 4/m full stages of a host become paged in place (paged_stage.py
            # apply-host: one pool size per host from Rule H, each rank charged the others' footprint; it rewrites
            # only the three stage documents -- profile, memory budget, activation -- which tp4-bind writes and
            # binding.json does not pin; snapshot of the three under PW/paged-snapshot/<host>). The derived pool
            # sizes are in PW/paged-<host>.json.
            banks = paged_resident_states(cluster)
            notes.append("%d machine(s): every host holds %d virtual ranks; their stages are made paged per host "
                         "after binding (paged_stage.py apply-host --resident-states %d); the pool sizes are in "
                         "%s/paged-<host>.json" % (len(cluster["machines"]), RANKS // m, banks, work))
            for h in lay["hosts"]:
                mine = [u for u in lay["units"] if u["host"] == h]
                if not mine:
                    continue
                snap = "%s/paged-snapshot/%s" % (work, h)
                s = common("paged-" + h, h) + "no_ranks\n" + step(
                    "paged-" + h, h, _q(snap), "dk \"$IMAGE\" -- /src/%s apply-host %s %s --resident-states %d "
                    "> \"$PW/paged-%s.json\"" % (PAGED_STAGE, _q(snap), " ".join(_q(u["dir"]) for u in mine), banks, h),
                    resumable=True, upstream=["bind-" + u["id"] for u in mine]) + \
                    "cat \"$PW/paged-%s.json\" >&2\n" % h
                paged_actions.append(_action("paged-%s@%s" % (h, h), h, 8, "paged pools for %s on this host (apply-host, "
                                             "%d bank(s); restore: paged_stage.py restore STAGE %s/rank<r>)" % (
                                                 ", ".join(u["id"] for u in mine), banks, snap), s))
        actions.extend(paged_actions)  # same wave, after each host's binds (a host's actions run in plan order)
        for u in lay["units"]:
            if u["host"] != b:
                actions.append(_action("view-act-%s" % u["id"], b, 9, "activation.json of %s -> %s's view (via the operator)"
                                       % (u["id"], b), kind="relay",
                                       extra={"from_host": u["host"], "path": u["dir"] + "/activation.json",
                                              "to_path": "%s/views/%s.activation.json" % (work, u["id"])}))
                if m < RANKS:  # the paged profile was derived on that host
                    actions.append(_action("view-prof-%s" % u["id"], b, 9, "tp4-profile.json of %s -> %s's view (via "
                                           "the operator)" % (u["id"], b), kind="relay",
                                           extra={"from_host": u["host"], "path": u["dir"] + "/tp4-profile.json",
                                                  "to_path": "%s/views/%s.tp4-profile.json" % (work, u["id"])}))
        s = common("views", b)
        for u in lay["units"]:
            src_dir = u["dir"] if u["kind"] == "layer-range" or u["host"] == b else lay["parents"][u["rank"]]["dir"]
            act = "" if u["host"] == b else " --activation \"$PW/views/%s.activation.json\"" % u["id"]
            if u["host"] != b and m < RANKS:
                act += " --profile \"$PW/views/%s.tp4-profile.json\"" % u["id"]
            s += "tools view --stage %s --rank %d --out %s%s >&2\n" % (_q(src_dir), u["rank"], _q(u["view"]), act)
        actions.append(_action("views@" + b, b, 9, "target-stage views for tp4_target.py under %s"
                               % cluster["stages"][0]["paths"]["target_stages"], s))
    for h in lay["hosts"]:
        mine = [u for u in lay["units"] if u["host"] == h]
        if mine or h == b:
            args = " ".join("--unit %s=%s" % (u["id"], _q(u["dir"])) for u in mine)
            if h == b:
                args += " --literals \"$PW/literals\""
            s = common("report", h) + "tools report %s\n" % args
            actions.append(_action("report@" + h, h, 10, "digests of %s" % ", ".join(
                [u["id"] for u in mine] + (["the literals"] if h == b else [])), s))

    for a in actions:  # every ledger step of a script is registered (has its own key on the line before it)
        if a["kind"] == "script":
            for name in re.findall(r"(?m)^(?:RESUMABLE=1 )?step (\S+) ", a["script"]):
                assert name in steps and "KEY=%s\n" % steps[name]["key"] in a["script"], (a["id"], name)

    # --rebuild: the named steps and every step that reads their outputs, forgotten first on each host.
    forgotten = rebuild_set(steps, rebuild)
    forget_actions = []
    for h in lay["hosts"]:
        mine = [n for n in steps if n in forgotten and steps[n]["host"] == h]
        if mine:
            s = common("forget", h) + "no_ranks\n" + "".join("forget %s %s\n" % (n, steps[n]["forget"]) for n in mine)
            forget_actions.append(_action("forget@" + h, h, 0, "--rebuild: drop %s (markers + the outputs they made)"
                                          % ", ".join(mine), s, extra={"always": True}))
    actions[:0] = forget_actions
    key = hashlib.sha256(json.dumps({n: st["key"] for n, st in steps.items()}, sort_keys=True).encode()).hexdigest()[:32]
    return {"cluster": cluster["name"], "key": key, "tree": tree, "layout": lay, "options": opts, "actions": actions,
            "notes": notes, "disk": disk, "relay": relay, "ship": shipped, "checkpoint_bytes": ckpt_bytes, "rates": rates,
            "download": download, "steps": steps, "source": source.label, "rebuild": sorted(forgotten, key=list(steps).index)}


def rebuild_set(steps: Dict[str, dict], rebuild: Sequence[str]) -> set:
    """Steps whose name starts with a --rebuild prefix, plus everything downstream of them (fails closed)."""
    out = set()
    for prefix in rebuild:
        hit = [n for n in steps if n.startswith(prefix)]
        if not hit:
            raise PackagesError("--rebuild %s: no such step (steps: %s)" % (prefix, ", ".join(steps)))
        out |= set(hit)
    grew = True
    while grew:
        more = {n for n, st in steps.items() if n not in out and any(u in out for u in st["upstream"])}
        out |= more
        grew = bool(more)
    for n in sorted(out):
        if n.startswith("paged-") and not all(u in out for u in steps[n]["upstream"]):
            raise PackagesError("--rebuild %s: rebuild its binds instead (%s): tp4-bind rewrites the documents "
                                "apply-host pages, and %s holds their only pre-paged snapshot"
                                % (n, ", ".join(steps[n]["upstream"]), n))
    return out


def _pkill_pattern(port: int) -> str:
    # The bracket keeps pkill from matching the shell that runs it.
    text = "ringcopy.py serve .* --bind .*:%d " % port
    return text[:-2] + "[" + text[-2] + "] "


def _gb(n: float) -> str:
    return "%.1f GB" % (n / 1e9)


def _dur(seconds: float) -> str:
    seconds = int(round(seconds))
    return "%dh%02dm" % (seconds // 3600, seconds % 3600 // 60) if seconds >= 3600 else "%dm%02ds" % (seconds // 60, seconds % 60)


def render_plan(pl: dict, commands: bool = False) -> str:
    lay, opts = pl["layout"], pl["options"]
    m, p = lay["topology"]
    out = ["build-packages %s: %d machine(s) -> (m=%d hosts per stage, P=%d stage(s)); build machine %s; key %s; tree %s"
           % (pl["cluster"], len({u["machine"] for u in lay["units"]}), m, p, lay["build_host"], pl["key"], pl["tree"][:12]),
           "options: drafter %s (%s head), overlay %s, literals %s, tools image %s" % (
               "on" if opts["dspark"] else "off", opts["head"], "on" if opts["overlay"] else "off (official model)",
               opts["literals_dir"] or "generated (tp4-literals, GPU)", opts["tools_image"] or "(the cluster image)"),
           "checkpoint %s on %s: %s (manifest %s, %s @ %s)%s" % (
               lay["checkpoint"], lay["build_host"], _gb(pl["checkpoint_bytes"]), MANIFEST_SHA256[:12], MODEL_ID,
               REVISION[:12], "; downloaded first" if pl["download"] else ""),
           "step keys: %d steps, each from its own inputs (code digests from the %s)" % (
               len(pl["steps"]), pl["source"])]
    if pl["rebuild"]:
        out.append("rebuild (markers + their outputs removed first): " + ", ".join(pl["rebuild"]))
    out += ["", "rank stages:"]
    for u in lay["units"]:
        out.append("  %-5s %-12s %-28s layers %2d-%-2d %s%s%s" % (
            u["id"], u["host"], u["dir"], u["layers"][0], u["layers"][1], u["kind"], " +engram" if u["engram"] else "",
            " +drafter" if u["dspark"] else ""))
    out += ["", "per host (disk = files this build leaves there; net in = ring bytes received, relays included):"]
    relay_in: Dict[str, int] = {}
    for dest, entry in pl["ship"].items():
        for _src, _addr, to in route_from_actions(pl, dest):
            relay_in[to] = relay_in.get(to, 0) + entry["bytes"]
    hosts_time: Dict[str, float] = {}
    for a in pl["actions"]:
        hosts_time[a["host"]] = hosts_time.get(a["host"], 0) + a["seconds"]
    for h in lay["hosts"]:
        roles = []
        if h == lay["build_host"]:
            roles.append("build (checkpoint %s)" % _gb(pl["checkpoint_bytes"]))
        units = [u["id"] for u in lay["units"] if u["host"] == h]
        roles.append("stages " + ",".join(units) if units else "relay only")
        extra = pl["checkpoint_bytes"] if h == lay["build_host"] and pl["download"] else 0
        transient = relay_in.get(h, 0) - pl["ship"].get(h, {}).get("bytes", 0)
        out.append("  %-12s disk %9s%s  net in %9s  busy ~%s  %s" % (
            h, _gb(pl["disk"][h] + extra), (" (+%s transient relay)" % _gb(transient)) if transient > 0 else "",
            _gb(relay_in.get(h, 0)), _dur(hosts_time.get(h, 0)), "; ".join(roles)))
    total = sum(a["seconds"] for a in pl["actions"])
    out += ["", "actions (in order; waves run their hosts in parallel; estimates from PACKAGES.md rates):"]
    wave_t: Dict[int, Dict[str, float]] = {}
    for a in pl["actions"]:
        wave_t.setdefault(a["wave"], {}).setdefault(a["host"], 0.0)
        wave_t[a["wave"]][a["host"]] += a["seconds"]
        out.append("  [%d] %-34s %-12s %8s  %s" % (a["wave"], a["id"], a["host"], _dur(a["seconds"]) if a["seconds"] else "",
                                                  a["title"]))
        if commands and a["kind"] == "script":
            out += ["      | " + line for line in a["script"].rstrip("\n").split("\n")]
        elif commands and a["kind"] == "stream":
            out.append("      | " + render_stream(pl["tree"], a))
        elif commands and a["kind"] == "relay":
            out.append("      | ssh %s cat %s | ssh %s 'cat > %s'" % (a["from_host"], a["path"], a["host"],
                                                                       a.get("to_path", a["path"])))
    if commands:
        out.append("(%s: the operator's archive of this run, substituted when it runs)" % ", ".join(ARCHIVE_FIELDS))
    wall = sum(max(h.values()) for h in wave_t.values())
    out += ["", "estimate: ~%s wall clock (sum of the slowest host per wave; %s of host work in total)" % (
        _dur(wall), _dur(total))]
    for note in pl["notes"]:
        out.append("NOTE " + note)
    out.append("NOTE control.json / tp4-profile.json record each rank's fixed TP4 slot label (deepseek_v41_tp_profile."
               "TP4_HOSTS, compared with serve/tp4_expert_format.hpp tp4::hosts, never with a hostname) as \"host\": "
               "the same on every cluster")
    return "\n".join(out) + "\n"


def render_stream(tree: str, a: dict) -> str:
    """What a stream action sends: the archive (`src@BUILD`, the one upload) or ringcopy.py from the tree."""
    what = "git archive %s | gzip" % tree[:12] if a.get("payload", "archive") == "archive" else \
        "git cat-file blob %s:%s" % (tree[:12], a["payload"])
    return "%s | ssh %s %s" % (what, a["host"], a["remote"])


def route_from_actions(pl: dict, dest: str) -> List[tuple]:
    hops = []
    for a in pl["actions"]:
        if a["id"].startswith("fetch-%s-" % dest):
            hops.append((None, None, a["host"]))
    return hops


# ---- execution ---------------------------------------------------------------------------------------------------
def _ssh_argv(cluster: dict, host: str, command: str) -> List[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
            "%s@%s" % (cluster["ssh_user"], host), command]


def _archive(tree: str) -> bytes:
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", tree], capture_output=True, check=True).stdout
    return subprocess.run(["gzip", "-n"], input=raw, capture_output=True, check=True).stdout


def _tree_file(tree: str, path: str) -> bytes:
    """One file of the tree (ringcopy.py for a host that has no source tree yet)."""
    return subprocess.run(["git", "-C", str(REPO), "cat-file", "blob", "%s:%s" % (tree, path)], capture_output=True,
                          check=True).stdout


class Runner:
    def __init__(self, cluster: dict, pl: dict, log_path: Path, out=sys.stdout):
        self.cluster, self.pl, self.out = cluster, pl, out
        self.log_path = log_path
        self.lock = threading.Lock()
        self._archive: Optional[bytes] = None
        self._files: Dict[str, bytes] = {}

    def archive(self) -> bytes:
        with self.lock:
            if self._archive is None:
                self._archive = _archive(self.pl["tree"])
            return self._archive

    def fill(self, text: str) -> str:
        """The archive's digest and size for the src actions' placeholders (computed once per run)."""
        if not any(f in text for f in ARCHIVE_FIELDS):
            return text
        raw = self.archive()
        sha = hashlib.sha256(raw).hexdigest()
        return text.replace(ARCHIVE_SHA256, sha).replace(ARCHIVE_SHA12, sha[:12]).replace(ARCHIVE_BYTES, str(len(raw)))

    def log(self, text: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            with open(self.log_path, "a") as f:
                for line in text.rstrip("\n").split("\n"):
                    f.write("%s %s\n" % (stamp, line))
            print(text.rstrip("\n"), file=self.out, flush=True)

    def _stream(self, argv: List[str], payload: bytes, on_line) -> int:
        """Run argv with ``payload`` on stdin; hand every output line (stdout + stderr) to on_line as it arrives."""
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        def feed() -> None:
            try:
                proc.stdin.write(payload)
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        writer = threading.Thread(target=feed)
        writer.start()
        for raw in proc.stdout:
            on_line(raw.decode(errors="replace").rstrip("\n"))
        writer.join()
        return proc.wait()

    def run_action(self, a: dict, on_line) -> int:
        c = self.cluster
        if a["kind"] == "script":
            return self._stream(_ssh_argv(c, a["host"], "bash -s"), self.fill(a["script"]).encode(), on_line)
        if a["kind"] == "stream":
            what = a.get("payload", "archive")
            if what == "archive":
                payload = self.archive()
            else:
                if what not in self._files:
                    self._files[what] = _tree_file(self.pl["tree"], what)
                payload = self._files[what]
            return self._stream(_ssh_argv(c, a["host"], self.fill(a["remote"])), payload, on_line)
        # relay: a small file from one host to another through this machine
        got = subprocess.run(_ssh_argv(c, a["from_host"], "cat %s" % _q(a["path"])), capture_output=True)
        if got.returncode:
            on_line((got.stderr or b"").decode(errors="replace").strip())
            return got.returncode
        dst = a.get("to_path", a["path"])
        return self._stream(_ssh_argv(c, a["host"], "mkdir -p %s && cat > %s.part && mv %s.part %s" % (
            _q(dst.rsplit("/", 1)[0]), _q(dst), _q(dst), _q(dst))), got.stdout, on_line)

    def execute(self, only: Optional[Sequence[str]] = None, start_at: Optional[str] = None) -> int:
        actions = self.pl["actions"]
        always = [a for a in actions if a.get("always")]  # --rebuild's forget@ actions run whatever --only / --from say
        if start_at:
            ids = [a["id"] for a in actions]
            if start_at not in ids:
                raise PackagesError("--from %s: no such action" % start_at)
            actions = actions[ids.index(start_at):]
        if only:
            actions = [a for a in actions if any(a["id"].startswith(o) for o in only)]
        actions = always + [a for a in actions if not a.get("always")]
        reports: List[dict] = []
        literals: List[dict] = []
        waves: Dict[int, List[dict]] = {}
        for a in actions:
            waves.setdefault(a["wave"], []).append(a)
        for wave in sorted(waves):
            by_host: Dict[str, List[dict]] = {}
            for a in waves[wave]:
                by_host.setdefault(a["host"], []).append(a)
            # Ring actions (serve on one host, fetch on the next) depend on each other across hosts: a wave holding
            # any (ship = wave 7, the src hops) runs strictly in order.
            serial = wave == 7 or any(a.get("serial") for a in waves[wave])
            groups = [waves[wave]] if serial else list(by_host.values())
            failed: List[str] = []

            def worker(seq: List[dict]) -> None:
                for a in seq:
                    if failed:
                        return
                    t0 = time.time()
                    self.log("==> %s (%s): %s" % (a["id"], a["host"], a["title"]))
                    progress = [0]

                    def on_line(line: str, a=a, progress=progress) -> None:
                        if line.startswith("REPORT "):
                            with self.lock:
                                reports.append(dict(json.loads(line[7:]), host=a["host"]))
                            return
                        if line.startswith("REPORT-LITERALS "):
                            literals.append(json.loads(line[16:]))
                            return
                        if '"blocks_done"' in line:  # derive-colsplit4 / tp4-dspark: one line per block
                            progress[0] += 1
                            if progress[0] % PROGRESS_EVERY:
                                return
                        self.log("    [%s] %s" % (a["host"], line))

                    code = self.run_action(a, on_line)
                    if code:
                        self.log("FAILED %s (exit %d) after %.0f s; rerun the same command%s to resume" % (
                            a["id"], code, time.time() - t0,
                            " without --rebuild (it would redo those steps again)" if self.pl.get("rebuild") else ""))
                        failed.append(a["id"])
                        return
                    self.log("<== %s ok in %.0f s" % (a["id"], time.time() - t0))

            threads = [threading.Thread(target=worker, args=(g,)) for g in groups]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if failed:
                return 1
        if reports or literals:
            report = digest_report(self.pl, reports, literals[0] if literals else None)
            path = self.log_path.with_name("packages-report.json")
            path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
            self.log(render_report(report))
            self.log("report: %s" % path)
            return 0 if report["pass"] else 1
        return 0


def literal_checks(ref: dict, got: Optional[dict]) -> Dict[str, bool]:
    """Each of the five literal files of the build against its pinned 4-Spark reference digest."""
    files = (got or {}).get("files", {})
    return {view: files.get(view, {}).get("sha256") == pin["sha256"] and files.get(view, {}).get("bytes") == pin["bytes"]
            for view, pin in sorted(ref["literals"].items())}


def digest_report(pl: dict, rows: List[dict], literals: Optional[dict] = None) -> dict:
    ref = reference()
    out, ok = [], True
    lits = literal_checks(ref, literals) if literals is not None else {}
    ok = all(lits.values())
    for row in sorted(rows, key=lambda x: x["unit"]):
        rank = row["tp_rank"]
        want = ref["ranks"][rank] if isinstance(rank, int) and 0 <= rank < RANKS else None
        checks = {}
        if want is not None:
            if row.get("layer_range"):
                checks["parent_expert_pack"] = row["layer_range"]["expert_pack_sha256"] == want["expert_pack"]["sha256"]
                if not pl["options"]["overlay"]:
                    checks["parent_resident_pack"] = row["layer_range"]["resident_pack_sha256"] == want["resident_pack"]["sha256"]
            else:
                checks["expert_pack"] = row["expert_pack_sha256"] == want["expert_pack"]["sha256"]
                if not pl["options"]["overlay"]:
                    checks["resident_pack"] = row["resident_pack_sha256"] == want["resident_pack"]["sha256"]
            if row.get("dspark_resident_pack_sha256") and pl["options"]["head"] == "fp8":
                checks["drafter_resident_pack"] = row["dspark_resident_pack_sha256"] == want["dspark_fp8"]["resident_pack"]["sha256"]
        checks["bound"] = bool(row.get("binding_sha256")) and bool(row.get("activation_sha256"))
        ok = ok and all(checks.values())
        out.append(dict(row, checks=checks))
    lay = pl["layout"]
    env = []
    if pl["options"]["dspark"] and lay["topology"] == [RANKS, 1]:  # paged (virtual-rank) stages carry no drafter
        stage_t = lay["stage_template"]
        bank = next((r["dspark_bank_bytes"] for r in rows if r.get("dspark_bank_bytes")), None)
        env = ["MIRAGE_V41_SPECULATE=1", "MIRAGE_V41_DSPARK=1", "MIRAGE_V41_DSPARK_ACTIVATION=%s/dspark/activation.json"
               % stage_t, "MIRAGE_V41_DSPARK_BANK_BYTES=%s" % bank]
    return {"schema": "mirage.v41.tp4-packages-report.v1", "cluster": pl["cluster"], "key": pl["key"],
            "tree": pl["tree"], "units": out, "pass": ok, "serve_extra_rank_env": env,
            "bound": True, "literals": {"source": "packages.literals_dir" if pl["options"]["literals_dir"]
                                                      else "tp4-literals in the tools image",
                                                      "files": (literals or {}).get("files"), "checks": lits}}


def lay_m(pl: dict) -> int:
    return pl["layout"]["topology"][0]


def render_report(report: dict) -> str:
    lines = ["digest report (%s, tree %s): %s%s" % (
        report["cluster"], report["tree"][:12], "PASS" if report["pass"] else "DIFFERS",
        "" if report.get("bound", True) else " (UNBOUND: not deployable)")]
    lit = report.get("literals") or {}
    if lit.get("checks"):
        lines.append("  literals (%s): %s" % (lit["source"], " ".join(
            "%s=%s" % (k.split(".")[-1], "ok" if v else "DIFFERS") for k, v in lit["checks"].items())))
    for u in report["units"]:
        lines.append("  %-5s %-12s root %s act %s resident %s experts %s %s" % (
            u["unit"], u["host"], (u["model_index_sha256"] or "-")[:12], (u["activation_sha256"] or "-")[:12],
            (u["resident_pack_sha256"] or "-")[:12], (u["expert_pack_sha256"] or "-")[:12],
            " ".join("%s=%s" % (k, "ok" if v else "DIFFERS") for k, v in u["checks"].items())))
    if report["serve_extra_rank_env"]:
        lines.append("serve.extra_rank_env for the drafter: " + " ".join(report["serve_extra_rank_env"]))
    return "\n".join(lines)


# ---- CLI ---------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="mirage_cluster.py build-packages", description=__doc__.split("\n", 1)[0])
    ap.add_argument("cluster")
    ap.add_argument("--dry-run", action="store_true", help="print the plan (hosts, bytes, disk, time); no host access")
    ap.add_argument("--commands", action="store_true", help="with the plan, print every host script")
    ap.add_argument("--download", action="store_true", help="fetch missing checkpoint files from the hub first")
    ap.add_argument("--tree", default=None, help="git tree-ish to ship (default HEAD; uncommitted changes are not used)")
    ap.add_argument("--only", action="append", help="run only actions whose id starts with this (repeatable)")
    ap.add_argument("--from", dest="start_at", help="start at this action id")
    ap.add_argument("--rebuild", action="append", default=[], metavar="STEP",
                    help="redo the steps whose name starts with this, and every step downstream of them: their "
                         "markers and the outputs they made are removed first (repeatable)")
    ap.add_argument("--rate", action="append", default=[], help="override an estimate rate, e.g. ring=2e9")
    ap.add_argument("--log-dir", default=None, help="where build-packages.log and packages-report.json go "
                    "(default ./mirage-logs/NAME, NAME = the cluster file's name; ignored by git)")
    ap.add_argument("--no-dspark", action="store_true", help="skip the DSpark drafter")
    a = ap.parse_args(argv)
    try:
        cluster = mc.load(a.cluster)
        overrides = {"dspark": False} if a.no_dspark else {}
        rates = {}
        for item in a.rate:
            k, _, v = item.partition("=")
            if k not in DEFAULT_RATES:
                raise PackagesError("--rate %s: unknown (known: %s)" % (k, ", ".join(DEFAULT_RATES)))
            rates[k] = float(v)
        tree = a.tree
        if tree is None:
            tree = "HEAD"
        if not (a.dry_run or a.commands):
            tree = subprocess.run(["git", "-C", str(REPO), "rev-parse", tree + "^{tree}"], capture_output=True, text=True,
                                  check=True).stdout.strip()
            source = SourceFiles.git(tree)  # the step keys digest the code that is shipped
        else:
            try:
                source = SourceFiles.git(tree)
            except (OSError, subprocess.CalledProcessError):  # no git here: the dry run digests the working tree
                source = SourceFiles.worktree()
        pl = plan(cluster, options(cluster, overrides), tree=tree, download=a.download, rates=rates, source=source,
                  rebuild=a.rebuild)
        sys.stdout.write(render_plan(pl, commands=a.commands))
        if a.dry_run or a.commands:
            return 0
        log_dir = Path(a.log_dir) if a.log_dir else Path("mirage-logs") / cluster["name"]
        log_dir.mkdir(parents=True, exist_ok=True)
        return Runner(cluster, pl, log_dir / "build-packages.log").execute(a.only, a.start_at)
    except (mc.ClusterError, PackagesError) as e:
        print("build-packages: " + str(e).replace("\n", "\nbuild-packages: "), file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print("build-packages: %s failed: %s" % (" ".join(e.cmd), (e.stderr or b"")[-300:]), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
