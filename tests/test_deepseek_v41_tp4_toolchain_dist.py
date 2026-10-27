"""`mirage_cluster.py distribute-toolchain` (tp4/bootstrap/toolchain_dist.py), host-free.

- the plan for our four Sparks: ring routes from build-packages' routing, relay hops, every script parses,
  no host or path of ours in the code;
- the host tool end to end on two directories standing in for the build machine and a destination, with a
  fake docker and the real ringcopy.py over localhost: placement at the cluster paths, image save/load with the
  same ID, an up-to-date destination moves nothing, a differing NCCL is refused, a differing frontend kept aside;
- the executor through a fake ssh (Q2's runner): waves in order, relays through the operator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.tp4 import mirage_cluster as mc
from runtime.experiments.deepseek_v41.tp4 import mirage_packages as mp
from runtime.experiments.deepseek_v41.tp4.bootstrap import toolchain_dist as td

ROOT = Path(__file__).resolve().parents[1]
TP4 = ROOT / "runtime/experiments/deepseek_v41/tp4"
OURS = TP4 / "ops/cluster.ours.json"
RINGCOPY = TP4 / "packages/ringcopy.py"
IMAGE = "sha256:" + "ab" * 32


def ours() -> dict:
    return mc.validate(json.loads(OURS.read_text()))


def test_plan_for_our_sparks_follows_the_serve_copy_tree():
    pl = td.plan(ours(), tree="t" * 40)
    assert pl["build_host"] == "spark-bc70" and pl["hosts"][0] == "spark-bc70"
    assert [h for _s, _a, h in pl["routes"]["spark-2a59"]] == ["spark-c4e4", "spark-2a59"]  # no 2a59 <-> bc70 cable
    assert pl["routes"]["spark-33bb"] == mp.route(ours(), "spark-bc70", "spark-33bb")
    ids = [a["id"] for a in pl["actions"]]
    assert ids.index("prepare@spark-bc70") < ids.index("have@spark-2a59") < ids.index("ship-manifest-spark-2a59@spark-bc70")
    assert ids.index("fetch-spark-2a59-0@spark-c4e4") < ids.index("serve-spark-2a59-1@spark-c4e4") < \
        ids.index("relay-clean-spark-2a59@spark-c4e4") < ids.index("install@spark-2a59")
    assert [a["wave"] for a in pl["actions"]] == sorted(a["wave"] for a in pl["actions"])
    relays = [a for a in pl["actions"] if a["kind"] == "relay"]
    assert all(a["from_host"] != a["host"] or a["id"].startswith("ship-") for a in relays)
    for a in pl["actions"]:
        if a["kind"] == "script":
            assert "no_ranks" in a["script"] or a["id"].startswith(
                ("serve-", "stop-", "relay-clean-", "ship-manifest-", "src-serve-", "src-stop-")) \
                or (a["id"].startswith("fetch-") and "(relay)" in a["title"]), a["id"]
            subprocess.run(["bash", "-n"], input=a["script"].encode(), check=True)
    text = td.render(pl, commands=True)
    assert "/home/null/tp4-ring/bin/lib/libnccl.so.2.30.7" in text and "47821" in text


def test_one_machine_only_places_its_own_copies():
    doc = json.loads(OURS.read_text())
    doc["machines"] = [m for m in doc["machines"] if m["host"] == "spark-bc70"]
    doc["machines"][0]["ports"] = []
    for key in ("relays", "serve_copy"):
        doc["network"].pop(key, None)
    doc["serve"].pop("resident_states", None)
    pl = td.plan(mc.validate(doc), tree="t" * 40)
    assert [a["id"] for a in pl["actions"]] == ["preflight@spark-bc70", "src@spark-bc70", "prepare@spark-bc70"]


def test_code_names_no_host_or_path_of_ours():
    pattern = re.compile(r"spark-[0-9a-f]{4}\b|/home/null|null@|100\.64\.|10\.10\.\d+\.\d+|wlP9s9|rocep")
    assert pattern.findall((TP4 / "bootstrap/toolchain_dist.py").read_text()) == []


def test_cluster_cli_dry_run(capsys):
    assert mc.main(["distribute-toolchain", str(OURS), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "spark-2a59   spark-bc70 -> spark-c4e4 (via 10.10.34.31) -> spark-2a59 (via 10.10.14.41)" in out


# ---- host tool end to end ---------------------------------------------------------------------------------------
FAKE_DOCKER = r'''#!/bin/bash
S=%(state)s; touch "$S"
case "$1" in
  image) id=${@: -1}; grep -qx "$id" "$S" && { echo "$id"; exit 0; }; exit 1;;
  save) out=$3; id=$4; printf 'image-tar %%s\n' "$id" > "$out";;
  load) id=$(cut -d' ' -f2 < "$3"); echo "$id" >> "$S";;
  tag) exit 0;;
  ps) exit 0;;
esac
'''


def _w(root: Path, path: str, data: bytes, mode: int = 0o644) -> dict:
    p = root / path.lstrip("/")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    p.chmod(mode)
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _docker(tmp: Path, name: str, images=()) -> str:
    state = tmp / ("%s.images" % name)
    state.write_text("".join(i + "\n" for i in images))
    path = tmp / ("docker-" + name)
    path.write_text(FAKE_DOCKER % {"state": str(state)})
    path.chmod(0o755)
    return str(path)


def _args(cmd, **kw):
    base = dict(nccl_dir="/c/nccl/lib", bootstrap_work="/c/bw", dist="/c/bw/toolchain/dist")
    base.update(kw)
    return argparse.Namespace(cmd=cmd, **base)


def _build(tmp: Path):
    a = tmp / "A"
    work = "/w"  # bootstrap ran with another WORK than the cluster's bootstrap_work
    man = {"image": {"id": IMAGE, "tag": "mirage-build-env:bootstrap-abab"},
           "nccl": {"lib": _w(a, work + "/nccl/lib/libnccl.so.2.30.7", b"\x7fELF nccl", 0o755)},
           "frontend": {"binary": _w(a, work + "/frontend/mirage-model-server", b"server", 0o755),
                        "runtime": {n: _w(a, work + "/frontend-runtime/" + n, n.encode(), 0o555)
                                    for n in ("ld-linux-aarch64.so.1", "libc.so.6")}}}
    _w(a, work + "/toolchain-manifest.json", json.dumps(man).encode())
    return a, work, man


def _serve(root: Path, manifest: Path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    proc = subprocess.Popen([sys.executable, str(RINGCOPY), "serve", "--root", str(root), "--bind", "127.0.0.1:%d" % port,
                             "--allow", str(manifest), "--lifetime", "60"], stdout=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.05)
    return proc, port


def _ship(tmp: Path, a: Path, b: Path, man: dict, dock_a: str, dock_b: str) -> dict:
    """One destination: manifest in, have, ship manifest, ringcopy, install."""
    ha, hb = td.Host(str(a), dock_a), td.Host(str(b), dock_b)
    (b / "c/bw/toolchain/dist").mkdir(parents=True, exist_ok=True)
    (b / "c/bw/toolchain/dist/incoming-manifest.json").write_bytes((a / "c/bw/toolchain-manifest.json").read_bytes())
    have = td.cmd_have(_args("have", manifest="/c/bw/toolchain/dist/incoming-manifest.json",
                             out="/c/bw/toolchain/dist/have.json"), hb)
    (a / "c/bw/toolchain/dist/have-b.json").write_bytes((b / "c/bw/toolchain/dist/have.json").read_bytes())
    ship = td.cmd_ship_manifest(_args("ship-manifest", manifest="/c/bw/toolchain-manifest.json",
                                      have="/c/bw/toolchain/dist/have-b.json", out="/c/bw/toolchain/dist/ship/b.json"), ha)
    mf = a / "c/bw/toolchain/dist/ship/b.json"
    proc, port = _serve(a, mf)
    try:
        subprocess.run([sys.executable, str(RINGCOPY), "fetch", "--manifest", str(mf), "--dest", str(b), "--server",
                        "127.0.0.1:%d" % port, "--streams", "2", "--state", str(tmp / "verified.json")],
                       check=True, stdout=subprocess.DEVNULL)
    finally:
        proc.kill()
    (tmp / "verified.json").unlink(missing_ok=True)
    inst = td.cmd_install(_args("install", manifest="/c/bw/toolchain/dist/incoming-manifest.json"), hb)
    return {"have": have, "ship": ship, "install": inst}


def test_host_tool_end_to_end_and_idempotent(tmp_path):
    a, work, man = _build(tmp_path)
    b = tmp_path / "B"
    b.mkdir()
    dock_a, dock_b = _docker(tmp_path, "a", [IMAGE]), _docker(tmp_path, "b")
    ha = td.Host(str(a), dock_a)
    got = td.cmd_prepare(_args("prepare", manifest=work + "/toolchain-manifest.json", cluster_image=IMAGE,
                               cluster_nccl_sha="0" * 64), ha)
    assert len(got["placed"]) == 5 and any("nccl.lib_sha256" in w for w in got["warnings"])
    assert os.readlink(a / "c/nccl/lib/libnccl.so.2") == "libnccl.so.2.30.7"
    assert (a / "c/bw/toolchain/dist/image-abababababab.tar").is_file()
    # prepare again: nothing placed, the saved image kept
    assert td.cmd_prepare(_args("prepare", manifest=work + "/toolchain-manifest.json", cluster_image=IMAGE,
                                cluster_nccl_sha=man["nccl"]["lib"]["sha256"]), ha) == dict(
        got, placed=[], warnings=[])

    first = _ship(tmp_path, a, b, man, dock_a, dock_b)
    assert first["have"] == {"present": [], "image": False} and first["ship"]["files"] == 5
    assert first["install"]["loaded"] is True
    assert (b / "c/bw/frontend/mirage-model-server").read_bytes() == b"server"
    assert os.access(b / "c/bw/frontend-runtime/ld-linux-aarch64.so.1", os.X_OK)  # ringcopy wrote 0644
    assert os.stat(b / "c/nccl/lib/libnccl.so.2.30.7").st_mode & 0o777 == 0o755
    assert os.readlink(b / "c/nccl/lib/libnccl.so") == "libnccl.so.2"
    assert not (b / "c/bw/toolchain/dist/image-abababababab.tar").exists()  # removed after the load
    assert (b / "c/bw/toolchain-manifest.json").read_bytes() == (a / "c/bw/toolchain-manifest.json").read_bytes()

    again = _ship(tmp_path, a, b, man, dock_a, dock_b)  # up to date: nothing moves
    assert again["have"]["image"] is True and len(again["have"]["present"]) == 4
    assert again["ship"] == {"files": 0, "bytes": 0} and again["install"]["loaded"] is False


def test_destination_differences_nccl_refused_frontend_kept_aside(tmp_path):
    a, work, man = _build(tmp_path)
    dock_a = _docker(tmp_path, "a", [IMAGE])
    td.cmd_prepare(_args("prepare", manifest=work + "/toolchain-manifest.json", cluster_image="", cluster_nccl_sha=""),
                   td.Host(str(a), dock_a))
    b = tmp_path / "B"
    _w(b, "/c/bw/frontend/mirage-model-server", b"old server")
    hb = td.Host(str(b), _docker(tmp_path, "b"))
    (b / "c/bw/toolchain/dist").mkdir(parents=True)
    (b / "c/bw/toolchain/dist/incoming-manifest.json").write_bytes((a / "c/bw/toolchain-manifest.json").read_bytes())
    have = td.cmd_have(_args("have", manifest="/c/bw/toolchain/dist/incoming-manifest.json", out="/c/h.json"), hb)
    assert have["present"] == [] and not (b / "c/bw/frontend/mirage-model-server").exists()
    assert [p.name for p in (b / "c/bw/frontend").iterdir()] == [
        "mirage-model-server.prev-" + hashlib.sha256(b"old server").hexdigest()[:12]]
    _w(b, "/c/nccl/lib/libnccl.so.2.30.7", b"\x7fELF another nccl")
    with pytest.raises(td.DistError, match="never replaced"):
        td.cmd_have(_args("have", manifest="/c/bw/toolchain/dist/incoming-manifest.json", out="/c/h.json"), hb)


def test_install_refuses_an_image_that_loads_under_another_id(tmp_path):
    a, work, man = _build(tmp_path)
    b = tmp_path / "B"
    for row in td.rows(man, "/c/nccl/lib", "/c/bw"):
        src = a / row["src"].lstrip("/")
        _w(b, row["path"], src.read_bytes())
    _w(b, "/c/bw/toolchain/dist/image-abababababab.tar", b"image-tar sha256:other\n")
    _w(b, "/c/bw/toolchain/dist/incoming-manifest.json", json.dumps(man).encode())
    with pytest.raises(td.DistError, match="did not produce image"):
        td.cmd_install(_args("install", manifest="/c/bw/toolchain/dist/incoming-manifest.json"),
                       td.Host(str(b), _docker(tmp_path, "b")))


def test_scripts_refuse_beside_a_rank_container(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "docker").write_text("#!/bin/sh\necho 'mirage-tp4-x-r1 tp4-x'\n")
    (bindir / "docker").chmod(0o755)
    pl = td.plan(ours(), tree="t" * 40)
    script = next(a for a in pl["actions"] if a["id"] == "install@spark-33bb")["script"]
    script = script.replace("/home/null", str(tmp_path / "h"))
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       env=dict(os.environ, PATH="%s:%s" % (bindir, os.environ["PATH"])))
    assert r.returncode == 1 and "a Mirage rank container runs here" in r.stderr


# ---- executor (fake ssh) ----------------------------------------------------------------------------------------
def test_executor_runs_the_plan_through_the_operator(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "calls"
    (bindir / "ssh").write_text("#!/bin/bash\necho \"${@: -2:1} ${@: -1}\" >> %s\ncat > /dev/null\nexit 0\n" % calls)
    (bindir / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (bindir, os.environ["PATH"]))
    cluster = ours()
    pl = td.plan(cluster, tree="t" * 40)
    runner = mp.Runner(cluster, pl, tmp_path / "distribute-toolchain.log", out=open(os.devnull, "w"))
    assert runner.execute(only=["preflight", "prepare", "manifest-in", "have", "ship", "serve", "fetch", "stop",
                                "relay-clean", "install"]) == 0
    lines = calls.read_text().splitlines()
    assert all(line.split()[0].startswith("null@spark-") for line in lines)
    hosts = [l.split()[0] for l in lines]
    # relays go through this machine: cat on the source host, then cat > on the destination
    cats = [l for l in lines if " cat " in " " + l.split(" ", 1)[1]]
    assert any(l.startswith("null@spark-bc70 cat /home/null/toolchain-manifest.json") for l in cats)
    assert any(l.startswith("null@spark-2a59 cat /home/null/toolchain/dist/have.json") for l in cats)
    assert hosts.count("null@spark-bc70") >= 1 + 1 + 3 + 3 + 3 * 2  # preflight, prepare, have-out, ship manifests, serve/stop
    log = (tmp_path / "distribute-toolchain.log").read_text()
    assert log.index("==> install@spark-2a59") > log.index("==> relay-clean-spark-2a59@spark-c4e4")


def test_log_defaults_to_mirage_logs_name(tmp_path, monkeypatch, capsys):
    seen = []

    class FakeRunner:
        def __init__(self, cluster, pl, log_path):
            seen.append(Path(log_path))

        def execute(self, only, start_at):
            return 0

    monkeypatch.setattr(mp, "Runner", FakeRunner)
    monkeypatch.chdir(tmp_path)
    assert td.main([str(OURS)]) == 0
    assert seen == [Path("mirage-logs/%s/distribute-toolchain.log" % ours()["name"])]
