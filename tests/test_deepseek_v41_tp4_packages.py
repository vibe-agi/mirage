"""`mirage_cluster.py build-packages` (runtime/experiments/deepseek_v41/tp4/mirage_packages.py), host-free.

- the committed official manifest and the 4-Spark reference payload digests are the pinned bytes;
- the plan for 1, 2, 4 and 8 machines (derived from ops/cluster.ours.json): where every rank stage is
  built, what each host receives over which ring hops, disk and bind work, the A4 gap for m < 4, the
  co-tenant levers for (4, 2) on four Sparks, the dry-run text;
- every rendered host script parses, and the resumable `step` ledger behaves (done -> kept,
  interrupted -> its own partial output removed, foreign output -> refused);
- host_tools.py (checkpoint verification, ship manifests, views, reference checks) and ringcopy.py
  (allowlist, no overwrite, verified relay) on synthetic files; the executor through a fake ssh.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.tp4 import mirage_cluster as mc
from runtime.experiments.deepseek_v41.tp4 import mirage_packages as mp
from runtime.experiments.deepseek_v41.tp4.packages import host_tools as ht

ROOT = Path(__file__).resolve().parents[1]
TP4 = ROOT / "runtime/experiments/deepseek_v41/tp4"
OURS = TP4 / "ops/cluster.ours.json"
RINGCOPY = TP4 / "packages/ringcopy.py"


def ours() -> dict:
    return json.loads(OURS.read_text())


def fresh(doc: dict, name: str) -> dict:
    """Our cluster with new stage paths (the live stages are never a build target)."""
    doc = copy.deepcopy(doc)
    doc["name"] = name
    doc["paths"] = {k: v for k, v in doc["paths"].items() if k in ("checkpoint", "work_root", "nccl_lib_dir")}
    doc["paths"]["stage_dir"] = "{work_root}/mirage-stages/{generation}/rank{rank}"
    for key in ("previous", "overlay", "packages"):
        doc.pop(key, None)
    doc["serve"] = {"resident_states": 3}
    return doc


def variant(machines: int) -> dict:
    """1, 2: the first machines of ours (spark-bc70 first: the checkpoint is there); 4: ours; 8: ours twice
    (stage 1 = the same four hosts under other names, the (4, 2) layout on four Sparks)."""
    d = fresh(ours(), "q2-m%d" % machines)
    if machines == 8:
        extra = []
        for m in d["machines"]:
            n = copy.deepcopy(m)
            n["name"] = m["host"] + "-s1"
            for p in n["ports"]:
                p["peer"] += "-s1"
            extra.append(n)
        d["machines"] += extra
        d["network"]["relays"] = {"spark-bc70": "spark-33bb", "spark-bc70-s1": "spark-33bb-s1"}
    elif machines < 4:
        keep = ["spark-bc70", "spark-33bb"][:machines]
        d["machines"] = sorted((m for m in d["machines"] if m["host"] in keep), key=lambda m: keep.index(m["host"]))
        for m in d["machines"]:
            m["ports"] = [p for p in m["ports"] if p["peer"] in keep]
        for key in ("relays", "serve_copy"):
            d["network"].pop(key, None)
        d["serve"].pop("resident_states")  # virtual ranks: the A3 default (1 bank at M = 1, 2 at M = 2)
    return d


def plan_of(doc: dict, **kw) -> dict:
    cluster = mc.validate(doc)
    return mp.plan(cluster, mp.options(cluster, kw.pop("overrides", None)), tree="0123456789abcdef" * 2, **kw)


def ids(pl: dict, prefix: str = "") -> list:
    return [a["id"] for a in pl["actions"] if a["id"].startswith(prefix)]


# ---- pins -----------------------------------------------------------------------------------------------------
def test_manifest_is_the_pinned_official_file():
    raw = mp.MANIFEST.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == mp.MANIFEST_SHA256 and len(raw) == 13_778
    man = mp.manifest()
    assert len(man) == 83 and sum(e["size"] for e in man.values()) == 510_311_045_295
    shards = sorted(k for k in man if k.endswith(".safetensors"))
    assert shards == ["model-%05d-of-00048.safetensors" % i for i in range(1, 49)]
    assert all(len(man[k]["sha256"]) == 64 for k in shards)
    others = [k for k in man if not k.endswith(".safetensors")]
    assert len(others) == 35 and all(len(man[k]["oid"]) == 40 for k in others)
    assert man["tokenizer.json"] == {"oid": "6a15814dd25c934028034531da744c689f87ff21", "sha256": None,
                                     "size": 6_367_257}


def test_model_identity_matches_the_adapters():
    from mirage.adapters.deepseek_v41_composition_profile import NATIVE_MODEL_ID, NATIVE_REVISION
    assert (mp.MODEL_ID, mp.REVISION) == (NATIVE_MODEL_ID, NATIVE_REVISION)
    ref = mp.reference()
    assert (ref["model_id"], ref["revision"], ref["source_manifest_sha256"]) == (
        NATIVE_MODEL_ID, NATIVE_REVISION, mp.MANIFEST_SHA256)


def test_reference_payloads_agree_with_the_layout_and_pins():
    from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
    from runtime.experiments.deepseek_v41.full_target_build import build_package as bp
    ref, man = mp.reference(), mp.manifest()
    assert mp.EXPERT_PACK == 40 * 384 * colsplit.TP4_EXPERTS.slot_bytes
    assert mp.LAYER_EXPERT_PACK == mp.EXPERT_PACK // 2
    assert ref["expert_layout_sha256"] == colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"]
    assert [r["tp_rank"] for r in ref["ranks"]] == [0, 1, 2, 3]
    assert {r["expert_pack"]["bytes"] for r in ref["ranks"]} == {mp.EXPERT_PACK}
    assert {r["resident_pack"]["bytes"] for r in ref["ranks"]} == {mp.RESIDENT_PACK}
    assert len({r["expert_pack"]["sha256"] for r in ref["ranks"]}) == 4
    pins = bp.tp4_literal_pins()
    assert {k: (v["file"], v["bytes"], v["sha256"]) for k, v in ref["literals"].items()} == pins
    assert sum(v["bytes"] for v in ref["literals"].values()) <= mp.LITERALS
    for row in ref["engram_shards"]:
        assert man[row["path"]]["size"] == row["bytes"] and man[row["path"]]["sha256"] == row["sha256"]


# ---- plans ------------------------------------------------------------------------------------------------------
def test_four_sparks_build_on_bc70_and_ship_each_rank_its_stage():
    pl = plan_of(variant(4))
    lay = pl["layout"]
    assert lay["build_host"] == "spark-bc70" and lay["topology"] == [4, 1]
    assert [(u["id"], u["host"], u["dir"]) for u in lay["units"]] == [
        ("s0r%d" % r, h, "/home/null/mirage-stages/q2-m4/rank%d" % r)
        for r, h in enumerate(["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"])]
    assert [p["expert_pack"] for p in lay["parents"]] == [
        "/home/null/mirage-stages/q2-m4/experts/rank%d/experts.pack" % r for r in range(4)]
    assert [u["engram"] for u in lay["units"]] == [True, False, False, False]
    assert all(u["dspark"] for u in lay["units"])
    ship = pl["ship"]
    assert set(ship) == {"spark-2a59", "spark-33bb", "spark-c4e4"}
    full = mp.EXPERT_PACK + mp.RESIDENT_PACK + mp.EXPERT_INDEX + mp.STAGE_DOCS + mp.DSPARK_PACKAGE
    engram = 101_535_150_936 + 101_537_926_640 + 6_367_257
    assert ship["spark-33bb"]["bytes"] == ship["spark-c4e4"]["bytes"] == full
    assert ship["spark-2a59"] == {"units": ["s0r0"], "bytes": full + engram, "engram": True}
    # rank 0 has no cable to bc70 in our serve-copy tree: relayed by spark-c4e4, which then cleans up
    cluster = mc.validate(variant(4))
    assert mp.route(cluster, "spark-bc70", "spark-2a59") == [("spark-bc70", "10.10.34.31", "spark-c4e4"),
                                                           ("spark-c4e4", "10.10.14.41", "spark-2a59")]
    assert pl["relay"]["spark-c4e4"] == full + engram
    assert "relay-clean-spark-2a59@spark-c4e4" in ids(pl)
    assert ids(pl, "bind-") == ["bind-s0r%d@%s" % (r, h) for r, h in
                                enumerate(["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"])]
    assert pl["disk"]["spark-33bb"] == full and pl["disk"]["spark-2a59"] == full + engram
    # the build machine keeps all four full stages and their packs
    assert pl["disk"]["spark-bc70"] == 4 * full + mp.LITERALS + 120_000_000


def test_one_and_two_machines_bind_then_page_each_host():
    """A3/A4 (C1): every stage binds (tp4-bind writes the activation), then the k full stages of a host become
    paged in place (paged_stage.py apply-host, one call per host, the cluster's bank count); no drafter."""
    for machines, hosts in ((1, ["spark-bc70"] * 4), (2, ["spark-bc70", "spark-bc70", "spark-33bb", "spark-33bb"])):
        pl = plan_of(variant(machines))
        assert [u["host"] for u in pl["layout"]["units"]] == hosts
        assert not any(u["dspark"] for u in pl["layout"]["units"])
        assert ids(pl, "stage-r") == ["stage-r%d@spark-bc70" % r for r in range(4)]
        paged = [a for a in pl["actions"] if a["id"].startswith("paged-")]
        assert [a["id"] for a in paged] == ["paged-%s@%s" % (h, h) for h in dict.fromkeys(hosts)]
        for a in paged:
            mine = [u["dir"] for u in pl["layout"]["units"] if u["host"] == a["host"]]
            assert ("runtime/experiments/deepseek_v41/tp4/paged_stage.py apply-host" in a["script"] and
                    " ".join(mine) in a["script"] and "--resident-states %d" % machines in a["script"])
        binds = ids(pl, "bind-")
        assert sorted(binds) == sorted("bind-s0r%d@%s" % (r, h) for r, h in enumerate(hosts))
        order = [a["id"] for a in pl["actions"] if a["wave"] == 8]
        for h in set(hosts):  # per host: its binds, then apply-host (a wave runs a host's actions in order)
            mine = [x for x in order if x.endswith("@" + h)]
            assert mine[-1] == "paged-%s@%s" % (h, h) and all(x.startswith("bind-") for x in mine[:-1])
        assert ids(pl, "views") == ["views@spark-bc70"]
        assert any("apply-host --resident-states %d" % machines in n for n in pl["notes"])
    pl = plan_of(variant(2))
    assert set(pl["ship"]) == {"spark-33bb"} and pl["ship"]["spark-33bb"]["units"] == ["s0r2", "s0r3"]
    # the paged profile and activation of the remote ranks reach the build machine's views
    assert {"view-act-s0r2", "view-prof-s0r2", "view-act-s0r3", "view-prof-s0r3"} <= set(ids(pl, "view-"))
    views = next(a for a in pl["actions"] if a["id"] == "views@spark-bc70")["script"]
    assert '--profile "$PW/views/s0r2.tp4-profile.json"' in views
    assert ids(plan_of(variant(1)), "fetch-") == []


def test_eight_machines_derive_layer_ranges_on_the_build_machine():
    pl = plan_of(variant(8))
    lay = pl["layout"]
    assert lay["topology"] == [4, 2]
    assert [p["dir"] for p in lay["parents"]] == ["/home/null/packages/q2-m8/parents/rank%d" % r for r in range(4)]
    units = {u["id"]: u for u in lay["units"]}
    assert units["s0r0"]["layers"] == [0, 20] and units["s1r3"]["layers"] == [20, 40]
    assert units["s1r3"]["dir"] == "/home/null/mirage-stages/q2-m8-s1/rank3"
    # no drafter by default under the pipeline (the serve refuses speculation on stages until A6)
    assert [u["dspark"] for u in lay["units"]] == [False] * 8
    assert [u["engram"] for u in lay["units"]] == [True] + [False] * 7
    assert units["s0r1"]["co_tenants"] == ["s1r1"]  # four Sparks: two stage processes per host
    layer = [a for a in pl["actions"] if a["id"].startswith("layer-")]
    assert len(layer) == 8 and all("--resident-states 1" in a["script"] and "--co-tenant-bytes" in a["script"]
                                   for a in layer)
    assert "--dspark" not in next(a for a in layer if a["id"].startswith("layer-s1r0"))["script"]
    assert "--dspark" not in next(a for a in layer if a["id"].startswith("layer-s0r0"))["script"].split("--dry-run")[-1]
    half = mp.LAYER_EXPERT_PACK + mp.RESIDENT_PACK + mp.EXPERT_INDEX + mp.STAGE_DOCS
    assert pl["ship"]["spark-33bb"]["bytes"] == 2 * half  # no drafter on pipeline stages by default
    assert sorted(ids(pl, "bind-")) == sorted("bind-s%dr%d@%s" % (s, r, h) for s in (0, 1) for r, h in
                                              enumerate(["spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4"]))
    assert not any("until A6" in n for n in pl["notes"])  # the note appears only when the drafter is forced


def test_eight_distinct_sparks_keep_three_resident_banks():
    doc = fresh(ours(), "q2-m8x")
    extra = []
    for m in doc["machines"]:
        n = copy.deepcopy(m)
        n["host"] = n["name"] = m["host"] + "x"
        for p in n["ports"]:
            p["peer"] += "x"
        extra.append(n)
    doc["machines"] += extra
    doc["network"]["relays"] = {"spark-bc70": "spark-33bb", "spark-bc70x": "spark-33bbx"}
    doc["network"]["serve_copy"] = doc["network"]["serve_copy"] + [["spark-33bb", "spark-2a59x"]]
    with pytest.raises(mc.ClusterError):  # spark-33bb and spark-2a59x share no cable: the copy plan is checked
        mc.validate(doc)
    doc["network"].pop("serve_copy")
    for i, m in enumerate(doc["machines"]):  # the (4, 2) lanes: stage-0 rank r <-> stage-1 rank r (C1 stage_link)
        m["stage_link"] = "10.30.0.%d" % (i + 1)
    for a, b in (("spark-2a59", "spark-2a59x"),):  # one cable between the two rings
        doc["machines"][0]["ports"].append({"iface": "enp2", "address": "10.20.0.1/24", "peer": b})
        doc["machines"][4]["ports"].append({"iface": "enp2", "address": "10.20.0.2/24", "peer": a})
    pl = plan_of(doc)
    assert all(not u["co_tenants"] for u in pl["layout"]["units"])
    assert all("--resident-states" not in a["script"] for a in pl["actions"] if a["id"].startswith("layer-"))
    assert len(pl["ship"]) == 7


def test_stage_dir_must_put_the_rank_last():
    doc = variant(4)
    doc["paths"]["stage_dir"] = "{work_root}/rank{rank}/stage"
    cluster = mc.validate(doc)
    with pytest.raises(mp.PackagesError, match="last path component"):
        mp.plan(cluster, mp.options(cluster))


def test_packages_options_are_validated():
    doc = variant(4)
    doc["packages"] = {"dspark": "yes", "dspark_head_numerics": "fp16", "literals_dir": "rel/dir", "port": 1,
                       "container_memory": "lots", "overlay": True, "colour": 1}
    text = str(pytest.raises(mc.ClusterError, mc.validate, doc).value)
    for field in ("packages.dspark:", "packages.dspark_head_numerics", "packages.literals_dir", "packages.port",
                  "packages.container_memory", "packages.overlay", "unknown key 'colour'"):
        assert field in text, field


def test_overlay_is_opt_in_and_builds_from_a_base_stage():
    assert all("deepseek_v41_tp4_overlay" not in a["script"] for a in plan_of(variant(4))["actions"])
    doc = variant(4)
    doc["overlay"] = {"patch": "/home/null/patches/wo_b_l10_35_1017.safetensors", "sha256": "8" * 64}
    doc["packages"] = {"overlay": True}
    pl = plan_of(doc)
    s = next(a for a in pl["actions"] if a["id"] == "stage-r1@spark-bc70")["script"]
    assert "--stage /home/null/packages/q2-m4/base/rank1 --output /home/null/mirage-stages/q2-m4/rank1" in s
    assert "step stage-r1 '/home/null/packages/q2-m4/base/rank1|/home/null/mirage-stages/q2-m4/rank1'" in s


def test_literals_and_the_h8_head_run_in_the_pinned_tools_image_by_default():
    tools = mp.tools_pins()
    pl = plan_of(variant(4))
    opts = pl["options"]
    assert opts["tools_image"] == tools["image"]["ref"] and opts["head"] == "fp8" and not opts["literals_dir"]
    assert opts["wheels"] == [{"path": "/home/null/toolchain/downloads/packages-tools/" + tools["wheels"][0]["file"],
                               "sha256": tools["wheels"][0]["sha256"], "name": "tokenizers", "version": "0.23.3"}]
    assert not any("tp4-literals needs" in n for n in pl["notes"])
    acts = {a["id"]: a["script"] for a in pl["actions"]}
    s = acts["plan@spark-bc70"]
    assert "step pydeps \"$PYDEPS\" tools unpack-wheels --out \"$PYDEPS\" --wheel " in s
    assert "dkt \"$PW/literals.build\" --gpus all -- $BP --phase tp4-literals" in s and "cp -p" not in s
    assert "dkt /home/null/mirage-stages/q2-m4/rank1 -- $BP --phase tp4-dspark --rank 1" in acts["stage-r1@spark-bc70"]
    assert "--dspark-head-numerics fp8" in acts["stage-r1@spark-bc70"]
    # the tools image sees the tree, the checkpoint, the wheels and the receipt read-only, only OUT writable
    assert ('local m=(-v "$SRC:/src:ro" -v "$CKPT:$CKPT:ro" -v "$out:$out")' in s and '"$PYDEPS:/pydeps:ro"' in s
            and '"$PW/shards.json:$PW/shards.json:ro"' in s and "--pull=never --network none" in s)
    pre = acts["preflight@spark-bc70"]
    assert tools["wheels"][0]["sha256"] in pre and "bootstrap.py fetch" in pre
    assert "--gpus all" in pre and "import numpy, sympy, torch" in pre and "cuda.is_available" in pre
    # BF16 head: the build image; literals_dir: a verified copy, no GPU, no wheel
    doc = variant(4)
    doc["packages"] = {"literals_dir": "/srv/literals", "dspark_head_numerics": "bf16"}
    acts = {a["id"]: a["script"] for a in plan_of(doc)["actions"]}
    assert "cp -p" in acts["plan@spark-bc70"] and "tp4-literals" not in acts["plan@spark-bc70"]
    assert "dk \"$IMAGE\" -- $BP --phase tp4-dspark" in acts["stage-r0@spark-bc70"]
    assert "--gpus all" not in acts["preflight@spark-bc70"] and "unpack-wheels" not in acts["plan@spark-bc70"]
    doc["packages"] = {"literals_dir": "/srv/literals", "dspark": False}
    assert all(not u["dspark"] for u in plan_of(doc)["layout"]["units"])


def test_every_host_script_parses():
    for machines in (1, 2, 4, 8):
        for a in plan_of(variant(machines), download=True)["actions"]:
            if a["kind"] == "script":
                r = subprocess.run(["bash", "-n"], input=a["script"], text=True, capture_output=True)
                assert r.returncode == 0, (a["id"], r.stderr)
            elif a["kind"] == "stream":
                r = subprocess.run(["bash", "-n", "-c", a["remote"]], text=True, capture_output=True)
                assert r.returncode == 0, (a["id"], r.stderr)


def test_scripts_run_models_only_in_docker_and_never_link():
    pl = plan_of(variant(8))
    text = "\n".join(a["script"] for a in pl["actions"])
    assert "ln " not in text and "cp -al" not in text and "cp -l" not in text
    for line in text.splitlines():
        if "$BP --phase" in line or "-m runtime.experiments" in line or "-m mirage.adapters" in line:
            assert line.strip().startswith(("dk ", "dkt ", "step ", "RESUMABLE=1 step ", "co=$(dk ", "if [")) or " dk " in line, line
    assert text.count("--network none") >= 2


def test_dry_run_cli_prints_the_plan_without_host_access(tmp_path, capsys):
    path = tmp_path / "m8.json"
    path.write_text(json.dumps(variant(8)))
    env_path = os.environ["PATH"]
    os.environ["PATH"] = "/nonexistent-ssh"  # any ssh/git call would fail
    try:
        assert mp.main([str(path), "--dry-run"]) == 0
    finally:
        os.environ["PATH"] = env_path
    out = capsys.readouterr().out
    assert "8 machine(s) -> (m=4 hosts per stage, P=2 stage(s)); build machine spark-bc70" in out
    assert "s1r3  spark-c4e4" in out and "layers 20-40 layer-range" in out and "+drafter" not in out
    assert "spark-c4e4   disk" in out and "transient relay" in out
    assert "estimate: ~" in out
    assert mp.main([str(path), "--commands"]) == 0
    assert "| step layer-s0r0" in capsys.readouterr().out


def test_cluster_cli_delegates_build_packages(tmp_path):
    path = tmp_path / "m4.json"
    path.write_text(json.dumps(variant(4)))
    r = subprocess.run([sys.executable, str(TP4 / "mirage_cluster.py"), "build-packages", str(path), "--dry-run"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "build machine spark-bc70" in r.stdout, r.stderr
    r = subprocess.run([sys.executable, str(TP4 / "mirage_cluster.py"), "build-packages", str(path), "--dry-run",
                        "--rate", "warp=9"], capture_output=True, text=True)
    assert r.returncode == 2 and "unknown" in r.stderr


# ---- the step ledger (bash) ---------------------------------------------------------------------------------------
def _prelude(tmp_path: Path, key: str = "k1") -> str:
    lay = {"work": str(tmp_path / "pw"), "build_host": "h", "parents": [], "units": [], "checkpoint": str(tmp_path)}
    opts = {"tools_image": None, "memory": "1g", "overlay": False}
    return mp._common({"image": "img"}, lay, opts, key, str(tmp_path / "src"), "t", "other")


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_step_keeps_done_redoes_interrupted_and_refuses_foreign_output(tmp_path):
    out = tmp_path / "stage"
    make = 'mk() { mkdir "$1"; echo x > "$1/f"; }\n'
    r = _bash(_prelude(tmp_path) + make + 'step s1 %s mk %s\n' % (out, out))
    assert r.returncode == 0 and (out / "f").exists() and "s1: done" in r.stderr
    r = _bash(_prelude(tmp_path) + make + 'step s1 %s false\n' % out)
    assert r.returncode == 0 and "done (kept)" in r.stderr
    r = _bash(_prelude(tmp_path, "k2") + make + 'step s1 %s mk %s\n' % (out, out))
    assert r.returncode != 0 and "other inputs" in r.stderr
    # interrupted: the started marker owns the partial output, which is removed and rebuilt
    other = tmp_path / "stage2"
    r = _bash(_prelude(tmp_path) + 'half() { mkdir "$1"; exit 3; }\nstep s2 %s half %s\n' % (other, other))
    assert r.returncode == 3 and other.exists()
    r = _bash(_prelude(tmp_path) + make + 'step s2 %s mk %s\n' % (other, other))
    assert r.returncode == 0 and "removing its partial output" in r.stderr and (other / "f").exists()
    # a directory this build did not make is never touched
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    r = _bash(_prelude(tmp_path) + make + 'step s3 %s mk %s\n' % (foreign, foreign))
    assert r.returncode != 0 and "not made by this build" in r.stderr and foreign.exists()
    # resumable steps keep their partial output (derive-colsplit4, ringcopy resume themselves)
    keep = tmp_path / "experts"
    r = _bash(_prelude(tmp_path) + 'half() { mkdir -p "$1"; exit 4; }\nRESUMABLE=1 step s4 %s half %s\n' % (keep, keep))
    r = _bash(_prelude(tmp_path) + 'ok() { test -d "$1"; }\nRESUMABLE=1 step s4 %s ok %s\n' % (keep, keep))
    assert r.returncode == 0 and keep.exists() and "removing" not in r.stderr


# ---- host_tools ---------------------------------------------------------------------------------------------------
def _blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_verify_checkpoint_checks_sizes_ids_and_subsets(tmp_path):
    files = {"config.json": b"{}", "inference/engram.py": b"print(1)\n", "model-00001-of-00002.safetensors": b"A" * 64}
    man = {}
    for rel, data in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
        man[rel] = {"oid": _blob_oid(data), "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest() if rel.endswith(".safetensors") else None}
    assert ht.verify_checkpoint(tmp_path, man)["problems"] == []
    (tmp_path / "inference/engram.py").write_bytes(b"print(2)\n")
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"B" * 64)  # same size: full pass hashes no shard
    res = ht.verify_checkpoint(tmp_path, man)
    assert len(res["problems"]) == 1 and "engram.py: oid" in res["problems"][0]
    sub = ht.verify_checkpoint(tmp_path, man, only=["model-00001-of-00002.safetensors"])
    assert len(sub["problems"]) == 1 and "sha256" in sub["problems"][0]
    man["missing.txt"] = {"oid": "0" * 40, "size": 1, "sha256": None}
    assert "missing.txt: missing" in ht.verify_checkpoint(tmp_path, man)["problems"]


def _stage(tmp_path: Path, rank: int = 1) -> Path:
    stage = tmp_path / ("stages/rank%d" % rank)
    pack = os.urandom(4096)
    (stage / "model/resident").mkdir(parents=True)
    (stage / "model/resident/resident.pack").write_bytes(pack)
    (stage / "model/resident/index.json").write_text(json.dumps({
        "pack_relative_path": "resident.pack", "pack_bytes": len(pack), "pack_sha256": hashlib.sha256(pack).hexdigest()}))
    (stage / ("model/experts/rank%d" % rank)).mkdir(parents=True)
    (stage / ("model/experts/rank%d/experts.pack" % rank)).write_bytes(b"")  # placeholder
    (stage / ("model/experts/rank%d/index.json" % rank)).write_text(json.dumps({"pack_bytes": 9, "pack_sha256": "e" * 64}))
    for rel in ("control.json", "model/plan.json", "model/model.index.json", "tp4-profile.json", "mounts.json"):
        (stage / rel).write_text(json.dumps({"rel": rel, "tp_rank": rank}))
    (stage / "binding.json").write_text("{}")
    (stage / "activation.json").write_text('{"a": 1}')
    (stage / "dspark/model").mkdir(parents=True)
    (stage / "dspark/model/plan.json").write_text("{}")
    (stage / "dspark/binding.json").write_text("{}")
    return stage


def test_stage_files_leave_bindings_and_the_adopted_drafter_to_the_destination(tmp_path):
    stage = _stage(tmp_path)
    rels = {str(p.relative_to(stage)) for p in ht.stage_files(stage)}
    assert "binding.json" not in rels and "activation.json" not in rels and "dspark/binding.json" not in rels
    assert "dspark/model/plan.json" in rels and "model/experts/rank1/experts.pack" in rels
    assert not any(r.startswith("dspark/") for r in {str(p.relative_to(stage)) for p in
                                                     ht.stage_files(stage, skip_adopted=True)})


def test_ship_manifest_takes_recorded_pack_digests(tmp_path, monkeypatch):
    stage = _stage(tmp_path)
    monkeypatch.setattr(ht, "LARGE", 1024)
    pack = stage / "model/resident/resident.pack"
    index = json.loads((stage / "model/resident/index.json").read_text())
    shard = tmp_path / "ckpt/model-00047-of-00048.safetensors"
    shard.parent.mkdir()
    shard.write_bytes(b"S" * 2048)
    known = {"model-00047-of-00048.safetensors": {"size": 2048, "sha256": "f" * 64, "oid": "x"}}
    hashed = []
    monkeypatch.setattr(ht, "file_hash", lambda p, kind="sha256": hashed.append(str(p)) or "h" * 64)
    out = ht.ship_manifest(ht.stage_files(stage, skip_adopted=True) + [shard], known, tmp_path / "ckpt", log=lambda m: None)
    assert out[str(pack)[1:]] == {"size": 4096, "oid": "", "sha256": index["pack_sha256"]}
    assert out[str(shard)[1:]]["sha256"] == "f" * 64
    assert str(pack) not in hashed and str(shard) not in hashed and str(stage / "control.json") in hashed
    assert all(not k.startswith("/") for k in out)


def test_view_and_reference_checks(tmp_path):
    stage = _stage(tmp_path, rank=2)
    view = tmp_path / "views/rank2"
    act = tmp_path / "remote-activation.json"
    act.write_text('{"remote": true}')
    written = ht.write_view(stage, 2, view, act)
    assert len(written) == 6 and (view / "activation.json").read_text() == '{"remote": true}'
    assert ht.write_view(stage, 2, view, act) == []  # equal files are kept
    act.write_text('{"remote": false}')
    with pytest.raises(ht.ToolError, match="refusing to overwrite"):
        ht.write_view(stage, 2, view, act)
    ref = mp.reference()
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"pack_bytes": mp.EXPERT_PACK, "pack_sha256": ref["ranks"][3]["expert_pack"]["sha256"]}))
    assert ht.check_reference(ref, 3, experts=index) == ["rank 3 expert pack %s = reference"
                                                        % ref["ranks"][3]["expert_pack"]["sha256"]]
    with pytest.raises(ht.ToolError, match="differs from the 4-Spark reference"):
        ht.check_reference(ref, 2, experts=index)


def test_mount_args_check_sources(tmp_path):
    stage = tmp_path / "rank0"
    stage.mkdir()
    payload = tmp_path / "experts.pack"
    payload.write_bytes(b"x" * 10)
    (stage / "mounts.json").write_text(json.dumps({"mounts": [
        {"target": "model/experts/rank0/experts.pack", "source": str(payload), "bytes": 10}]}))
    assert ht.mount_args(stage) == ["type=bind,src=%s,dst=%s/model/experts/rank0/experts.pack,readonly" % (payload, stage)]
    payload.write_bytes(b"x")
    with pytest.raises(ht.ToolError, match="another size"):
        ht.mount_args(stage)


def test_report_and_digest_check(tmp_path):
    stage = _stage(tmp_path, rank=0)
    row = ht.report_unit("s0r0", stage)
    ref = mp.reference()
    row.update(resident_pack_sha256=ref["ranks"][0]["resident_pack"]["sha256"],
               expert_pack_sha256=ref["ranks"][0]["expert_pack"]["sha256"], host="h")
    pl = plan_of(variant(4), overrides={"dspark": False})
    report = mp.digest_report(pl, [row])
    assert report["pass"] and report["units"][0]["checks"] == {"expert_pack": True, "resident_pack": True, "bound": True}
    row["expert_pack_sha256"] = "0" * 64
    assert not mp.digest_report(pl, [row])["pass"]
    assert "DIFFERS" in mp.render_report(mp.digest_report(pl, [row]))


# ---- ringcopy -------------------------------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ringcopy_serves_only_the_manifest_and_never_overwrites(tmp_path):
    src = tmp_path / "src/home/op/stages/rank1"
    src.mkdir(parents=True)
    a, b = os.urandom(1 << 20), b"secret"
    (src / "a.pack").write_bytes(a)
    (src / "other").write_bytes(b)
    man = {str(src / "a.pack")[1:].replace(str(tmp_path / "src")[1:] + "/", ""): {
        "size": len(a), "oid": "", "sha256": hashlib.sha256(a).hexdigest()}}
    rel = next(iter(man))
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(man))
    port = _free_port()
    server = subprocess.Popen([sys.executable, str(RINGCOPY), "serve", "--root", str(tmp_path / "src"), "--bind",
                               "127.0.0.1:%d" % port, "--allow", str(mpath), "--lifetime", "60"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(0.5)
        dest = tmp_path / "dest"
        fetch = [sys.executable, str(RINGCOPY), "fetch", "--manifest", str(mpath), "--dest", str(dest), "--server",
                 "127.0.0.1:%d" % port, "--streams", "2", "--state", str(tmp_path / "state.json")]
        r = subprocess.run(fetch, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        assert (dest / rel).read_bytes() == a and not (dest / rel).with_name("a.pack.partial").exists()
        # a path outside the manifest is refused by the server (answers as missing)
        bad = {rel.replace("a.pack", "other"): {"size": len(b), "oid": "", "sha256": hashlib.sha256(b).hexdigest()}}
        (tmp_path / "bad.json").write_text(json.dumps(bad))
        r = subprocess.run(fetch[:4] + [str(tmp_path / "bad.json")] + fetch[5:-2] + ["--state", str(tmp_path / "s2.json"), "--wait", "1"],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode != 0 and not (dest / rel.replace("a.pack", "other")).exists()
        # an equal file already in place is accepted without a transfer; a differing one is never replaced
        r = subprocess.run(fetch[:-1] + [str(tmp_path / "s3.json")], capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stdout
        (dest / rel).write_bytes(b"x" * len(a))
        r = subprocess.run(fetch[:-1] + [str(tmp_path / "s4.json")], capture_output=True, text=True, timeout=30)
        assert r.returncode != 0 and "refusing to overwrite" in r.stdout
        assert (dest / rel).read_bytes() == b"x" * len(a)
    finally:
        server.kill()


# ---- executor (fake ssh) ---------------------------------------------------------------------------------------
def test_executor_runs_waves_over_ssh_and_stops_at_the_first_failure(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "calls"
    (bindir / "ssh").write_text("#!/bin/bash\nhost=${@: -2:1}\necho \"$host ${@: -1}\" >> %s\ncat > /dev/null\n"
                                "case \"${@: -1}\" in *fail-here*) exit 7;; esac\n"
                                "[ \"$host\" = null@spark-33bb ] && [ -n \"$FAIL_33BB\" ] && exit 5\nexit 0\n" % calls)
    (bindir / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (bindir, os.environ["PATH"]))
    cluster = mc.validate(variant(4))
    pl = mp.plan(cluster, mp.options(cluster), tree="t" * 40)
    runner = mp.Runner(cluster, pl, tmp_path / "build-packages.log", out=open(os.devnull, "w"))
    assert runner.execute(only=["preflight"]) == 0
    lines = calls.read_text().splitlines()
    assert sorted(line.split()[0] for line in lines) == sorted("null@" + h for h in pl["layout"]["hosts"])
    assert all(line.endswith("bash -s") for line in lines)
    calls.unlink()
    monkeypatch.setenv("FAIL_33BB", "1")
    assert runner.execute(only=["preflight", "checkpoint"]) == 1  # 33bb's preflight fails: wave 2 never starts
    assert not any("bc70 bash -s" in l and "checkpoint" in l for l in calls.read_text().splitlines())
    log = (tmp_path / "build-packages.log").read_text()
    assert "FAILED preflight@spark-33bb" in log and "rerun the same command to resume" in log


def test_package_scripts_name_no_host_or_path_of_ours():
    import re
    pattern = re.compile(r"spark-[0-9a-f]{4}\b|/home/null|null@|100\.64\.|10\.10\.\d+\.\d+|wlP9s9|rocep")
    for path in (TP4 / "mirage_packages.py", TP4 / "packages/host_tools.py", TP4 / "packages/ringcopy.py",
                 TP4 / "packages/dspark_terms.py"):
        assert pattern.findall(path.read_text()) == [], path


def test_step_without_an_output_path(tmp_path):
    r = _bash(_prelude(tmp_path) + "RESUMABLE=1 step dl '' true\nRESUMABLE=1 step dl '' false\n")
    assert r.returncode == 0 and "dl: done (kept)" in r.stderr, r.stderr


def test_ours_takes_the_defaults_and_is_refused_as_a_build_target():
    cluster = mc.validate(ours())
    assert "literals_dir" not in cluster["packages"]  # generated from the checkpoint by default
    pl = mp.plan(cluster, mp.options(cluster), tree="t" * 40)
    pre = next(a for a in pl["actions"] if a["id"] == "preflight@spark-bc70")["script"]
    # the live overlay stage is a target path here: the preflight refuses unless this build made it
    assert "/home/null/tp4-overlay-1017-20261022/rank2 ] ||" in pre and "was not built by this build" in pre
    assert "import numpy, sympy, torch" in pre


def test_unpack_wheels_checks_the_pin_and_stays_inside(tmp_path):
    import zipfile
    wheel = tmp_path / "demo-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("demo/__init__.py", "VALUE = 7\n")
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    with pytest.raises(ht.ToolError, match="pinned"):
        ht.unpack_wheels(tmp_path / "bad", [(wheel, "0" * 64)])
    assert ht.unpack_wheels(tmp_path / "deps", [(wheel, sha)]) == [wheel.name]
    assert (tmp_path / "deps/demo/__init__.py").read_text() == "VALUE = 7\n"
    with pytest.raises(ht.ToolError, match="exists"):
        ht.unpack_wheels(tmp_path / "deps", [(wheel, sha)])
    evil = tmp_path / "evil.whl"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escape.py", "")
    with pytest.raises(ht.ToolError, match="unsafe"):
        ht.unpack_wheels(tmp_path / "e", [(evil, hashlib.sha256(evil.read_bytes()).hexdigest())])


def test_report_compares_the_literals_with_the_pins(tmp_path):
    ref = mp.reference()
    d = tmp_path / "literals"
    d.mkdir()
    files = {}
    for view, pin in ref["literals"].items():
        if pin["bytes"] < 1 << 20:  # the four Engram tables are committed fixtures with the pinned bytes
            data = (ROOT / "tests/fixtures/deepseek_v41_engram_hash" / pin["file"]).read_bytes()
        else:
            data = b"\0" * 16  # the RoPE table stands in with other bytes
        (d / pin["file"]).write_bytes(data)
        files[view] = {"file": pin["file"]}
    (d / "literals.json").write_text(json.dumps({"files": files, "rope_device": "cuda"}))
    got = ht.literal_digests(d)
    pl = plan_of(variant(4), overrides={"dspark": False})
    report = mp.digest_report(pl, [], got)
    checks = dict(report["literals"]["checks"])
    assert checks.pop("resident.rope.compressed") is False and all(checks.values()) and not report["pass"]
    assert "compressed=DIFFERS" in mp.render_report(report) and "token_map=ok" in mp.render_report(report)


def test_official_token_map_needs_tokenizers_not_transformers(tmp_path):
    """OfficialTokenizerView gives the official build_compressed_token_map what it reads (no transformers)."""
    tokenizers = pytest.importorskip("tokenizers")
    from runtime.experiments.deepseek_v41.full_target_build.build_package import OfficialTokenizerView
    from tokenizers import Tokenizer, models, decoders, pre_tokenizers
    tok = Tokenizer(models.BPE(vocab={"a": 0, "b": 1, "ab": 2}, merges=[("a", "b")]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|end|>"])
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    view = OfficialTokenizerView(path)
    assert len(view) == 4 and view.backend_tokenizer.id_to_token(3) == "<|end|>"
    assert view.backend_tokenizer.decode([3], skip_special_tokens=False) == "<|end|>"
    # The real checkpoint (opt-in: MIRAGE_V41_1017_SOURCE with tokenizer.json + inference/engram.py):
    # the official function over this view reproduces the pinned token map byte for byte.
    source = os.environ.get("MIRAGE_V41_1017_SOURCE")
    if not source:
        return
    import importlib.util
    import struct
    import types
    stubs = {}
    for name in ("torch", "numpy", "sympy"):  # module-level imports of engram.py the token map never uses
        if name not in sys.modules:
            stubs[name] = sys.modules[name] = types.ModuleType(name)
    if "torch" in stubs:
        stubs["torch"].nn = types.SimpleNamespace(Module=object)
        stubs["torch"].inference_mode = lambda *a, **k: (lambda f: f)
        stubs["torch"].Tensor = object
    if "sympy" in stubs:
        stubs["sympy"].isprime = None
    try:
        spec = importlib.util.spec_from_file_location("official_engram_test", Path(source) / "inference/engram.py")
        engram = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engram)
        lookup, size = engram.build_compressed_token_map(OfficialTokenizerView(Path(source) / "tokenizer.json"))
    finally:
        for name in stubs:
            del sys.modules[name]
    payload = struct.pack("<%di" % len(lookup), *lookup)
    assert (len(lookup), size) == (129_280, 99_092)
    assert payload == (ROOT / "tests/fixtures/deepseek_v41_engram_hash/token_map.i32").read_bytes()


def test_executor_streams_lines_and_thins_block_progress(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "ssh").write_text("#!/bin/bash\ncat > /dev/null\nfor i in $(seq 1 1100); do "
                                "echo '{\"blocks_done\": '$i', \"blocks\": 1100}' >&2; done\necho tail-line\n")
    (bindir / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (bindir, os.environ["PATH"]))
    cluster = mc.validate(variant(1))
    pl = mp.plan(cluster, mp.options(cluster), tree="t" * 40)
    runner = mp.Runner(cluster, pl, tmp_path / "build-packages.log", out=open(os.devnull, "w"))
    assert runner.execute(only=["experts"]) == 0
    log = (tmp_path / "build-packages.log").read_text()
    assert log.count("blocks_done") == 1100 // mp.PROGRESS_EVERY and "tail-line" in log


def test_unbound_report_says_so():
    pl = plan_of(variant(2), overrides={"dspark": False})
    ref = mp.reference()
    row = {"unit": "s0r2", "host": "spark-33bb", "tp_rank": 2, "model_index_sha256": "a" * 64,
           "activation_sha256": None, "binding_sha256": None,
           "resident_pack_sha256": ref["ranks"][2]["resident_pack"]["sha256"],
           "expert_pack_sha256": ref["ranks"][2]["expert_pack"]["sha256"]}
    report = mp.digest_report(pl, [row])
    assert not report["pass"] and not report["units"][0]["checks"]["bound"]


# ---- the source tree: one upload, then the ring ----------------------------------------------------------------------
def test_source_tree_goes_up_once_then_follows_the_serve_copy_tree():
    pl = plan_of(variant(4))
    src = [a for a in pl["actions"] if a["id"].startswith("src")]
    assert [a["id"] for a in src] == [
        "src@spark-bc70",
        "src-serve-spark-33bb@spark-bc70", "src@spark-33bb", "src-stop-spark-33bb@spark-bc70",
        "src-serve-spark-c4e4@spark-bc70", "src@spark-c4e4", "src-stop-spark-c4e4@spark-bc70",
        "src-serve-spark-2a59@spark-c4e4", "src@spark-2a59", "src-stop-spark-2a59@spark-c4e4"]
    streams = [a for a in src if a["kind"] == "stream"]
    # exactly one archive upload from the operator (to the build machine); the others get ringcopy.py (stdin)
    assert [(a["host"], a["payload"]) for a in streams] == [("spark-bc70", "archive")] + [
        (h, mp.RINGCOPY) for h in ("spark-33bb", "spark-c4e4", "spark-2a59")]
    assert all(a["serial"] and a["wave"] == 1 for a in src)
    by = {a["id"]: a for a in src}
    assert "--server 10.10.14.41:47820" in by["src@spark-2a59"]["remote"]  # from c4e4, its serve-copy parent
    assert "--bind 10.10.14.41:47820" in by["src-serve-spark-2a59@spark-c4e4"]["script"]
    # a relay keeps this run's archive to serve the next hop; a leaf only needs the tree
    assert "if tree_ok && tar_ok; then" in by["src@spark-c4e4"]["remote"]
    assert "if tree_ok; then cat" in by["src@spark-33bb"]["remote"]
    tree = "0123456789abcdef" * 2
    assert all(("printf %%s %s > \"$S.part/.tree\"" % tree) in a["remote"] for a in streams)
    out = mp.render_plan(pl, commands=True)
    assert out.count("git archive") == 1 and out.count("git cat-file blob 0123456789ab:%s" % mp.RINGCOPY) == 3
    assert ids(plan_of(variant(1)), "src") == ["src@spark-bc70"]


def _src_world(tmp_path: Path) -> Path:
    """Hosts as directories (/home/null -> FAKE_ROOT/<host>), ring addresses -> localhost; stream stdin recorded."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "ssh").write_text(r'''#!/bin/bash
while [ "${1:-}" = -o ]; do shift 2; done
host=${1#*@}; cmd=$2; root=$FAKE_ROOT/$host; mkdir -p "$root"
fix() { sed -e "s#/home/null#$root#g" -E -e 's/10\.10\.[0-9]+\.[0-9]+/127.0.0.1/g'; }
if [ "$cmd" = "bash -s" ]; then fix | bash -s; exit; fi  # stdin, as on a host (pkill -f sees no script)
n=$(ls "$FAKE_ROOT"/stdin.* 2>/dev/null | wc -l)
cmd=$(printf '%s' "$cmd" | fix)
tee "$FAKE_ROOT/stdin.$(printf %03d "$n").$host" | bash -c "$cmd"
''')
    (bindir / "ssh").chmod(0o755)
    hosts = tmp_path / "hosts"
    hosts.mkdir()
    os.environ["FAKE_ROOT"] = str(hosts)
    os.environ["PATH"] = "%s:%s" % (bindir, os.environ["PATH"])
    return hosts


def _fake_archive(stamp: int) -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in ((mp.RINGCOPY, RINGCOPY.read_bytes()), ("marker.txt", b"tree contents\n")):
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), stamp  # git archive of a tree stamps the time
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_source_tree_relays_over_the_ring_and_is_idempotent(tmp_path, monkeypatch):
    """The plan's src actions run for real: fake ssh into per-host directories, ringcopy.py over localhost."""
    monkeypatch.setenv("PATH", os.environ["PATH"])  # restored after the test
    monkeypatch.setenv("FAKE_ROOT", "")
    hosts = _src_world(tmp_path)
    tree = "0123456789abcdef" * 2
    archives = [_fake_archive(1_700_000_000), _fake_archive(1_700_000_999)]
    assert archives[0] != archives[1]
    monkeypatch.setattr(mp, "_tree_file", lambda t, path: (ROOT / path).read_bytes())
    pl = plan_of(variant(4), overrides={"port": _free_port()})
    work = pl["layout"]["work"].replace("/home/null/", "")
    src = "%s/src-%s" % (work, tree[:12])
    order = ["spark-bc70", "spark-33bb", "spark-c4e4", "spark-2a59"]

    def run(k: int, code: int = 0) -> str:
        monkeypatch.setattr(mp, "_archive", lambda t: archives[k])
        log = tmp_path / ("run%d.log" % k)
        for f in hosts.glob("stdin.*"):
            f.unlink()
        got = mp.Runner(mc.validate(variant(4)), pl, log, out=open(os.devnull, "w")).execute(only=["src"])
        assert got == code, log.read_text()[-3000:]
        return log.read_text()

    def leftovers(h: str) -> list:
        return sorted(p.name for p in (hosts / h / work).glob("src-%s-*" % tree[:12]))

    text = run(0)
    sha = hashlib.sha256(archives[0]).hexdigest()
    sent = sorted(hosts.glob("stdin.*"))
    # one upload of the archive from this machine (to the build machine); ringcopy.py (~10 KB) to the others
    assert [p.name.split(".", 2)[2] for p in sent] == order
    assert sent[0].read_bytes() == archives[0] and all(p.read_bytes() == RINGCOPY.read_bytes() for p in sent[1:])
    for h in order:
        d = hosts / h / src
        assert (d / ".tree").read_text() == tree and (d / "marker.txt").read_text() == "tree contents\n", h
        assert json.loads((hosts / h / ("%s-%s.json" % (src, sha[:12]))).read_text()) == {
            "src-%s-%s.tar.gz" % (tree[:12], sha[:12]): {"size": len(archives[0]), "oid": "", "sha256": sha}}
    assert text.count("unpacked (tree %s, archive sha256 %s)" % (tree, sha)) == 4
    assert text.count("ok src-%s-%s.tar.gz" % (tree[:12], sha[:12])) == 3  # ringcopy verified each arrival
    # 2a59 fetched from c4e4 (its serve-copy parent), which kept the archive to serve it
    assert (hosts / "spark-c4e4" / ("%s-%s.tar.gz" % (src, sha[:12]))).read_bytes() == archives[0]

    # rerun: same tree, new archive bytes (the time stamp): nothing unpacks, leaves fetch nothing, the relay
    # (c4e4) fetches this run's archive to serve 2a59; the older archive files are removed
    text = run(1)
    sha1 = hashlib.sha256(archives[1]).hexdigest()
    assert "unpacked" not in text and text.count("kept (tree %s)" % tree) == 4
    assert text.count("ok src-%s-%s.tar.gz" % (tree[:12], sha1[:12])) == 1
    new = "src-%s-%s." % (tree[:12], sha1[:12])
    assert leftovers("spark-bc70") == [new + "json", new + "tar.gz"]
    assert leftovers("spark-c4e4") == [new + "json", new + "tar.gz", new + "verified.json"]
    assert leftovers("spark-33bb") == [new + "json"]

    # a host whose src-<tree12> holds another tree is refused, never replaced (the build machine: the first
    # action, so no server is left running)
    (hosts / "spark-bc70" / src / ".tree").write_text("f" * 40)
    text = run(1, code=1)
    assert "exists with another tree" in text and "FAILED src@spark-bc70" in text
    assert (hosts / "spark-bc70" / src / ".tree").read_text() == "f" * 40
