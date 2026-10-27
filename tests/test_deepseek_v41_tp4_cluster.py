"""runtime/experiments/deepseek_v41/tp4/mirage_cluster.py: the one-file cluster description.

- topology derivation (M -> (hosts per stage, stages)) and rank placement, rejections with reasons;
- validation errors name the field;
- our cluster file (ops/cluster.ours.json) renders ops/production.conf byte for byte, and every setting of the
  hand-written production conf it replaced (tests/fixtures/tp4_production_conf_before_cluster_file.conf) is
  unchanged; tp4-ring.env renders back to the file it was before templating;
- an older snapshot conf completed by `redeploy.sh complete-conf` equals the rendered conf in every setting;
- check/status/persist touch hosts only through `ssh`, which is faked here (no host access);
- every ops script parses (bash -n) and tp4_dry_run_test.sh passes.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.tp4 import mirage_cluster as mc

ROOT = Path(__file__).resolve().parents[1]
TP4 = ROOT / "runtime/experiments/deepseek_v41/tp4"
OURS = TP4 / "ops/cluster.ours.json"
PRODUCTION = TP4 / "ops/production.conf"
BEFORE_CONF = ROOT / "tests/fixtures/tp4_production_conf_before_cluster_file.conf"
BEFORE_RING = ROOT / "tests/fixtures/tp4_ring_env_before_cluster_file.env"
SCRIPTS = ["tp4.sh", "tp4_dry_run_test.sh", "host-tuning.sh", "ops/gate.sh", "ops/hold_gpu_locks.sh", "ops/traces.sh",
           "autoresearch/redeploy.sh"]


def conf_names(path: Path) -> list:
    return sorted(set(re.findall(r"(?m)^([A-Z_][A-Z0-9_]*)=", path.read_text())))


def ours() -> dict:
    return json.loads(OURS.read_text())


def star(machines: int, user: str = "op") -> dict:
    """A synthetic cluster: per stage, rank 0's machine is cabled to the other machines of its stage."""
    m, p = mc.topology(machines)
    ms = [{"host": "node%d" % i, "ports": []} for i in range(machines)]
    for s in range(p):
        lead = s * m
        for k in range(1, m):
            f = lead + k
            net = "10.%d.%d" % (s, k)
            ms[lead]["ports"].append({"iface": "eth%d" % k, "address": net + ".1/24", "peer": "node%d" % f})
            ms[f]["ports"].append({"iface": "eth0", "address": net + ".2/24", "peer": "node%d" % lead})
    for s in range(1, p):  # stage leaders cabled in a chain, so the serve copy reaches every stage
        a, b = (s - 1) * m, s * m
        ms[a]["ports"].append({"iface": "eth9", "address": "10.99.%d.1/24" % s, "peer": "node%d" % b})
        ms[b]["ports"].append({"iface": "eth8", "address": "10.99.%d.2/24" % s, "peer": "node%d" % a})
    return {"schema": mc.SCHEMA, "name": "demo", "ssh_user": user, "image": "mirage:demo", "machines": ms,
            "network": {"session_port": 20000, "nccl_bootstrap_iface": "eno1", "nccl_ib_hca": ["mlx5_0"]},
            "paths": {"checkpoint": "/data/DeepSeek-V4.1-Flash-1017", "work_root": "/srv/mirage"},
            "nccl": {"lib_sha256": "0" * 64},
            "frontend": {"listen": "0.0.0.0:8080", "api_key_file": "/srv/mirage/api-key"}}


def errors(doc: dict) -> str:
    with pytest.raises(mc.ClusterError) as e:
        mc.validate(doc)
    return str(e.value)


# ---- topology ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("machines,expected", [(1, (1, 1)), (2, (2, 1)), (3, (1, 3)), (4, (4, 1)), (8, (4, 2)),
                                               (12, (4, 3))])
def test_topology_follows_the_plan(machines, expected):
    assert mc.topology(machines) == expected


@pytest.mark.parametrize("machines", [5, 6, 7, 9, 10])
def test_other_machine_counts_are_rejected_with_the_reason(machines):
    with pytest.raises(mc.ClusterError, match="not supported.*1, 2, 3 and multiples of 4.*wo_a"):
        mc.topology(machines)


@pytest.mark.parametrize("bad", [0, -4, True, "4"])
def test_machine_count_must_be_a_positive_integer(bad):
    with pytest.raises(mc.ClusterError, match="positive integer"):
        mc.topology(bad)


def test_placement_hosts_four_virtual_ranks_per_stage():
    assert mc.placement(1) == [[0, 0, 0, 0]]
    assert mc.placement(2) == [[0, 0, 1, 1]]
    assert mc.placement(3) == [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]]
    assert mc.placement(4) == [[0, 1, 2, 3]]
    assert mc.placement(8) == [[0, 1, 2, 3], [4, 5, 6, 7]]


# ---- our cluster == production -----------------------------------------------------------------------------------
def test_ours_renders_production_conf_byte_for_byte():
    cluster = mc.load(OURS)
    assert cluster["topology"] == (4, 1)
    assert mc.render_conf(cluster, 0) == PRODUCTION.read_text()


def test_ours_keeps_every_setting_of_the_hand_written_production_conf(tmp_path):
    names = conf_names(BEFORE_CONF)
    assert len(names) == 23
    rendered = tmp_path / "stage0.conf"
    mc.render(mc.load(OURS), tmp_path)
    before, after = mc.conf_values(BEFORE_CONF, names), mc.conf_values(rendered, names)
    assert {n: after[n] for n in names} == before
    # the literal {rank} the serve expands per rank survives rendering
    assert "MIRAGE_V41_DSPARK_ACTIVATION=/home/null/tp4-dspark-h8/rank{rank}/dspark/activation.json" in after["EXTRA_RANK_ENV"]
    assert after["LEADER_ADDR"] == ["-", "10.10.12.11", "10.10.12.11", "10.10.14.11"]
    assert after["FOLLOWER_ADDR"] == ["-", "10.10.12.21", "10.10.23.31", "10.10.14.41"]


def test_ours_ops_settings_equal_the_former_script_literals():
    c = mc.conf_values(PRODUCTION, ["SSH_USER", "BUILD_HOST", "BUILD_TREE", "GPU_LOCK", "GATES_DIR", "SNAPSHOT_DIR",
                                    "PERSIST_DIR", "TARGET_STAGES", "TARGET_WORK_DIR", "SERVE_COPY",
                                    "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_SUBNET_PREFIX_LEN",
                                    "PIPELINE_STAGES"])
    assert c == {
        "SSH_USER": "null", "BUILD_HOST": "spark-bc70", "BUILD_TREE": "/home/null/tp4-agents/main",
        "GPU_LOCK": "/home/null/tp4-agents/gpu.lock", "GATES_DIR": "/home/null/tp4-gates",
        "SNAPSHOT_DIR": "/home/null/mirage-tp4/snapshots", "PERSIST_DIR": "/home/null/tp4-persist",
        "TARGET_STAGES": "/home/null/tp4-pkg/overlay/target-stages", "TARGET_WORK_DIR": "/home/null/tp4-release",
        # redeploy.sh's hand-written copy: bc70 serves on 23.31 + 34.31, 33bb and c4e4 fetch, c4e4 relays to 2a59
        "SERVE_COPY": ["spark-bc70 10.10.23.31 spark-33bb", "spark-bc70 10.10.34.31 spark-c4e4",
                       "spark-c4e4 10.10.14.41 spark-2a59"],
        "NCCL_SOCKET_IFNAME": "wlP9s9", "NCCL_IB_HCA": "=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1",
        "NCCL_IB_SUBNET_PREFIX_LEN": "24", "PIPELINE_STAGES": "1"}


def test_ring_env_renders_back_to_the_pre_template_file():
    c = mc.conf_values(PRODUCTION, list(mc.RING_ENV_KEYS))
    out = subprocess.run(["python3", str(TP4 / "mirage_cluster.py"), "ring-env", str(TP4 / "tp4-ring.env"),
                          "--nccl-ib-hca", c["NCCL_IB_HCA"], "--nccl-socket-ifname", c["NCCL_SOCKET_IFNAME"],
                          "--nccl-ib-subnet-prefix-len", c["NCCL_IB_SUBNET_PREFIX_LEN"]],
                         capture_output=True, text=True, check=True).stdout
    assert out == BEFORE_RING.read_text()


def test_old_snapshot_conf_completed_equals_the_rendered_conf(tmp_path):
    old = tmp_path / "snapshot-tp4.conf"
    old.write_text(BEFORE_CONF.read_text())
    r = subprocess.run(["bash", str(TP4 / "autoresearch/redeploy.sh"), "complete-conf", str(old)],
                       capture_output=True, text=True, env=dict(os.environ, CONF=str(PRODUCTION)))
    assert r.returncode == 0, r.stderr
    names = conf_names(PRODUCTION)
    assert mc.conf_values(old, names) == mc.conf_values(PRODUCTION, names)
    # a complete conf is left as it is
    again = old.read_text()
    subprocess.run(["bash", str(TP4 / "autoresearch/redeploy.sh"), "complete-conf", str(old)], check=True,
                   capture_output=True, env=dict(os.environ, CONF=str(PRODUCTION)))
    assert old.read_text() == again


# ---- validation ------------------------------------------------------------------------------------------------
def test_minimal_cluster_takes_paths_under_work_root():
    cluster = mc.validate(star(4))
    st = cluster["stages"][0]
    assert st["paths"]["release_dir"] == "/srv/mirage/release/demo"
    assert st["paths"]["stages"][3] == "/srv/mirage/stages/demo/rank3"
    assert st["paths"]["tokenizer"] == "/data/DeepSeek-V4.1-Flash-1017/tokenizer.json"
    assert st["leader_addr"] == ["-", "10.0.1.1", "10.0.2.1", "10.0.3.1"]
    assert st["follower_addr"] == ["-", "10.0.1.2", "10.0.2.2", "10.0.3.2"]
    conf = mc.render_conf(cluster, 0)
    assert "spark" not in conf and "/home/null" not in conf
    assert "SERVE_COPY=('node0 10.0.1.1 node1' 'node0 10.0.2.1 node2' 'node0 10.0.3.1 node3')" in conf
    assert "CURRENT_CONTAINERS=()" in conf


def test_eight_machines_render_two_pipeline_stage_groups(tmp_path):
    cluster = mc.validate(star(8))
    written = mc.render(cluster, tmp_path)
    assert [p.name for p in written] == ["topology.json", "stage0.conf", "stage1.conf"]
    s0 = mc.conf_values(tmp_path / "stage0.conf", ["GENERATION", "HOSTS", "PORT", "PIPELINE_STAGES", "PIPELINE_STAGE",
                                                  "UNIT", "RELEASE_DIR"])
    s1 = mc.conf_values(tmp_path / "stage1.conf", ["GENERATION", "HOSTS", "PORT", "PIPELINE_STAGE", "UNIT"])
    assert s0 == {"GENERATION": "demo-s0", "HOSTS": ["node0", "node1", "node2", "node3"], "PORT": "20000",
                  "PIPELINE_STAGES": "2", "PIPELINE_STAGE": "0", "UNIT": "mirage-demo-s0.service",
                  "RELEASE_DIR": "/srv/mirage/release/demo-s0"}
    assert s1 == {"GENERATION": "demo-s1", "HOSTS": ["node4", "node5", "node6", "node7"], "PORT": "20002",
                  "PIPELINE_STAGE": "1", "UNIT": "mirage-demo-s1.service"}
    topo = json.loads((tmp_path / "topology.json").read_text())
    assert (topo["hosts_per_stage"], topo["stages"], topo["launchable_by_tp4_sh"]) == (4, 2, False)
    # tp4.sh refuses a pipeline stage before any host command (plan A2)
    r = subprocess.run(["bash", str(TP4 / "tp4.sh"), str(tmp_path / "stage1.conf"), "status"], capture_output=True,
                       text=True, env=dict(os.environ, PATH="/nonexistent-ssh:" + os.environ["PATH"]))
    assert r.returncode == 2 and "plan A2" in r.stderr


@pytest.mark.parametrize("machines", [1, 2, 3])
def test_virtual_rank_topologies_validate_but_do_not_render_a_launch_conf(machines, tmp_path):
    doc = star(4)
    doc["machines"] = doc["machines"][:machines]
    for m in doc["machines"]:
        m["ports"] = []
    if machines == 2:  # one cable between the two
        doc["machines"][0]["ports"] = [{"iface": "eth1", "address": "10.1.0.1/24", "peer": "node1"}]
        doc["machines"][1]["ports"] = [{"iface": "eth0", "address": "10.1.0.2/24", "peer": "node0"}]
    if machines == 3:
        doc["machines"][0]["ports"] = [{"iface": "eth1", "address": "10.1.0.1/24", "peer": "node1"}]
        doc["machines"][1]["ports"] = [{"iface": "eth0", "address": "10.1.0.2/24", "peer": "node0"},
                                       {"iface": "eth1", "address": "10.2.0.1/24", "peer": "node2"}]
        doc["machines"][2]["ports"] = [{"iface": "eth0", "address": "10.2.0.2/24", "peer": "node1"}]
    cluster = mc.validate(doc)
    assert cluster["topology"] == mc.topology(machines)
    with pytest.raises(mc.ClusterError, match="virtual TP4 ranks.*plan A3"):
        mc.render(cluster, tmp_path)
    topo = json.loads((tmp_path / "topology.json").read_text())
    assert topo["virtual_ranks_per_host"] == 4 // mc.topology(machines)[0]


def test_validation_names_each_problem():
    doc = star(4)
    doc["schema"] = "mirage.cluster.v0"
    doc["colour"] = "blue"
    doc["machines"][1]["ports"][0]["address"] = "10.0.1.2"  # no prefix
    doc["paths"]["work_root"] = "srv"
    doc["frontend"]["listen"] = "8080"
    doc["nccl"]["lib_sha256"] = "abc"
    msg = errors(doc)
    for want in ("schema: must be 'mirage.cluster.v1'", "cluster: unknown key 'colour'",
                 "machines[1].ports[0].address", "needs a prefix length", "paths.work_root",
                 "frontend.listen: must be ADDRESS:PORT", "nccl.lib_sha256"):
        assert want in msg, (want, msg)


def test_rejects_six_machines_as_a_topology_error():
    doc = star(4)
    doc["machines"] += [{"host": "node4"}, {"host": "node5"}]
    assert "6 machines: not supported" in errors(doc)


def test_one_ended_cable_and_unknown_peer_are_errors():
    doc = star(4)
    doc["machines"][3]["ports"] = []
    assert "node3 lists no port back to node0" in errors(doc)
    doc = star(4)
    doc["machines"][0]["ports"][0]["peer"] = "node9"
    assert "'node9' is not a machine name" in errors(doc)


def test_unreachable_follower_needs_a_relay():
    doc = ours()
    del doc["network"]["relays"]
    assert "spark-bc70 has no ring cable to rank 0's spark-2a59; add network.relays" in errors(doc)
    doc = ours()
    doc["network"]["relays"] = {"spark-bc70": "spark-c4e4"}
    cluster = mc.validate(doc)  # c4e4 is cabled to both 2a59 and bc70: the other way round the ring
    assert cluster["stages"][0]["leader_addr"][2] == "10.10.14.11"
    assert cluster["stages"][0]["follower_addr"][2] == "10.10.34.31"


def test_serve_copy_is_checked_and_derived():
    doc = ours()
    doc["network"]["serve_copy"] = [["spark-33bb", "spark-2a59"]]
    assert "spark-33bb has no copy yet" in errors(doc)
    doc["network"]["serve_copy"] = [["spark-bc70", "spark-2a59"]]
    assert "share no ring cable" in errors(doc)
    doc["network"]["serve_copy"] = [["spark-bc70", "spark-33bb"]]
    assert "never reaches" in errors(doc)
    del doc["network"]["serve_copy"]
    assert mc.validate(doc)["serve_copy"] == [("spark-bc70", "10.10.23.31", "spark-33bb"),
                                              ("spark-bc70", "10.10.34.31", "spark-c4e4"),
                                              ("spark-33bb", "10.10.12.21", "spark-2a59")]


def test_path_placeholders_are_checked():
    doc = star(4)
    doc["paths"]["release_dir"] = "{work_root}/{model}/release"
    assert "unknown placeholder(s) {model}" in errors(doc)
    doc = star(4)
    doc["paths"]["stage_dir"] = "{work_root}/stages"
    assert "must contain {rank}" in errors(doc)


def test_duplicate_machine_names_and_shared_stage_hosts():
    doc = star(4)
    doc["machines"][2]["name"] = "node1"
    assert "name 'node1' appears more than once" in errors(doc)


def test_comments_are_ignored():
    doc = star(4)
    doc["_comment"] = "anything"
    doc["network"]["_comment"] = "x"
    mc.validate(doc)


# ---- host commands through a fake ssh ---------------------------------------------------------------------------------
def fake_ssh(tmp_path: Path, reply: str) -> dict:
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log = tmp_path / "ssh.log"
    (bin_ / "ssh").write_text("#!/bin/bash\nwhile [ \"${1:-}\" = -o ]; do shift 2; done\n"
                              "printf '%s\\t%s\\n' \"$1\" \"$2\" >> " + str(log) + "\ncat >/dev/null\n"
                              "printf '%s\\n' " + json.dumps(reply) + "\n")
    (bin_ / "ssh").chmod(0o755)
    return {"env": dict(os.environ, PATH="%s:%s" % (bin_, os.environ["PATH"])), "log": log}


def run_cli(args, env):
    return subprocess.run(["python3", str(TP4 / "mirage_cluster.py")] + args, capture_output=True, text=True, env=env)


def test_check_probes_every_machine_over_ssh(tmp_path):
    ok = {"problems": [], "notes": [], "gpu": "NVIDIA GB10", "mem_total": 130_600_000_000,
          "mem_available": 100 * 2**30, "disk_free": 2**40, "docker": "28.0"}
    f = fake_ssh(tmp_path, json.dumps(ok))
    r = run_cli(["check", str(OURS)], f["env"])
    assert r.returncode == 0 and "check PASS" in r.stdout, r.stdout + r.stderr
    calls = [line.split("\t") for line in f["log"].read_text().splitlines()]
    assert [c[0] for c in calls] == ["null@spark-2a59", "null@spark-33bb", "null@spark-bc70", "null@spark-c4e4"]
    args = json.loads(shlex.split(calls[2][1])[2])
    assert args["ports"] == [
        {"iface": "enp1s0f0np0", "address": "10.10.34.31/24", "peer": "spark-c4e4", "peer_address": "10.10.34.41"},
        {"iface": "enp1s0f1np1", "address": "10.10.23.31/24", "peer": "spark-33bb", "peer_address": "10.10.23.21"}]
    assert args["needs_checkpoint"] is True and args["image"].startswith("sha256:c5cfdf9f")


def test_check_reports_host_problems(tmp_path):
    bad = {"problems": ["image sha256:x missing"], "notes": [], "gpu": None, "mem_total": 1, "mem_available": 1,
           "disk_free": 1, "docker": None}
    f = fake_ssh(tmp_path, json.dumps(bad))
    r = run_cli(["check", str(OURS)], f["env"])
    assert r.returncode == 1 and "PROBLEM image sha256:x missing" in r.stdout and "check FAIL" in r.stdout


def test_check_probe_script_compiles():
    compile(mc.CHECK_PY, "check_py", "exec")


def test_status_is_read_only(tmp_path):
    f = fake_ssh(tmp_path, "mirage-tp4-20261022-v1-r0 Up 2 hours")
    r = run_cli(["status", str(OURS)], f["env"])
    assert r.returncode == 0, r.stderr
    for _, command in (line.split("\t") for line in f["log"].read_text().splitlines()):
        assert re.match(r"^(docker ps -a --filter label=mirage\.tp4=tp4-20261022-v1|systemctl --user is-active)",
                        command), command


def test_validate_and_topology_cli():
    assert run_cli(["validate", str(OURS)], os.environ).returncode == 0
    r = run_cli(["topology", "8"], os.environ)
    assert json.loads(r.stdout) == {"machines": 8, "hosts_per_stage": 4, "stages": 2, "virtual_ranks_per_host": 1}
    r = run_cli(["topology", "6"], os.environ)
    assert r.returncode == 2 and "6 machines: not supported" in r.stderr


# ---- persistence ----------------------------------------------------------------------------------------------------
def test_persist_renders_autostart_and_unit_from_the_cluster(tmp_path):
    r = run_cli(["persist", str(OURS), "--out", str(tmp_path), "--install"], os.environ)
    assert r.returncode == 0, r.stderr
    script = (tmp_path / "tp4-autostart.sh").read_text()
    unit = (tmp_path / "mirage-tp4-20261022-v1.service").read_text()
    assert 'LINKS="10.10.12.11>10.10.12.21 10.10.12.11>10.10.23.31 10.10.14.11>10.10.14.41"' in script
    assert "exec /usr/bin/python3 -B /home/null/mirage-tp4/tp4-20261022-v1/frontend.py" in script
    assert "ExecStart=/bin/bash /home/null/tp4-persist/tp4-autostart.sh" in unit and "Restart=on-failure" in unit
    subprocess.run(["bash", "-n", str(tmp_path / "tp4-autostart.sh")], check=True)
    assert "ssh -o BatchMode=yes null@spark-2a59" in r.stdout and "systemctl --user enable" in r.stdout
    # a generic cluster: nothing of ours in the files
    files = mc.render_persist(mc.validate(star(4)))
    assert not any("spark" in t or "/home/null" in t for t in files.values())


def test_persist_apply_refuses_to_overwrite_a_differing_installed_file(tmp_path):
    f = fake_ssh(tmp_path, "#!/bin/bash\n# the live, hand-written autostart\n")
    r = run_cli(["persist", str(OURS), "--out", str(tmp_path / "p"), "--install", "--apply"], f["env"])
    assert r.returncode == 1 and "differs from the rendered file" in r.stderr
    commands = [line.split("\t")[1] for line in f["log"].read_text().splitlines()]
    assert all(c.startswith("cat ") and "|| true" in c for c in commands), commands


# ---- scripts ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse(script):
    subprocess.run(["bash", "-n", str(TP4 / script)], check=True)


def test_example_cluster_validates_and_names_nothing_of_ours(tmp_path):
    example = TP4 / "ops/cluster.example.json"
    cluster = mc.load(example)
    assert cluster["topology"] == (4, 1)
    mc.render(cluster, tmp_path)
    c = mc.conf_values(tmp_path / "stage0.conf", ["LEADER_ADDR", "FOLLOWER_ADDR", "HOSTS"])
    assert c["FOLLOWER_ADDR"][2] == "192.168.23.3"  # rank 2 relayed through rank 1
    ours_ = re.compile(r"spark-[0-9a-f]{4}|/home/null|\bnull\b|100\.64\.|10\.10\.|18971\.|wlP9s9")
    for text in [example.read_text(), (tmp_path / "stage0.conf").read_text()]:
        assert not ours_.search(text), ours_.search(text)


def test_no_script_names_our_hosts_or_paths():
    pattern = re.compile(r"spark-[0-9a-f]{4}|/home/null|null@|100\.64\.|10\.10\.\d+\.\d+|18971|wlP9s9|rocep")
    files = SCRIPTS[:1] + SCRIPTS[2:] + ["tp4-ring.env", "autoresearch/harness.py", "autoresearch/probe.py",
                                        "autoresearch/seeded_identity_probe.py", "autoresearch/trace_prompts.py"]
    files += [str(p.relative_to(TP4)) for p in sorted((TP4 / "gates").glob("*.py"))]
    hits = [(f, m.group(0)) for f in files for m in pattern.finditer((TP4 / f).read_text())]
    assert hits == []


def test_dry_run_test_passes():
    r = subprocess.run(["bash", str(TP4 / "tp4_dry_run_test.sh")], capture_output=True, text=True)
    assert r.returncode == 0 and "tp4.sh dry run PASS" in r.stdout, r.stdout + r.stderr


def test_probes_take_the_endpoint_from_the_environment(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    key = tmp_path / "key"
    key.write_text("k\n")
    (release / "frontend-config.json").write_text(json.dumps(
        {"environment": {"MIRAGE_API_KEY": {"from_file": str(key)}}}))
    code = "import sys; sys.path.insert(0, %r); import ar_probe as p; print(p.RELEASE, p.HOST, p.PORT)" % str(
        TP4 / "gates")
    env = dict(os.environ, MIRAGE_TP4_RELEASE=str(release), MIRAGE_TP4_SERVER_ADDR="192.0.2.7:8080")
    r = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env)
    assert r.stdout.split() == [str(release), "192.0.2.7", "8080"], r.stderr
    env.pop("MIRAGE_TP4_RELEASE")
    r = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "MIRAGE_TP4_RELEASE" in r.stderr
