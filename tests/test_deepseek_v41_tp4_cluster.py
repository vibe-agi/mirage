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

import copy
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
@pytest.mark.parametrize("machines,expected", [(1, (1, 1)), (2, (2, 1)), (4, (4, 1)), (8, (4, 2))])
def test_topology_follows_the_plan(machines, expected):
    assert mc.topology(machines) == expected


@pytest.mark.parametrize("machines", [3, 5, 6, 7, 9, 10, 12, 16])
def test_other_machine_counts_are_rejected_with_the_reason(machines):
    with pytest.raises(mc.ClusterError, match="not supported.*layer 20.*1, 2, 4 and 8.*wo_a"):
        mc.topology(machines)


@pytest.mark.parametrize("bad", [0, -4, True, "4"])
def test_machine_count_must_be_a_positive_integer(bad):
    with pytest.raises(mc.ClusterError, match="positive integer"):
        mc.topology(bad)


def test_placement_hosts_four_virtual_ranks_per_stage():
    assert mc.placement(1) == [[0, 0, 0, 0]]
    assert mc.placement(2) == [[0, 0, 1, 1]]
    assert mc.placement(4) == [[0, 1, 2, 3]]
    assert mc.placement(8) == [[0, 1, 2, 3], [4, 5, 6, 7]]


# ---- our cluster == production -----------------------------------------------------------------------------------
def test_ours_renders_production_conf_byte_for_byte():
    cluster = mc.load(OURS)
    assert cluster["topology"] == (4, 1)
    assert mc.render_conf(cluster) == PRODUCTION.read_text()


def test_ours_keeps_every_setting_of_the_hand_written_production_conf(tmp_path):
    names = conf_names(BEFORE_CONF)
    assert len(names) == 23
    rendered = tmp_path / "tp4.conf"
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
                                    "PIPELINE_STAGES", "BOOTSTRAP_WORK", "CHECKPOINT"])
    assert c == {
        "SSH_USER": "null", "BUILD_HOST": "spark-bc70", "BUILD_TREE": "/home/null/tp4-agents/main",
        "GPU_LOCK": "/home/null/tp4-agents/gpu.lock", "GATES_DIR": "/home/null/tp4-gates",
        "SNAPSHOT_DIR": "/home/null/mirage-tp4/snapshots", "PERSIST_DIR": "/home/null/tp4-persist",
        "TARGET_STAGES": "/home/null/tp4-pkg/overlay/target-stages", "TARGET_WORK_DIR": "/home/null/tp4-release",
        # redeploy.sh's hand-written copy: bc70 serves on 23.31 + 34.31, 33bb and c4e4 fetch, c4e4 relays to 2a59
        "SERVE_COPY": ["spark-bc70 10.10.23.31 spark-33bb", "spark-bc70 10.10.34.31 spark-c4e4",
                       "spark-c4e4 10.10.14.41 spark-2a59"],
        "NCCL_SOCKET_IFNAME": "wlP9s9", "NCCL_IB_HCA": "=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1",
        "NCCL_IB_SUBNET_PREFIX_LEN": "24", "PIPELINE_STAGES": "1", "BOOTSTRAP_WORK": "/home/null",
        "CHECKPOINT": "/home/null/models/DeepSeek-V4.1-Flash-1017"}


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
    assert st["paths"]["tokenizer"] == "/srv/mirage/release/demo/tokenizer.json"  # deploy copies it from the checkpoint
    assert st["paths"]["frontend_runtime_dir"] == "/srv/mirage/release/demo/frontend-runtime"
    assert st["leader_addr"] == ["-", "10.0.1.1", "10.0.2.1", "10.0.3.1"]
    assert st["follower_addr"] == ["-", "10.0.1.2", "10.0.2.2", "10.0.3.2"]
    conf = mc.render_conf(cluster)
    assert "spark" not in conf and "/home/null" not in conf
    assert "SERVE_COPY=('node0 10.0.1.1 node1' 'node0 10.0.2.1 node2' 'node0 10.0.3.1 node3')" in conf
    assert "CURRENT_CONTAINERS=()" in conf


def eight(colocated: bool) -> dict:
    """8 machines: stage 1 on four more hosts (lanes over stage_link addresses) or, colocated, on the same four
    hosts under other machine names (8 processes on 4 Sparks, as tests/test_deepseek_v41_tp4_packages builds it)."""
    if not colocated:
        doc = star(8)
        for i, m in enumerate(doc["machines"]):
            m["stage_link"] = "10.50.0.%d" % (i + 1)
        return doc
    doc = star(4)
    extra = copy.deepcopy(doc["machines"])
    for m in extra:
        m["name"] = m["host"] + "-s1"
        for p in m["ports"]:
            p["peer"] += "-s1"
    doc["machines"] += extra
    return doc


def test_eight_machines_render_one_pipeline_conf(tmp_path):
    cluster = mc.validate(eight(colocated=False))
    written = mc.render(cluster, tmp_path)
    assert [p.name for p in written] == ["topology.json", "tp4.conf"]
    c = mc.conf_values(tmp_path / "tp4.conf", ["GENERATION", "HOSTS", "PORT", "PIPELINE_STAGES", "UNIT", "RELEASE_DIR",
                                               "STAGES", "LANE_PORT", "LANE_ADDR", "RESIDENT_STATES", "EXTRA_RANK_ENV"])
    assert c == {"GENERATION": "demo", "HOSTS": ["node%d" % i for i in range(8)], "PORT": "20000",
                 "PIPELINE_STAGES": "2", "UNIT": "mirage-demo.service", "RELEASE_DIR": "/srv/mirage/release/demo",
                 "STAGES": ["/srv/mirage/stages/demo-s%d/rank%d" % (s_, r) for s_ in (0, 1) for r in range(4)],
                 "LANE_PORT": "20020", "LANE_ADDR": ["10.50.0.%d" % (i + 1) for i in range(8)], "RESIDENT_STATES": "3",
                 "EXTRA_RANK_ENV": list(mc.PIPELINE_OFF)}
    topo = json.loads((tmp_path / "topology.json").read_text())
    assert (topo["hosts_per_stage"], topo["stages"], topo["launchable_by_tp4_sh"]) == (4, 2, True)
    assert [s_["target"] for s_ in topo["pipeline"]] == ["target-s0.json", "target-s1.json"]
    assert topo["pipeline"][1]["ranks"][2]["container"] == "mirage-demo-s1-r2"


def test_eight_processes_on_four_hosts_use_loopback_lanes_and_one_bank(tmp_path):
    doc = eight(colocated=True)
    doc["serve"] = {"extra_rank_env": ["MIRAGE_V41_SPECULATE=1", "MIRAGE_V41_DSPARK=1",
                                       "MIRAGE_V41_DSPARK_ACTIVATION={work_root}/d/rank{rank}/a.json",
                                       "MIRAGE_V41_RDMA_GATHER=1", "MIRAGE_V41_COLSPLIT4_SHARED_SPLIT=256,128,160,0,0,0,0"]}
    conf = mc.render_conf(mc.validate(doc))
    (tmp_path / "tp4.conf").write_text(conf)
    c = mc.conf_values(tmp_path / "tp4.conf", ["HOSTS", "LANE_ADDR", "RESIDENT_STATES", "EXTRA_RANK_ENV",
                                               "LEADER_ADDR", "FOLLOWER_ADDR"])
    assert c["HOSTS"] == ["node0", "node1", "node2", "node3"] * 2
    # a distinct loopback pair per lane (the transport refuses local == peer): stage 0 .1, stage 1 .2
    assert c["LANE_ADDR"] == ["127.0.0.1"] * 4 + ["127.0.0.2"] * 4 and c["RESIDENT_STATES"] == "1"
    assert c["LEADER_ADDR"][4:] == c["LEADER_ADDR"][:4] and c["FOLLOWER_ADDR"][4:] == c["FOLLOWER_ADDR"][:4]
    assert c["EXTRA_RANK_ENV"] == ["MIRAGE_V41_COLSPLIT4_SHARED_SPLIT=256,128,160,0,0,0,0"] + list(mc.PIPELINE_OFF)
    assert "dropped from serve.extra_rank_env: MIRAGE_V41_SPECULATE=1 MIRAGE_V41_DSPARK=1" in conf


def test_pipeline_lane_rules():
    doc = eight(colocated=False)
    del doc["machines"][5]["stage_link"]
    assert "machines[5].stage_link: required: rank 1 of stage 1 (node5) and its stage partner node1" in errors(doc)
    doc = eight(colocated=False)
    del doc["machines"][0]["stage_link"], doc["machines"][4]["stage_link"]  # node0 and node4 are cabled
    lanes = mc.validate(doc)["lanes"]
    assert (lanes["addr"][0][0], lanes["addr"][1][0]) == ("10.99.1.1", "10.99.1.2")
    doc = eight(colocated=False)
    doc["machines"][0]["stage_link"] = "10.50.0"
    assert "machines[0].stage_link: '10.50.0' is not an IPv4 address" in errors(doc)
    doc = eight(colocated=True)
    doc["machines"][5]["stage_link"] = "10.50.0.6"
    assert "machines[5].stage_link: unused" in errors(doc)
    doc = eight(colocated=True)  # half co-located: banks would differ across a lane
    doc["machines"][7]["host"] = "node9"
    assert "either every stage-1 rank on its stage-0 rank's host" in errors(doc)


def small(machines: int) -> dict:
    """1 or 2 machines (virtual ranks); two machines share one cable."""
    doc = star(4)
    doc["machines"] = doc["machines"][:machines]
    for m in doc["machines"]:
        m["ports"] = []
    if machines == 2:
        doc["machines"][0]["ports"] = [{"iface": "eth1", "address": "10.1.0.1/24", "peer": "node1"}]
        doc["machines"][1]["ports"] = [{"iface": "eth0", "address": "10.1.0.2/24", "peer": "node0"}]
    return doc


@pytest.mark.parametrize("machines", [1, 2])
def test_virtual_rank_topologies_render_a_socket_collective_conf(machines, tmp_path):
    doc = small(machines)
    doc["serve"] = {"extra_rank_env": ["MIRAGE_V41_RDMA_GATHER=1", "MIRAGE_V41_FOLLOWER_AHEAD=1", "MIRAGE_V41_DSPARK=1",
                                       "MIRAGE_V41_EVICT=lfu"]}
    cluster = mc.validate(doc)
    assert cluster["topology"] == mc.topology(machines)
    mc.render(cluster, tmp_path)
    c = mc.conf_values(tmp_path / "tp4.conf", ["HOSTS", "LEADER_ADDR", "FOLLOWER_ADDR", "COLLECTIVE", "RESIDENT_STATES",
                                               "EXTRA_RANK_ENV", "PIPELINE_STAGES"])
    if machines == 1:
        assert c["HOSTS"] == ["node0"] * 4
        assert c["LEADER_ADDR"] == ["-", "127.0.0.1", "127.0.0.1", "127.0.0.1"]
        assert c["FOLLOWER_ADDR"] == ["-", "127.0.0.2", "127.0.0.3", "127.0.0.4"]
    else:
        assert c["HOSTS"] == ["node0", "node0", "node1", "node1"]
        assert c["LEADER_ADDR"] == ["-", "127.0.0.1", "10.1.0.1", "10.1.0.1"]
        assert c["FOLLOWER_ADDR"] == ["-", "127.0.0.2", "10.1.0.2", "10.1.0.2"]
    want = "stream" if machines == 1 else "socket"  # measured defaults (window 8)
    assert c["COLLECTIVE"] == want and c["RESIDENT_STATES"] == str(machines) and c["PIPELINE_STAGES"] == "1"
    forced = ["MIRAGE_V41_COLLECTIVE=" + want if v == "MIRAGE_V41_COLLECTIVE=socket" else v for v in mc.SOCKET_ENV]
    assert c["EXTRA_RANK_ENV"] == ["MIRAGE_V41_EVICT=lfu"] + forced + (["CUDA_MODULE_LOADING=EAGER"] if want == "stream" else [])
    topo = json.loads((tmp_path / "topology.json").read_text())
    assert topo["virtual_ranks_per_host"] == 4 // mc.topology(machines)[0] and topo["collective"] == ("stream" if machines == 1 else "socket")
    assert "COLLECTIVE" not in PRODUCTION.read_text()  # four Sparks: NCCL, unchanged


def test_virtual_rank_bank_limits():
    doc = small(1)
    doc["serve"] = {"resident_states": 3}
    with pytest.raises(mc.ClusterError, match="1 machine\\(s\\) hold 1..2 resident banks"):
        mc.render_conf(mc.validate(doc))
    doc = small(2)
    doc["serve"] = {"resident_states": 3}
    assert "RESIDENT_STATES=3" in mc.render_conf(mc.validate(doc))
    assert mc.SOCKET_ENV == ("MIRAGE_V41_COLLECTIVE=socket", "MIRAGE_V41_SPAN_WINDOWS=0", "MIRAGE_V41_SPECULATE=0",
                             "MIRAGE_V41_DSPARK=0", "MIRAGE_V41_JOINT_VERIFY=0", "MIRAGE_V41_GO_WORD=0",
                             "MIRAGE_V41_FOLLOWER_AHEAD=0", "MIRAGE_V41_RDMA_GATHER=0", "MIRAGE_V41_SHARED_SPLIT=0")


def test_virtual_rank_persistence_starts_one_at_a_time(tmp_path):
    files = mc.render_persist(mc.validate(small(2)))
    script = files["tp4-autostart.sh"]
    (tmp_path / "a.sh").write_text(script)
    subprocess.run(["bash", "-n", str(tmp_path / "a.sh")], check=True)
    order = re.findall(r"docker start (mirage-demo-r[0-3])|wait_measured '[^']*' (mirage-demo-r[0-3])", script)
    assert [x or y for x, y in order] == ["mirage-demo-r3", "mirage-demo-r3", "mirage-demo-r2", "mirage-demo-r2",
                                          "mirage-demo-r1", "mirage-demo-r1"]
    assert "ssh -n -o BatchMode=yes op@node1 'docker start mirage-demo-r3'" in script
    assert "docker start mirage-demo-r1\n" in script  # rank 0's own host: no ssh
    assert 'LINKS="10.1.0.1>10.1.0.2 10.1.0.1>10.1.0.2"' in script  # loopback pairs are not waited for
    assert script.rstrip().endswith("frontend.py")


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


def test_check_asks_each_host_for_the_files_and_devices_it_needs(tmp_path):
    ok = {"problems": [], "notes": ["running Mirage rank containers: mirage-x-r0 (stop them ...)"],
          "ok": ["ring enp1s0f0np0 10.10.12.11/24 up, spark-33bb (10.10.12.21) answers", "nccl_ib_hca rocep1s0f0"],
          "containers": ["mirage-x-r0"], "gpu": "NVIDIA GB10", "mem_total": 130_600_000_000,
          "mem_available": 100 * 2**30, "disk_free": 2**40, "docker": "28.0"}
    f = fake_ssh(tmp_path, json.dumps(ok))
    r = run_cli(["check", str(OURS)], f["env"])
    assert r.returncode == 0 and "check PASS" in r.stdout, r.stdout + r.stderr  # containers are informational
    assert "  OK ring enp1s0f0np0 10.10.12.11/24 up" in r.stdout and "note: running Mirage rank containers" in r.stdout
    calls = [json.loads(shlex.split(line.split("\t")[1])[2]) for line in f["log"].read_text().splitlines()]
    hosts = [m["host"] for m in ours()["machines"]]
    by_host = dict(zip(hosts, calls))
    man = json.loads((TP4 / "packages/official-1017-manifest.json").read_text())
    assert all(a["hcas"] == ours()["network"]["nccl_ib_hca"] for a in calls)
    build = by_host[ours()["build"]["machine"]]
    assert build["checkpoint_files"] == {k: v["size"] for k, v in man.items()} and len(build["checkpoint_files"]) == 83
    rank0 = by_host[hosts[0]]
    assert sorted(rank0["checkpoint_files"]) == sorted(
        [k for k in man if re.match(r"model-0004[78]-of-00048\.safetensors$", k)] + ["tokenizer.json"])
    assert all(by_host[h]["checkpoint_files"] == {} for h in hosts[1:] if h != ours()["build"]["machine"])


def _run_probe(tmp_path, args):
    """CHECK_PY on this machine with fake system tools on PATH (no GPU, docker, RDMA or ring needed)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    for tool, body in {"nvidia-smi": "echo GB10", "docker": 'case "$1" in version) echo 28;; image) echo sha256:x;; '
                       'ps) printf "mirage-old-r1 \\nweb-1 \\n";; esac', "ip": "exit 0", "ping": "exit 0"}.items():
        (bin_ / tool).write_text("#!/bin/bash\n" + body + "\n")
        (bin_ / tool).chmod(0o755)
    env = dict(os.environ, PATH="%s:%s" % (bin_, os.environ["PATH"]))
    r = subprocess.run(["python3", "-", json.dumps(args)], input=mc.CHECK_PY, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_check_probe_verifies_checkpoint_sizes_hca_names_and_lists_rank_containers(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_bytes(b"x" * 10)
    (ckpt / "a.safetensors").write_bytes(b"x" * 5)
    args = {"min_mem_total": 0, "min_disk_free": 0, "work_root": str(tmp_path), "image": "img", "ports": [],
            "nccl_lib_dir": str(tmp_path), "hcas": ["no_such_hca_0"], "checkpoint": str(ckpt),
            "checkpoint_files": {"tokenizer.json": 10, "a.safetensors": 6, "b.safetensors": 1},
            "checkpoint_role": "rank 0", "checkpoint_source": "build-packages ships them", "needs_checkpoint": False}
    res = _run_probe(tmp_path, args)
    problems = "\n".join(res["problems"])
    assert "a.safetensors (5 B, manifest 6 B)" in problems and "tokenizer.json" not in problems
    assert "network.nccl_ib_hca no_such_hca_0 not in /sys/class/infiniband" in problems
    notes = "\n".join(res["notes"])
    assert "1 of 3 files this host needs" in notes and "b.safetensors" in notes and "ships them" in notes
    assert res["containers"] == ["mirage-old-r1"]
    args["checkpoint_files"] = {"tokenizer.json": 10}
    args["hcas"] = []
    res = _run_probe(tmp_path, args)
    assert any(line.startswith("checkpoint: all 1 files") for line in res["ok"]), res


def test_check_probe_script_compiles():
    compile(mc.CHECK_PY, "check_py", "exec")


def test_status_is_read_only(tmp_path):
    f = fake_ssh(tmp_path, "mirage-tp4-20261022-v1-r0 Up 2 hours")
    r = run_cli(["status", str(OURS)], f["env"])
    assert r.returncode == 0, r.stderr
    for _, command in (line.split("\t") for line in f["log"].read_text().splitlines()):
        assert re.match(r"^(docker ps -a --filter 'name=\^mirage-tp4-20261022-v1-r[0-3]\$'|systemctl --user is-active)",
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


def test_example_cluster_fails_until_filled_from_the_bootstrap_manifest_then_validates(tmp_path):
    example = TP4 / "ops/cluster.example.json"
    with pytest.raises(mc.ClusterError) as e:
        mc.load(example)  # a stale image or NCCL digest must never pass silently
    msg = str(e.value)
    assert re.search(r"(?m)^image: .*fill from bootstrap manifest", msg), msg
    assert re.search(r"(?m)^nccl\.lib_sha256: .*fill from bootstrap manifest", msg), msg
    doc = json.loads(example.read_text())
    doc["image"], doc["nccl"]["lib_sha256"] = "sha256:" + "ab" * 32, "cd" * 32
    cluster = mc.validate(doc)
    assert cluster["topology"] == (4, 1)
    mc.render(cluster, tmp_path)
    c = mc.conf_values(tmp_path / "tp4.conf", ["LEADER_ADDR", "FOLLOWER_ADDR", "HOSTS"])
    assert c["FOLLOWER_ADDR"][2] == "192.168.23.3"  # rank 2 relayed through rank 1
    # wlP9s9 is a Spark interface name (the example's nccl_bootstrap_iface), not one of our sites'.
    ours_ = re.compile(r"spark-[0-9a-f]{4}|/home/null|\bnull\b|100\.64\.|10\.10\.|18971\.")
    for text in [example.read_text(), (tmp_path / "tp4.conf").read_text()]:
        assert not ours_.search(text), ours_.search(text)
    assert "stage0.conf" not in example.read_text() and "Host prerequisites" not in example.read_text()


@pytest.mark.parametrize("field,value", [("image", "mirage-v41:REPLACE-WITH-THE-IMAGE-ID"),
                                         ("image", "fill-me"), ("nccl", {"lib_sha256": "FILL"})])
def test_placeholders_are_refused(field, value):
    doc = star(4)
    doc[field] = value
    assert "fill from bootstrap manifest" in errors(doc)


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


# ---- deploy / gate (DRY_RUN, fake ssh) --------------------------------------------------------------------------
DEPLOY_SSH = r'''#!/bin/bash
while [ "${1:-}" = -o ] || [ "${1:-}" = -n ]; do [ "$1" = -o ] && shift; shift; done
host=${1#*@}; shift
command="$*"
printf '%s\t%s\n' "$host" "$command" >> "$FAKE_SSH_LOG"
case "$command" in
  *"docker ps -a --filter label="*) ;;
  *peer.key*"echo none"*) echo none ;;
  *"find "*mirage_deepseek_v41_serve*) echo /build/out/native/bin/mirage_deepseek_v41_serve ;;
  *sha256sum*) echo "4444444444444444444444444444444444444444444444444444444444444444  f" ;;
  *operator-nonce*) echo 1111111111111111111111111111111111111111111111111111111111111111 ;;
  *"/deployment"*) echo 2222222222222222222222222222222222222222222222222222222222222222 ;;
  *mounts.json*) echo "type=bind,src=/packs/$host/experts.pack,dst=/stages/$host/model/experts/rank/experts.pack,readonly" ;;
  "docker ps"*) ;;
  *) echo "unexpected query: $command" >&2; exit 9 ;;
esac
'''


def deploy_env(tmp_path: Path) -> dict:
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "ssh").write_text(DEPLOY_SSH)
    (bin_ / "ssh").chmod(0o755)
    return dict(os.environ, PATH="%s:%s" % (bin_, os.environ["PATH"]), FAKE_SSH_LOG=str(tmp_path / "ssh.log"))


def run_deploy(tmp_path: Path, doc: dict):
    (tmp_path / "cluster.json").write_text(json.dumps(doc))
    env = deploy_env(tmp_path)
    r = subprocess.run(["python3", str(TP4 / "mirage_cluster.py"), "deploy", str(tmp_path / "cluster.json"), "--out",
                        str(tmp_path / "r"), "--dry-run"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env=env)  # one stream: the order of the printed steps is checked
    log = tmp_path / "ssh.log"
    queries = [line.split("\t", 1)[-1] for line in log.read_text().splitlines()] if log.exists() else []
    return r, queries


STATE_CHANGE = re.compile(r"docker (create|start|stop|rm|run)|mkdir|cat >|cp |mv |systemd-run|systemctl --user (start|stop)")


def test_deploy_dry_run_eight_processes_on_four_sparks(tmp_path):
    r, queries = run_deploy(tmp_path, eight(colocated=True))
    assert r.returncode == 0, r.stdout[-4000:]
    out = r.stdout
    assert not [q for q in queries if STATE_CHANGE.search(q)], "a state change ran under DRY_RUN"
    steps = [
        "ssh op@node0 mkdir -p /srv/mirage/release/demo",
        "umask 077 && cat > /srv/mirage/release/demo/peer.key",
        "cat > /srv/mirage/release/demo/seccomp.json",
        "cp /srv/mirage/frontend/mirage-model-server /srv/mirage/release/demo/mirage-model-server",
        "cp -a /srv/mirage/frontend-runtime /srv/mirage/release/demo/frontend-runtime.new",
        "cp /data/DeepSeek-V4.1-Flash-1017/tokenizer.json /srv/mirage/release/demo/tokenizer.json",
        "cp /build/out/native/bin/mirage_deepseek_v41_serve /srv/mirage/release/demo/serve.new",
        "http://10.0.1.1:47811/serve.new", "http://10.0.1.1:47811/tokenizer.json",
        "mv /srv/mirage/release/demo/serve.new /srv/mirage/release/demo/serve",
        "--stage /srv/mirage/target-stages/demo/s0/rank3 --serve /srv/mirage/release/demo/serve "
        "--output /srv/mirage/target/demo/target-s0.json",
        "--stage /srv/mirage/target-stages/demo/s1/rank0", "cat > /srv/mirage/release/demo/target-s1.json",
        "--name=mirage-demo-s1-r3", "--name=mirage-demo-s0-r0",
        "docker start mirage-demo-s1-r0", "wait until mirage-demo-s1-r3", "docker start mirage-demo-s0-r1",
        "systemd-run --user --unit=mirage-demo.service", "wait for http://0.0.0.0:8080/healthz on node0",
        "deployed demo (2 stage(s))"]
    at = 0
    for step in steps:
        found = out.find(step, at)
        assert found >= 0, "missing or out of order: %s" % step
        at = found
    assert out.count("docker create") == 8 and "--restart=unless-stopped" not in out
    assert "--stage-link up 127.0.0.2 127.0.0.1 20020" in out and "--stage-link down 127.0.0.1 127.0.0.2 20020" in out
    assert out.count("--network=host") == 8


def test_deploy_dry_run_one_group(tmp_path):
    r, queries = run_deploy(tmp_path, star(4))
    assert r.returncode == 0, r.stdout[-4000:]
    out = r.stdout
    assert out.count("docker create") == 4 and "--name=mirage-demo-r0" in out and "--stage-link" not in out
    assert "--output /srv/mirage/target/demo/target.json" in out and "cat > /srv/mirage/release/demo/target.json" in out
    assert all("ssh op@node%d docker update --restart=unless-stopped mirage-demo-r%d" % (r, r) in out for r in (1, 2, 3))
    assert "tp4.sh %s/r/tp4.conf preflight" % tmp_path in out
    assert not [q for q in queries if STATE_CHANGE.search(q)]


# A fresh cluster before bootstrap: no serve in the build tree, no release files, no stage documents yet.
FRESH_SSH = r'''#!/bin/bash
while [ "${1:-}" = -o ] || [ "${1:-}" = -n ]; do [ "$1" = -o ] && shift; shift; done
host=${1#*@}; shift
command="$*"
printf '%s\t%s\n' "$host" "$command" >> "$FAKE_SSH_LOG"
case "$command" in
  *peer.key*"echo none"*) echo none ;;
  *"find "*mirage_deepseek_v41_serve*) ;;
  *sha256sum*|*"cat "*|*mounts.json*) echo "No such file or directory" >&2; exit 1 ;;
  "docker ps"*|*"docker ps -a --filter label="*) ;;
  *) echo "unexpected query: $command" >&2; exit 9 ;;
esac
'''


def test_deploy_dry_run_before_bootstrap_runs_the_whole_plan(tmp_path):
    env = deploy_env(tmp_path)
    (tmp_path / "bin" / "ssh").write_text(FRESH_SSH)
    (tmp_path / "cluster.json").write_text(json.dumps(star(4)))
    r = subprocess.run(["python3", str(TP4 / "mirage_cluster.py"), "deploy", str(tmp_path / "cluster.json"), "--out",
                        str(tmp_path / "r"), "--dry-run"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env=env)
    out = r.stdout
    assert r.returncode == 0, out[-4000:]
    steps = ["no serve in node0:/srv/mirage/build/mirage/out/native yet",
             "cp /srv/mirage/build/mirage/out/native/SERVE-NOT-BUILT-YET/mirage_deepseek_v41_serve "
             "/srv/mirage/release/demo/serve.new", "tp4.sh %s/r/tp4.conf prepare" % tmp_path,
             "tp4-ring.env", "tp4.sh %s/r/tp4.conf create" % tmp_path, "--name=mirage-demo-r3",
             "DRY-RUN-DEPLOYMENT DRY-RUN-NONCE", "tp4.sh %s/r/tp4.conf start" % tmp_path,
             "docker start mirage-demo-r1", "systemd-run --user --unit=mirage-demo.service", "deployed demo"]
    at = 0
    for step in steps:
        found = out.find(step, at)
        assert found >= 0, "missing or out of order: %s\n%s" % (step, out[-3000:])
        at = found
    queries = [line.split("\t", 1)[-1] for line in (tmp_path / "ssh.log").read_text().splitlines()]
    assert not [q for q in queries if STATE_CHANGE.search(q)], "a state change ran under DRY_RUN"


@pytest.mark.parametrize("machines", [1, 2])
def test_deploy_dry_run_virtual_ranks(machines, tmp_path):
    r, queries = run_deploy(tmp_path, small(machines))
    assert r.returncode == 0, r.stdout[-4000:]
    out = r.stdout
    assert not [q for q in queries if STATE_CHANGE.search(q)]
    assert out.count("docker create") == 4 and out.count("--network=host") == 4
    want = "stream" if machines == 1 else "socket"
    assert out.count("MIRAGE_V41_COLLECTIVE=" + want) == 4 and "--restart=unless-stopped" not in out
    assert "MIRAGE_SESSION_RESIDENT_STATES=%d" % machines in out
    assert ("--cluster 127.0.0.1,127.0.0.1,127.0.0.1 127.0.0.2,127.0.0.3,127.0.0.4 20000,20004,20008" if machines == 1 else
            "--cluster 127.0.0.1,10.1.0.1,10.1.0.1 127.0.0.2,10.1.0.2,10.1.0.2 20000,20004,20008") in out
    assert ("--cluster %s 20008" % ("127.0.0.4 127.0.0.1" if machines == 1 else "10.1.0.2 10.1.0.1")) in out
    steps = ["docker start mirage-demo-r3", "wait until mirage-demo-r3 on node%d logs 'Rule H collectives: measured='"
             % (machines - 1), "docker start mirage-demo-r2", "wait until mirage-demo-r2", "docker start mirage-demo-r1",
             "wait until mirage-demo-r1", "systemd-run --user --unit=mirage-demo.service", "deployed demo (1 stage(s))"]
    at = 0
    for step in steps:
        found = out.find(step, at)
        assert found >= 0, "missing or out of order: %s" % step
        at = found
    assert out.count("drop_caches") == machines


def test_deploy_refuses_an_existing_generation(tmp_path):
    env = deploy_env(tmp_path)
    (tmp_path / "bin" / "ssh").write_text(DEPLOY_SSH.replace('*"docker ps -a --filter label="*) ;;',
                                                            '*"docker ps -a --filter label="*) echo mirage-demo-r0 ;;'))
    (tmp_path / "cluster.json").write_text(json.dumps(star(4)))
    r = run_cli(["deploy", str(tmp_path / "cluster.json"), "--out", str(tmp_path / "r"), "--dry-run"], env)
    assert r.returncode == 1 and "already deployed" in r.stderr


def test_listening_wait_reads_only_this_run(tmp_path):
    """LISTENING_SH (tp4.sh start, pipeline autostart): `docker logs --since <StartedAt>`, locally or through ssh."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "docker").write_text("#!/bin/bash\ncase \"$1\" in inspect) echo 2026-10-27T10:00:00Z ;;\n"
                                 "logs) [ \"$2\" = --since ] && [ \"$3\" = 2026-10-27T10:00:00Z ] && "
                                 "echo 'V4.1 stage 1/2 rank 0 layers [20,40) banks=1: listening for 127.0.0.1:20020' ;;\n"
                                 "esac\n")
    (bin_ / "ssh").write_text("#!/bin/bash\nwhile [ \"${1:-}\" = -o ] || [ \"${1:-}\" = -n ]; do "
                              "[ \"$1\" = -o ] && shift; shift; done\nshift\nbash -c \"$*\"\n")
    for f in ("docker", "ssh"):
        (bin_ / f).chmod(0o755)
    script = mc.LISTENING_SH + "wait_listening 'ssh -n -o BatchMode=yes op@node1' mirage-demo-s1-r1\nwait_listening '' x\n"
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, PATH="%s:%s" % (bin_, os.environ["PATH"])))
    assert r.returncode == 0 and r.stdout.count("listening") == 2, r.stdout + r.stderr


def test_gate_selects_the_public_suite_without_private_references():
    gate = (TP4 / "ops/gate.sh").read_text()
    assert "GATE_SUITE:-auto" in gate and "test -f $G/ref/SHA256SUMS" in gate
    assert "public_suite.py record --url http://$SERVER_ADDR --key-file" in gate
    assert "PUBLIC_REFERENCE=${PUBLIC_REFERENCE:-reference/public-official-1017.json}" in gate
    r = run_cli(["gate", "--help"], os.environ)
    assert r.returncode == 0 and "--public" in r.stdout


def test_seccomp_is_the_nvfp4_policy():
    import hashlib
    assert hashlib.sha256(mc.seccomp_bytes()).hexdigest() == \
        "bccf73beb66bc47c448d500f72c4df0fb52ad925487fda614609aebcdf82845d"


def test_deploy_dry_run_eight_machines_lanes_over_stage_link(tmp_path):
    r, queries = run_deploy(tmp_path, eight(colocated=False))
    assert r.returncode == 0, r.stdout[-4000:]
    assert "--stage-link down 10.50.0.2 10.50.0.6 20020" in r.stdout  # stage 0 rank 1 -> stage 1 rank 1
    assert "--stage-link up 10.50.0.6 10.50.0.2 20020" in r.stdout
    assert "MIRAGE_SESSION_RESIDENT_STATES=3" in r.stdout
    assert not [q for q in queries if STATE_CHANGE.search(q)]


def test_pipeline_persistence_starts_stage_one_first(tmp_path):
    files = mc.render_persist(mc.validate(eight(colocated=True)))
    script = files["tp4-autostart.sh"]
    (tmp_path / "a.sh").write_text(script)
    subprocess.run(["bash", "-n", str(tmp_path / "a.sh")], check=True)
    order = [m.group(0) for m in re.finditer(r"docker start mirage-demo-s[01]-r[0-3]|wait_listening '[^']*' "
                                             r"mirage-demo-s1-r[0-3]|exec /usr/bin/python3", script)]
    assert [o.split()[-1] if not o.startswith("exec") else "frontend" for o in order] == \
        ["mirage-demo-s1-r%d" % r for r in range(4)] * 2 + ["mirage-demo-s0-r3", "mirage-demo-s0-r2",
                                                             "mirage-demo-s0-r1", "frontend"]
    assert "ssh -n -o BatchMode=yes op@node1 'docker start mirage-demo-s1-r1'" in script
    assert script.count("drop_caches") == 4 and "mirage-demo.service" in files


def test_reduced_gate_for_paged_topologies(tmp_path):
    gate = (TP4 / "ops/gate.sh").read_text()
    assert 'REDUCED=0; [ "${COLLECTIVE:-nccl}" != nccl ] && REDUCED=1' in gate
    assert "for i in (0, 11, 22, 33, 43)" in gate and "gate replay5" in gate and "5 equal, 0 differ, 0 missing" in gate

    def row(rid, text):  # compare.py on a subset: the five ids only
        return {"id": rid, "blocks": [{"type": "text"}], "events": [[0.1, 0, text]], "usage": {"output_tokens": 3},
                "stop_reason": "end_turn"}
    ref = tmp_path / "ref.jsonl"
    ref.write_text("".join(json.dumps(row("r%02d" % i, "x%d" % i)) + "\n" for i in range(44)))
    ids = sorted("r%02d" % i for i in range(44))
    pick = [ids[i] for i in (0, 11, 22, 33, 43)]
    run = tmp_path / "run.jsonl"
    run.write_text("".join(json.dumps(row(i, "x%d" % int(i[1:]))) + "\n" for i in pick))
    r = subprocess.run(["python3", str(TP4 / "gates/compare.py"), str(ref), str(run), ",".join(pick)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "identity: 5 equal, 0 differ, 0 missing" in r.stdout
    r = subprocess.run(["python3", str(TP4 / "gates/compare.py"), str(ref), str(run)], capture_output=True, text=True)
    assert r.returncode == 1 and "39 missing" in r.stdout


# ---- the source tree: one operator upload, then ring relays (build-packages, distribute-toolchain) ---------------
SRC_SSH = r'''#!/bin/bash
while [ "${1:-}" = -o ]; do shift 2; done
data=$(mktemp); cat > "$data"
printf '%s\t%s\t%s\t%s\n' "${1#*@}" "$(wc -c < "$data")" "$(sha256sum "$data" | cut -c1-64)" "$2" >> "$FAKE_SSH_LOG"
rm -f "$data"
'''


@pytest.mark.parametrize("tool", ["build-packages", "distribute-toolchain"])
def test_source_tree_is_uploaded_once_then_relayed_over_the_ring(tool, tmp_path, monkeypatch):
    import hashlib
    from runtime.experiments.deepseek_v41.tp4 import mirage_packages as mp
    from runtime.experiments.deepseek_v41.tp4.bootstrap import toolchain_dist as td
    (tmp_path / "ssh").write_text(SRC_SSH)
    (tmp_path / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (tmp_path, os.environ["PATH"]))
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "ssh.log"))
    archive, ringcopy = os.urandom(1 << 20), (TP4 / "packages/ringcopy.py").read_bytes()
    monkeypatch.setattr(mp, "_archive", lambda tree: archive)
    monkeypatch.setattr(mp, "_tree_file", lambda tree, path: (ROOT / path).read_bytes())
    cluster = mc.validate(eight(colocated=False))  # node0 -> node1..4; node4 -> node5..7 (stage leaders chained)
    tree = "ab" * 20
    pl = mp.plan(cluster, mp.options(cluster), tree=tree) if tool == "build-packages" else td.plan(cluster, tree=tree)
    assert mp.Runner(cluster, pl, tmp_path / "run.log", out=open(os.devnull, "w")).execute(only=["src"]) == 0
    calls = [line.split("\t", 3) for line in (tmp_path / "ssh.log").read_text().splitlines()]
    sha = hashlib.sha256(archive).hexdigest()
    # exactly one transfer of the archive leaves this machine, to the build machine
    uploads = [c[0] for c in calls if c[2] == sha]
    assert uploads == ["node0"]
    # every other host gets only ringcopy.py from here (its own source arrives over the ring)
    fetchers = [c[0] for c in calls if c[2] == hashlib.sha256(ringcopy).hexdigest()]
    assert sorted(fetchers) == ["node%d" % i for i in range(1, 8)]
    assert fetchers.index("node4") < min(fetchers.index("node%d" % i) for i in (5, 6, 7))  # the relay first
    assert all(int(c[1]) < len(archive) // 8 for c in calls if c[2] != sha)  # scripts and ringcopy.py: small
    port = 47820 if tool == "build-packages" else td.DEFAULT_PORT
    for c in calls:
        assert "@ARCHIVE" not in c[3], c  # the run's archive digest and size were substituted
        if c[0] in ("node5", "node6", "node7") and "fetch" in c[3]:
            assert "--server 10.1.%d.1:%d" % (int(c[0][-1]) - 4, port) in c[3]  # from node4, not node0
            assert ('M="$S-%s.json"' % sha[:12]) in c[3] and ("want=%s;" % sha) in c[3]
    serves = [a for a in pl["actions"] if a["id"].startswith("src-serve-")]
    assert [(a["id"].split("@")[1], a["id"][10:].split("@")[0]) for a in serves] == [
        ("node0", "node%d" % i) for i in range(1, 5)] + [("node4", "node%d" % i) for i in range(5, 8)]


def test_gate_public_reference_follows_the_weights():
    official = {"overlay": None}
    assert mc.public_reference(official) == "reference/public-official-1017.json"
    patched = {"overlay": {"patch": "/x/wo_b_l10_35_1017.safetensors",
                           "sha256": "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864"}}
    assert mc.public_reference(patched) == "reference/public-overlay-1017-abliterated.json"
    assert mc.public_reference(patched, "reference/mine.json") == "reference/mine.json"
    other = {"overlay": {"patch": "/x/p.safetensors", "sha256": "1" * 64}}
    with pytest.raises(mc.ClusterError, match="no recorded public reference"):
        mc.public_reference(other)
    for name in set(mc.PUBLIC_REFERENCES.values()):
        assert (Path(mc.__file__).parent / "gates" / name).is_file()


def test_virtual_rank_collective_can_be_shm(tmp_path):
    doc = json.loads((Path(mc.__file__).parent / "ops/cluster.example.json").read_text())
    doc["machines"] = doc["machines"][:2]
    doc["image"] = "sha256:" + "a" * 64
    doc["nccl"] = {"lib_sha256": "b" * 64}
    for m in doc["machines"]:
        m["ports"] = []
    doc["machines"][0]["ports"] = [{"iface": "eth1", "address": "10.1.0.1/24", "peer": doc["machines"][1]["host"]}]
    doc["machines"][1]["ports"] = [{"iface": "eth1", "address": "10.1.0.2/24", "peer": doc["machines"][0]["host"]}]
    doc.setdefault("network", {}).pop("relays", None)
    doc["network"].pop("serve_copy", None)
    doc.setdefault("serve", {})["collective"] = "shm"
    cluster = mc.validate(doc)
    conf = next(p for p in mc.render(cluster, tmp_path) if str(p).endswith("tp4.conf")).read_text()
    assert "COLLECTIVE=shm" in conf and "MIRAGE_V41_COLLECTIVE=shm" in conf and "MIRAGE_V41_COLLECTIVE=socket" not in conf
    doc["serve"]["collective"] = "stream"  # S4: the stream-ordered mode of the same segments
    conf = next(p for p in mc.render(mc.validate(doc), tmp_path / "stream") if str(p).endswith("tp4.conf")).read_text()
    assert "COLLECTIVE=stream" in conf and "MIRAGE_V41_COLLECTIVE=stream" in conf and "MIRAGE_V41_COLLECTIVE=socket" not in conf
    doc["serve"]["collective"] = "nvlink"
    with pytest.raises(mc.ClusterError, match="serve.collective"):
        mc.validate(doc)
