"""Sanitized cluster topology, config validation, and beginner deploy-script tests."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.tp4 import mirage_cluster as mc

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_cluster(machines: int = 4) -> dict:
    m, p = mc.topology(machines)
    ms = [{"host": f"node-{i}", "ports": []} for i in range(machines)]
    for s in range(p):
        lead = s * m
        for k in range(1, m):
            f = lead + k
            net = f"198.51.{100 + s * 10 + k}"
            ms[lead]["ports"].append({"iface": f"eth{k}", "address": f"{net}.1/24", "peer": f"node-{f}"})
            ms[f]["ports"].append({"iface": "eth0", "address": f"{net}.2/24", "peer": f"node-{lead}"})
    return {
        "schema": mc.SCHEMA,
        "name": "demo-cluster",
        "ssh_user": "mirage",
        "image": "mirage-glm:demo",
        "machines": ms,
        "network": {"session_port": 19610, "nccl_bootstrap_iface": "eth0", "nccl_ib_hca": ["mlx5_0"]},
        "paths": {"checkpoint": "/srv/mirage/models/demo", "work_root": "/srv/mirage"},
        "nccl": {"lib_sha256": "0" * 64},
        "frontend": {"listen": "0.0.0.0:18971", "api_key_file": "/srv/mirage/api-key"},
    }


@pytest.mark.parametrize("machines,expected", [(1, (1, 1)), (2, (2, 1)), (4, (4, 1)), (8, (4, 2))])
def test_supported_cluster_topologies(machines: int, expected: tuple[int, int]):
    assert mc.topology(machines) == expected


def test_synthetic_cluster_validates_and_renders():
    doc = _synthetic_cluster(4)
    validated = mc.validate(doc)
    assert len(validated["machines"]) == 4
    rendered = mc.render_conf(validated)
    assert "node-0" in rendered and "node-3" in rendered


@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/setup-cluster.sh",
        "scripts/deploy.sh",
        "scripts/verify.sh",
        "runtime/experiments/deepseek_v41/tp4/miraged/install.sh",
        "runtime/experiments/glm53_flash/engine/glm_service.sh",
        "runtime/experiments/ergo/deploy/create_one_rank.sh",
        "runtime/experiments/ergo/deploy/stage_dgpp_containers.sh",
        "runtime/experiments/ergo/deploy/sync_ergo_weights.sh",
        "runtime/experiments/ergo/scripts/build_dgpp_native.sh",
    ],
)
def test_production_shell_scripts_parse(rel_path: str):
    p = ROOT / rel_path
    assert p.is_file(), f"missing script: {rel_path}"
    res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_dsv41_1214_deploy_scripts_dual_pcie_nccl_and_no_1017_overlay():
    for rel in (
        "runtime/experiments/ergo/deploy/create_one_rank.sh",
        "runtime/experiments/ergo/deploy/stage_dgpp_containers.sh",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "OpenUncensored--DeepSeek-V4.1-Flash-1214-Uncensored" in text
        assert "dsv41-1214-unc-r" in text
        assert "cluster_dsv41_1214_uncensored_nccl_w4.json" in text
        assert "dsv41-*" in text
        assert "NCCL_NET_MERGE_LEVEL=LOC" in text
        assert "NCCL_IB_EXTENDED_IPV4_GIDS=1" in text
        assert "NCCL_IB_PRESERVE_PCI_DOMAIN=1" in text
        assert "wo_b_l10_35_1017.safetensors" not in text
    sync_text = (ROOT / "runtime/experiments/ergo/deploy/sync_ergo_weights.sh").read_text(encoding="utf-8")
    assert "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored" in sync_text
    assert "DeepSeek-V4.1-Flash-1017" not in sync_text


def test_deploy_script_help_runs():
    res = subprocess.run(["bash", str(ROOT / "scripts/deploy.sh"), "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "setup-cluster.sh" in res.stdout and "ssd-protect" in res.stdout
