"""TP4 toolchain bootstrap (runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py), CPU only."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY
from runtime.experiments.deepseek_v41.tp4.bootstrap import bootstrap as b

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CONF = ROOT / "runtime/experiments/deepseek_v41/tp4/ops/production.conf"


def _conf(name: str) -> str:
    match = re.search(rf"^{name}=(\S+)$", PRODUCTION_CONF.read_text(), re.M)
    assert match, name
    return match.group(1)


def test_toolchain_json_reproduces_production_byte_for_byte():
    """The AOT toolchain provenance is derivable from the authority plus the image's dpkg inventory."""
    ref = b.pins()["reference"]
    data = b.toolchain_json_bytes(ref["dpkg_inventory_sha256"])
    assert hashlib.sha256(data).hexdigest() == ref["toolchain_json_sha256"]
    body = json.loads(data)
    assert len(body["inputs"]) == 1 + 156 and body["schema"] == "mirage.v41.aot-toolchain.v1"


def test_pins_agree_with_authority_and_production():
    p = b.pins()
    index = json.loads(AUTHORITY.read_text())
    assert p["cutlass"]["commit"] == index["cutlass"]["commit"]
    assert p["cutlass"]["commit"] in p["cutlass"]["archive"]["url"]
    nccl = p["nccl"]
    assert nccl["commit"] in nccl["archive"]["url"] and nccl["archive"]["root"] == "nccl-" + nccl["commit"]
    assert nccl["patch"]["url"].endswith("/nccl-2.30.7-dual-pci-domain.patch")
    assert nccl["patch"]["git_blob"].startswith("f4853e84")
    assert "code=sm_121" in nccl["nvcc_gencode"]
    assert p["reference"]["image_id"] == _conf("IMAGE")
    assert p["reference"]["nccl_lib_sha256"] == _conf("NCCL_LIB_SHA256")
    assert set(p["reference"]["frontend_runtime"]) == {
        "ld-linux-aarch64.so.1", "libc.so.6", "libgcc_s.so.1", "libm.so.6", "libstdc++.so.6"}


def test_tree_digest_equals_the_shell_pipeline(tmp_path):
    root = tmp_path / "t"
    for rel, body in {"a-b": "1", "a/b": "2", "B": "3", "a/c d/e.txt": "4", "build/x.o": "5", "z/build/k": "6",
                      ".hidden": "7"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body)
    os.symlink("B", root / "link")
    expected = subprocess.run(
        "find . -path ./build -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum",
        shell=True, cwd=root, capture_output=True, text=True, check=True).stdout.split()[0]
    assert b.tree_digest(root) == (expected, 6)


def test_serving_containers_detects_ranks_only():
    ps = "mirage-tp4-20261022-v1-r2\t\nmirage-bootstrap-serve\t\nother\ttp4-x\nmain-build\t\n"
    assert b.serving_containers(ps) == ["mirage-tp4-20261022-v1-r2", "other"]
    assert b.serving_containers("") == []


def test_configure_matches_the_production_build_recipe():
    flags = set(b.cmake_configure())
    for flag in ("-DMIRAGE_BUILD_RDMA_GATHER=ON", "-DMIRAGE_BUILD_RDMA_PEER=OFF",
                 "-DMIRAGE_MODEL_RUNTIME_BUILD_CUDA_PLATFORM=ON", "-DMIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART=ON",
                 "-DCMAKE_CUDA_ARCHITECTURES=121a", "-DMIRAGE_NVFP4_CODE_ARCH=sm_121a", "-DMIRAGE_V41_AOT_MODE=source",
                 "-DMIRAGE_BUILD_DEEPSEEK_V4_ROUTED=OFF", "-DMIRAGE_V4_NCCL_ROOT=/opt/nccl",
                 "-DMIRAGE_V41_AOT_HOST_INCLUDE_ROOTS=/usr/include;/usr/lib/gcc/aarch64-linux-gnu/13",
                 "-DMIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE=/metadata/toolchain.json"):
        assert flag in flags
    assert "mirage_deepseek_v41_serve" in b.DEFAULT_TARGETS


def _fake_verbs(root: Path) -> None:
    lib = root / "usr/lib/aarch64-linux-gnu"
    (root / "usr/include/infiniband").mkdir(parents=True)
    (root / "usr/include/infiniband/verbs.h").write_text("")
    (root / "usr/include/rdma").mkdir(parents=True)
    lib.mkdir(parents=True)
    (lib / "libibverbs.so.1.99.0").write_bytes(b"\x7fELF")
    os.symlink("libibverbs.so.1.99.0", lib / "libibverbs.so.1")
    for name in ("libnl-3.so.200", "libnl-route-3.so.200"):
        (lib / (name + ".26.0")).write_bytes(b"\x7fELF")
        os.symlink(name + ".26.0", lib / name)


def test_verbs_mounts_discover_the_library_version(tmp_path):
    _fake_verbs(tmp_path)
    mounts = b.verbs_mounts(str(tmp_path))
    dsts = {dst: src for src, dst, mode in mounts}
    assert all(mode == "ro" for _, _, mode in mounts)
    assert dsts["/usr/lib/aarch64-linux-gnu/libibverbs.so.1.99.0"].endswith("libibverbs.so.1.99.0")
    assert dsts["/usr/lib/aarch64-linux-gnu/libibverbs.so"] == dsts["/usr/lib/aarch64-linux-gnu/libibverbs.so.1"]
    assert dsts["/usr/lib/aarch64-linux-gnu/libnl-3.so.200"].endswith("libnl-3.so.200.26.0")
    shutil.rmtree(tmp_path / "usr/include/rdma")
    with pytest.raises(b.BootstrapError, match="libibverbs-dev"):
        b.verbs_mounts(str(tmp_path))


def test_dry_run_of_all_steps_is_host_neutral(tmp_path):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert b.main(["all", "--work", str(tmp_path / "w"), "--dry-run"]) == 0
    finally:
        b.DRY = False
    text = out.getvalue()
    for forbidden in ("/home/null", "spark-", "1.14.50.0", "c5cfdf9f", "tp4-build-deps"):
        assert forbidden not in text
    runs = [line for line in text.splitlines() if line.startswith("docker run ")]
    assert len(runs) == 2 + 1 + len(b.CPU_TESTS) + 1  # nccl, serve, tests, cargo build + closure
    assert all("--network none" in line and "--user " in line for line in runs)
    assert "-DMIRAGE_BUILD_RDMA_GATHER=ON" in text
    assert "patch -p1 --forward" in text and "NVCC_GENCODE=-gencode=arch=compute_121,code=sm_121" in text
    assert "--locked --offline --release" in text


def test_tree_wrapper_calls_the_tree_copy_of_bootstrap(tmp_path):
    layout = b.Layout(tmp_path / "w")
    layout.tree.mkdir(parents=True)
    wrapper = b.write_tree_wrapper(layout)
    body = wrapper.read_text()
    assert os.access(wrapper, os.X_OK)
    assert f"{layout.tree}/src/runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py serve" in body
    assert body.rstrip().endswith('-- "$@"')
    subprocess.run(["sh", "-n", str(wrapper)], check=True)


def test_serve_targets_follow_the_separator(tmp_path):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert b.main(["serve", "--work", str(tmp_path / "w"), "--dry-run", "--", "mirage_deepseek_v41_serve"]) == 0
    finally:
        b.DRY = False
    assert "--target mirage_deepseek_v41_serve >" in out.getvalue()


def test_serve_with_an_existing_image_derives_toolchain_json(tmp_path):
    image = "sha256:" + "c" * 64
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert b.main(["serve", "--work", str(tmp_path / "w"), "--image", image, "--dry-run"]) == 0
    finally:
        b.DRY = False
    lines = out.getvalue().splitlines()
    assert any(line.startswith("docker run --rm --network none --read-only --entrypoint /usr/bin/dpkg-query " + image)
               for line in lines)
    assert any(line.startswith("docker run ") and image in line and "mirage-bootstrap-serve" in line for line in lines)


def test_distribute_rejects_bad_destinations(tmp_path):
    layout = b.Layout(tmp_path / "w")
    layout.work.mkdir(parents=True)
    layout.manifest.write_text("{}")

    class A:
        hosts = ["-oProxyCommand=x"]

    with pytest.raises(b.BootstrapError, match="bad destination"):
        b.step_distribute(layout, A())


def test_fetch_gets_the_packages_tools_wheel_and_image(tmp_path):
    tools = b.pins()["packages_tools"]
    assert tools["image"]["ref"].startswith("nvcr.io/nvidia/pytorch:25.09-py3@sha256:f3b4a33f")
    assert tools["image"]["id"].startswith("sha256:8cd4d4cf")
    (wheel,) = tools["wheels"]
    assert (wheel["name"], wheel["version"]) == ("tokenizers", "0.23.3") and wheel["url"].endswith("/" + wheel["file"])
    assert "aarch64" in wheel["file"] and "abi3" in wheel["file"] and len(wheel["sha256"]) == 64
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert b.main(["fetch", "--work", str(tmp_path / "w"), "--dry-run"]) == 0
    finally:
        b.DRY = False
    text = out.getvalue()
    assert str(tmp_path / "w/toolchain/downloads/packages-tools" / wheel["file"]) in text
    assert "docker pull --platform linux/arm64 " + tools["image"]["ref"] in text
