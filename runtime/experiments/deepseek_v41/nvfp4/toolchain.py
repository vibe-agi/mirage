"""Verify downloaded public inputs and install the pinned offline arm64 build image.

Download/pull happens separately. This helper consumes only caller paths, changes
only its fresh Docker container/image, and retains installation evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import time

from .build import AUTHORITY, BuildError, _authority, _json, _sha, _write_json, verify_file


def selected_debs() -> list[tuple[str, dict]]:
    root = AUTHORITY.parent
    cuda = _json(root / "cuda-selected-closure.json")["records"]
    ubuntu = _json(root / "ubuntu-selected-closure.json")["records"]
    if len(cuda) != 19 or len(ubuntu) != 137:
        raise BuildError("selected public package closure count differs")
    return [("nvidia", x) for x in cuda] + [("ubuntu", x) for x in ubuntu]


def _name(row: dict) -> str:
    name = PurePosixPath(row["Filename"]).name
    if not name.endswith(".deb") or name in (".", ".."):
        raise BuildError("invalid package filename")
    return name


def verify_downloads(downloads: Path) -> dict:
    """Verify every selected archive before an offline image installation."""
    authority = _authority()
    records = []
    for group, row in selected_debs():
        path = downloads / group / _name(row)
        verify_file(path, {"bytes": int(row["Size"]), "sha256": row["SHA256"]})
        records.append({"group": group, "package": row["Package"], "version": row["Version"],
                        "url": row["public_url"], "bytes": int(row["Size"]), "sha256": row["SHA256"]})
    wheel = authority["tilelang_wheel"]
    verify_file(downloads / "tilelang.whl", {"bytes": wheel["bytes"], "sha256": wheel["sha256"]})
    json_path = downloads / "json.tar.xz"
    if _sha(json_path) != authority["json_source"]["sha256"]:
        raise BuildError("official JSON source archive differs")
    rust = _json(AUTHORITY.parent / "rust-public-authority.json")
    for component in ("rustc", "rust-std", "cargo"):
        record = rust["artifacts"][component]
        path = downloads / Path(record["xz_url"]).name
        if _sha(path) != record["xz_hash"]:
            raise BuildError("official Rust component differs")
    return {"schema_version": 1, "authority_index_sha256": _sha(AUTHORITY),
            "packages": records, "json_sha256": _sha(json_path), "wheel_sha256": wheel["sha256"],
            "rust_manifest_sha256": rust["sha256"]}


def _command(argv: list[str], timeout: int, output: Path, name: str) -> subprocess.CompletedProcess:
    try:
        with (output / f"{name}.stdout").open("wb") as out, (output / f"{name}.stderr").open("wb") as err:
            result = subprocess.run(argv, stdout=out, stderr=err, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        if name == "simulate":
            container_name = argv[argv.index("--name") + 1]
            subprocess.run(["docker", "kill", container_name], capture_output=True, timeout=30, check=False)
        raise BuildError(f"{name} exceeded finite timeout") from exc
    _write_json(output / f"{name}.json", {"argv": argv, "exit_code": result.returncode})
    if result.returncode:
        raise BuildError(f"{name} failed with exit {result.returncode}")
    return result


def install_image(downloads: Path, base_image: str, output: Path) -> dict:
    """Simulate exact APT closure, then install it into one disposable container."""
    if output.exists():
        raise BuildError("output already exists")
    verified = verify_downloads(downloads)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", base_image):
        raise BuildError("base image must be an exact local image ID")
    base = _json(AUTHORITY.parent / "cuda-base-image-authority.json")
    if base_image != base["config_digest"]:
        raise BuildError("base image config digest differs from public origin")
    inspect = subprocess.run(["docker", "image", "inspect", base_image], capture_output=True,
                             text=True, timeout=30, check=True)
    image = json.loads(inspect.stdout)[0]
    config = _json(AUTHORITY.parent / "cuda-base-image-arm64-config.json")
    if (image.get("Id") != base_image or image.get("Architecture") != "arm64" or image.get("Os") != "linux" or
            image.get("RootFS", {}).get("Layers") != config["rootfs"]["diff_ids"]):
        raise BuildError("local base image rootfs differs from official arm64 child")
    output.mkdir(parents=True)
    _write_json(output / "verified-downloads.json", verified)
    _write_json(output / "base-inspect.json", image)
    name = "mirage-v41-public-install-" + hashlib.sha256(str(output).encode()).hexdigest()[:16]
    mounts = ["-v", f"{(downloads / 'ubuntu').resolve()}:/inputs/ubuntu:ro",
              "-v", f"{(downloads / 'nvidia').resolve()}:/inputs/nvidia:ro"]
    common = ["--network", "none", "--cpus", "4", "--memory", "8g", "--label", f"mirage.job={name}", *mounts]
    apt_flags = "-o Dir::Etc::sourcelist=/dev/null -o Dir::Etc::sourceparts=-"
    simulate_script = ("export LC_ALL=C; apt-get --simulate --no-download --no-install-recommends " +
                       apt_flags + " install /inputs/ubuntu/*.deb /inputs/nvidia/*.deb")
    simulate = ["docker", "run", "--rm", "--name", name + "-simulate", *common,
                "--entrypoint", "/bin/sh", base_image, "-ec", simulate_script]
    _command(simulate, 180, output, "simulate")
    expected = {row["Package"]: row["Version"] for _, row in selected_debs()}
    lines = (output / "simulate.stdout").read_text().splitlines()
    for line in lines:
        if line.startswith("Remv ") or line.startswith("Del "):
            raise BuildError("offline APT simulation requested package removal/download")
        if line.startswith("Inst "):
            found = re.match(r"Inst (\S+)(?: \[[^]]+\])? \((\S+)", line)
            if not found or expected.get(found.group(1).split(":")[0]) != found.group(2):
                raise BuildError("offline APT simulation selected undeclared package/version")
    install_script = ("export LC_ALL=C DEBIAN_FRONTEND=noninteractive; apt-get --yes --no-install-recommends " +
                      apt_flags + " install /inputs/ubuntu/*.deb /inputs/nvidia/*.deb\n" +
                      "mkdir -p /opt/nccl\n" +
                      "ln -s /usr/include /opt/nccl/include\n" +
                      "ln -s /usr/lib/aarch64-linux-gnu /opt/nccl/lib\n" +
                      "test -f /usr/include/nccl.h\n" +
                      "test -f /usr/lib/aarch64-linux-gnu/libnccl.so.2\n" +
                      "test -f /usr/local/cuda-13.0/targets/sbsa-linux/include/nvtx3/nvToolsExt.h\n" +
                      "/usr/local/cuda-13.0/bin/nvcc --version\n/usr/bin/g++-13 -dumpfullversion\ncmake --version\n")
    create = ["docker", "create", "--name", name, *common, "--entrypoint", "/bin/sh", base_image,
              "-ec", install_script]
    created = subprocess.run(create, capture_output=True, text=True, timeout=30, check=True)
    cid = created.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{64}", cid):
        raise BuildError("Docker create returned invalid container ID")
    _write_json(output / "install-launch.json", {"argv": create, "container_id": cid})
    try:
        _command(["docker", "start", "--attach", cid], 660, output, "install")
        commit = subprocess.run(["docker", "commit", cid], capture_output=True, text=True,
                                timeout=300, check=True)
        installed_image = commit.stdout.strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", installed_image):
            raise BuildError("Docker commit returned invalid image ID")
        (output / "installed-image.id").write_text(installed_image + "\n")
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=30, check=False)
    query = subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only",
                            "--entrypoint", "/usr/bin/dpkg-query", installed_image,
                            "-W", "-f=${Package}\\t${Version}\\n"],
                           capture_output=True, text=True, timeout=60, check=True)
    inventory = output / "dpkg-inventory.tsv"
    inventory.write_text(query.stdout)
    actual = dict(line.split("\t", 1) for line in query.stdout.splitlines())
    if any(actual.get(name) != version for name, version in expected.items()):
        raise BuildError("installed package versions differ")
    receipt = {"schema_version": 1, "installed_image_id": installed_image,
               "base_image_id": base_image, "offline": True, "gpu_used": False,
               "verified_selected_packages": len(expected), "total_installed_packages": len(actual),
               "dpkg_inventory_sha256": _sha(inventory), "authority_index_sha256": _sha(AUTHORITY),
               "verified_downloads_sha256": _sha(output / "verified-downloads.json")}
    _write_json(output / "install-completion.json", receipt)
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--base-image")
    args = p.parse_args()
    if args.base_image:
        receipt = install_image(args.downloads, args.base_image, args.output)
    else:
        if args.output.exists():
            raise BuildError("output already exists")
        receipt = verify_downloads(args.downloads)
        args.output.mkdir(parents=True)
        _write_json(args.output / "verified-downloads.json", receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
