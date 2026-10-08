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
import shutil
import subprocess

from .build import AUTHORITY, BuildError, _authority, _json, _sha, _write_json, verify_file
from .inventory import inventory_tree

RUST_CONTAINER_PREFIX = "/opt/rust-1.93.1"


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


def prepare_language(downloads: Path, image: str, output: Path) -> dict:
    """Extract verified JSON/Rust archives and install Rust in a local prefix."""
    verify_downloads(downloads)
    if output.exists() or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise BuildError("fresh language output and exact derived image ID required")
    output.mkdir(parents=True)
    distribution = output / "distribution"
    json_dir = output / "json"
    rust_prefix = output / "rust-1.93.1"
    for directory in (distribution, json_dir, rust_prefix):
        directory.mkdir()
    rust = _json(AUTHORITY.parent / "rust-public-authority.json")
    for component in ("rustc", "rust-std", "cargo"):
        record = rust["artifacts"][component]
        archive = downloads / Path(record["xz_url"]).name
        if _sha(archive) != record["xz_hash"]:
            raise BuildError("Rust component archive differs")
        _command(["tar", "-xJf", str(archive), "-C", str(distribution)], 180, output,
                 "extract-" + component)
    _command(["tar", "-xJf", str(downloads / "json.tar.xz"), "-C", str(json_dir)], 120,
             output, "extract-json")
    json_roots = list(json_dir.glob("*/CMakeLists.txt"))
    if len(json_roots) != 1:
        raise BuildError("JSON source archive root differs")
    inner = ("set -eu; "
             "for component in rustc rust-std cargo; do "
             "/bin/sh /distribution/${component}-1.93.1-aarch64-unknown-linux-gnu/install.sh "
             f"--prefix={RUST_CONTAINER_PREFIX} --disable-ldconfig; done; "
             f"{RUST_CONTAINER_PREFIX}/bin/rustc -Vv; {RUST_CONTAINER_PREFIX}/bin/cargo -V")
    name = "mirage-v41-rust-" + hashlib.sha256(str(output).encode()).hexdigest()[:16]
    command = ["docker", "run", "--rm", "--name", name, "--label", f"mirage.job={name}",
               "--network", "none", "--read-only", "--user", f"{os.getuid()}:{os.getgid()}",
               "--cpus", "4", "--memory", "6g", "--tmpfs", "/tmp:rw,size=2g",
               "-v", f"{distribution}:/distribution:ro", "-v", f"{rust_prefix}:{RUST_CONTAINER_PREFIX}:rw",
               "--entrypoint", "/bin/sh", image, "-ec", inner]
    components = [{"name": Path(rust["artifacts"][component]["xz_url"]).name,
                   "sha256": rust["artifacts"][component]["xz_hash"],
                   "bytes": (downloads / Path(rust["artifacts"][component]["xz_url"]).name).stat().st_size}
                  for component in ("rustc", "rust-std", "cargo")]
    _write_json(output / "language-launch.json", {"command": command, "components": components,
                                                  "json_source": str(json_roots[0].parent)})
    try:
        _command(command, 900, output, "install-rust")
    except BuildError:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=30, check=False)
        raise
    receipt = {"schema_version": 1, "image_id": image, "json_source": str(json_roots[0].parent),
               "json_archive_sha256": _sha(downloads / "json.tar.xz"),
               "rust_prefix": str(rust_prefix), "rust_manifest_sha256": rust["sha256"],
               "rust_tree": inventory_tree(rust_prefix), "json_tree": inventory_tree(json_roots[0].parent),
               "components": components, "exit_code": 0,
               "stdout_tail": (output / "install-rust.stdout").read_text(errors="replace")[-4096:],
               "offline": True, "gpu_used": False}
    _write_json(output / "language-completion.json", receipt)
    return receipt


def prepare_vendor(source: Path, rust_prefix: Path, image: str,
                   crate_cache: Path, output: Path) -> dict:
    """Run pinned Cargo vendor from separately downloaded, verified crate archives."""
    if output.exists() or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise BuildError("fresh vendor output and exact derived image ID required")
    lock = source / "runtime/services/deepseek_v41_agent/Cargo.lock"
    authority = _json(AUTHORITY.parent / "cargo-lock-inventory.json")
    if _sha(lock) != authority["cargo_lock_sha256"]:
        raise BuildError("Cargo.lock differs from public authority")
    packages = authority["registry_packages"]
    if len(packages) != 259:
        raise BuildError("Cargo package count differs")
    output.mkdir(parents=True)
    cache_source = crate_cache / "registry/cache/index.crates.io-1949cf8c6b5b557f"
    index_source = crate_cache / "registry/index/index.crates.io-1949cf8c6b5b557f"
    if not cache_source.is_dir() or not index_source.is_dir():
        raise BuildError("Cargo sparse index and crate cache are both required")
    shutil.copytree(crate_cache / "registry", output / "cargo-home/registry")
    cache = output / "cargo-home/registry/cache/index.crates.io-1949cf8c6b5b557f"
    for package in packages:
        name = package["name"] + "-" + package["version"] + ".crate"
        archive = cache / name
        if _sha(archive) != package["checksum"]:
            raise BuildError("official crate archive checksum differs")
    name = "mirage-v41-vendor-" + hashlib.sha256(str(output).encode()).hexdigest()[:16]
    command = ["docker", "run", "--rm", "--name", name, "--label", f"mirage.job={name}",
               "--network", "none", "--read-only", "--user", f"{os.getuid()}:{os.getgid()}",
               "--cpus", "4", "--memory", "6g", "--tmpfs", "/tmp:rw,size=1g",
               "-e", "CARGO_HOME=/workspace/output/cargo-home", "-e", "PATH=/opt/rust/bin:/usr/bin:/bin",
               "-v", f"{source.resolve()}:/workspace/src:ro", "-v", f"{rust_prefix.resolve()}:/opt/rust:ro",
               "-v", f"{output.resolve()}:/workspace/output:rw", "--entrypoint", "/opt/rust/bin/cargo", image,
               "vendor", "--locked", "--offline", "--versioned-dirs", "--manifest-path",
               "/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml", "/workspace/output/vendor"]
    try:
        _command(command, 900, output, "cargo-vendor")
    except BuildError:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=30, check=False)
        raise
    vendor = output / "vendor"
    expected = {(row["name"], row["version"]): row["checksum"] for row in packages}
    rows = []
    for (crate, version), checksum in sorted(expected.items()):
        directory = vendor / f"{crate}-{version}"
        if directory.is_symlink() or not directory.is_dir():
            raise BuildError("vendored crate directory differs")
        path = directory / ".cargo-checksum.json"
        body = _json(path)
        if body.get("package") != checksum or not isinstance(body.get("files"), dict):
            raise BuildError("vendored crate checksum differs")
        if any(p.is_symlink() for p in directory.rglob("*")):
            raise BuildError("vendored crate contains symlink")
        observed = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
        if observed != set(body["files"]) | {".cargo-checksum.json"}:
            raise BuildError("vendored crate file set differs")
        total = 0
        for relative, digest in body["files"].items():
            file = directory / relative
            if _sha(file) != digest:
                raise BuildError("vendored crate file differs")
            total += file.stat().st_size
        rows.append({"directory": directory.name, "name": crate, "version": version,
                     "package_sha256": checksum, "checksum_manifest_sha256": _sha(path),
                     "file_count": len(body["files"]), "bytes": total})
    receipt = {"schema_version": 1, "lock_sha256": _sha(lock), "packages": rows,
               "package_count": len(rows), "offline": True, "gpu_used": False}
    _write_json(output / "cargo-vendor-verified.json", receipt)
    return receipt


def fetch_crates(source: Path, rust_prefix: Path, crate_cache: Path, output: Path) -> dict:
    """Let pinned Cargo acquire sparse index/cache, then verify all lockfile crates."""
    if output.exists():
        raise BuildError("crate acquisition receipt output already exists")
    if crate_cache.exists() and any(crate_cache.iterdir()):
        raise BuildError("crate cache must be fresh")
    crate_cache.mkdir(parents=True, exist_ok=True)
    authority = _json(AUTHORITY.parent / "cargo-lock-inventory.json")
    lock = source / "runtime/services/deepseek_v41_agent/Cargo.lock"
    if _sha(lock) != authority["cargo_lock_sha256"]:
        raise BuildError("Cargo.lock differs from public crate authority")
    output.mkdir(parents=True)
    argv = [str(rust_prefix / "bin/cargo"), "fetch", "--locked", "--manifest-path",
            str(source / "runtime/services/deepseek_v41_agent/Cargo.toml")]
    env = {"CARGO_HOME": str(crate_cache.resolve()), "HOME": str(output.resolve()),
           "PATH": str(rust_prefix / "bin") + os.pathsep + "/usr/bin:/bin",
           "LANG": "C", "LC_ALL": "C"}
    for key in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy"):
        if key in os.environ:
            env[key] = os.environ[key]
    try:
        with (output / "cargo-fetch.stdout").open("wb") as stdout, (output / "cargo-fetch.stderr").open("wb") as stderr:
            fetch = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr, timeout=3600, check=False)
    except subprocess.TimeoutExpired as exc:
        raise BuildError("Cargo network acquisition exceeded 3600 seconds") from exc
    _write_json(output / "cargo-fetch.json", {"argv": argv, "exit_code": fetch.returncode,
                                                "environment": {"CARGO_HOME": env["CARGO_HOME"], "PATH": env["PATH"]}})
    if fetch.returncode:
        raise BuildError("pinned Cargo fetch failed")
    cache = crate_cache / "registry/cache/index.crates.io-1949cf8c6b5b557f"
    index = crate_cache / "registry/index/index.crates.io-1949cf8c6b5b557f"
    if not index.is_dir():
        raise BuildError("Cargo sparse index cache missing")
    records = []
    for package in authority["registry_packages"]:
        name = package["name"] + "-" + package["version"] + ".crate"
        url = package["download_url"]
        if not url.startswith("https://static.crates.io/crates/"):
            raise BuildError("crate URL differs from public origin")
        path = cache / name
        if _sha(path) != package["checksum"]:
            raise BuildError(f"crate archive checksum differs: {name}")
        records.append({"name": name, "url": url, "bytes": path.stat().st_size,
                        "sha256": package["checksum"]})
    if len(records) != 259:
        raise BuildError("crate acquisition count differs")
    receipt = {"schema_version": 1, "lock_sha256": authority["cargo_lock_sha256"],
               "archives": records, "count": len(records),
               "sparse_index_tree": inventory_tree(index)}
    _write_json(output / "crate-acquisition.json", receipt)
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--base-image")
    p.add_argument("--language-image")
    p.add_argument("--vendor-source", type=Path)
    p.add_argument("--rust-prefix", type=Path)
    p.add_argument("--crate-cache", type=Path)
    p.add_argument("--fetch-crates", action="store_true")
    args = p.parse_args()
    if args.fetch_crates:
        if not args.crate_cache or not args.vendor_source or not args.rust_prefix:
            raise BuildError("crate acquisition requires source, Rust prefix and cache")
        receipt = fetch_crates(args.vendor_source, args.rust_prefix, args.crate_cache, args.output)
    elif args.vendor_source:
        if not args.language_image or not args.rust_prefix or not args.crate_cache:
            raise BuildError("vendor preparation requires image, Rust prefix, and crate cache")
        receipt = prepare_vendor(args.vendor_source, args.rust_prefix, args.language_image,
                                 args.crate_cache, args.output)
    elif args.language_image:
        if not args.downloads:
            raise BuildError("language preparation requires --downloads")
        receipt = prepare_language(args.downloads, args.language_image, args.output)
    elif args.base_image:
        if not args.downloads:
            raise BuildError("image installation requires --downloads")
        receipt = install_image(args.downloads, args.base_image, args.output)
    else:
        if not args.downloads:
            raise BuildError("input verification requires --downloads")
        if args.output.exists():
            raise BuildError("output already exists")
        receipt = verify_downloads(args.downloads)
        args.output.mkdir(parents=True)
        _write_json(args.output / "verified-downloads.json", receipt)
    print(json.dumps({"output": str(args.output), "schema_version": receipt["schema_version"],
                      "package_count": receipt.get("package_count", receipt.get("count", len(receipt.get("packages", [])))),
                      "installed_image_id": receipt.get("installed_image_id"),
                      "offline": receipt.get("offline")}, sort_keys=True))


if __name__ == "__main__":
    main()
