#!/usr/bin/env python3
"""Build every binary the TP4 service needs from this repository and public inputs.

    bootstrap.py STEP --work WORK [options]

Steps, in order (`all` runs fetch .. manifest):
  fetch      network: pinned .debs, TileLang wheel, nlohmann/json, Rust, CUTLASS, NCCL + patch, the build-packages tokenizers wheel; docker pull (+ the packages tools image)
             of the official CUDA base; verifies every byte and the CUTLASS tree (no container)
  image      install the pinned package closure into the base (toolchain.py), tag it, write toolchain.json
  rust       Rust 1.93.1 prefix (container), Cargo.lock crates (network, host cargo), offline vendor (container)
  nccl       NCCL 2.30.7 + dual-PCI-domain patch, built in the image -> WORK/nccl/lib
  serve      the serve and its tests in the image (RDMA gather on), build tree WORK/build/mirage
  cpu-tests  the CPU unit tests of that build tree, networkless
  frontend   mirage-model-server (pinned Rust, vendored crates) and its loader/libc closure
             -> WORK/frontend/mirage-model-server, WORK/frontend-runtime/
  manifest   re-hash every output -> WORK/toolchain-manifest.json (+ the cluster-config values)
  verify     re-hash the outputs named by WORK/toolchain-manifest.json
  distribute copy image, NCCL, frontend and manifest to other hosts (same WORK path) and verify there,
             for clusters whose hosts ssh each other; the default is the operator-driven, ring-routed
             `mirage_cluster.py distribute-toolchain CLUSTER` (toolchain_dist.py)

Every container step is CPU-only and refuses to run beside a live serving rank. Nothing here names a
host or a host path: WORK is the only location (C1's work_root gives the same layout). --dry-run
prints each docker/ssh/network action instead of running it.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PINS_PATH = HERE / "pins.json"
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA = "mirage.tp4.toolchain-manifest.v1"
DEFAULT_TARGETS = ("mirage_tp2_rdma_gather", "mirage_tp4_rdma_gather_probe", "mirage_deepseek_v41_serve",
                   "mirage_tp2_rdma_plan_test", "mirage_tp2_serving_test", "mirage_tp2_memory_protocol_test",
                   "mirage_tp2_n_rank_test", "mirage_tp2_spmd_lifecycle_test")
CPU_TESTS = ("mirage_tp2_rdma_plan_test", "mirage_tp2_serving_test", "mirage_tp2_memory_protocol_test",
             "mirage_tp2_n_rank_test", "mirage_tp2_spmd_lifecycle_test")
LIBDIR = "/usr/lib/aarch64-linux-gnu"
CUDA = "/usr/local/cuda-13.0"
TOOLCHAIN_SCOPE = ("independently installed official base plus explicit pinned offline package inputs; "
                   "actual image IDs retained per host; model unqualified")
DRY = False


class BootstrapError(RuntimeError):
    pass


# ---- small helpers ----------------------------------------------------------------------------------
def pins() -> dict:
    return json.loads(PINS_PATH.read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> dict:
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def say(msg: str) -> None:
    print("bootstrap: " + msg, file=sys.stderr, flush=True)


def run(argv: list[str], *, timeout: int, log: Path | None = None, check: bool = True,
        capture: bool = False, stdin=None, stdout=None) -> subprocess.CompletedProcess | None:
    """Run one command (or print it under --dry-run). `log` receives stdout+stderr."""
    if DRY:
        print(shlex.join(argv))
        return None
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as out:
            result = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, timeout=timeout, stdin=stdin)
    elif capture:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=stdin)
    else:
        result = subprocess.run(argv, timeout=timeout, stdin=stdin, stdout=stdout)
    if check and result.returncode:
        tail = ""
        if log is not None:
            tail = "\n" + log.read_text(errors="replace")[-4000:]
        elif capture:
            tail = "\n" + (result.stderr or "")[-4000:]
        raise BootstrapError(f"command failed (exit {result.returncode}): {shlex.join(argv)}{tail}")
    return result


class Layout:
    """Every path under WORK. Matches C1's defaults when WORK is the cluster's work_root."""

    def __init__(self, work: Path, tree: Path | None = None):
        self.work = work.resolve()
        t = self.work / "toolchain"
        self.toolchain = t
        self.downloads = t / "downloads"
        self.image_dir = t / "image"
        self.language = t / "language"
        self.rust_prefix = t / "language" / "rust-1.93.1"
        self.crates = t / "crates"
        self.crates_receipt = t / "crates-receipt"
        self.vendor_dir = t / "vendor"
        self.cutlass = t / "cutlass"
        self.toolchain_json = t / "toolchain.json"
        self.receipts = t / "receipts"
        self.nccl = self.work / "nccl"
        self.nccl_src = self.nccl / "src"
        self.nccl_lib = self.nccl / "lib"
        self.tree = (tree or self.work / "build" / "mirage").resolve()
        self.frontend = self.work / "frontend"
        self.frontend_runtime = self.work / "frontend-runtime"
        self.manifest = self.work / "toolchain-manifest.json"

    def receipt(self, step: str) -> Path:
        return self.receipts / (step + ".json")

    def json_source(self) -> Path:
        roots = sorted(self.language.glob("json/*/CMakeLists.txt"))
        if len(roots) != 1:
            raise BootstrapError("nlohmann/json source missing: run `rust` (language) first")
        return roots[0].parent


def load_receipt(layout: Layout, step: str) -> dict:
    path = layout.receipt(step)
    if not path.is_file():
        raise BootstrapError(f"{path} missing: run the `{step}` step first")
    return json.loads(path.read_text())


def image_id(layout: Layout, override: str | None) -> str:
    if override:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", override):
            raise BootstrapError("--image must be a full local image ID (sha256:<64 hex>)")
        return override
    if DRY and not layout.receipt("image").is_file():
        return "sha256:" + "0" * 64
    return load_receipt(layout, "image")["image_id"]


def serving_containers(docker_ps: str) -> list[str]:
    """Running rank containers in `docker ps` NAME<TAB>mirage.tp4-label lines (tp4.sh: mirage-GEN-rN)."""
    busy = []
    for line in docker_ps.splitlines():
        name, _, label = line.partition("\t")
        if label.strip() or re.fullmatch(r"mirage-.+-r\d+", name.strip()):
            busy.append(name.strip())
    return busy


def host_idle() -> None:
    """Refuse container work beside a live rank (build containers can push a rank below its floor)."""
    if DRY:
        return
    out = run(["docker", "ps", "--format", "{{.Names}}\t{{.Label \"mirage.tp4\"}}"], timeout=30, capture=True)
    busy = serving_containers(out.stdout)
    if busy:
        raise BootstrapError("serving containers are running here (" + ", ".join(busy) +
                             "); stop the service first: builds never run beside a live rank")


def docker_run_argv(name: str, image: str, *, mounts: list[tuple[str, str, str]], env: dict[str, str],
                    command: list[str], cpus: int, memory: str, workdir: str | None = None,
                    entrypoint: str = "/bin/bash", read_only: bool = False, tmpfs: str | None = None,
                    user: str | None = None) -> list[str]:
    argv = ["docker", "run", "--rm", "--name", name, "--label", "mirage.bootstrap=" + name,
            "--network", "none", f"--cpus={cpus}", f"--memory={memory}",
            "--user", user or f"{os.getuid()}:{os.getgid()}"]
    if read_only:
        argv.append("--read-only")
    if tmpfs:
        argv += ["--tmpfs", tmpfs]
    for src, dst, mode in mounts:
        argv += ["-v", f"{src}:{dst}:{mode}"]
    for key in sorted(env):
        argv += ["-e", f"{key}={env[key]}"]
    if workdir:
        argv += ["-w", workdir]
    return argv + ["--entrypoint", entrypoint, image, *command]


# ---- fetch -------------------------------------------------------------------------------------------
def download(url: str, path: Path, sha256: str | None, size: int | None = None, *, strict: bool = True) -> bool:
    """Fetch url to path unless a verified copy exists. Returns whether the digest matched."""
    if path.is_file() and (sha256 is None or sha256_file(path) == sha256):
        return True
    if DRY:
        print(f"curl --fail --location -o {shlex.quote(str(path))} {shlex.quote(url)}")
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "mirage-bootstrap"})
    for attempt in range(4):  # public mirrors reset connections now and then
        h = hashlib.sha256()
        count = 0
        try:
            with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
                    h.update(chunk)
                    count += len(chunk)
            break
        except OSError as exc:
            if attempt == 3:
                raise BootstrapError(f"download failed: {url}: {exc}") from exc
            time.sleep(5 * (attempt + 1))
    ok = (sha256 is None or h.hexdigest() == sha256) and (size is None or count == size)
    if not ok and strict:
        tmp.unlink()
        raise BootstrapError(f"download differs from its pin: {url} (sha256 {h.hexdigest()}, {count} bytes)")
    os.replace(tmp, path)
    return ok


def nccl_inputs(layout: Layout) -> tuple[Path, Path]:
    p = pins()["nccl"]
    return (layout.downloads / ("nccl-" + p["commit"] + ".tar.gz"),
            layout.downloads / Path(p["patch"]["url"]).name)


def packages_wheel(layout: Layout, wheel: dict) -> Path:
    """Where `fetch` puts a build-packages wheel (mirage_packages.py reads the same path)."""
    return layout.downloads / "packages-tools" / wheel["file"]


def cutlass_archive(layout: Layout) -> Path:
    return layout.downloads / ("cutlass-" + pins()["cutlass"]["commit"] + ".tar.gz")


def base_image_ref() -> tuple[str, str]:
    from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY
    base = json.loads((AUTHORITY.parent / "cuda-base-image-authority.json").read_text())
    return base["tag"].split(":")[0] + "@" + base["arm64_manifest_digest"], base["config_digest"]


def step_fetch(layout: Layout, args) -> dict:
    from runtime.experiments.deepseek_v41.nvfp4 import toolchain
    from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY
    authority = json.loads(AUTHORITY.read_text())
    d = layout.downloads
    for group, row in toolchain.selected_debs():
        download(row["public_url"], d / group / toolchain._name(row), row["SHA256"], int(row["Size"]))
    wheel = authority["tilelang_wheel"]
    download(wheel["url"], d / "tilelang.whl", wheel["sha256"], wheel["bytes"])
    download(authority["json_source"]["url"], d / "json.tar.xz", authority["json_source"]["sha256"])
    rust = json.loads((AUTHORITY.parent / "rust-public-authority.json").read_text())
    for component in ("rustc", "rust-std", "cargo"):
        record = rust["artifacts"][component]
        download(record["xz_url"], d / Path(record["xz_url"]).name, record["xz_hash"])
    p = pins()
    archive_ok = {}
    archive_ok["cutlass"] = download(p["cutlass"]["archive"]["url"], cutlass_archive(layout),
                                     p["cutlass"]["archive"]["sha256"], strict=False)
    nccl_tar, nccl_patch = nccl_inputs(layout)
    archive_ok["nccl"] = download(p["nccl"]["archive"]["url"], nccl_tar, p["nccl"]["archive"]["sha256"], strict=False)
    download(p["nccl"]["patch"]["url"], nccl_patch, p["nccl"]["patch"]["sha256"], p["nccl"]["patch"]["bytes"])
    tools = p["packages_tools"]
    for wheel in tools["wheels"]:  # build-packages: tp4-literals' tokenizer (mounted, never installed)
        download(wheel["url"], packages_wheel(layout, wheel), wheel["sha256"], wheel["bytes"])
    hub_ref, config_digest = base_image_ref()
    # The same manifest digest is published on NVIDIA's registry and Docker Hub; the digest pins the bytes, so
    # either mirror is fine. nvcr.io first: Docker Hub is unreachable from some networks (e.g. mainland China).
    ref = None
    for candidate in ("nvcr.io/" + hub_ref, hub_ref):
        pulled = run(["docker", "pull", "--platform", "linux/arm64", candidate], timeout=1800, check=False)
        if pulled is None or pulled.returncode == 0:  # None: --dry-run
            ref = candidate
            break
    if ref is None:
        raise BootstrapError(f"cannot pull the CUDA base image {hub_ref} from nvcr.io or Docker Hub")
    run(["docker", "pull", "--platform", tools["image"]["platform"], tools["image"]["ref"]], timeout=3600)
    if DRY:
        return {}
    tools_local = run(["docker", "image", "inspect", "--format", "{{.Id}}", tools["image"]["ref"]], timeout=30,
                      capture=True).stdout.strip()
    if tools_local != tools["image"]["id"]:
        raise BootstrapError(f"the packages tools image {tools['image']['ref']} has local ID {tools_local}, "
                             f"not {tools['image']['id']} (containerd image store? see the base image note)")
    local = run(["docker", "image", "inspect", "--format", "{{.Id}}", ref], timeout=30, capture=True).stdout.strip()
    if local != config_digest:
        raise BootstrapError(
            f"the pulled base image has local ID {local}, not its config digest {config_digest}: this Docker "
            "uses the containerd image store. Use the classic overlay2 store (DGX OS default; /etc/docker/"
            'daemon.json {"features": {"containerd-snapshotter": false}}, restart docker) and fetch again')
    verified = toolchain.verify_downloads(d)
    cutlass = extract_cutlass(layout)
    receipt = {"schema": SCHEMA, "step": "fetch", "verified_downloads": verified, "base_image": ref,
               "base_image_id": local, "packages_tools_image_id": tools_local, "cutlass_tree_files": cutlass,
               "archive_digest_matched": archive_ok,
               "nccl_patch_sha256": sha256_file(nccl_patch), "nccl_archive_sha256": sha256_file(nccl_tar)}
    write_json(layout.receipt("fetch"), receipt)
    return receipt


def extract_cutlass(layout: Layout) -> int:
    """Extract CUTLASS at the pinned commit and check all 7934 files against the public inventory."""
    from runtime.experiments.deepseek_v41.nvfp4.build import _verify_cutlass_authority
    from runtime.experiments.deepseek_v41.nvfp4.inventory import inventory_tree
    inventory = layout.toolchain / "cutlass-inventory.json"
    if not layout.cutlass.is_dir():
        pending = layout.toolchain / ".cutlass.pending"
        shutil.rmtree(pending, ignore_errors=True)
        pending.mkdir(parents=True)
        root = "cutlass-" + pins()["cutlass"]["commit"]
        with tarfile.open(cutlass_archive(layout)) as tar:
            selected = []
            for m in tar.getmembers():
                if m.name == root:
                    continue
                if (not m.name.startswith(root + "/") or not (m.isfile() or m.isdir())
                        or ".." in Path(m.name).parts):
                    raise BootstrapError(f"unexpected CUTLASS archive member {m.name}")
                m.name = m.name[len(root) + 1:]
                selected.append(m)
            kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tar.extractall(pending, members=selected, **kwargs)
        os.replace(pending, layout.cutlass)
    write_json(inventory, inventory_tree(layout.cutlass))
    _verify_cutlass_authority(layout.cutlass, inventory)
    return 7934


# ---- image -------------------------------------------------------------------------------------------
def toolchain_json_bytes(dpkg_inventory_sha256: str) -> bytes:
    """The AOT toolchain provenance (MIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE) of an installed image.

    Base image manifest digest plus every selected package archive (sorted by package name) and the
    image's observed dpkg inventory. Reproduces production's file byte for byte from the same inventory.
    """
    from runtime.experiments.deepseek_v41.nvfp4 import toolchain
    from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY
    base = json.loads((AUTHORITY.parent / "cuda-base-image-authority.json").read_text())
    rows = sorted(({"name": row["Package"] + "=" + row["Version"], "sha256": row["SHA256"]}
                   for _, row in toolchain.selected_debs()), key=lambda r: r["name"].split("=")[0])
    value = {"inputs": [{"name": base["tag"] + "-linux-arm64", "sha256": base["arm64_manifest_digest"][7:]}] + rows,
             "observed_dpkg_inventory_sha256": dpkg_inventory_sha256,
             "schema": "mirage.v41.aot-toolchain.v1", "scope": TOOLCHAIN_SCOPE}
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def derive_toolchain_json(layout: Layout, image: str) -> None:
    """toolchain.json for an existing image (--image): its dpkg inventory, as install_image records it."""
    host_idle()
    argv = ["docker", "run", "--rm", "--network", "none", "--read-only", "--entrypoint", "/usr/bin/dpkg-query",
            image, "-W", "-f=${Package}\\t${Version}\\n"]
    result = run(argv, timeout=60, capture=True)
    if DRY:
        return
    inventory = layout.toolchain / "image-dpkg-inventory.tsv"
    inventory.parent.mkdir(parents=True, exist_ok=True)
    inventory.write_text(result.stdout)
    digest = sha256_file(inventory)
    layout.toolchain_json.write_bytes(toolchain_json_bytes(digest))
    if digest != pins()["reference"]["dpkg_inventory_sha256"]:
        say(f"WARNING: {image} has dpkg inventory {digest}, not the production image's")


def step_image(layout: Layout, args) -> dict:
    from runtime.experiments.deepseek_v41.nvfp4 import toolchain
    _, config_digest = base_image_ref()
    if layout.receipt("image").is_file():
        say("image: receipt exists, reusing " + load_receipt(layout, "image")["image_id"])
        return load_receipt(layout, "image")
    host_idle()
    if DRY:
        print(f"python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain --downloads {layout.downloads} "
              f"--base-image {config_digest} --output {layout.image_dir}")
        print(f"docker tag <installed image> mirage-build-env:bootstrap-<id12>")
        return {}
    receipt = toolchain.install_image(layout.downloads, config_digest, layout.image_dir)
    image = receipt["installed_image_id"]
    tag = "mirage-build-env:bootstrap-" + image[7:19]
    run(["docker", "tag", image, tag], timeout=30)
    inventory_sha = sha256_file(layout.image_dir / "dpkg-inventory.tsv")
    layout.toolchain_json.write_bytes(toolchain_json_bytes(inventory_sha))
    ref = pins()["reference"]
    out = {"schema": SCHEMA, "step": "image", "image_id": image, "tag": tag, "base_image_id": config_digest,
           "dpkg_inventory_sha256": inventory_sha,
           "dpkg_inventory_matches_reference": inventory_sha == ref["dpkg_inventory_sha256"],
           "toolchain_json": describe(layout.toolchain_json),
           "toolchain_json_matches_reference": sha256_file(layout.toolchain_json) == ref["toolchain_json_sha256"]}
    if not out["dpkg_inventory_matches_reference"]:
        say("WARNING: the installed package inventory differs from the production image's "
            "(see toolchain/image/dpkg-inventory.tsv); the build is a new toolchain")
    write_json(layout.receipt("image"), out)
    return out


# ---- rust (language, crates, vendor) -------------------------------------------------------------------
def step_rust(layout: Layout, args) -> dict:
    from runtime.experiments.deepseek_v41.nvfp4 import toolchain
    from runtime.experiments.deepseek_v41.nvfp4.build import AUTHORITY, verify_tree
    image = image_id(layout, args.image)
    source = REPO
    if DRY:
        print(f"python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain --downloads {layout.downloads} "
              f"--language-image {image} --output {layout.language}")
        print(f"python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain --fetch-crates --vendor-source {source} "
              f"--rust-prefix {layout.rust_prefix} --crate-cache {layout.crates} --output {layout.crates_receipt}")
        print(f"python3 -m runtime.experiments.deepseek_v41.nvfp4.toolchain --vendor-source {source} "
              f"--language-image {image} --rust-prefix {layout.rust_prefix} --crate-cache {layout.crates} "
              f"--output {layout.vendor_dir}")
        return {}
    if not (layout.language / "language-completion.json").is_file():
        host_idle()
        toolchain.prepare_language(layout.downloads, image, layout.language)
    language = json.loads((layout.language / "language-completion.json").read_text())
    tree_pins = json.loads((AUTHORITY.parent / "language-tree-pins.json").read_text())
    for name, tree in (("json", language["json_tree"]), ("rust", language["rust_tree"])):
        root = layout.json_source() if name == "json" else layout.rust_prefix
        if verify_tree(root, tree["files"]) != tree_pins[name + "_tree_id"]:
            raise BootstrapError(f"installed {name} tree differs from the pinned public extraction")
    if not (layout.crates_receipt / "crate-acquisition.json").is_file():
        toolchain.fetch_crates(source, layout.rust_prefix, layout.crates, layout.crates_receipt)
    if not (layout.vendor_dir / "cargo-vendor-verified.json").is_file():
        host_idle()
        toolchain.prepare_vendor(source, layout.rust_prefix, image, layout.crates, layout.vendor_dir)
    vendor = json.loads((layout.vendor_dir / "cargo-vendor-verified.json").read_text())
    out = {"schema": SCHEMA, "step": "rust", "image_id": image,
           "json_tree_id": tree_pins["json_tree_id"], "rust_tree_id": tree_pins["rust_tree_id"],
           "cargo_lock_sha256": vendor["lock_sha256"], "vendored_crates": vendor["package_count"]}
    write_json(layout.receipt("rust"), out)
    return out


# ---- nccl --------------------------------------------------------------------------------------------
def tree_digest(root: Path, exclude: str = "build") -> tuple[str, int]:
    """`find . -path ./build -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum`."""
    names = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        if rel == ".":
            dirnames[:] = [n for n in dirnames if n != exclude]
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.isfile(path) and not os.path.islink(path):
                names.append("./" + os.path.normpath(os.path.join(rel, name)))
    names.sort(key=lambda s: s.encode())
    h = hashlib.sha256()
    for name in names:
        h.update(f"{sha256_file(root / name[2:])}  {name}\n".encode())
    return h.hexdigest(), len(names)


def nccl_argv(layout: Layout, image: str, jobs: int) -> list[str]:
    p = pins()["nccl"]
    tar, patch = nccl_inputs(layout)
    # Same container paths as the production build (/src/nccl-build, BUILDDIR inside it), NCCL's default
    # CUDA_HOME=/usr/local/cuda when the image has that link.
    script = ("set -eu; cd /src; test ! -e nccl-build; "
              f"tar -xzf /inputs/{tar.name}; mv {p['archive']['root']} nccl-build; cd nccl-build; "
              f"patch -p1 --forward -s -i /inputs/{patch.name}; "
              f"cuda=; [ -x /usr/local/cuda/bin/nvcc ] || cuda=CUDA_HOME={CUDA}; "
              f"make -j{jobs} src.build BUILDDIR=/src/nccl-build/build NVCC_GENCODE={p['nvcc_gencode']} $cuda")
    return docker_run_argv("mirage-bootstrap-nccl", image,
                           mounts=[(str(layout.nccl_src), "/src", "rw"), (str(layout.downloads), "/inputs", "ro")],
                           env={"PATH": f"{CUDA}/bin:/usr/bin:/bin", "HOME": "/tmp"},
                           command=["-c", script], cpus=jobs, memory="32g")


def step_nccl(layout: Layout, args) -> dict:
    p = pins()
    image = image_id(layout, args.image)
    tar, patch = nccl_inputs(layout)
    if not DRY and sha256_file(patch) != p["nccl"]["patch"]["sha256"]:
        raise BootstrapError("NCCL patch differs from its pin: run fetch")
    built = layout.nccl_src / "nccl-build" / "build" / "lib" / ("libnccl.so." + p["nccl"]["version"])
    if not built.is_file():
        host_idle()
        if not DRY:
            if (layout.nccl_src / "nccl-build").exists():
                raise BootstrapError(f"{layout.nccl_src / 'nccl-build'} holds a failed build: remove it and retry")
            layout.nccl_src.mkdir(parents=True, exist_ok=True)
        run(nccl_argv(layout, image, args.jobs), timeout=5400, log=layout.nccl / "nccl-build.log")
    if DRY:
        return {}
    digest, files = tree_digest(layout.nccl_src / "nccl-build")
    if (digest, files) != (p["nccl"]["patched_tree"]["digest"], p["nccl"]["patched_tree"]["files"]):
        raise BootstrapError(f"patched NCCL source tree differs from its pin ({digest}, {files} files)")
    data = built.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or int.from_bytes(data[18:20], "little") != 183:
        raise BootstrapError("built NCCL is not an AArch64 ELF64 library")
    layout.nccl_lib.mkdir(parents=True, exist_ok=True)
    name = built.name
    tmp = layout.nccl_lib / ("." + name + ".tmp")
    shutil.copyfile(built, tmp)
    tmp.chmod(0o755)
    os.replace(tmp, layout.nccl_lib / name)
    for link, target in (("libnccl.so.2", name), ("libnccl.so", "libnccl.so.2")):
        path = layout.nccl_lib / link
        if path.is_symlink() or path.exists():
            path.unlink()
        path.symlink_to(target)
    lib = describe(layout.nccl_lib / name)
    out = {"schema": SCHEMA, "step": "nccl", "image_id": image, "lib_dir": str(layout.nccl_lib), "lib": lib,
           "patched_tree_digest": digest, "matches_reference": lib["sha256"] == p["reference"]["nccl_lib_sha256"]}
    write_json(layout.receipt("nccl"), out)
    return out


# ---- serve -------------------------------------------------------------------------------------------
def export_source(layout: Layout) -> dict:
    """The build tree's src/: `git archive` of this checkout's HEAD (uncommitted changes are not built).

    Re-exported whenever HEAD's tree differs from the exported one (src/.bootstrap-tree), so a rerun after a
    pull builds the new sources. Every exported file is stamped with the export time: `git archive` writes the
    commit time, which can be older than the previous build's objects (an older commit built after a newer
    one), and the incremental build must never skip a changed file.
    """
    src = layout.tree / "src"
    if src.is_dir() and Path(REPO).resolve() == src.resolve():
        # Called through BUILD_TREE/build.sh: redeploy.sh build synced src/ (its .synced-head) and builds it.
        return {"exported": False, "path": str(src), "synced_by": "redeploy.sh build"}
    marker = src / ".bootstrap-tree"
    tree = run(["git", "-C", str(REPO), "rev-parse", "HEAD^{tree}"], timeout=30, capture=True)
    tree = tree.stdout.strip() if tree else "HEAD^{tree}"
    if src.is_dir() and marker.is_file() and marker.read_text().strip() == tree:
        return {"exported": False, "path": str(src), "tree": tree}
    commit = run(["git", "-C", str(REPO), "rev-parse", "HEAD"], timeout=30, capture=True)
    commit = commit.stdout.strip() if commit else "HEAD"
    archive = layout.tree / f"source-{commit[:12]}.tar"
    run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", str(archive), commit], timeout=600)
    if DRY:
        return {"exported": True}
    pending = layout.tree / ".src.pending"
    shutil.rmtree(pending, ignore_errors=True)
    pending.mkdir()
    run(["tar", "-xf", str(archive), "-C", str(pending)], timeout=600)
    now = time.time()
    for path in pending.rglob("*"):
        if not path.is_symlink():
            os.utime(path, (now, now))
    (pending / ".bootstrap-tree").write_text(tree + "\n")
    if src.is_dir():
        shutil.rmtree(src)
    os.replace(pending, src)
    dirty = run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], timeout=60,
                capture=True).stdout.strip() != ""
    return {"exported": True, "commit": commit, "tree": tree, "archive": describe(archive),
            "checkout_had_uncommitted_changes": dirty}


def verbs_mounts(root: str = "/") -> list[tuple[str, str, str]]:
    """Host rdma-core (libibverbs-dev) headers and libraries, bind-mounted read-only (the image has none).

    The libibverbs version is discovered, never assumed; the serve links it dynamically and the rank
    containers mount the host's copy at run time as well.
    """
    r = Path(root)
    lib = r / LIBDIR.lstrip("/")
    need = [r / "usr/include/infiniband/verbs.h", r / "usr/include/rdma", lib / "libibverbs.so.1",
            lib / "libnl-3.so.200", lib / "libnl-route-3.so.200"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise BootstrapError("rdma-core development files missing (" + ", ".join(missing) +
                             "): install libibverbs-dev on this host")
    real = Path(os.path.realpath(lib / "libibverbs.so.1"))
    mounts = [(str(r / "usr/include/infiniband"), "/usr/include/infiniband", "ro"),
              (str(r / "usr/include/rdma"), "/usr/include/rdma", "ro")]
    for dst in (f"{LIBDIR}/{real.name}", f"{LIBDIR}/libibverbs.so.1", f"{LIBDIR}/libibverbs.so"):
        mounts.append((str(real), dst, "ro"))
    for name in ("libnl-3.so.200", "libnl-route-3.so.200"):
        mounts.append((os.path.realpath(lib / name), f"{LIBDIR}/{name}", "ro"))
    return mounts


def cmake_configure(jobs_note: str = "") -> list[str]:
    return ["cmake", "-S", "/workspace/src/runtime", "-B", "/workspace/output/native", "-G", "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/g++-13",
            f"-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc", "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13",
            "-DCMAKE_CUDA_ARCHITECTURES=121a", "-DMIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN=ON",
            "-DMIRAGE_BUILD_DEEPSEEK_V41_NVFP4=ON", "-DMIRAGE_BUILD_DEEPSEEK_V4_ROUTED=OFF",
            "-DMIRAGE_BUILD_RDMA_PEER=OFF", "-DMIRAGE_BUILD_RDMA_GATHER=ON",
            "-DMIRAGE_MODEL_RUNTIME_BUILD_CUDA_PLATFORM=ON", "-DMIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART=ON",
            "-DMIRAGE_NVFP4_CODE_ARCH=sm_121a", "-DMIRAGE_CUTLASS_SOURCE_DIR=/deps/cutlass",
            "-DMIRAGE_V4_NCCL_ROOT=/opt/nccl", f"-DMIRAGE_NVTX3_INCLUDE_DIR={CUDA}/targets/sbsa-linux/include",
            "-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/json", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
            "-DMIRAGE_V41_AOT_MODE=source", "-DMIRAGE_V41_AOT_ARTIFACT_DIR=/workspace/output/native/resident-aot",
            "-DMIRAGE_V41_AOT_TILELANG_WHEEL=/inputs/tilelang.whl", "-DMIRAGE_V41_AOT_HOST_CXX=/usr/bin/g++-13",
            f"-DMIRAGE_V41_AOT_TOOLKIT_ROOT={CUDA}",
            "-DMIRAGE_V41_AOT_HOST_INCLUDE_ROOTS=/usr/include;/usr/lib/gcc/aarch64-linux-gnu/13",
            "-DMIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE=/metadata/toolchain.json"]


def serve_argv(layout: Layout, image: str, targets: list[str], jobs: int, verbs_root: str = "/") -> list[str]:
    configure = shlex.join(cmake_configure())
    build = shlex.join(["cmake", "--build", "/workspace/output/native", "--parallel", str(jobs),
                        "--target", *targets])
    script = (f"set -e\n{configure} > /workspace/output/configure.log 2>&1 || "
              "{ tail -40 /workspace/output/configure.log; exit 1; }\n"
              f"status=0; {build} > /workspace/output/build.log 2>&1 || status=$?\n"
              "grep -E 'error|Error|warning:|Built target|\\*\\*\\*' /workspace/output/build.log | "
              "grep -v '/deps/cutlass' | head -80\necho build-status=$status\nexit $status\n")
    mounts = [(str(layout.tree / "src"), "/workspace/src", "ro"), (str(layout.tree / "out"), "/workspace/output", "rw"),
              (str(layout.cutlass), "/deps/cutlass", "ro"),
              (str(layout.json_source()) if not DRY else str(layout.language / "json/json"), "/deps/json", "ro"),
              (str(layout.downloads / "tilelang.whl"), "/inputs/tilelang.whl", "ro"),
              (str(layout.toolchain_json), "/metadata/toolchain.json", "ro")]
    try:
        mounts += verbs_mounts(verbs_root)
    except BootstrapError:
        if not DRY:
            raise
        mounts.append(("<host rdma-core files: libibverbs-dev, libnl>", "/usr/include/infiniband", "ro"))
    return docker_run_argv("mirage-bootstrap-serve", image, mounts=mounts,
                           env={"PATH": f"{CUDA}/bin:/usr/bin:/bin",
                                "LIBRARY_PATH": f"{CUDA}/targets/sbsa-linux/lib/stubs",
                                "PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp"},
                           command=["-c", script], cpus=jobs, memory=f"{max(16, 4 * jobs)}g",
                           workdir="/workspace/src")


def write_tree_wrapper(layout: Layout) -> Path:
    """BUILD_TREE/build.sh, the entry ops (autoresearch/redeploy.sh build) call after syncing src/."""
    script = layout.tree / "src/runtime/experiments/deepseek_v41/tp4/bootstrap/bootstrap.py"
    wrapper = layout.tree / "build.sh"
    body = ("#!/bin/sh\n# Generated by bootstrap.py serve: the serve build of this tree (targets as arguments).\n"
            f"exec python3 {shlex.quote(str(script))} serve --work {shlex.quote(str(layout.work))} "
            f"--tree {shlex.quote(str(layout.tree))} -- \"$@\"\n")
    if not DRY:
        wrapper.write_text(body)
        wrapper.chmod(0o755)
    return wrapper


def find_one(root: Path, name: str) -> Path:
    found = sorted(p for p in root.rglob(name) if p.is_file() and not p.is_symlink())
    if len(found) != 1:
        raise BootstrapError(f"expected one {name} under {root}, found {len(found)}")
    return found[0]


def step_serve(layout: Layout, args) -> dict:
    image = image_id(layout, args.image)
    targets = list(args.targets or DEFAULT_TARGETS)
    if not layout.toolchain_json.is_file() and args.image:
        derive_toolchain_json(layout, image)
    if not DRY:
        for need in (layout.cutlass, layout.toolchain_json, layout.downloads / "tilelang.whl"):
            if not need.exists():
                raise BootstrapError(f"{need} missing: run fetch and image first")
        layout.tree.mkdir(parents=True, exist_ok=True)
    source = export_source(layout)
    write_tree_wrapper(layout)
    host_idle()
    if not DRY:
        (layout.tree / "out").mkdir(exist_ok=True)
    with tree_lock(layout):
        run(serve_argv(layout, image, targets, args.jobs, args.verbs_root), timeout=5400,
            log=layout.tree / "serve-build.log")
    if DRY:
        return {}
    native = layout.tree / "out" / "native"
    artifacts = {}
    for target in targets:  # executables only (library targets have lib*.a/.so names)
        found = sorted(p for p in native.rglob(target) if p.is_file() and os.access(p, os.X_OK))
        if len(found) == 1:
            artifacts[target] = describe(found[0])
    if "mirage_deepseek_v41_serve" in targets and "mirage_deepseek_v41_serve" not in artifacts:
        raise BootstrapError("the build finished without one mirage_deepseek_v41_serve executable")
    previous = json.loads(layout.receipt("serve").read_text()) if layout.receipt("serve").is_file() else {}
    out = {"schema": SCHEMA, "step": "serve", "image_id": image, "tree": str(layout.tree),
           "source": source if source.get("exported") else previous.get("source", source),
           "targets": targets, "artifacts": artifacts,
           "serve": artifacts.get("mirage_deepseek_v41_serve", previous.get("serve")),
           "toolchain_json_sha256": sha256_file(layout.toolchain_json),
           "aot_artifacts": describe(native / "resident-aot" / "artifacts.json")
           if (native / "resident-aot" / "artifacts.json").is_file() else None}
    write_json(layout.receipt("serve"), out)
    return out


class tree_lock:
    def __init__(self, layout: Layout):
        self.path = layout.tree / "build.lock"

    def __enter__(self):
        if DRY:
            return self
        self.f = self.path.open("a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if not DRY:
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()


def step_cpu_tests(layout: Layout, args) -> dict:
    image = image_id(layout, args.image)
    native = layout.tree / "out" / "native"
    host_idle()
    results = {}
    for name in CPU_TESTS:
        binary = find_one(native, name) if not DRY else native / name
        # As cpu_test.sh: the tree at its build-time container path and at its host path.
        argv = docker_run_argv("mirage-bootstrap-test-" + name.replace("_", "-"), image,
                               mounts=[(str(native), "/workspace/output/native", "ro"), (str(native), str(native), "ro"),
                                       (str(layout.tree / "src"), "/workspace/src", "ro")],
                               env={"HOME": "/tmp"}, cpus=4, memory="4g", read_only=True,
                               tmpfs="/tmp:rw,size=1g", workdir=str(binary.parent),
                               command=["-c", "./" + shlex.quote(binary.name)])
        log = layout.tree / "cpu-tests" / (name + ".log")
        result = run(argv, timeout=900, log=log, check=False)
        if result is not None:
            results[name] = {"exit_code": result.returncode, "log": str(log)}
            say(f"{name} rc={result.returncode}")
    if DRY:
        return {}
    out = {"schema": SCHEMA, "step": "cpu-tests", "results": results,
           "passed": all(r["exit_code"] == 0 for r in results.values())}
    write_json(layout.receipt("cpu-tests"), out)
    if not out["passed"]:
        raise BootstrapError("CPU tests failed: " + ", ".join(n for n, r in results.items() if r["exit_code"]))
    return out


# ---- frontend ----------------------------------------------------------------------------------------
CLOSURE_SCRIPT = r'''
import os, re, shutil, subprocess, sys, json
binary, out = sys.argv[1], sys.argv[2]
text = subprocess.run(["ldd", binary], capture_output=True, text=True, check=True).stdout
rows = []
for line in text.splitlines():
    line = line.strip()
    if "not found" in line:
        sys.exit("unresolved library: " + line)
    m = re.match(r"(\S+) => (\S+) \(0x", line) or re.match(r"(/\S+) \(0x", line)
    if not m:
        continue
    path = m.group(2) if m.lastindex == 2 else m.group(1)
    name = os.path.basename(m.group(1))
    real = os.path.realpath(path)
    shutil.copyfile(real, os.path.join(out, name))
    os.chmod(os.path.join(out, name), 0o555)
    rows.append({"soname": name, "resolved_path": path, "real_path": real})
print(json.dumps(rows))
'''


def frontend_argvs(layout: Layout, image: str, jobs: int) -> list[list[str]]:
    env = {"PATH": "/opt/rust/bin:/usr/bin:/bin", "CARGO_HOME": "/workspace/output/cargo-home",
           "CARGO_TARGET_DIR": "/workspace/output/target", "CC": "/usr/bin/gcc-13", "CXX": "/usr/bin/g++-13",
           "HOME": "/tmp"}
    mounts = [(str(layout.tree / "src"), "/workspace/src", "ro"), (str(layout.vendor_dir / "vendor"), "/deps/vendor", "ro"),
              (str(layout.rust_prefix), "/opt/rust", "ro"),
              (str(layout.frontend / "vendor-config.toml"), "/inputs/config.toml", "ro"),
              (str(layout.frontend), "/workspace/output", "rw")]
    build = docker_run_argv("mirage-bootstrap-frontend", image, mounts=mounts, env=env, cpus=jobs,
                            memory="12g", read_only=True, tmpfs="/tmp:rw,size=4g", workdir="/workspace/src",
                            entrypoint="/opt/rust/bin/cargo",
                            command=["build", "--locked", "--offline", "--release", "--manifest-path",
                                     "/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml",
                                     "--jobs", str(jobs), "--bin", "mirage-model-server",
                                     "--config", "/inputs/config.toml"])
    closure = docker_run_argv("mirage-bootstrap-frontend-closure", image,
                              mounts=[(str(layout.frontend / "target/release"), "/bin-in", "ro"),
                                      (str(layout.frontend_runtime) + ".pending", "/runtime", "rw")],
                              env={}, cpus=1, memory="1g", read_only=True, entrypoint="/usr/bin/python3",
                              command=["-c", CLOSURE_SCRIPT, "/bin-in/mirage-model-server", "/runtime"])
    return [build, closure]


def step_frontend(layout: Layout, args) -> dict:
    image = image_id(layout, args.image)
    if not DRY:
        if not (layout.tree / "src").is_dir():
            raise BootstrapError(f"{layout.tree / 'src'} missing: run serve first (it exports the source)")
        if not (layout.vendor_dir / "vendor").is_dir():
            raise BootstrapError("vendored crates missing: run rust first")
        layout.frontend.mkdir(parents=True, exist_ok=True)
        (layout.frontend / "vendor-config.toml").write_text(
            '[source.crates-io]\nreplace-with = "vendored-sources"\n[source.vendored-sources]\ndirectory = "/deps/vendor"\n')
    host_idle()
    build, closure = frontend_argvs(layout, image, args.jobs)
    run(build, timeout=3600, log=layout.frontend / "cargo-build.log")
    pending = Path(str(layout.frontend_runtime) + ".pending")
    if not DRY:
        shutil.rmtree(pending, ignore_errors=True)
        pending.mkdir(parents=True)
    result = run(closure, timeout=300, capture=True)
    if DRY:
        return {}
    rows = json.loads(result.stdout)
    names = sorted(r["soname"] for r in rows)
    if "ld-linux-aarch64.so.1" not in names:
        raise BootstrapError("frontend closure has no loader")
    if layout.frontend_runtime.exists():
        shutil.rmtree(layout.frontend_runtime)
    os.replace(pending, layout.frontend_runtime)
    binary = layout.frontend / "mirage-model-server"
    shutil.copyfile(layout.frontend / "target/release/mirage-model-server", binary)
    binary.chmod(0o755)
    # The launch shape tp4.sh writes into frontend-config.json: the pinned loader, nothing from the host.
    loader = layout.frontend_runtime / "ld-linux-aarch64.so.1"
    listed = run([str(loader), "--inhibit-cache", "--library-path", str(layout.frontend_runtime), "--list",
                  str(binary)], timeout=30, capture=True).stdout
    for line in listed.splitlines():
        m = re.search(r"=> (\S+) \(0x", line)
        if m and Path(m.group(1)).parent != layout.frontend_runtime:
            raise BootstrapError(f"frontend resolves a library outside its runtime dir: {line.strip()}")
    ref = pins()["reference"]
    files = {n: describe(layout.frontend_runtime / n) for n in names}
    out = {"schema": SCHEMA, "step": "frontend", "image_id": image, "binary": describe(binary),
           "runtime_dir": str(layout.frontend_runtime), "runtime": files,
           "runtime_matches_reference": {n: ref["frontend_runtime"].get(n) == f["sha256"] for n, f in files.items()},
           "binary_matches_reference": describe(binary)["sha256"] == ref["frontend_sha256"]}
    write_json(layout.receipt("frontend"), out)
    return out


# ---- manifest / verify / distribute ------------------------------------------------------------------
def outputs_of(manifest: dict) -> list[dict]:
    rows = [manifest["nccl"]["lib"], manifest["serve"]["serve"], manifest["frontend"]["binary"],
            manifest["toolchain_json"]]
    rows += list(manifest["frontend"]["runtime"].values())
    return rows


def step_manifest(layout: Layout, args) -> dict:
    if DRY:
        print(f"# write {layout.manifest}")
        return {}
    image, nccl, serve, frontend = (load_receipt(layout, s) for s in ("image", "nccl", "serve", "frontend"))
    rust = load_receipt(layout, "rust")
    ids = {image["image_id"], nccl["image_id"], serve["image_id"], frontend["image_id"], rust["image_id"]}
    for row in [nccl["lib"], serve["serve"], frontend["binary"], *frontend["runtime"].values()]:
        if describe(Path(row["path"])) != row:
            raise BootstrapError(f"{row['path']} changed since its step ran")
    ref = pins()["reference"]
    manifest = {
        "schema": SCHEMA, "created_unix": int(time.time()), "work": str(layout.work),
        "image": {"id": image["image_id"], "tag": image["tag"], "dpkg_inventory_sha256": image["dpkg_inventory_sha256"],
                  "steps_used_one_image": len(ids) == 1},
        "toolchain_json": describe(layout.toolchain_json),
        "nccl": {"lib_dir": nccl["lib_dir"], "lib": nccl["lib"], "patched_tree_digest": nccl["patched_tree_digest"]},
        "serve": {"tree": serve["tree"], "source": serve["source"], "serve": serve["serve"],
                  "aot_artifacts": serve["aot_artifacts"]},
        "frontend": {"binary": frontend["binary"], "runtime_dir": frontend["runtime_dir"],
                     "runtime": frontend["runtime"]},
        "rust": {k: rust[k] for k in ("json_tree_id", "rust_tree_id", "cargo_lock_sha256", "vendored_crates")},
        "reference_comparison": {
            "dpkg_inventory": image["dpkg_inventory_sha256"] == ref["dpkg_inventory_sha256"],
            "toolchain_json": image["toolchain_json"]["sha256"] == ref["toolchain_json_sha256"],
            "nccl_lib": nccl["lib"]["sha256"] == ref["nccl_lib_sha256"],
            "serve": serve["serve"]["sha256"] == ref["serve_sha256"],
            "frontend_runtime": all(frontend["runtime_matches_reference"].values()),
            "frontend_binary": frontend["binary"]["sha256"] == ref["frontend_sha256"]},
        # The values a cluster config / tp4 conf takes from this build (C1: image, nccl.lib_sha256, paths).
        "cluster_config": {"image": image["image_id"], "nccl": {"lib_sha256": nccl["lib"]["sha256"]},
                           "paths": {"nccl_lib_dir": nccl["lib_dir"], "frontend_runtime_dir": frontend["runtime_dir"],
                                     "build_tree": serve["tree"]}},
    }
    write_json(layout.manifest, manifest)
    print(json.dumps(manifest["cluster_config"], indent=2, sort_keys=True))
    return manifest


def step_verify(layout: Layout, args) -> dict:
    manifest = json.loads(layout.manifest.read_text())
    bad = [row["path"] for row in outputs_of(manifest) if not Path(row["path"]).is_file()
           or describe(Path(row["path"])) != row]
    if not DRY:
        got = run(["docker", "image", "inspect", "--format", "{{.Id}}", manifest["image"]["id"]], timeout=30,
                  capture=True, check=False)
        if got.returncode or got.stdout.strip() != manifest["image"]["id"]:
            bad.append("image " + manifest["image"]["id"])
    if bad:
        raise BootstrapError("outputs differ from the manifest: " + ", ".join(bad))
    say("verify: every output matches " + str(layout.manifest))
    return manifest


def step_distribute(layout: Layout, args) -> dict:
    """Copy the image (docker save | docker load keeps its ID), NCCL, frontend and manifest to each host."""
    if not args.hosts:
        raise BootstrapError("distribute needs at least one destination: --to [USER@]HOST ...")
    manifest = json.loads(layout.manifest.read_text())
    paths = [layout.nccl_lib, layout.frontend_runtime, layout.frontend / "mirage-model-server",
             layout.toolchain_json, layout.manifest]
    for host in args.hosts:
        if not re.fullmatch(r"(?:[a-z_][a-z0-9_-]*@)?[A-Za-z0-9][A-Za-z0-9.:-]*", host):
            raise BootstrapError(f"bad destination {host!r}")
        run(["ssh", "-o", "BatchMode=yes", host, "mkdir", "-p", str(layout.toolchain), str(layout.frontend),
             str(layout.nccl)], timeout=60)
        if DRY:
            print(f"docker save {manifest['image']['id']} | ssh {host} docker load")
        else:
            save = subprocess.Popen(["docker", "save", manifest["image"]["id"]], stdout=subprocess.PIPE)
            run(["ssh", "-o", "BatchMode=yes", host, "docker", "load"], timeout=3600, stdin=save.stdout,
                stdout=subprocess.DEVNULL)
            if save.wait(timeout=60):
                raise BootstrapError("docker save failed")
            run(["ssh", "-o", "BatchMode=yes", host, "docker", "tag", manifest["image"]["id"], manifest["image"]["tag"]],
                timeout=60)
        for path in paths:
            if path.is_dir():
                argv = ["rsync", "-a", "--delete", f"{path}/", f"{host}:{path}/"]
            else:
                argv = ["rsync", "-a", str(path), f"{host}:{path}"]
            run(argv, timeout=1800)
        rows = [manifest["nccl"]["lib"], manifest["frontend"]["binary"], *manifest["frontend"]["runtime"].values(),
                manifest["toolchain_json"]]
        check = run(["ssh", "-o", "BatchMode=yes", host, "sha256sum", *[r["path"] for r in rows]], timeout=300,
                    capture=True)
        if check is not None:
            got = {line.split()[1]: line.split()[0] for line in check.stdout.splitlines()}
            bad = [r["path"] for r in rows if got.get(r["path"]) != r["sha256"]]
            if bad:
                raise BootstrapError(f"{host}: copies differ: {', '.join(bad)}")
            image = run(["ssh", "-o", "BatchMode=yes", host, "docker", "image", "inspect", "--format", "{{.Id}}",
                         manifest["image"]["id"]], timeout=60, capture=True).stdout.strip()
            if image != manifest["image"]["id"]:
                raise BootstrapError(f"{host}: image ID differs after load ({image})")
            say(f"{host}: image, NCCL, frontend and manifest verified")
    return manifest


STEPS = {"fetch": step_fetch, "image": step_image, "rust": step_rust, "nccl": step_nccl, "serve": step_serve,
         "cpu-tests": step_cpu_tests, "frontend": step_frontend, "manifest": step_manifest,
         "verify": step_verify, "distribute": step_distribute}
ALL = ("fetch", "image", "rust", "nccl", "serve", "cpu-tests", "frontend", "manifest")


def main(argv: list[str] | None = None) -> int:
    global DRY
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=[*STEPS, "all"])
    p.add_argument("--work", required=True, type=Path, help="work directory (all inputs and outputs live here)")
    p.add_argument("--tree", type=Path, help="serve build tree (default WORK/build/mirage)")
    p.add_argument("--image", help="use this local image ID instead of the one the image step installed")
    p.add_argument("--jobs", type=int, default=16, help="parallel compile jobs / container CPUs (default 16)")
    p.add_argument("--verbs-root", default="/", help="root of the host rdma-core files (default /)")
    p.add_argument("--to", dest="hosts", nargs="*", default=[], help="distribute: destination [USER@]HOST ...")
    p.add_argument("--dry-run", action="store_true", help="print each docker/ssh/network action instead")
    p.epilog = "serve: CMake targets follow `--` (default: the release set)"
    argv = list(sys.argv[1:] if argv is None else argv)
    targets = argv[argv.index("--") + 1:] if "--" in argv else []
    args = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    args.targets = targets
    DRY = args.dry_run
    if not args.work.is_absolute():
        raise SystemExit("--work must be an absolute path")
    if not 1 <= args.jobs <= 64:
        raise SystemExit("--jobs must be 1..64")
    layout = Layout(args.work, args.tree)
    steps = ALL if args.step == "all" else (args.step,)
    try:
        for step in steps:
            say(f"{step} ...")
            started = time.monotonic()
            STEPS[step](layout, args)
            say(f"{step} done in {time.monotonic() - started:.0f} s")
    except BootstrapError as exc:
        print(f"bootstrap: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:  # a missing input: an earlier step has not run
        print(f"bootstrap: {step}: {exc} (run the earlier steps first: {' '.join(ALL)})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
