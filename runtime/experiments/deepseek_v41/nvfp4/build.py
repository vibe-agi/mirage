"""Offline, receipt-bound V4.1 NVFP4 local build and ordered pair release.

Acquisition is explicit and separate. This module never fetches an input, starts a
GPU, or uses SSH. Local mode compiles in a bounded, networkless container; pair
mode only verifies immutable input bytes and assembles a release identity.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from typing import Any

from mirage.model_composition import CompositionLock
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE


class BuildError(ValueError):
    """A requested build or release has unverified or incompatible inputs."""


HEX = re.compile(r"[0-9a-f]{64}\Z")
ROOT = Path(__file__).parent
AUTHORITY = ROOT / "toolchain_authority" / "index.json"
NATIVE_TARGETS = (
    "mirage_deepseek_v41_serve", "mirage_deepseek_v41_fp8_gemv_test",
    "mirage_deepseek_v41_engram_hash_driver_test",
    "mirage_deepseek_v41_nvfp4_descriptor_contract_test",
    "mirage_deepseek_v41_nvfp4_ffn_test", "mirage_cursor_backend_harness",
    "mirage_deepseek_v41_target_manifest_test",
    "mirage_session_backend_service_test", "mirage_cursor_backend_service_test",
)
NATIVE_1017_TARGETS = (
    "mirage_deepseek_v41_fp4_gemv_test", "mirage_deepseek_v41_prefill_ffn_test",
    "mirage_deepseek_v41_decode_twins_test", "mirage_deepseek_v41_prefill_attention_test",
)


def _native_profile(profile_id=None) -> bool:
    if profile_id not in (None, NATIVE_1017_PROFILE):
        raise BuildError("unsupported build architecture profile")
    return profile_id == NATIVE_1017_PROFILE


def _targets(profile_id=None):
    return NATIVE_TARGETS + (NATIVE_1017_TARGETS if _native_profile(profile_id) else ())


def _domain(suffix, profile_id=None):
    return "mirage.v41." + ("native." if _native_profile(profile_id) else "nvfp4.") + suffix


CPU_CTEST = "^mirage_(deepseek_v41_target_manifest|session_backend_service|cursor_backend_service)_test$"


def _strict(value: dict, keys: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise BuildError(f"{label} requires exactly {sorted(keys)}")


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BuildError("identity must be finite JSON") from exc


def canonical_digest(value: Any, domain: str = "mirage.v41.nvfp4.identity.v1") -> str:
    return hashlib.sha256(domain.encode() + b"\0" + _canonical(value)).hexdigest()


def _json(path: Path) -> dict:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=no_duplicates,
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise BuildError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise BuildError(f"JSON object required: {path}")
    _canonical(value)
    return value


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_rel(value: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise BuildError("unsafe relative path")
    parts = PurePosixPath(value).parts
    if value.startswith("/") or any(x in (".", "..") for x in parts) or str(PurePosixPath(value)) != value:
        raise BuildError("unsafe relative path")
    return Path(*parts)


def verify_file(path: Path, identity: dict) -> dict:
    _strict(identity, {"bytes", "sha256"}, "file identity")
    if (type(identity["bytes"]) is not int or identity["bytes"] < 0 or
            not isinstance(identity["sha256"], str) or not HEX.fullmatch(identity["sha256"])):
        raise BuildError("invalid file identity")
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"missing regular file: {path}")
    if path.stat().st_size != identity["bytes"] or _sha(path) != identity["sha256"]:
        raise BuildError(f"file size/hash differs: {path}")
    return identity


def _descriptor(value: dict, label: str) -> tuple[Path, dict]:
    _strict(value, {"path", "bytes", "sha256"}, label)
    p = Path(value["path"]).expanduser().resolve(strict=True)
    pin = {"bytes": value["bytes"], "sha256": value["sha256"]}
    verify_file(p, pin)
    return p, pin


def verify_tree(root: Path, records: list[dict]) -> str:
    if not isinstance(records, list) or not records:
        raise BuildError("tree inventory must be a nonempty list")
    if not root.is_dir() or root.is_symlink():
        raise BuildError(f"tree root missing: {root}")
    expected = set()
    previous = ""
    for row in records:
        _strict(row, {"path", "bytes", "sha256"}, "tree file")
        name = row["path"]
        rel = _safe_rel(name)
        if name <= previous or name in expected:
            raise BuildError("tree inventory must be sorted and unique")
        previous = name
        expected.add(name)
        verify_file(root / rel, {"bytes": row["bytes"], "sha256": row["sha256"]})
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise BuildError(f"tree contains symlink: {path}")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise BuildError(f"tree contains unsupported entry: {path}")
    if actual != expected:
        raise BuildError(f"tree file set differs: {sorted(actual ^ expected)[:4]}")
    return canonical_digest(records, "mirage.v41.nvfp4.tree.v1")


def _tree(value: dict, label: str) -> tuple[Path, dict]:
    _strict(value, {"root", "inventory"}, label)
    root = Path(value["root"]).expanduser().resolve(strict=True)
    inventory_path, identity = _descriptor(value["inventory"], label + " inventory")
    manifest = _json(inventory_path)
    _strict(manifest, {"schema_version", "files"}, label + " inventory body")
    if manifest["schema_version"] != 1:
        raise BuildError(f"{label} inventory schema differs")
    digest = verify_tree(root, manifest["files"])
    return root, {"inventory": identity, "tree_id": digest, "file_count": len(manifest["files"])}


def _verify_source_export(archive: Path, inventory_path: Path) -> None:
    expected = {row["path"]: row for row in _json(inventory_path)["files"]}
    seen = set()
    try:
        with tarfile.open(archive, "r:gz") as stream:
            for member in stream:
                name = member.name.removeprefix("./").rstrip("/")
                if not name:
                    continue
                _safe_rel(name)
                if member.isdir():
                    continue
                if not member.isfile() or name in seen or name not in expected:
                    raise BuildError("source export has unsafe or unrecorded entry")
                reader = stream.extractfile(member)
                if reader is None:
                    raise BuildError("source export file unreadable")
                digest = hashlib.sha256()
                count = 0
                for block in iter(lambda: reader.read(8 << 20), b""):
                    count += len(block)
                    digest.update(block)
                if count != expected[name]["bytes"] or digest.hexdigest() != expected[name]["sha256"]:
                    raise BuildError("source export file hash differs")
                seen.add(name)
    except (tarfile.TarError, OSError) as exc:
        raise BuildError("invalid source export archive") from exc
    if seen != set(expected):
        raise BuildError("source export tree differs")


def _authority() -> dict:
    value = _json(AUTHORITY)
    for item in value["files"]:
        verify_file(AUTHORITY.parent / _safe_rel(item["path"]),
                    {"bytes": item["bytes"], "sha256": item["sha256"]})
    return value


def _verify_cutlass_authority(root: Path, inventory_path: Path) -> None:
    actual = _json(inventory_path)["files"]
    selected = _json(ROOT / "toolchain_authority/cutlass-public-commit.json")
    if (selected.get("sha") != "0b55a2f691d69981583568fd9eb69687b1f0de8a" or
            selected.get("tree", {}).get("sha") != "a7f94ab5f420f9a2f38c11908c349aac048b9f51"):
        raise BuildError("native CUTLASS commit authority differs")
    full = json.loads((ROOT / "toolchain_authority/cutlass-public-full-inventory.json").read_bytes())
    expected = sorted(({"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
                       for item in full), key=lambda item: item["path"])
    if actual != expected or len(actual) != 7934:
        raise BuildError("native CUTLASS full public inventory differs")


def _verify_vendor(root: Path, receipt: dict, lock_authority: dict) -> None:
    packages = receipt.get("packages")
    official = {(p["name"], p["version"]): p["checksum"] for p in lock_authority["registry_packages"]}
    if not isinstance(packages, list) or len(packages) != len(official):
        raise BuildError("vendor package count differs")
    seen = set()
    for row in packages:
        key = row.get("name"), row.get("version")
        if key not in official or key in seen or row.get("package_sha256") != official[key]:
            raise BuildError("vendor package authority differs")
        seen.add(key)
        directory = root / _safe_rel(row["directory"])
        if directory.is_symlink() or not directory.is_dir() or any(p.is_symlink() for p in directory.rglob("*")):
            raise BuildError("vendor crate tree contains symlink or missing directory")
        checksum_path = directory / ".cargo-checksum.json"
        if _sha(checksum_path) != row.get("checksum_manifest_sha256"):
            raise BuildError("vendor checksum manifest differs")
        checksum = _json(checksum_path)
        if checksum.get("package") != official[key] or not isinstance(checksum.get("files"), dict):
            raise BuildError("vendor crate checksum differs")
        observed = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
        if observed != set(checksum["files"]) | {".cargo-checksum.json"}:
            raise BuildError("vendor crate file set differs")
        for name, digest in checksum["files"].items():
            if not isinstance(digest, str) or not HEX.fullmatch(digest) or _sha(directory / _safe_rel(name)) != digest:
                raise BuildError("vendor file checksum differs")


def _selected_deb_records(root_by_group: dict) -> dict[str, dict]:
    _strict(root_by_group, {"nvidia", "ubuntu"}, "selected package roots")
    expected = {}
    for group, authority_name, count in (("nvidia", "cuda-selected-closure.json", 19),
                                         ("ubuntu", "ubuntu-selected-closure.json", 137)):
        rows = _json(AUTHORITY.parent / authority_name)["records"]
        if len(rows) != count:
            raise BuildError("selected package authority count differs")
        root = Path(root_by_group[group]).expanduser().resolve(strict=True)
        selected_names = set()
        for row in rows:
            name = PurePosixPath(row["Filename"]).name
            if not name.endswith(".deb") or row["Package"] in expected:
                raise BuildError("selected package authority duplicate/filename differs")
            selected_names.add(name)
            verify_file(root / name, {"bytes": int(row["Size"]), "sha256": row["SHA256"]})
            expected[row["Package"]] = {"version": row["Version"],
                                         "archive": root / name,
                                         "sha256": row["SHA256"]}
        if {path.name for path in root.iterdir()} != selected_names:
            raise BuildError("selected package root contains undeclared files")
    return expected


def _selected_debs(root_by_group: dict) -> dict[str, str]:
    return {name: row["version"] for name, row in _selected_deb_records(root_by_group).items()}


def _archive_file_origins(root_by_group: dict, consumed_path: Path) -> dict:
    """Join image-consumed file bytes to regular members of exact selected debs."""
    consumed = _json(consumed_path)
    _strict(consumed, {"schema_version", "files"}, "native consumed files")
    files = consumed["files"]
    if consumed["schema_version"] != 1 or not isinstance(files, dict) or not files:
        raise BuildError("native consumed file inventory malformed")
    selected = _selected_deb_records(root_by_group)
    needed = {}
    for absolute, observed in files.items():
        if not isinstance(absolute, str) or not absolute.startswith("/") or ".." in Path(absolute).parts:
            raise BuildError("native consumed file path malformed")
        _strict(observed, {"bytes", "sha256", "owners"}, "native consumed file")
        verify_identity = {key: observed[key] for key in ("bytes", "sha256")}
        if (type(verify_identity["bytes"]) is not int or verify_identity["bytes"] < 0 or
                not isinstance(verify_identity["sha256"], str) or
                not HEX.fullmatch(verify_identity["sha256"]) or
                not isinstance(observed["owners"], list) or
                any(owner not in selected for owner in observed["owners"])):
            raise BuildError("native consumed file identity/owner malformed")
        needed[absolute.lstrip("/")] = {**verify_identity, "owners": observed["owners"]}
    origins = {}
    for package, record in selected.items():
        targets = {path for path, row in needed.items() if not row["owners"] or package in row["owners"]}
        if not targets:
            continue
        with tempfile.TemporaryFile() as decoded:
            try:
                decoded_result = subprocess.run(["dpkg-deb", "--fsys-tarfile", str(record["archive"])],
                                                stdout=decoded, stderr=subprocess.PIPE,
                                                timeout=300, check=False)
                if decoded_result.returncode:
                    raise BuildError(f"selected package cannot be decoded: {package}")
                decoded.seek(0)
                with tarfile.open(fileobj=decoded, mode="r:") as stream:
                    for member in stream:
                        path = member.name.removeprefix("./").lstrip("/")
                        if path not in targets or not member.isfile():
                            continue
                        reader = stream.extractfile(member)
                        if reader is None:
                            raise BuildError(f"selected package file unreadable: {package}:{path}")
                        digest = hashlib.sha256()
                        count = 0
                        for block in iter(lambda: reader.read(8 << 20), b""):
                            count += len(block)
                            digest.update(block)
                        if {"bytes": count, "sha256": digest.hexdigest()} == {
                                key: needed[path][key] for key in ("bytes", "sha256")}:
                            origins.setdefault("/" + path, []).append({"package": package,
                                "version": record["version"], "archive_sha256": record["sha256"]})
            except (OSError, tarfile.TarError, subprocess.TimeoutExpired) as exc:
                raise BuildError(f"selected package file origin failed: {package}") from exc
    if set(origins) != set(files):
        raise BuildError(f"native consumed file differs from selected public packages: {sorted(set(files)-set(origins))[:4]}")
    return {"receipt": {"bytes": consumed_path.stat().st_size, "sha256": _sha(consumed_path)},
            "files": {path: {"identity": {key: files[path][key] for key in ("bytes", "sha256")},
                             "origins": sorted(origins[path], key=lambda x: x["package"])}
                      for path in sorted(origins)}}


def _installed_image(image: str, base_id: str, dpkg_path: Path,
                     expected_packages: dict[str, str]) -> dict:
    inspect = subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                             text=True, timeout=30, check=False)
    if inspect.returncode:
        raise BuildError("derived image inspect failed")
    try:
        body = json.loads(inspect.stdout)[0]
    except (ValueError, IndexError, TypeError) as exc:
        raise BuildError("derived image inspect malformed") from exc
    official = _json(AUTHORITY.parent / "cuda-base-image-arm64-config.json")
    base_layers = official["rootfs"]["diff_ids"]
    if (body.get("Id") != image or body.get("Architecture") != "arm64" or
            body.get("Os") != "linux" or body.get("RootFS", {}).get("Layers", [])[:len(base_layers)] != base_layers or
            len(body.get("RootFS", {}).get("Layers", [])) <= len(base_layers)):
        raise BuildError("derived image does not extend pinned public arm64 base")
    name = "mirage-v41-nvfp4-dpkg-" + image[7:23]
    command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
               "--cpus", "2", "--memory", "1g", "--entrypoint", "/usr/bin/dpkg-query", image,
               "-W", "-f=${Package}\\t${Version}\\n"]
    try:
        query = subprocess.run(command, capture_output=True, timeout=90, check=False)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=30, check=False)
        raise BuildError("live package inventory probe timed out") from exc
    if query.returncode or query.stdout != dpkg_path.read_bytes():
        raise BuildError("live derived image package inventory differs")
    actual = {}
    for line in query.stdout.decode().splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or parts[0] in actual:
            raise BuildError("installed package inventory malformed")
        actual[parts[0]] = parts[1]
    if any(actual.get(name) != version for name, version in expected_packages.items()):
        raise BuildError("installed package versions differ from public closure")
    return {"base_image_id": base_id, "image_id": image, "dpkg_inventory_sha256": _sha(dpkg_path),
            "selected_package_count": len(expected_packages), "selected_packages": expected_packages,
            "installed_packages": actual}


def _verify_language(paths: dict, identities: dict, image: str) -> dict:
    pins = _json(AUTHORITY.parent / "language-tree-pins.json")
    for name in ("json", "rust"):
        if (identities[name]["tree_id"] != pins[name + "_tree_id"] or
                identities[name]["file_count"] != pins[name + "_file_count"]):
            raise BuildError("installed language tree differs from pinned public extraction")
    official = _authority()
    if identities["json_archive"]["sha256"] != official["json_source"]["sha256"]:
        raise BuildError("official JSON archive differs")
    rust_authority = _json(AUTHORITY.parent / "rust-public-authority.json")
    for component in ("rustc", "rust-std", "cargo"):
        if identities[component + "_archive"]["sha256"] != rust_authority["artifacts"][component]["xz_hash"]:
            raise BuildError("official Rust archive differs")
    receipt = _json(paths["language_receipt"])
    launch = _json(paths["language_launch"])
    components = receipt.get("components")
    def component_map(rows: Any) -> dict:
        if not isinstance(rows, list) or len(rows) != 3 or any(not isinstance(row, dict) for row in rows):
            raise BuildError("language component receipt malformed")
        mapped = {row.get("name"): {"bytes": row.get("bytes"), "sha256": row.get("sha256")}
                  for row in rows}
        if len(mapped) != 3:
            raise BuildError("language component receipt duplicate")
        return mapped
    expected = {Path(rust_authority["artifacts"][c]["xz_url"]).name:
                identities[c + "_archive"] for c in ("rustc", "rust-std", "cargo")}
    if (receipt.get("exit_code") != 0 or receipt.get("gpu_used") is not False or
            component_map(components) != expected or
            Path(receipt.get("json_source", "")).resolve() != paths["json"] or
            Path(receipt.get("rust_prefix", "")).resolve() != paths["rust"] or
            pins["rustc_version"] not in receipt.get("stdout_tail", "") or
            pins["cargo_version"] not in receipt.get("stdout_tail", "")):
        raise BuildError("language preparation receipt does not join pinned inputs")
    command = launch.get("command", launch.get("argv"))
    if (not isinstance(command, list) or image not in command or "--network" not in command or
            command.index("--network") + 1 >= len(command) or
            command[command.index("--network") + 1] != "none"):
        raise BuildError("language install command/image differs")
    joined = " ".join(command)
    if (str(paths["rust"]) not in joined or str(paths["json"]) not in str(launch) or
            component_map(launch.get("components")) != expected):
        raise BuildError("language launch mounts/components differ")
    return {"json_archive": identities["json_archive"],
            "rust_archives": {c: identities[c + "_archive"] for c in ("rustc", "rust-std", "cargo")},
            "json_tree_id": identities["json"]["tree_id"], "rust_tree_id": identities["rust"]["tree_id"]}


def _native_commands(profile_id=None) -> list[list[Any]]:
    configure = ["cmake", "-S", "/workspace/src/runtime", "-B", "/workspace/output/native", "-G", "Unix Makefiles",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/g++-13",
        "-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc", "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13",
        "-DCMAKE_CUDA_ARCHITECTURES=121a", "-DMIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN=ON",
        "-DMIRAGE_BUILD_DEEPSEEK_V41_NVFP4=ON", "-DMIRAGE_BUILD_DEEPSEEK_V4_ROUTED=OFF",
        "-DMIRAGE_BUILD_RDMA_PEER=OFF", "-DMIRAGE_MODEL_RUNTIME_BUILD_CUDA_PLATFORM=ON",
        "-DMIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART=ON", "-DMIRAGE_NVFP4_CODE_ARCH=sm_121a",
        "-DMIRAGE_CUTLASS_SOURCE_DIR=/deps/cutlass", "-DMIRAGE_V4_NCCL_ROOT=/opt/nccl",
        "-DMIRAGE_NVTX3_INCLUDE_DIR=/usr/local/cuda-13.0/targets/sbsa-linux/include",
        "-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/json", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        "-DMIRAGE_V41_AOT_MODE=source", "-DMIRAGE_V41_AOT_ARTIFACT_DIR=/workspace/output/native/resident-aot",
        "-DMIRAGE_V41_AOT_TILELANG_WHEEL=/inputs/tilelang.whl", "-DMIRAGE_V41_AOT_HOST_CXX=/usr/bin/g++-13",
        "-DMIRAGE_V41_AOT_TOOLKIT_ROOT=/usr/local/cuda-13.0",
        "-DMIRAGE_V41_AOT_HOST_INCLUDE_ROOTS=/usr/include;/usr/lib/gcc/aarch64-linux-gnu/13",
        "-DMIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE=/metadata/toolchain.json"]
    build = ["cmake", "--build", "/workspace/output/native", "--parallel", "2", "--target", *_targets(profile_id)]
    ctest = ["ctest", "--test-dir", "/workspace/output/native", "--output-on-failure", "-R", CPU_CTEST]
    aot = ["python3", "-m", "runtime.backends.deepseek_v41_ffn.aot.generate", "verify",
           "--manifest", "/workspace/src/runtime/backends/deepseek_v41_ffn/aot/manifest.json",
           "--artifacts", "/workspace/output/native/resident-aot/artifacts.json"]
    return [["configure", configure, 120], ["build", build, 1500],
            ["aot-verify", aot, 180], ["cpu-ctest", ctest, 180]]


def _cargo_commands() -> list[list[Any]]:
    base = ["/opt/rust/bin/cargo", "--config", "/inputs/config.toml"]
    common = ["--locked", "--offline", "--manifest-path", "/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml", "--jobs", "4"]
    return [["cargo-build", [*base[:1], "build", *common, "--release", "--bin", "mirage-model-server", *base[1:]], 1500],
            ["cargo-schema-test", [*base[:1], "test", *common, "--test", "cursor_stdio_interop", "nvfp4_schema2_child_provenance", *base[1:]], 300],
            ["cargo-health-test", [*base[:1], "test", *common, "--test", "resident_http", "nvfp4_schema2_health_provenance", *base[1:]], 300]]


# The script runs inside the already verified image. It writes complete output
# logs and a status file after each phase; the host checks every status.
_INNER = r'''import json,pathlib,subprocess,sys,time
root=pathlib.Path('/workspace/output')
for name,argv,limit in json.loads(sys.argv[1]):
 started=time.monotonic()
 try:
  with (root/(name+'.stdout')).open('wb') as out,(root/(name+'.stderr')).open('wb') as err:
   result=subprocess.run(argv,stdout=out,stderr=err,timeout=limit,check=False)
  code=result.returncode; timeout=False
 except subprocess.TimeoutExpired:
  code=124; timeout=True
 receipt={'argv':argv,'exit_code':code,'timeout':timeout,'elapsed_s':time.monotonic()-started}
 (root/(name+'.json')).write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
 if code: raise SystemExit(code)
'''

_ELF_INVENTORY = r'''import hashlib,json,pathlib,re,shutil,subprocess
root=pathlib.Path('/workspace/output')
names=['mirage_deepseek_v41_serve','mirage_deepseek_v41_fp8_gemv_test',
 'mirage_deepseek_v41_engram_hash_driver_test','mirage_deepseek_v41_nvfp4_descriptor_contract_test',
 'mirage_deepseek_v41_nvfp4_ffn_test','mirage_cursor_backend_harness',
 'mirage_deepseek_v41_target_manifest_test','mirage_session_backend_service_test',
 'mirage_cursor_backend_service_test','mirage-model-server']
libraries={}; binaries=[]; observations=[]; missing=set()
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
 return h.hexdigest()
for name in names:
 matches=([root/'target/release/mirage-model-server'] if name=='mirage-model-server' else
          [p for p in (root/'native').rglob(name) if p.is_file()])
 if len(matches)!=1: raise SystemExit('binary count differs: '+name)
 binary=matches[0]
 needed=subprocess.run(['readelf','-d',str(binary)],capture_output=True,text=True,timeout=20,check=True).stdout
 direct=sorted(re.findall(r'\(NEEDED\).*?\[(.*?)\]',needed))
 proc=subprocess.run(['ldd',str(binary)],capture_output=True,text=True,timeout=20,check=True)
 resolved=[]
 observations.append({'name':name,'ldd_stdout':proc.stdout,'ldd_stderr':proc.stderr})
 for line in proc.stdout.splitlines():
  if '=> not found' in line:
   missing.add(line.split('=>')[0].strip()); continue
  match=re.search(r'=>\s+(/\S+)',line)
  if not match: match=re.search(r'^\s*(/\S+)',line)
  if not match: continue
  location=pathlib.Path(match.group(1)); real=location.resolve()
  resolved.append({'soname':line.split('=>')[0].strip() if '=>' in line else location.name,
                   'resolved_path':str(real)})
  if str(real) in libraries: continue
  owner=subprocess.run(['dpkg-query','-S',str(location)],capture_output=True,text=True,timeout=20)
  if owner.returncode: owner=subprocess.run(['dpkg-query','-S',str(real)],capture_output=True,text=True,timeout=20)
  if owner.returncode: raise SystemExit('unowned runtime library: '+str(location))
  stored='runtime-libraries/'+str(real).lstrip('/')
  target=root/stored;target.parent.mkdir(parents=True,exist_ok=True)
  shutil.copyfile(real,target)
  if digest(target)!=digest(real): raise SystemExit('copied runtime library changed')
  libraries[str(real)]={'soname_path':str(location),'stored_path':stored,'bytes':real.stat().st_size,
   'sha256':digest(real),'dpkg_owner':owner.stdout.strip()}
 binaries.append({'name':name,'needed':direct,'resolved':sorted(resolved,key=lambda x:(x['soname'],x['resolved_path']))})
if missing-{'libcuda.so.1'}: raise SystemExit('unresolved runtime libraries: '+repr(sorted(missing)))
if any('/stubs/' in key for key in libraries): raise SystemExit('CUDA link stub in runtime closure')
root.joinpath('runtime-closure.json').write_text(json.dumps({'schema_version':1,
 'binaries':binaries,'libraries':libraries,'missing_host_driver':sorted(missing)},sort_keys=True,indent=2)+'\n')
root.joinpath('runtime-ldd-observation.json').write_text(json.dumps({'schema_version':1,
 'binaries':observations},sort_keys=True,indent=2)+'\n')
receipt=json.loads((root/'native/resident-aot/artifacts.json').read_text())
recipe=receipt['recipe']; provenance=receipt['provenance']
consumed={}
def collect(path, declared=None):
 real=pathlib.Path(path).resolve(strict=True)
 if not real.is_file(): raise SystemExit('native input is not a file: '+str(real))
 pin={'bytes':real.stat().st_size,'sha256':digest(real)}
 if declared is not None and pin!=declared: raise SystemExit('native input differs from source AOT recipe: '+str(real))
 owner=subprocess.run(['dpkg-query','-S',str(real)],capture_output=True,text=True,timeout=20)
 names=sorted(set(re.findall(r'^([A-Za-z0-9+.-]+)(?::[A-Za-z0-9_-]+)?: ',owner.stdout,re.M)))
 consumed[str(real)]={**pin,'owners':names}
for name in ('nvcc','host_cxx'):
 collect(provenance[name],recipe['tools'][name])
toolkit=pathlib.Path(provenance['roots']['toolkit'])
for item in recipe['tools']['toolkit_executables']:
 collect(toolkit/item['path'],{'bytes':item['bytes'],'sha256':item['sha256']})
helpers={item['name']:item['path'] for item in provenance['host_helpers']}
for item in recipe['tools']['host_helpers']:
 collect(helpers[item['name']],{'bytes':item['bytes'],'sha256':item['sha256']})
for item in recipe['consumed_headers']:
 if item['role'] in ('host_0','host_1','toolkit'):
  collect(pathlib.Path(provenance['roots'][item['role']])/item['path'],
          {'bytes':item['bytes'],'sha256':item['sha256']})
for path in ('/usr/bin/cmake','/usr/bin/make','/usr/bin/g++-13','/usr/bin/gcc-13',
             '/usr/bin/readelf'):
 collect(path)
for path,row in libraries.items():
 collect(path,{'bytes':row['bytes'],'sha256':row['sha256']})
root.joinpath('native-consumed-files.json').write_text(json.dumps({'schema_version':1,
 'files':consumed},sort_keys=True,indent=2)+'\n')
'''


def _elf_inventory(profile_id=None):
    if not _native_profile(profile_id):
        return _ELF_INVENTORY
    return _ELF_INVENTORY.replace("libraries={}; binaries=[]",
        "names += " + repr(list(NATIVE_1017_TARGETS)) + "\nlibraries={}; binaries=[]", 1)


def _docker_run(image: str, name: str, mounts: list[tuple[Path, str, str]], output: Path,
                phases: list[list[Any]], env: dict[str, str], timeout: int, memory: str) -> dict:
    command = ["docker", "run", "--rm", "--name", name, "--label", "mirage.job=" + name,
               "--network", "none", "--read-only", "--user", f"{os.getuid()}:{os.getgid()}",
               "--cpus", "6", "--memory", memory, "--tmpfs", "/tmp:rw,size=2g",
               "--workdir", "/workspace/src"]
    for key, value in sorted(env.items()):
        command += ["-e", f"{key}={value}"]
    for src, dest, mode in mounts:
        command += ["-v", f"{src}:{dest}:{mode}"]
    command += ["-v", f"{output}:/workspace/output:rw", "--entrypoint", "python3", image,
                "-c", _INNER, json.dumps(phases, separators=(",", ":"))]
    launch = {"argv": command, "environment": env, "phases": phases, "network": "none", "gpus": [],
              "started_unix": time.time()}
    (output / (name + ".launch.json")).write_text(json.dumps(launch, indent=2) + "\n")
    try:
        with (output / (name + ".stdout")).open("wb") as out, (output / (name + ".stderr")).open("wb") as err:
            process = subprocess.run(command, stdout=out, stderr=err, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=30, check=False)
        raise BuildError(f"{name} exceeded outer timeout") from exc
    statuses = []
    for phase, _, _ in phases:
        path = output / (phase + ".json")
        if not path.is_file():
            raise BuildError(f"missing {phase} command status (docker exit {process.returncode})")
        status = _json(path)
        statuses.append(status)
        if status.get("exit_code") != 0 or status.get("timeout") is not False:
            raise BuildError(f"{phase} failed: exit {status.get('exit_code')}")
    if process.returncode:
        raise BuildError(f"{name} container exit {process.returncode}")
    return {"outer_exit_code": process.returncode, "phases": statuses,
            "launch_sha256": _sha(output / (name + ".launch.json"))}


def _artifact(path: Path, root: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"missing output: {path}")
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": _sha(path)}


def _aot_recipe_contract(recipe: dict, provenance: dict, manifest: dict,
                         input_identity: dict | None) -> None:
    def file_pin(row: dict, keys: set[str], label: str) -> None:
        _strict(row, keys, label)
        if (type(row["bytes"]) is not int or row["bytes"] <= 0 or
                not isinstance(row["sha256"], str) or not HEX.fullmatch(row["sha256"])):
            raise BuildError(f"{label} has invalid bytes/hash")
    for name in ("nvcc", "host_cxx"):
        file_pin(recipe["tools"][name], {"bytes", "sha256"}, "source AOT compiler")
        if not isinstance(provenance[name], str) or not provenance[name].startswith("/"):
            raise BuildError("source AOT compiler path invalid")
    if (not isinstance(recipe["toolchain_provenance_sha256"], str) or
            not HEX.fullmatch(recipe["toolchain_provenance_sha256"]) or
            not isinstance(provenance["toolchain_path"], str) or
            not provenance["toolchain_path"].startswith("/")):
        raise BuildError("source AOT provenance file identity malformed")
    for field, key in (("toolkit_executables", "path"), ("host_helpers", "name")):
        rows = recipe["tools"][field]
        if not isinstance(rows, list) or not rows:
            raise BuildError(f"source AOT {field} missing")
        names = []
        for row in rows:
            file_pin(row, {key, "bytes", "sha256"}, "source AOT helper")
            if not isinstance(row[key], str) or not row[key]:
                raise BuildError("source AOT helper name invalid")
            if key == "path":
                _safe_rel(row[key])
            names.append(row[key])
        if len(set(names)) != len(names):
            raise BuildError("source AOT helper duplicate")
    helpers = provenance["host_helpers"]
    if (not isinstance(helpers, list) or
            {row.get("name") for row in helpers if isinstance(row, dict)} !=
            {row["name"] for row in recipe["tools"]["host_helpers"]} or
            any(set(row) != {"name", "path"} or not isinstance(row["path"], str) or
                not row["path"].startswith("/") for row in helpers)):
        raise BuildError("source AOT helper provenance differs")
    roots = provenance["roots"]
    _strict(roots, {"host_0", "host_1", "repository", "toolkit", "wheel"}, "source AOT roots")
    if any(not isinstance(value, str) or not value.startswith("/") for value in roots.values()):
        raise BuildError("source AOT root path invalid")
    headers = recipe["headers"]
    previous = ""
    for row in headers:
        file_pin(row, {"path", "bytes", "sha256"}, "source AOT wheel header")
        _safe_rel(row["path"])
        if row["path"] <= previous:
            raise BuildError("source AOT wheel header inventory unsorted")
        previous = row["path"]
    wheel_headers = {row["path"]: row for row in headers}
    consumed = recipe["consumed_headers"]
    if not consumed or {row.get("role") for row in consumed if isinstance(row, dict)} != set(roots):
        raise BuildError("source AOT consumed header roles differ")
    seen = set()
    for row in consumed:
        file_pin(row, {"role", "path", "bytes", "sha256"}, "source AOT consumed header")
        _safe_rel(row["path"])
        key = row["role"], row["path"]
        if key in seen:
            raise BuildError("source AOT consumed header duplicate")
        seen.add(key)
        if row["role"] == "wheel" and wheel_headers.get(row["path"]) != {
                key: row[key] for key in ("path", "bytes", "sha256")}:
            raise BuildError("source AOT wheel consumed header differs")
        if row["role"] == "repository":
            source = ROOT.parents[2] / "backends/deepseek_v41_ffn" / _safe_rel(row["path"])
            verify_file(source, {key: row[key] for key in ("bytes", "sha256")})
    toolchain = provenance["toolchain"]
    _strict(toolchain, {"schema", "scope", "inputs", "observed_dpkg_inventory_sha256"},
            "source AOT toolchain provenance")
    base = _json(AUTHORITY.parent / "cuda-base-image-authority.json")
    expected = {base["tag"] + "-linux-arm64": base["arm64_manifest_digest"].removeprefix("sha256:")}
    expected.update({f'{row["Package"]}={row["Version"]}': row["SHA256"]
                     for name in ("cuda-selected-closure.json", "ubuntu-selected-closure.json")
                     for row in _json(AUTHORITY.parent / name)["records"]})
    if (toolchain["schema"] != "mirage.v41.aot-toolchain.v1" or
            not isinstance(toolchain["inputs"], list) or
            {row.get("name"): row.get("sha256") for row in toolchain["inputs"]
             if isinstance(row, dict)} != expected or
            len(toolchain["inputs"]) != len(expected) or
            (input_identity is not None and toolchain["observed_dpkg_inventory_sha256"] !=
                input_identity["toolchain"]["dpkg_inventory_sha256"])):
        raise BuildError("source AOT toolchain provenance/public inputs differ")
    if (not isinstance(provenance["commands"], list) or
            [row.get("symbol") for row in provenance["commands"] if isinstance(row, dict)] !=
                sorted({item["symbol"] for item in manifest["sources"]}) or
            any(set(row) != {"compile", "cwd", "dependencies", "symbol"} or
                not isinstance(row["compile"], list) or not row["compile"] or
                not isinstance(row["dependencies"], list) or not row["dependencies"] or
                not isinstance(row["cwd"], str) or not row["cwd"].startswith("/")
                for row in provenance["commands"]) or
            provenance["environment"].get("LANG") != "C" or
            provenance["environment"].get("LC_ALL") != "C" or
            "13.0.88" not in provenance["versions"].get("nvcc", "") or
            "13.3.0" not in provenance["versions"].get("host_cxx", "")):
        raise BuildError("source AOT commands/environment/version evidence differs")


def _output_artifacts(output: Path, input_identity: dict | None = None, profile_id=None) -> tuple[list[dict], dict]:
    result = []
    for target in (*_targets(profile_id), "mirage-model-server"):
        matches = ([output / "target/release/mirage-model-server"] if target == "mirage-model-server"
                   else [p for p in (output / "native").rglob(target) if p.is_file() and not p.is_symlink()])
        if len(matches) != 1:
            raise BuildError(f"required output {target} count {len(matches)}")
        result.append({"name": target, **_artifact(matches[0], output)})
    receipt_path = output / "native/resident-aot/artifacts.json"
    aot = _json(receipt_path)
    artifacts = aot.get("artifacts")
    from runtime.backends.deepseek_v41_ffn.aot import generate as aot_generator
    FROZEN, LOCAL, SCHEMA = aot_generator.FROZEN, aot_generator.LOCAL, aot_generator.SCHEMA
    source_manifest = ROOT.parents[2] / "backends/deepseek_v41_ffn/aot/manifest.json"
    try:
        contract = aot_generator.validate_manifest(source_manifest)
    except (ValueError, KeyError, OSError) as exc:
        raise BuildError("source AOT manifest verification failed") from exc
    recipe = aot.get("recipe")
    if (set(aot) != {"schema", "mode", "input_manifest_sha256", "recipe", "recipe_id",
                     "artifacts", "artifact_set_id", "validation", "provenance"} or
            aot["schema"] != SCHEMA or aot["mode"] != "public-source" or
            aot["validation"] != {"cpu_build": "passed", "gpu_execution": "not_run"} or
            not isinstance(artifacts, list) or len(artifacts) != 27 or
            not isinstance(recipe, dict) or
            aot["input_manifest_sha256"] != _sha(source_manifest) or
            recipe.get("input_manifest_sha256") != aot["input_manifest_sha256"] or
            recipe.get("generator_sha256") != _sha(Path(aot_generator.__file__)) or
            recipe.get("wheel_sha256") != _authority()["tilelang_wheel"]["sha256"] or
            set(recipe) != {"consumed_headers", "generator_sha256", "headers",
                            "input_manifest_sha256", "toolchain_provenance_sha256",
                            "tools", "wheel_sha256"} or
            not isinstance(recipe["headers"], list) or
            len(recipe["headers"]) != contract["wheel"]["selected_files"] or
            aot_generator.identity("mirage.v41.resident-aot-headers.v1", recipe["headers"]) !=
                contract["wheel"]["selected_inventory_id"] or
            not isinstance(recipe["consumed_headers"], list) or
            not isinstance(recipe["tools"], dict) or
            set(recipe["tools"]) != {"nvcc", "host_cxx", "toolkit_executables", "host_helpers"} or
            not isinstance(aot.get("provenance"), dict) or
            set(aot["provenance"]) != {"commands", "environment", "host_cxx", "host_helpers",
                                       "nvcc", "roots", "toolchain", "toolchain_path", "versions"} or
            (input_identity is not None and recipe["toolchain_provenance_sha256"] !=
                input_identity["dependencies"]["provenance"]["sha256"]) or
            aot["recipe_id"] != canonical_digest(recipe, "mirage.v41.resident-aot-recipe.v1") or
            aot["artifact_set_id"] != canonical_digest(
                {"recipe_id": aot["recipe_id"], "artifacts": artifacts}, SCHEMA)):
        raise BuildError("source-mode resident AOT receipt incomplete")
    if (any(not isinstance(row, dict) for row in artifacts) or
            [row.get("symbol") for row in artifacts] != sorted(FROZEN | LOCAL) or
            any(set(row) != {"symbol", "relative_path", "code_arch", "source_sha256",
                             "bytes", "cubin_sha256", "entries"} for row in artifacts) or
            any(row.get("relative_path") != f"cubins/{row['symbol']}.cubin" or
                row.get("code_arch") != "sm_121" for row in artifacts)):
        raise BuildError("source-mode resident AOT symbol closure differs")
    try:
        _aot_recipe_contract(recipe, aot["provenance"], contract, input_identity)
    except BuildError:
        raise
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        raise BuildError("source AOT recipe/provenance malformed") from exc
    cubins = [_artifact(p, output) for p in sorted((receipt_path.parent / "cubins").rglob("*.cubin"))]
    if len(cubins) != 27:
        raise BuildError("resident cubin count differs")
    by_relative = {row["path"].removeprefix("native/resident-aot/"): row for row in cubins}
    expected_sources = {row["symbol"]: row for row in contract["sources"]}
    if any((item.get("relative_path") not in by_relative or
            item.get("bytes") != by_relative[item["relative_path"]]["bytes"] or
            item.get("cubin_sha256") != by_relative[item["relative_path"]]["sha256"] or
            item.get("source_sha256") != expected_sources[item["symbol"]]["sha256"])
           for item in artifacts):
        raise BuildError("resident receipt/cubin bytes differ")
    try:
        for item in artifacts:
            cubin = receipt_path.parent / _safe_rel(item["relative_path"])
            if item.get("entries") != aot_generator.select_entries(
                    expected_sources[item["symbol"]], aot_generator.elf_kernels(cubin)):
                raise BuildError("resident AOT entry contract differs")
    except (ValueError, KeyError, OSError) as exc:
        raise BuildError("resident AOT ELF/entry contract differs") from exc
    return result, {"receipt": _artifact(receipt_path, output), "artifact_set_id": aot["artifact_set_id"],
                    "cubins": cubins}


def _dpkg_owner_packages(value: str) -> set[str]:
    """Parse regular dpkg-query -S owners and usrmerge diversion owners."""
    if not isinstance(value, str) or not value:
        raise BuildError("runtime library dpkg owner missing")
    owners = set()
    for line in value.splitlines():
        diverted = re.fullmatch(r"diversion by ([a-z0-9][a-z0-9+.-]*) (?:from|to): /\S+", line)
        if diverted:
            owners.add(diverted.group(1))
            continue
        packages, separator, path = line.partition(": ")
        if not separator or not path.startswith("/"):
            raise BuildError("runtime library dpkg owner malformed")
        for package in packages.split(", "):
            match = re.fullmatch(r"([a-z0-9][a-z0-9+.-]*)(?::[a-z0-9-]+)?", package)
            if not match:
                raise BuildError("runtime library dpkg owner malformed")
            owners.add(match.group(1))
    if not owners:
        raise BuildError("runtime library dpkg owner missing")
    return owners


def _runtime_closure(output: Path, artifacts: list[dict], installed_packages: dict | None = None) -> dict:
    path = output / "runtime-closure.json"
    body = _json(path)
    _strict(body, {"schema_version", "binaries", "libraries", "missing_host_driver"}, "runtime closure")
    if body["schema_version"] != 1 or body["missing_host_driver"] != ["libcuda.so.1"]:
        raise BuildError("runtime closure driver contract differs")
    if (not isinstance(body["binaries"], list) or
            any(not isinstance(row, dict) or not isinstance(row.get("name"), str)
                for row in body["binaries"]) or
            sorted(row.get("name") for row in body["binaries"]) !=
            sorted(row["name"] for row in artifacts)):
        raise BuildError("runtime closure executable set differs")
    if not isinstance(body["libraries"], dict) or not body["libraries"]:
        raise BuildError("runtime library closure missing")
    copied = []
    for absolute, row in sorted(body["libraries"].items()):
        _strict(row, {"soname_path", "stored_path", "bytes", "sha256", "dpkg_owner"}, "runtime library")
        if (not absolute.startswith("/") or "/stubs/" in absolute or
                not isinstance(row["dpkg_owner"], str) or
                not row["dpkg_owner"] or not isinstance(row["soname_path"], str) or
                not row["soname_path"].startswith("/") or
                row["stored_path"] != "runtime-libraries/" + absolute.lstrip("/")):
            raise BuildError("runtime library path/owner differs")
        if installed_packages is not None:
            owners = _dpkg_owner_packages(row["dpkg_owner"])
            if not owners or any(owner not in installed_packages for owner in owners):
                raise BuildError("runtime library owner absent from installed package inventory")
        stored = output / _safe_rel(row["stored_path"])
        verify_file(stored, {"bytes": row["bytes"], "sha256": row["sha256"]})
        copied.append({"path": row["stored_path"], "bytes": row["bytes"], "sha256": row["sha256"]})
    for row in body["binaries"]:
        _strict(row, {"name", "needed", "resolved"}, "runtime executable")
        if (not isinstance(row["needed"], list) or not isinstance(row["resolved"], list) or
                any(not isinstance(x, str) or not x for x in row["needed"])):
            raise BuildError("runtime ELF NEEDED record differs")
        for entry in row["resolved"]:
            _strict(entry, {"soname", "resolved_path"}, "ELF resolution")
            if entry["resolved_path"] not in body["libraries"]:
                raise BuildError("ELF resolution outside retained closure")
    linked = " ".join(body["libraries"])
    for required in ("libnccl", "libcudart", "libcublas", "libcrypto", "libstdc++", "libgcc_s", "libc.so"):
        if required not in linked:
            raise BuildError(f"ELF runtime library missing: {required}")
    return {"receipt": _artifact(path, output), "libraries": body["libraries"],
            "files": sorted(copied, key=lambda x: x["path"]),
            "missing_host_driver": body["missing_host_driver"]}


def _preflight_local(config: dict) -> tuple[dict, dict]:
    native = _native_profile(config.get("architecture_profile"))
    _strict(config, {"schema_version", "mode", "host_id", "rank", "source", "inputs_manifest",
                     "toolchain", "dependencies", "bounds"} | ({"architecture_profile"} if native else set()), "local config")
    if type(config["schema_version"]) is not int or config["schema_version"] != (2 if native else 1) or config["mode"] != "local" or type(config["rank"]) is not int or config["rank"] not in (0, 1):
        raise BuildError("local schema/mode/rank differs")
    if not isinstance(config["host_id"], str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", config["host_id"]):
        raise BuildError("invalid host_id")
    _strict(config["source"], {"origin", "revision", "export", "tree"}, "source")
    if not all(isinstance(config["source"][k], str) and config["source"][k] for k in ("origin", "revision")):
        raise BuildError("source origin/revision missing")
    source, source_identity = _tree(config["source"]["tree"], "source")
    export_path, export_pin = _descriptor(config["source"]["export"], "source export")
    _verify_source_export(export_path, Path(config["source"]["tree"]["inventory"]["path"]))
    manifest_path, manifest_pin = _descriptor(config["inputs_manifest"], "inputs manifest")
    manifest = _json(manifest_path)
    _strict(manifest, {"schema_version", "authority_index_sha256", "source_inventory_sha256",
                       "dependency_identities", "toolchain_receipt_sha256"}, "inputs manifest body")
    authority = _authority()
    if manifest["schema_version"] != 1 or manifest["authority_index_sha256"] != _sha(AUTHORITY):
        raise BuildError("public authority index differs")
    if manifest["source_inventory_sha256"] != source_identity["inventory"]["sha256"]:
        raise BuildError("source inventory differs from inputs manifest")
    _strict(config["toolchain"], {"image_id", "receipt", "dpkg_inventory",
                                  "install_launch", "deb_roots"}, "toolchain")
    image = config["toolchain"]["image_id"]
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise BuildError("derived image ID must be full sha256")
    tool_receipt, tool_pin = _descriptor(config["toolchain"]["receipt"], "toolchain receipt")
    dpkg_path, dpkg_pin = _descriptor(config["toolchain"]["dpkg_inventory"], "dpkg inventory")
    launch_path, launch_pin = _descriptor(config["toolchain"]["install_launch"], "installation launch")
    if manifest["toolchain_receipt_sha256"] != tool_pin["sha256"]:
        raise BuildError("toolchain receipt differs from inputs manifest")
    receipt_body = _json(tool_receipt)
    base = _json(AUTHORITY.parent / "cuda-base-image-authority.json")
    base_id = base["config_digest"]
    if (receipt_body.get("installed_image_id") != image or
            receipt_body.get("base_image_id") != base_id or
            receipt_body.get("dpkg_inventory_sha256") != dpkg_pin["sha256"] or
            receipt_body.get("offline") is not True or
            receipt_body.get("gpu_used") is not False or
            receipt_body.get("verified_selected_packages") != 156):
        raise BuildError("toolchain installation receipt failed")
    launch = _json(launch_path)
    install_argv = launch.get("command", launch.get("argv"))
    if (not isinstance(install_argv, list) or base_id not in install_argv or
            "--network" not in install_argv or
            install_argv.index("--network") + 1 >= len(install_argv) or
            install_argv[install_argv.index("--network") + 1] != "none"):
        raise BuildError("installation launch/base/offline evidence differs")
    expected_packages = _selected_debs(config["toolchain"]["deb_roots"])
    if any(str(Path(config["toolchain"]["deb_roots"][group]).expanduser().resolve()) not in str(install_argv)
           for group in ("nvidia", "ubuntu")):
        raise BuildError("installation launch does not mount verified selected packages")
    tool_identity = _installed_image(image, base_id, dpkg_path, expected_packages)
    deps = config["dependencies"]
    _strict(deps, {"cutlass", "json", "wheel", "provenance", "rust", "vendor", "vendor_receipt",
                   "json_archive", "rustc_archive", "rust-std_archive", "cargo_archive",
                   "language_receipt", "language_launch"}, "dependencies")
    paths, identities = {}, {}
    for name in ("cutlass", "json", "rust", "vendor"):
        paths[name], identities[name] = _tree(deps[name], name)
    for name in ("wheel", "provenance", "vendor_receipt", "json_archive", "rustc_archive",
                 "rust-std_archive", "cargo_archive", "language_receipt", "language_launch"):
        paths[name], identities[name] = _descriptor(deps[name], name)
    if identities["wheel"] != {k: authority["tilelang_wheel"][k] for k in ("bytes", "sha256")}:
        raise BuildError("TileLang public wheel pin differs")
    _verify_cutlass_authority(paths["cutlass"], Path(deps["cutlass"]["inventory"]["path"]))
    language_identity = _verify_language(paths, identities, image)
    if manifest["dependency_identities"] != identities:
        raise BuildError("dependency identities differ from inputs manifest")
    lock = source / "runtime/services/deepseek_v41_agent/Cargo.lock"
    lock_authority = _json(ROOT / "toolchain_authority/cargo-lock-inventory.json")
    if _sha(lock) != lock_authority["cargo_lock_sha256"]:
        # A new source revision can update the lock only with a revised committed authority.
        raise BuildError("Cargo.lock differs from public crate authority")
    vendor_body = _json(paths["vendor_receipt"])
    if vendor_body.get("lock_sha256") != _sha(lock) or vendor_body.get("package_count") != 259:
        raise BuildError("vendor receipt/lock differs")
    _verify_vendor(paths["vendor"], vendor_body, lock_authority)
    bounds = config["bounds"]
    _strict(bounds, {"native_outer_seconds", "rust_outer_seconds"}, "command bounds")
    if any(type(bounds[k]) is not int or bounds[k] <= 0 or bounds[k] > 2400 for k in bounds):
        raise BuildError("finite command bounds required")
    inputs = {"source": {"origin": config["source"]["origin"], "revision": config["source"]["revision"],
                         "export": export_pin, **source_identity},
              "authority_index_sha256": _sha(AUTHORITY), "toolchain": tool_identity,
              "dependencies": {key: identities[key] for key in ("cutlass", "json", "wheel", "provenance",
                                                              "rust", "vendor", "vendor_receipt")},
              "language": language_identity}
    observations = {"inputs_manifest": manifest_pin, "toolchain_install_receipt": tool_pin,
                    "toolchain_install_launch": launch_pin, "language_receipt": identities["language_receipt"],
                    "language_launch": identities["language_launch"]}
    return {"source": source, "paths": paths, "image": image, "bounds": bounds,
            "deb_roots": config["toolchain"]["deb_roots"],
            "observations": observations}, inputs


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False).encode() + b"\n")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_pending(pending: Path, output: Path) -> None:
    """Durably publish a completed tree without replacing a racing destination."""
    if any(path.is_symlink() for path in (output, *output.parents)):
        raise BuildError("output path contains a symlink")
    for path in pending.rglob("*"):
        if path.is_symlink():
            raise BuildError("pending output contains a symlink")
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    for directory in sorted((p for p in pending.rglob("*") if p.is_dir()),
                            key=lambda p: len(p.parts), reverse=True):
        _fsync_directory(directory)
    _fsync_directory(pending)
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise BuildError("Linux renameat2 is required for immutable publication")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(pending), -100, os.fsencode(output), 1) != 0:
        reason = ctypes.get_errno()
        if reason == errno.EEXIST:
            raise BuildError("output appeared during immutable publication")
        raise OSError(reason, os.strerror(reason), str(output))
    _fsync_directory(output.parent)


def _local(config: dict, output: Path) -> dict:
    profile_id = config.get("architecture_profile")
    resolved, inputs = _preflight_local(config)
    if output.exists():
        raise BuildError("output already exists")
    pending = output.parent / ("." + output.name + ".pending")
    if pending.exists():
        raise BuildError("pending output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending.mkdir()
    paths = resolved["paths"]
    config_path = pending / "vendor-config.toml"
    config_path.write_text('[source.crates-io]\nreplace-with = "vendored-sources"\n[source.vendored-sources]\ndirectory = "/deps/vendor"\n')
    native_mounts = [(resolved["source"], "/workspace/src", "ro"), (paths["cutlass"], "/deps/cutlass", "ro"),
                     (paths["json"], "/deps/json", "ro"), (paths["wheel"], "/inputs/tilelang.whl", "ro"),
                     (paths["provenance"], "/metadata/toolchain.json", "ro")]
    rust_mounts = [(resolved["source"], "/workspace/src", "ro"), (paths["vendor"], "/deps/vendor", "ro"),
                   (paths["rust"], "/opt/rust", "ro"), (config_path, "/inputs/config.toml", "ro")]
    name_base = "mirage-v41-nvfp4-" + hashlib.sha256((str(output) + config["host_id"]).encode()).hexdigest()[:16]
    native = _docker_run(resolved["image"], name_base + "-native", native_mounts, pending,
                         _native_commands(**({"profile_id":profile_id} if profile_id else {})), {"PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin",
                                              "LIBRARY_PATH": "/usr/local/cuda-13.0/targets/sbsa-linux/lib/stubs"},
                         resolved["bounds"]["native_outer_seconds"], "16g")
    ctest_out = (pending / "cpu-ctest.stdout").read_text(errors="replace")
    if "100% tests passed, 0 tests failed out of 3" not in ctest_out:
        raise BuildError("required CPU CTest count differs")
    rust = _docker_run(resolved["image"], name_base + "-rust", rust_mounts, pending,
                       _cargo_commands(), {"PATH": "/opt/rust/bin:/usr/bin:/bin",
                                           "CARGO_HOME": "/workspace/output/cargo-home",
                                           "CARGO_TARGET_DIR": "/workspace/output/target",
                                           "CC": "/usr/bin/gcc-13", "CXX": "/usr/bin/g++-13",
                                           "MIRAGE_CURSOR_CPU_BACKEND": "/workspace/output/native/modules/model_runtime/mirage_cursor_backend_harness"},
                       resolved["bounds"]["rust_outer_seconds"], "12g")
    for phase in ("cargo-schema-test", "cargo-health-test"):
        test_output = (pending / (phase + ".stdout")).read_text(errors="replace")
        if not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored", test_output):
            raise BuildError(f"{phase} selected no exact CPU test")
    elf = _docker_run(resolved["image"], name_base + "-elf", [(resolved["source"], "/workspace/src", "ro")], pending,
                      [["elf-inventory", ["python3", "-c", _elf_inventory(profile_id)], 120]],
                      {"PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin"}, 180, "4g")
    artifacts, aot = _output_artifacts(pending, inputs, **({"profile_id":profile_id} if profile_id else {}))
    library_identity = _runtime_closure(pending, artifacts, inputs["toolchain"]["installed_packages"])
    native_origins = _archive_file_origins(resolved["deb_roots"], pending / "native-consumed-files.json")
    ldd_observation = _artifact(pending / "runtime-ldd-observation.json", pending)
    identity = {"host_id": config["host_id"], "rank": config["rank"], "inputs": inputs,
                "artifacts": artifacts, "aot": aot, "runtime_libraries": library_identity,
                "native_file_origins": native_origins,
                "required_cpu_gates": ["cpu-ctest", "cargo-schema-test", "cargo-health-test"]}
    if profile_id is not None:
        identity["architecture_profile"] = profile_id
    local_id = canonical_digest(identity, _domain("local-build.v1", profile_id))
    receipt = {"schema_version": 1, "kind": _domain("local-build", profile_id), "state": "candidate",
               "local_build_id": local_id, "identity": identity, "execution": {"native": native, "rust": rust, "elf": elf},
               "observations": {**resolved["observations"], "ldd": ldd_observation},
               "gpu_evidence": "not_run", "runtime_prerequisite": "host-injected libcuda/driver required at deployment"}
    _write_json(pending / "local-build.json", receipt)
    _publish_pending(pending, output)
    return receipt


def _bundle(root: Path, inventory: list[dict], profile_id=None) -> dict:
    if not isinstance(inventory, list) or not inventory:
        raise BuildError("artifact inventory missing")
    previous = ""
    for row in inventory:
        _strict(row, {"path", "bytes", "sha256"}, "artifact identity")
        if row["path"] <= previous:
            raise BuildError("artifact inventory must be sorted and unique")
        previous = row["path"]
        verify_file(root / _safe_rel(row["path"]), {"bytes": row["bytes"], "sha256": row["sha256"]})
    return {"bundle_id": canonical_digest(inventory, _domain("artifact-bundle.v1", profile_id)), "files": inventory}


def _completed_cpu_execution(execution: dict, profile_id=None) -> None:
    _strict(execution, {"native", "rust", "elf"}, "local CPU execution")
    for group, commands in (("native", _native_commands(profile_id)), ("rust", _cargo_commands()),
                            ("elf", [["elf-inventory", ["python3", "-c", _elf_inventory(profile_id)], 120]])):
        record = execution[group]
        if not isinstance(record, dict) or record.get("outer_exit_code") != 0:
            raise BuildError("local CPU container did not finish")
        phases = record.get("phases")
        if not isinstance(phases, list) or len(phases) != len(commands):
            raise BuildError("required CPU command inventory differs")
        for observed, (_, expected_argv, _) in zip(phases, commands):
            if (not isinstance(observed, dict) or observed.get("argv") != expected_argv or
                    observed.get("exit_code") != 0 or observed.get("timeout") is not False):
                raise BuildError("required CPU command failed or differs")


def _native_file_pins(paths):
    """Retain already-admitted ordinary-file facts without rereading payloads."""
    from mirage.adapters.deepseek_v41_native_overlay import _InputPin
    from mirage.io_reader import LocalFileIdentity
    result = []
    for value in paths:
        path = Path(value).absolute()
        if path.is_symlink() or not path.is_file():
            raise BuildError("native admission requires an ordinary file")
        result.append(_InputPin(path, LocalFileIdentity.from_stat(path.stat()), ''))
    return tuple(result)


def _native_host_pins(row):
    _strict(row, {"host_id", "rank", "local_receipt", "artifact_bundle"}, "pair host")
    _strict(row["artifact_bundle"], {"root", "inventory"}, "artifact bundle")
    initial_pins = _native_file_pins([Path(row["local_receipt"]["path"]).expanduser(),
        Path(row["artifact_bundle"]["inventory"]["path"]).expanduser()])
    _descriptor(row["local_receipt"], "local receipt")
    inventory, _ = _descriptor(row["artifact_bundle"]["inventory"], "bundle inventory")
    root = Path(row["artifact_bundle"]["root"]).expanduser().resolve(strict=True)
    manifest = _json(inventory)
    _strict(manifest, {"schema_version", "files"}, "bundle inventory body")
    if not isinstance(manifest["files"], list):
        raise BuildError("artifact inventory missing")
    return initial_pins + _native_file_pins(root / _safe_rel(item["path"])
                                             for item in manifest["files"])


def _native_package_pins(stage, composition):
    from mirage.adapters.deepseek_v41_native_overlay import _native_receipt_input_pins
    return (_native_receipt_input_pins(stage, composition) +
            _native_file_pins([Path(stage)/'composition-receipt.json']))


def _pair_host(row: dict, profile_id=None) -> tuple[dict, dict]:
    native_pins = _native_host_pins(row) if _native_profile(profile_id) else ()
    _strict(row, {"host_id", "rank", "local_receipt", "artifact_bundle"}, "pair host")
    if type(row["rank"]) is not int or row["rank"] not in (0, 1):
        raise BuildError("pair rank must be 0 or 1")
    receipt_path, receipt_pin = _descriptor(row["local_receipt"], "local receipt")
    receipt = _json(receipt_path)
    _strict(receipt, {"schema_version", "kind", "state", "local_build_id", "identity",
                      "execution", "observations", "gpu_evidence", "runtime_prerequisite"}, "local receipt")
    if (receipt["schema_version"] != 1 or receipt["kind"] != _domain("local-build", profile_id) or
            (_native_profile(profile_id) and type(receipt["schema_version"]) is not int) or
            receipt.get("local_build_id") != canonical_digest(receipt.get("identity"), _domain("local-build.v1", profile_id))):
        raise BuildError("local receipt ID differs")
    _strict(receipt["identity"], {"host_id", "rank", "inputs", "artifacts", "aot",
                                   "runtime_libraries", "native_file_origins", "required_cpu_gates"} |
            ({"architecture_profile"} if _native_profile(profile_id) else set()), "local identity")
    if profile_id is not None and receipt["identity"]["architecture_profile"] != profile_id:
        raise BuildError("local receipt architecture profile differs")
    if (receipt.get("state") != "candidate" or receipt.get("gpu_evidence") != "not_run" or
            receipt["identity"]["rank"] != row["rank"] or
            receipt["identity"]["host_id"] != row["host_id"]):
        raise BuildError("local receipt host/rank/state differs")
    _strict(receipt["identity"]["inputs"], {"source", "authority_index_sha256", "toolchain",
                                               "dependencies", "language"}, "local input identity")
    _strict(receipt["identity"]["inputs"]["toolchain"],
            {"base_image_id", "image_id", "dpkg_inventory_sha256", "selected_package_count",
             "selected_packages", "installed_packages"}, "local toolchain identity")
    tool = receipt["identity"]["inputs"]["toolchain"]
    expected_versions = {row["Package"]: row["Version"] for name in
                         ("cuda-selected-closure.json", "ubuntu-selected-closure.json")
                         for row in _json(AUTHORITY.parent / name)["records"]}
    if (receipt["identity"]["inputs"]["authority_index_sha256"] != _sha(AUTHORITY) or
            tool["base_image_id"] != _json(AUTHORITY.parent / "cuda-base-image-authority.json")["config_digest"] or
            not isinstance(tool["image_id"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", tool["image_id"]) or
            tool["selected_package_count"] != 156 or tool["selected_packages"] != expected_versions or
            not isinstance(tool["installed_packages"], dict) or
            any(tool["installed_packages"].get(key) != value for key, value in expected_versions.items())):
        raise BuildError("local public toolchain identity differs")
    if receipt["identity"]["required_cpu_gates"] != ["cpu-ctest", "cargo-schema-test", "cargo-health-test"]:
        raise BuildError("required CPU gate identity differs")
    _completed_cpu_execution(receipt["execution"], profile_id)
    _strict(row["artifact_bundle"], {"root", "inventory"}, "artifact bundle")
    root = Path(row["artifact_bundle"]["root"]).expanduser().resolve(strict=True)
    manifest_path, manifest_pin = _descriptor(row["artifact_bundle"]["inventory"], "bundle inventory")
    manifest = _json(manifest_path)
    _strict(manifest, {"schema_version", "files"}, "bundle inventory body")
    if manifest["schema_version"] != 1:
        raise BuildError("bundle inventory schema differs")
    bundle = _bundle(root, manifest["files"], profile_id)
    actual_artifacts, actual_aot = _output_artifacts(root, receipt["identity"]["inputs"], **({"profile_id":profile_id} if profile_id else {}))
    actual_libraries = _runtime_closure(root, actual_artifacts,
                                        receipt["identity"]["inputs"]["toolchain"]["installed_packages"])
    origin_body = _json(root / "native-consumed-files.json")
    origin_identity = receipt["identity"]["native_file_origins"]
    _strict(origin_identity, {"receipt", "files"}, "native file origin identity")
    if (origin_identity["receipt"] != {"bytes": (root / "native-consumed-files.json").stat().st_size,
                                      "sha256": _sha(root / "native-consumed-files.json")} or
            origin_body.get("schema_version") != 1 or
            not isinstance(origin_body.get("files"), dict) or
            set(origin_body["files"]) != set(origin_identity["files"])):
        raise BuildError("native file origin receipt differs")
    selected_archives = {row["Package"]: {"version": row["Version"], "sha256": row["SHA256"]}
                         for name in ("cuda-selected-closure.json", "ubuntu-selected-closure.json")
                         for row in _json(AUTHORITY.parent / name)["records"]}
    for path, origin_row in origin_identity["files"].items():
        _strict(origin_row, {"identity", "origins"}, "native file origin")
        original = origin_body["files"][path]
        _strict(original, {"bytes", "sha256", "owners"}, "native consumed file")
        if (not isinstance(origin_row["origins"], list) or not origin_row["origins"] or
                not path.startswith("/") or not isinstance(original["owners"], list) or
                origin_row["identity"] != {key: original[key] for key in ("bytes", "sha256")} or
                any(selected_archives.get(item.get("package")) !=
                    {"version": item.get("version"), "sha256": item.get("archive_sha256")} or
                    (original["owners"] and item.get("package") not in original["owners"])
                    for item in origin_row["origins"])):
            raise BuildError("native file origin/public archive join differs")
    for path, library in actual_libraries["libraries"].items():
        if origin_identity["files"].get(path, {}).get("identity") != {
                key: library[key] for key in ("bytes", "sha256")}:
            raise BuildError("runtime library lacks selected public file origin")
    source_aot = _json(root / "native/resident-aot/artifacts.json")
    tools = source_aot["recipe"]["tools"]
    required_native = [tools["nvcc"], tools["host_cxx"],
                       *tools["toolkit_executables"], *tools["host_helpers"],
                       *(item for item in source_aot["recipe"]["consumed_headers"]
                         if item["role"] in ("host_0", "host_1", "toolkit"))]
    available = {(row["identity"]["bytes"], row["identity"]["sha256"])
                 for row in origin_identity["files"].values()}
    if any((item["bytes"], item["sha256"]) not in available for item in required_native):
        raise BuildError("native compiler/header lacks selected public file origin")
    if (receipt["identity"]["artifacts"] != actual_artifacts or
            receipt["identity"]["aot"] != actual_aot or
            receipt["identity"]["runtime_libraries"] != actual_libraries):
        raise BuildError("local executable/AOT/runtime closure identity differs")
    required = (receipt["identity"]["artifacts"] + receipt["identity"]["aot"]["cubins"] +
                   [receipt["identity"]["aot"]["receipt"], receipt["identity"]["runtime_libraries"]["receipt"]] +
                   receipt["identity"]["runtime_libraries"]["files"] +
                   [_artifact(root / "native-consumed-files.json", root)])
    required = [{key: record[key] for key in ("path", "bytes", "sha256")} for record in required]
    if manifest["files"] != sorted(required, key=lambda x: x["path"]):
        raise BuildError("local artifact bundle file set differs")
    if native_pins:
        from mirage.adapters.deepseek_v41_native_overlay import _check_pins
        _check_pins(native_pins)
    return {"host_id": row["host_id"], "rank": row["rank"],
            "local_build_id": receipt["local_build_id"],
            "identity_receipt_id": canonical_digest(receipt["identity"], _domain("local-identity-receipt.v1", profile_id)),
            "artifact_bundle": {"inventory": manifest_pin, "bundle_id": bundle["bundle_id"]},
            "artifacts": receipt["identity"]["artifacts"], "aot": receipt["identity"]["aot"],
            "runtime_libraries": receipt["identity"]["runtime_libraries"]}, (receipt, receipt_pin)


# derive_colsplit_kernel_layout of the pinned full layout 297ec0ff...;
# tests/test_deepseek_v41_nvfp4_colsplit_release.py rederives it.
COLSPLIT_TARGET = {"kernel_id": "deepseek_v41.nvfp4_routed_expert.colsplit2.v1",
                   "layout_sha256": "474ecaef9b0362f5794b028421533ce58471f017c1693ec3a781e5da4a45df9f",
                   "block_bytes": 9_957_376}


def derive_target(base: dict, release_build_id: str, *, composition: CompositionLock | None = None) -> dict:
    if not isinstance(release_build_id, str) or not HEX.fullmatch(release_build_id):
        raise BuildError("release ID must be a full SHA256")
    _strict(base, {"schema_version", "kind", "source_revision", "overlay_sha256",
                   "build_id", "layout_sha256", "package_sha256", "activation_sha256",
                   "model_id", "kernel_id", "target_sm", "code_arch", "quantization_id",
                   "served_model", "block_bytes", "workspace_bytes_per_token"}, "target base")
    pinned = {"schema_version": 1, "kind": "mirage.v41.target",
              "source_revision": "3431dde3247c13b5957f682b1e3c6fcae2566079",
              "overlay_sha256": "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5",
              "layout_sha256": "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510",
              "model_id": "nvidia/DeepSeek-V4.1-Flash-NVFP4",
              "kernel_id": "deepseek_v41.nvfp4_routed_expert.v1", "target_sm": "sm_121",
              "code_arch": "sm_121a", "quantization_id": "nvfp4-e2m1-e4m3-group16-w4a4-v1",
              "served_model": "deepseek-v4.1-flash", "block_bytes": 19_910_656,
              "workspace_bytes_per_token": 11_149_568}
    if base.get("kernel_id") == COLSPLIT_TARGET["kernel_id"]:
        # The TP2 column split: the colsplit2 kernel over half-block slots in
        # the layout derived from the pinned full layout above.
        pinned.update(COLSPLIT_TARGET)
    if composition is not None:
        from mirage.model_composition import ARCHITECTURE_PROFILE, _recipe
        try:
            _recipe(composition.recipe.to_dict())
        except ValueError as exc:
            raise BuildError("invalid composition recipe") from exc
        if (composition.recipe.architecture_profile not in (ARCHITECTURE_PROFILE, NATIVE_1017_PROFILE) or
                composition.recipe.base.model_id != composition.source.model_id or
                composition.recipe.base.revision != composition.source.revision or
                (composition.recipe.overlay is None) != (composition.replacement is None) or
                not HEX.fullmatch(composition.source.normalized_layout_sha256)):
            raise BuildError("composition identity differs")
        if composition.recipe.architecture_profile == NATIVE_1017_PROFILE:
            from mirage.model_composition import parse_composition_lock
            from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
            try:
                parse_composition_lock(composition.to_dict())
            except ValueError as exc:
                raise BuildError("invalid native source lock") from exc
            layout = load_native_expert_layout()
            pinned.update(kernel_id=layout.kernel_id, quantization_id=layout.quantization_id,
                layout_sha256=layout.layout_sha256, target_sm=layout.target_sm, code_arch=layout.code_arch,
                block_bytes=layout.block_bytes, workspace_bytes_per_token=layout.workspace_bytes_per_token,
                build_id=hashlib.sha256(_canonical(_build_identity(layout))).hexdigest())
        pinned.update(model_id=composition.source.model_id, source_revision=composition.source.revision,
                      served_model=composition.recipe.served_model,
                      overlay_sha256=None if composition.replacement is None else composition.replacement.file.sha256)
        if composition.replacement and composition.recipe.overlay.sha256 != composition.replacement.file.sha256:
            raise BuildError("composition replacement differs")
    if any(base[key] != expected or (type(expected) is int and type(base[key]) is not int)
           for key, expected in pinned.items()):
        raise BuildError("target native allow-list differs")
    if (not isinstance(base["build_id"], str) or not HEX.fullmatch(base["build_id"]) or
            any(not isinstance(base[key], list) or len(base[key]) != 2 or
                any(not isinstance(value, str) or not HEX.fullmatch(value) for value in base[key])
                for key in ("package_sha256", "activation_sha256"))):
        raise BuildError("target rank hash contract differs")
    value = dict(base)
    value["schema_version"] = 2
    value["release_build_id"] = release_build_id
    if composition is not None:
        value.update(schema_version=3, architecture_profile=composition.recipe.architecture_profile,
                     composition_sha256=composition.composition_sha256,
                     source_layout_sha256=composition.source.normalized_layout_sha256)
    return value


COLSPLIT_PROVENANCE = "colsplit-provenance.json"


def _build_identity(layout) -> dict:
    """The producer build identity of a package in ``layout`` (EP2 or the
    column split); the release build_id is its canonical SHA-256."""
    from mirage.adapters.deepseek_v41_composition_profile import NativeExpertLayout
    if isinstance(layout, NativeExpertLayout):
        from ..native_package import native_build_identity
        return native_build_identity(layout)
    from mirage.adapters.deepseek_v41_nvfp4_pack import KERNEL_ID, QUANTIZATION_ID, nvfp4_build_identity
    if getattr(layout, "column_split", False):
        return nvfp4_build_identity(layout)
    return {"compiler_id": "mirage.deepseek_v41.nvfp4.v1", "package_schema_version": 1,
            "target_sm": "sm_121", "kernel_id": KERNEL_ID, "quantization_id": QUANTIZATION_ID,
            "kernel_layout_sha256": layout.layout_sha256, "scratch_bytes": layout.scratch_bytes,
            "alignment": layout.alignment}


def _colsplit_provenance(stage: Path, rank: int, model: dict, layout, overlay: dict) -> str:
    """Join a column-split stage's derivation record to its own package and
    layout; returns the EP2 overlay model index its overlay verification
    names (the stage's own verified base)."""
    from mirage.resident_build import _canonical_sha256
    record = _json(stage / COLSPLIT_PROVENANCE)
    base = record.get("base", {}).get(str(rank), {})
    output = record.get("output", {})
    if (record.get("schema_version") != 1 or record.get("kind") != "deepseek-v41-nvfp4-colsplit2-stage" or
            record.get("tp_rank") != rank or record.get("transform") != "tp2-colsplit2-v1" or
            set(record.get("base", {})) != {"0", "1"} or
            record.get("layout") != {"base_layout_sha256": layout.raw["column_split"]["base_layout_sha256"],
                                     "layout_sha256": layout.layout_sha256} or
            any(item.get("kernel_layout_sha256") != record["layout"]["base_layout_sha256"]
                for item in record["base"].values()) or
            output.get("model_index_sha256") != _sha(stage / "model/model.index.json") or
            output.get("plan_sha256") != model["plan"]["index_sha256"] or
            output.get("resident_index_sha256") != model["resident"]["index_sha256"] or
            output.get("expert_index_sha256") != model["experts"][0]["index_sha256"] or
            record.get("overlay_manifest_sha256") != _canonical_sha256(overlay) or
            record.get("model_executed") is not False or record.get("model_quality_verified") is not False or
            not isinstance(base.get("model_index_sha256"), str) or not HEX.fullmatch(base["model_index_sha256"])):
        raise BuildError("column-split derivation/provenance joins differ")
    return base["model_index_sha256"]


def _join_native_package_inventory(root: Path, inventory: list[dict]) -> None:
    from mirage.model_package import describe_model_package_files
    from mirage.errors import MirageError
    try:
        declared = describe_model_package_files(root)
    except (MirageError, OSError, ValueError) as exc:
        raise BuildError("native portable package/schema verification failed") from exc
    observed = {row["path"]: {"bytes": row["bytes"], "sha256": row["sha256"]}
                for row in inventory}
    for native in declared:
        if observed.get(native.relative_path) != {"bytes": native.bytes, "sha256": native.sha256}:
            raise BuildError(f"native package payload identity differs: {native.relative_path}")


def _package_mapping(item: dict, rank: int, common: dict, source_path: Path, *, composition: CompositionLock | None = None) -> tuple[dict, dict]:
    from mirage.adapters.deepseek_v41_native_overlay import OVERLAY_MODEL, OVERLAY_REVISION, PATCH_SHA256
    from mirage.adapters.deepseek_v41_nvfp4_pack import KERNEL_ID, QUANTIZATION_ID, load_nvfp4_kernel_layout
    from mirage.model_package import verify_model_package
    from mirage.resident_build import _canonical_sha256
    from mirage.errors import MirageError
    _strict(item, {"rank", "root", "inventory", "build_id", "package_sha256"}, "package")
    if type(item["rank"]) is not int or item["rank"] != rank or not all(isinstance(item[k], str) and HEX.fullmatch(item[k])
                                      for k in ("build_id", "package_sha256")):
        raise BuildError("package rank/identity differs")
    root = Path(item["root"]).expanduser().resolve(strict=True)
    if root.name != "model":
        raise BuildError("package root must be the native model directory")
    native = composition is not None and composition.recipe.architecture_profile == NATIVE_1017_PROFILE
    native_pins = ()
    if native:
        from .prepare import _check_native_stage_namespace
        _check_native_stage_namespace(root.parent)
        native_pins = _native_package_pins(root.parent, composition)
        native_pins += _native_file_pins([Path(item["inventory"]["path"]).expanduser(), source_path])
    inventory_path, inventory_pin = _descriptor(item["inventory"], "package inventory")
    inventory = _json(inventory_path)
    _strict(inventory, {"schema_version", "files"}, "package inventory body")
    if inventory["schema_version"] != 1:
        raise BuildError("package inventory schema differs")
    tree_id = verify_tree(root, inventory["files"])
    if item["package_sha256"] != _sha(root / "model.index.json"):
        raise BuildError("package SHA differs from native model.index.json bytes")
    try:
        verified = verify_model_package(root, payload_hashes=False)
        if native:
            from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
            layout = load_native_expert_layout(root.parent / "kernel-layout.json")
        else:
            layout = load_nvfp4_kernel_layout(root.parent / "kernel-layout.json")
    except (MirageError, OSError, ValueError) as exc:
        raise BuildError("native portable package/schema verification failed") from exc
    _join_native_package_inventory(root, inventory["files"])
    stage = root.parent
    model = _json(root / "model.index.json")
    plan = _json(root / "plan.json")
    producer = _json(stage / "package-identity.json")
    source = _json(source_path)
    if composition is not None:
        from mirage.adapters.deepseek_v41_native_overlay import verify_nvfp4_composition_receipt
        from mirage.model_composition import source_receipt, source_receipt_bytes
        from .prepare import validate_nvfp4_profile
        try:
            if native:
                from mirage.adapters.deepseek_v41_native_overlay import verify_composition_receipt
                from .prepare import validate_composition_profile
                receipt = verify_composition_receipt(stage, rank=rank, composition=composition)
                validate_composition_profile(stage, _json(stage / "runtime-profile.json"), composition=composition)
            else:
                receipt = verify_nvfp4_composition_receipt(stage, rank=rank, composition=composition)
                validate_nvfp4_profile(stage, _json(stage / "nvfp4-profile.json"), layout=layout, composition=composition)
        except (MirageError, OSError, ValueError) as exc:
            raise BuildError("composition package admission failed") from exc
        expected_build = hashlib.sha256(_canonical(_build_identity(layout))).hexdigest()
        if (source != source_receipt(composition.source) or
                producer.get("source_receipt_sha256") != hashlib.sha256(source_receipt_bytes(composition.source)).hexdigest() or
                producer.get("build_identity_sha256") != expected_build or item["build_id"] != expected_build or
                common["source"]["sha256"] != _sha(source_path) or
                common["source"]["sha256"] != producer.get("source_receipt_sha256") or
                common["layout"]["sha256"] != _sha(stage / "kernel-layout.json") or
                common["tokenizer"]["sha256"] != composition.source.tokenizer_sha256 or
                common["composition"]["sha256"] != _sha(stage / "composition-lock.json") or
                common["overlay"] != (None if composition.replacement is None else {
                    "bytes":composition.replacement.file.bytes,"sha256":composition.replacement.file.sha256})):
            raise BuildError("composition package/common joins differ")
        identity = model["identity"]
        if (len(model.get("experts", [])) != 1 or model["experts"][0].get("owner") != f"rank{rank}" or
                not isinstance(plan.get("routed_domains"), list) or not plan["routed_domains"]):
            raise BuildError("native rank owner/route closure differs")
        # Destination binding/profile/receipt bytes change on independent copy;
        # portable release metadata is the immutable source and replacement authority.
        names = ["package-identity.json", "kernel-layout.json", "composition-lock.json", "source-lock.json",
                 "config.json", "model.safetensors.index.json"]
        if native:
            names += ["source-verification.json", "literal-provenance.json", "byte-audit.json",
                      "stage-provenance.json", "literal-inputs/rope-generation-receipt.json",
                      "literal-inputs/engram-hash-receipt.json"]
        else:
            names += ["hf_quant_config.json"]
        if composition.replacement is not None:
            names += ["overlay-manifest.json", "overlay-provenance.json", "overlay-verification.json"]
        result = {"rank":rank,"build_id":expected_build,"package_sha256":item["package_sha256"],
                  "inventory":inventory_pin,"tree_id":tree_id,
                  "metadata":{name:_artifact(stage/name,stage) for name in names}}
        if native:
            from mirage.adapters.deepseek_v41_native_overlay import _check_pins
            _check_pins(native_pins)
            _check_native_stage_namespace(stage)
        return result, {**({"architecture_profile":NATIVE_1017_PROFILE,
                           "attention_profile":"flash_1017_v1"} if native else {}),
                       "model_identity":identity,"plan":plan,
                       "overlay_id":None if receipt["replacement"] is None else receipt["replacement"]["manifest_sha256"],
                       "source_revision":composition.source.revision,"layout_sha256":layout.layout_sha256,
                       "composition_sha256":composition.composition_sha256,
                       "source_lock_sha256":composition.source.source_sha256,"verification":verified}
    overlay = _json(stage / "overlay-manifest.json")
    overlay_provenance = _json(stage / "overlay-provenance.json")
    overlay_verification = _json(stage / "overlay-verification.json")
    expected_build = hashlib.sha256(_canonical(_build_identity(layout))).hexdigest()
    column_split = bool(getattr(layout, "column_split", False))
    kernel_id = layout.kernel_id if column_split else KERNEL_ID
    # A column-split stage keeps its EP2 overlay documents verbatim (they
    # prove the resident overlay); colsplit-provenance.json joins them to the
    # derived package, whose model index is therefore not the verified one.
    verified_index = item["package_sha256"]
    if column_split:
        verified_index = _colsplit_provenance(stage, rank, model, layout, overlay)
    if (producer.get("schema_version") != 1 or producer.get("tp_rank") != rank or
            producer.get("build_identity_sha256") != expected_build or item["build_id"] != expected_build or
            producer.get("kernel_layout_sha256") != layout.layout_sha256 or
            producer.get("model_id") != "nvidia/DeepSeek-V4.1-Flash-NVFP4" or
            producer.get("revision") != "3431dde3247c13b5957f682b1e3c6fcae2566079" or
            source.get("revision") != producer["revision"] or
            source.get("normalized_source_layout_sha256") != producer.get("source_layout_sha256") or
            producer.get("source_receipt_sha256") != source.get("acquisition_sha256") or
            producer.get("gate_sha256") != source.get("gate_sha256") or
            source.get("model_id") != producer["model_id"]):
        raise BuildError("expert producer/source/build identity differs")
    if (common["layout"]["sha256"] != _sha(stage / "kernel-layout.json") or
            common["tokenizer"]["sha256"] != model.get("identity", {}).get("tokenizer_sha256") or
            common["overlay"]["sha256"] != PATCH_SHA256):
        raise BuildError("package/common source/layout/overlay/tokenizer joins differ")
    model_identity = model.get("identity", {})
    try:
        overlay_id = _canonical_sha256(overlay)
        expected_source_layout = _canonical_sha256({"base_layout":
            overlay.get("base_identity", {}).get("source_layout_sha256"),
            "patch": overlay.get("patch"), "transform": overlay.get("transform")})
    except MirageError as exc:
        raise BuildError("native overlay identity must be finite JSON") from exc
    if (overlay.get("kind") != "deepseek-v41-native-overlay-content" or
            overlay.get("patch", {}).get("sha256") != PATCH_SHA256 or
            overlay.get("base_identity", {}).get("revision") != source["revision"] or
            overlay.get("base_identity", {}).get("source_layout_sha256") != producer["source_layout_sha256"] or
            model_identity.get("model_id") != OVERLAY_MODEL or
            model_identity.get("revision") != f"{OVERLAY_REVISION}+native.{overlay_id}" or
            model_identity.get("source_layout_sha256") != expected_source_layout or
            producer.get("tokenizer_sha256") != model_identity.get("tokenizer_sha256") or
            model_identity.get("graph_variant", "").endswith(f"tp2-rank{rank}") is not True or
            plan.get("identity") != model_identity or
            producer.get("kernel_id") != kernel_id or producer.get("quantization_id") != QUANTIZATION_ID):
        raise BuildError("native overlay/model/package content joins differ")
    resident = _json(root / "resident/index.json")
    if (overlay_provenance.get("manifest_sha256") != overlay_id or
            overlay_provenance.get("tp_rank") != rank or
            overlay_verification.get("manifest_sha256") != overlay_id or
            overlay_verification.get("tp_rank") != rank or
            overlay_verification.get("model_index_sha256") != verified_index or
            overlay_verification.get("pack_sha256") != resident.get("pack_sha256") or
            overlay_verification.get("payload_verified") is not True or
            overlay_verification.get("model_executed") is not False or
            overlay_verification.get("model_quality_verified") is not False):
        raise BuildError("native overlay verification/provenance joins differ")
    if (len(model.get("experts", [])) != 1 or model["experts"][0].get("owner") != f"rank{rank}" or
            not isinstance(plan.get("routed_domains"), list) or not plan["routed_domains"]):
        raise BuildError("native rank owner/route closure differs")
    metadata = {name: _artifact(stage / name, stage) for name in
                ("package-identity.json", "kernel-layout.json", "overlay-manifest.json",
                 "overlay-provenance.json", "overlay-verification.json",
                 *((COLSPLIT_PROVENANCE,) if column_split else ()))}
    result = {"rank": rank, "build_id": expected_build, "package_sha256": item["package_sha256"],
              "inventory": inventory_pin, "tree_id": tree_id, "metadata": metadata}
    return result, {"model_identity": model_identity, "plan": plan,
                    "overlay_id": overlay_id, "source_revision": source["revision"],
                    "layout_sha256": layout.layout_sha256, "verification": verified}


def _complementary_packages(facts: list[dict]) -> None:
    first, second = facts
    if (first.get("architecture_profile") != second.get("architecture_profile") or
            first.get("attention_profile") != second.get("attention_profile") or
            first.get("composition_sha256") != second.get("composition_sha256") or
            first.get("source_lock_sha256") != second.get("source_lock_sha256") or
            first["overlay_id"] != second["overlay_id"] or
            first["source_revision"] != second["source_revision"] or
            first["layout_sha256"] != second["layout_sha256"] or
            {key: value for key, value in first["model_identity"].items()
             if key not in ("graph_sha256", "graph_variant")} !=
            {key: value for key, value in second["model_identity"].items()
             if key not in ("graph_sha256", "graph_variant")}):
        raise BuildError("paired model/common content differs")
    domains = [row["plan"]["routed_domains"] for row in facts]
    if len(domains[0]) != len(domains[1]):
        raise BuildError("paired routed domain count differs")
    split = [any(domain.get("expert_kernel_id") == COLSPLIT_TARGET["kernel_id"] for domain in rows)
             for rows in domains]
    if split[0] != split[1]:
        raise BuildError("paired routed expert topologies differ")
    if split[0] and first.get("architecture_profile") == NATIVE_1017_PROFILE:
        raise BuildError("native composition requires complementary EP2 ownership")
    if split[0]:
        # TP2 column split: both ranks hold the column half of every Expert.
        for a, b in zip(*domains):
            if (a != b or a.get("expert_id_start") != 0 or a.get("expert_count", 0) % 2 or
                    a.get("owned_expert_start") != 0 or a.get("owned_expert_count") != a.get("expert_count") or
                    a.get("expert_kernel_id") != COLSPLIT_TARGET["kernel_id"]):
                raise BuildError("paired column-split routed experts differ")
        return
    for a, b in zip(*domains):
        owner = {"owned_expert_start", "owned_expert_count"}
        if ({k: v for k, v in a.items() if k not in owner} !=
                {k: v for k, v in b.items() if k not in owner} or
                a.get("expert_id_start") != 0 or a.get("expert_count", 0) % 2 or
                a.get("owned_expert_start") != 0 or
                a.get("owned_expert_count") != b.get("owned_expert_count") or
                a.get("owned_expert_count") != a["expert_count"] // 2 or
                b.get("owned_expert_start") != a["owned_expert_count"]):
            raise BuildError("paired routed expert owners are not complementary")


def _pair(config: dict, output: Path) -> dict:
    profile_id = config.get("architecture_profile")
    native = _native_profile(profile_id)
    _strict(config, {"schema_version", "mode", "hosts", "packages", "common", "comparison", "target_inputs"} |
            ({"architecture_profile"} if native else set()), "pair config")
    if type(config["schema_version"]) is not int or config["schema_version"] not in ((3,) if native else (1, 2)) or config["mode"] != "pair":
        raise BuildError("pair schema/mode differs")
    if not isinstance(config["hosts"], list) or len(config["hosts"]) != 2:
        raise BuildError("pair requires exactly two ranks")
    native_pins = tuple(pin for row in config["hosts"] for pin in _native_host_pins(row)) if native else ()
    hosts, receipts = zip(*[_pair_host(row, **({"profile_id":profile_id} if native else {})) for row in config["hosts"]])
    if [h["rank"] for h in hosts] != [0, 1] or hosts[0]["host_id"] == hosts[1]["host_id"]:
        raise BuildError("ordered pair ranks/hosts differ")
    a, b = (r[0]["identity"]["inputs"] for r in receipts)
    if a["source"] != b["source"] or a["authority_index_sha256"] != b["authority_index_sha256"] or a["dependencies"] != b["dependencies"]:
        raise BuildError("pair common source/dependencies differ")
    _strict(config["common"], {"source", "layout", "overlay", "tokenizer"} | ({"composition"} if config["schema_version"] in (2, 3) else set()), "common")
    common = {}
    common_paths = {}
    if native:
        native_pins += _native_file_pins(Path(value["path"]).expanduser()
                                        for value in config["common"].values() if value is not None)
    for key, value in config["common"].items():
        if config["schema_version"] in (2, 3) and key == "overlay" and value is None:
            common[key] = None
            continue
        path, pin = _descriptor(value, key)
        common[key] = pin
        common_paths[key] = path
    if not isinstance(config["packages"], list) or len(config["packages"]) != 2:
        raise BuildError("package mapping requires ranks 0 and 1")
    composition = None
    if config["schema_version"] in (2, 3):
        from mirage.model_composition import load_composition_lock
        from .prepare import verify_nvfp4_composition_publication
        try:
            composition = load_composition_lock(common_paths["composition"])
            roots = [Path(item["root"]).resolve().parent for item in config["packages"]]
            if roots != [roots[0].parent / f"rank{rank}" for rank in (0, 1)]:
                raise BuildError("composition packages require one paired publication")
            if native:
                from .prepare import verify_composition_publication
                if composition.recipe.architecture_profile != profile_id:
                    raise BuildError("pair composition architecture profile differs")
                native_pins += tuple(pin for root in roots for pin in _native_package_pins(root, composition))
                native_pins += _native_file_pins([Path(item["inventory"]["path"]).expanduser()
                                                  for item in config["packages"]])
                native_pins += _native_file_pins([*common_paths.values(), roots[0].parent/"publication.json"])
                verify_composition_publication(roots[0].parent, composition=composition)
            else:
                verify_nvfp4_composition_publication(roots[0].parent, composition=composition)
        except (OSError, ValueError) as exc:
            raise BuildError("composition publication admission failed") from exc
    package_rows = [_package_mapping(item, rank, common, common_paths["source"],
                    **({"composition":composition} if composition is not None else {}))
                    for rank, item in enumerate(config["packages"])]
    packages = [row[0] for row in package_rows]
    _complementary_packages([row[1] for row in package_rows])
    if packages[0]["build_id"] != packages[1]["build_id"]:
        raise BuildError("package build IDs differ")
    _strict(config["comparison"], {"status", "evidence"}, "comparison")
    if config["comparison"]["status"] not in ("pending", "reviewed"):
        raise BuildError("comparison status differs")
    comparison_path, comparison_pin = _descriptor(config["comparison"]["evidence"], "comparison evidence")
    if native:
        native_pins += _native_file_pins([comparison_path])
    identity = {"hosts": list(hosts), "packages": packages, "common": common,
                "comparison": {"status": config["comparison"]["status"], "evidence": comparison_pin}}
    if composition is not None:
        identity["composition"] = composition.to_dict()
    if native:
        identity["architecture_profile"] = profile_id
    release_id = canonical_digest(identity, _domain("ordered-pair-release.v1", profile_id))
    release = {"schema_version": 1, "kind": _domain("pair-release", profile_id), "state": "candidate",
               "build_id": release_id, "identity": identity,
               "execution_receipt_sha256": [r[1]["sha256"] for r in receipts],
               "qualification": "GPU/component and full-model evidence pending for these exact artifacts"}
    if output.exists():
        raise BuildError("output already exists")
    pending = output.parent / ("." + output.name + ".pending")
    if pending.exists():
        raise BuildError("pending output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending.mkdir()
    _write_json(pending / "release.json", release)
    target_inputs = config["target_inputs"]
    if target_inputs is not None:
        _strict(target_inputs, {"target", "model_indices", "activations"}, "target inputs")
        target_path, _ = _descriptor(target_inputs["target"], "target base")
        if native:
            native_pins += _native_file_pins([target_path])
        if any(len(target_inputs[k]) != 2 for k in ("model_indices", "activations")):
            raise BuildError("both final native target input ranks required")
        for key in ("model_indices", "activations"):
            for desc in target_inputs[key]:
                path, _ = _descriptor(desc, key)
                if native:
                    native_pins += _native_file_pins([path])
        if [x["sha256"] for x in target_inputs["model_indices"]] != [x["package_sha256"] for x in packages]:
            raise BuildError("target native model-index file hashes differ")
        target = derive_target(_json(target_path), release_id, composition=composition)
        if (target["source_revision"] != package_rows[0][1]["source_revision"] or
                target["overlay_sha256"] != (None if common["overlay"] is None else common["overlay"]["sha256"]) or
                target["layout_sha256"] != package_rows[0][1]["layout_sha256"]):
            raise BuildError("target source/overlay/layout facts differ from verified packages")
        if target.get("build_id") != packages[0]["build_id"]:
            raise BuildError("target package build ID differs")
        if target.get("activation_sha256") != [x["sha256"] for x in target_inputs["activations"]]:
            raise BuildError("target activation file byte hashes differ")
        if target.get("package_sha256") != [x["package_sha256"] for x in packages]:
            raise BuildError("target package file byte hashes differ")
        for rank, descriptor in enumerate(target_inputs["activations"]):
            activation = _json(Path(descriptor["path"]))
            if (activation.get("schema_version") != 1 or
                    activation.get("target") != package_rows[rank][1]["model_identity"] or
                    activation.get("model_index_sha256") != packages[rank]["package_sha256"]):
                raise BuildError("final native activation/package identity differs")
        _write_json(pending / "target.json", target)
    else:
        _write_json(pending / "target-contract.json", {"schema_version": 2,
            "release_build_id": release_id, "package_build_id": packages[0]["build_id"],
            "requires": ["two finalized model.index.json file-byte hashes", "two finalized activation file-byte hashes"]})
    if native:
        from mirage.adapters.deepseek_v41_native_overlay import _check_pins
        from .prepare import _check_native_stage_namespace
        _check_pins(native_pins)
        for root in roots:
            _check_native_stage_namespace(root)
    _publish_pending(pending, output)
    return release


def build_nvfp4_release(config: dict, output: Path) -> dict:
    """Build a local candidate, or seal an ordered pair identity from verified bytes."""
    if isinstance(config, dict) and "architecture_profile" in config:
        raise BuildError("NVFP4 wrapper requires legacy build configuration")
    if not isinstance(config, dict) or config.get("mode") not in ("local", "pair"):
        raise BuildError("mode must be local or pair")
    output = Path(output).expanduser().absolute()
    if config["mode"] == "local":
        return _local(config, output)
    return _pair(config, output)


def build_composition_release(config: dict, output: Path) -> dict:
    """Build or admit the explicit native architecture profile, without GPU execution."""
    if (not isinstance(config, dict) or config.get("architecture_profile") != NATIVE_1017_PROFILE or
            config.get("mode") not in ("local", "pair")):
        raise BuildError("native build requires explicit architecture profile and mode")
    output = Path(output).expanduser().absolute()
    return _local(config, output) if config["mode"] == "local" else _pair(config, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build_nvfp4_release(_json(args.config), args.output)
    print(json.dumps({"kind": result["kind"], "id": result.get("local_build_id", result.get("build_id")),
                      "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
