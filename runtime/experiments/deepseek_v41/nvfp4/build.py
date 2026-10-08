"""Offline, receipt-bound V4.1 NVFP4 local build and ordered pair release.

Acquisition is explicit and separate. This module never fetches an input, starts a
GPU, or uses SSH. Local mode compiles in a bounded, networkless container; pair
mode only verifies immutable input bytes and assembles a release identity.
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
import tarfile
import time
from typing import Any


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


def _native_commands() -> list[list[Any]]:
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
    build = ["cmake", "--build", "/workspace/output/native", "--parallel", "2", "--target", *NATIVE_TARGETS]
    ctest = ["ctest", "--test-dir", "/workspace/output/native", "--output-on-failure", "-R", CPU_CTEST]
    return [["configure", configure, 120], ["build", build, 1500], ["cpu-ctest", ctest, 180]]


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

_ELF_INVENTORY = r'''import hashlib,json,pathlib,re,subprocess
root=pathlib.Path('/workspace/output')
names=['mirage_deepseek_v41_serve','mirage_deepseek_v41_fp8_gemv_test',
 'mirage_deepseek_v41_engram_hash_driver_test','mirage_deepseek_v41_nvfp4_descriptor_contract_test',
 'mirage_deepseek_v41_nvfp4_ffn_test','mirage_cursor_backend_harness',
 'mirage_deepseek_v41_target_manifest_test','mirage_session_backend_service_test',
 'mirage_cursor_backend_service_test','mirage-model-server']
libraries={}; binaries=[]; missing=set()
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
 binaries.append({'name':name,'needed':direct,'ldd':proc.stdout})
 for line in proc.stdout.splitlines():
  if '=> not found' in line:
   missing.add(line.split('=>')[0].strip()); continue
  match=re.search(r'=>\s+(/\S+)',line)
  if not match: match=re.search(r'^\s*(/\S+)',line)
  if not match: continue
  location=pathlib.Path(match.group(1)); real=location.resolve()
  if str(real) in libraries: continue
  owner=subprocess.run(['dpkg-query','-S',str(location)],capture_output=True,text=True,timeout=20)
  if owner.returncode: owner=subprocess.run(['dpkg-query','-S',str(real)],capture_output=True,text=True,timeout=20)
  if owner.returncode: raise SystemExit('unowned runtime library: '+str(location))
  libraries[str(real)]={'soname_path':str(location),'bytes':real.stat().st_size,
   'sha256':digest(real),'dpkg_owner':owner.stdout.strip()}
if missing-{'libcuda.so.1'}: raise SystemExit('unresolved runtime libraries: '+repr(sorted(missing)))
if any('/stubs/' in key for key in libraries): raise SystemExit('CUDA link stub in runtime closure')
root.joinpath('runtime-closure.json').write_text(json.dumps({'schema_version':1,
 'binaries':binaries,'libraries':libraries,'missing_host_driver':sorted(missing)},sort_keys=True,indent=2)+'\n')
'''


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


def _output_artifacts(output: Path) -> tuple[list[dict], dict]:
    result = []
    for target in (*NATIVE_TARGETS, "mirage-model-server"):
        matches = ([output / "target/release/mirage-model-server"] if target == "mirage-model-server"
                   else [p for p in (output / "native").rglob(target) if p.is_file() and not p.is_symlink()])
        if len(matches) != 1:
            raise BuildError(f"required output {target} count {len(matches)}")
        result.append({"name": target, **_artifact(matches[0], output)})
    receipt_path = output / "native/resident-aot/artifacts.json"
    aot = _json(receipt_path)
    artifacts = aot.get("artifacts")
    if (aot.get("mode") != "public-source" or not isinstance(aot.get("artifact_set_id"), str) or
            not HEX.fullmatch(aot["artifact_set_id"]) or not isinstance(artifacts, list) or len(artifacts) != 27):
        raise BuildError("source-mode resident AOT receipt incomplete")
    cubins = [_artifact(p, output) for p in sorted((receipt_path.parent / "cubins").rglob("*.cubin"))]
    if len(cubins) != 27:
        raise BuildError("resident cubin count differs")
    by_relative = {row["path"].removeprefix("native/resident-aot/"): row for row in cubins}
    if any((item.get("relative_path") not in by_relative or
            item.get("bytes") != by_relative[item["relative_path"]]["bytes"] or
            item.get("cubin_sha256") != by_relative[item["relative_path"]]["sha256"])
           for item in artifacts):
        raise BuildError("resident receipt/cubin bytes differ")
    return result, {"receipt": _artifact(receipt_path, output), "artifact_set_id": aot["artifact_set_id"],
                    "cubins": cubins}


def _preflight_local(config: dict) -> tuple[dict, dict]:
    _strict(config, {"schema_version", "mode", "host_id", "rank", "source", "inputs_manifest",
                     "toolchain", "dependencies", "bounds"}, "local config")
    if config["schema_version"] != 1 or config["mode"] != "local" or type(config["rank"]) is not int or config["rank"] not in (0, 1):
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
    _strict(config["toolchain"], {"image_id", "receipt", "dpkg_inventory"}, "toolchain")
    image = config["toolchain"]["image_id"]
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise BuildError("derived image ID must be full sha256")
    tool_receipt, tool_pin = _descriptor(config["toolchain"]["receipt"], "toolchain receipt")
    dpkg_path, dpkg_pin = _descriptor(config["toolchain"]["dpkg_inventory"], "dpkg inventory")
    if manifest["toolchain_receipt_sha256"] != tool_pin["sha256"]:
        raise BuildError("toolchain receipt differs from inputs manifest")
    receipt_body = _json(tool_receipt)
    if (receipt_body.get("installed_image_id") != image or
            receipt_body.get("dpkg_inventory_sha256") != dpkg_pin["sha256"] or
            receipt_body.get("offline") is not True or
            receipt_body.get("verified_selected_packages") != 156):
        raise BuildError("toolchain installation receipt failed")
    if not dpkg_path.read_text().strip():
        raise BuildError("empty installed package inventory")
    deps = config["dependencies"]
    _strict(deps, {"cutlass", "json", "wheel", "provenance", "rust", "vendor", "vendor_receipt"}, "dependencies")
    paths, identities = {}, {}
    for name in ("cutlass", "json", "rust", "vendor"):
        paths[name], identities[name] = _tree(deps[name], name)
    for name in ("wheel", "provenance", "vendor_receipt"):
        paths[name], identities[name] = _descriptor(deps[name], name)
    if identities["wheel"] != {k: authority["tilelang_wheel"][k] for k in ("bytes", "sha256")}:
        raise BuildError("TileLang public wheel pin differs")
    _verify_cutlass_authority(paths["cutlass"], Path(deps["cutlass"]["inventory"]["path"]))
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
              "inputs_manifest": manifest_pin, "authority_index_sha256": _sha(AUTHORITY),
              "toolchain": {"image_id": image, "receipt": tool_pin, "dpkg_inventory": dpkg_pin},
              "dependencies": identities}
    return {"source": source, "paths": paths, "image": image, "bounds": bounds}, inputs


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False).encode() + b"\n")


def _local(config: dict, output: Path) -> dict:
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
                         _native_commands(), {"PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin",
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
                      [["elf-inventory", ["python3", "-c", _ELF_INVENTORY], 120]],
                      {"PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin"}, 180, "4g")
    artifacts, aot = _output_artifacts(pending)
    elf_path = pending / "runtime-closure.json"
    elf_body = _json(elf_path)
    if not elf_body.get("libraries") or len(elf_body.get("binaries", [])) != len(artifacts):
        raise BuildError("ELF runtime closure incomplete")
    linked_names = " ".join(elf_body["libraries"])
    for required in ("libnccl", "libcudart", "libcublas", "libcrypto", "libstdc++", "libgcc_s", "libc.so"):
        if required not in linked_names:
            raise BuildError(f"ELF runtime library missing: {required}")
    library_identity = {"receipt": _artifact(elf_path, pending),
                        "libraries": elf_body["libraries"],
                        "missing_host_driver": elf_body["missing_host_driver"]}
    identity = {"host_id": config["host_id"], "rank": config["rank"], "inputs": inputs,
                "artifacts": artifacts, "aot": aot, "runtime_libraries": library_identity,
                "required_cpu_gates": ["cpu-ctest", "cargo-schema-test", "cargo-health-test"]}
    local_id = canonical_digest(identity, "mirage.v41.nvfp4.local-build.v1")
    receipt = {"schema_version": 1, "kind": "mirage.v41.nvfp4.local-build", "state": "candidate",
               "local_build_id": local_id, "identity": identity, "execution": {"native": native, "rust": rust, "elf": elf},
               "gpu_evidence": "not_run", "runtime_prerequisite": "host-injected libcuda/driver required at deployment"}
    _write_json(pending / "local-build.json", receipt)
    pending.rename(output)
    return receipt


def _bundle(root: Path, inventory: list[dict]) -> dict:
    if not isinstance(inventory, list) or not inventory:
        raise BuildError("artifact inventory missing")
    previous = ""
    for row in inventory:
        _strict(row, {"path", "bytes", "sha256"}, "artifact identity")
        if row["path"] <= previous:
            raise BuildError("artifact inventory must be sorted and unique")
        previous = row["path"]
        verify_file(root / _safe_rel(row["path"]), {"bytes": row["bytes"], "sha256": row["sha256"]})
    return {"bundle_id": canonical_digest(inventory, "mirage.v41.nvfp4.artifact-bundle.v1"), "files": inventory}


def _pair_host(row: dict) -> tuple[dict, dict]:
    _strict(row, {"host_id", "rank", "local_receipt", "artifact_bundle"}, "pair host")
    if type(row["rank"]) is not int or row["rank"] not in (0, 1):
        raise BuildError("pair rank must be 0 or 1")
    receipt_path, receipt_pin = _descriptor(row["local_receipt"], "local receipt")
    receipt = _json(receipt_path)
    if receipt.get("local_build_id") != canonical_digest(receipt.get("identity"), "mirage.v41.nvfp4.local-build.v1"):
        raise BuildError("local receipt ID differs")
    if (receipt.get("state") != "candidate" or receipt.get("gpu_evidence") != "not_run" or
            receipt.get("identity", {}).get("rank") != row["rank"] or
            receipt.get("identity", {}).get("host_id") != row["host_id"]):
        raise BuildError("local receipt host/rank/state differs")
    _strict(row["artifact_bundle"], {"root", "inventory"}, "artifact bundle")
    root = Path(row["artifact_bundle"]["root"]).expanduser().resolve(strict=True)
    manifest_path, manifest_pin = _descriptor(row["artifact_bundle"]["inventory"], "bundle inventory")
    manifest = _json(manifest_path)
    _strict(manifest, {"schema_version", "files"}, "bundle inventory body")
    if manifest["schema_version"] != 1:
        raise BuildError("bundle inventory schema differs")
    bundle = _bundle(root, manifest["files"])
    required = (receipt["identity"]["artifacts"] + receipt["identity"]["aot"]["cubins"] +
                   [receipt["identity"]["aot"]["receipt"], receipt["identity"]["runtime_libraries"]["receipt"]])
    required = [{key: record[key] for key in ("path", "bytes", "sha256")} for record in required]
    if manifest["files"] != sorted(required, key=lambda x: x["path"]):
        raise BuildError("local artifact bundle file set differs")
    return {"host_id": row["host_id"], "rank": row["rank"],
            "local_build_id": receipt["local_build_id"],
            "identity_receipt_id": canonical_digest(receipt["identity"], "mirage.v41.nvfp4.local-identity-receipt.v1"),
            "artifact_bundle": {"inventory": manifest_pin, "bundle_id": bundle["bundle_id"]},
            "artifacts": receipt["identity"]["artifacts"], "aot": receipt["identity"]["aot"],
            "runtime_libraries": receipt["identity"]["runtime_libraries"]}, (receipt, receipt_pin)


def derive_target(base: dict, release_build_id: str) -> dict:
    if not isinstance(release_build_id, str) or not HEX.fullmatch(release_build_id):
        raise BuildError("release ID must be a full SHA256")
    if base.get("schema_version") != 1 or "release_build_id" in base:
        raise BuildError("target base must be schema1 without release ID")
    value = dict(base)
    value["schema_version"] = 2
    value["release_build_id"] = release_build_id
    return value


def _pair(config: dict, output: Path) -> dict:
    _strict(config, {"schema_version", "mode", "hosts", "packages", "common", "comparison", "target_inputs"}, "pair config")
    if config["schema_version"] != 1 or config["mode"] != "pair":
        raise BuildError("pair schema/mode differs")
    if not isinstance(config["hosts"], list) or len(config["hosts"]) != 2:
        raise BuildError("pair requires exactly two ranks")
    hosts, receipts = zip(*[_pair_host(row) for row in config["hosts"]])
    if [h["rank"] for h in hosts] != [0, 1] or hosts[0]["host_id"] == hosts[1]["host_id"]:
        raise BuildError("ordered pair ranks/hosts differ")
    a, b = (r[0]["identity"]["inputs"] for r in receipts)
    if a["source"] != b["source"] or a["authority_index_sha256"] != b["authority_index_sha256"] or a["dependencies"] != b["dependencies"]:
        raise BuildError("pair common source/dependencies differ")
    if not isinstance(config["packages"], list) or len(config["packages"]) != 2:
        raise BuildError("package mapping requires ranks 0 and 1")
    packages = []
    for rank, item in enumerate(config["packages"]):
        _strict(item, {"rank", "root", "inventory", "build_id", "package_sha256"}, "package")
        if item["rank"] != rank or not all(isinstance(item[k], str) and HEX.fullmatch(item[k]) for k in ("build_id", "package_sha256")):
            raise BuildError("package rank/identity differs")
        root = Path(item["root"]).expanduser().resolve(strict=True)
        inventory_path, inventory_pin = _descriptor(item["inventory"], "package inventory")
        files = _json(inventory_path)["files"]
        tree_id = verify_tree(root, files)
        if item["package_sha256"] != _sha(root / "model.index.json"):
            raise BuildError("package SHA differs from native model.index.json bytes")
        packages.append({"rank": rank, "build_id": item["build_id"], "package_sha256": item["package_sha256"],
                         "inventory": inventory_pin, "tree_id": tree_id})
    if packages[0]["build_id"] != packages[1]["build_id"]:
        raise BuildError("package build IDs differ")
    _strict(config["common"], {"source", "layout", "overlay", "tokenizer"}, "common")
    common = {}
    for key, value in config["common"].items():
        path, pin = _descriptor(value, key)
        common[key] = pin
    _strict(config["comparison"], {"status", "evidence"}, "comparison")
    if config["comparison"]["status"] not in ("pending", "reviewed"):
        raise BuildError("comparison status differs")
    _, comparison_pin = _descriptor(config["comparison"]["evidence"], "comparison evidence")
    identity = {"hosts": list(hosts), "packages": packages, "common": common,
                "comparison": {"status": config["comparison"]["status"], "evidence": comparison_pin}}
    release_id = canonical_digest(identity, "mirage.v41.nvfp4.ordered-pair-release.v1")
    release = {"schema_version": 1, "kind": "mirage.v41.nvfp4.pair-release", "state": "candidate",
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
        if any(len(target_inputs[k]) != 2 for k in ("model_indices", "activations")):
            raise BuildError("both final native target input ranks required")
        for key in ("model_indices", "activations"):
            for desc in target_inputs[key]:
                _descriptor(desc, key)
        if [x["sha256"] for x in target_inputs["model_indices"]] != [x["package_sha256"] for x in packages]:
            raise BuildError("target native model-index file hashes differ")
        target = derive_target(_json(target_path), release_id)
        if target.get("build_id") != packages[0]["build_id"]:
            raise BuildError("target package build ID differs")
        if target.get("activation_sha256") != [x["sha256"] for x in target_inputs["activations"]]:
            raise BuildError("target activation file byte hashes differ")
        if target.get("package_sha256") != [x["package_sha256"] for x in packages]:
            raise BuildError("target package file byte hashes differ")
        _write_json(pending / "target.json", target)
    else:
        _write_json(pending / "target-contract.json", {"schema_version": 2,
            "release_build_id": release_id, "package_build_id": packages[0]["build_id"],
            "requires": ["two finalized model.index.json file-byte hashes", "two finalized activation file-byte hashes"]})
    pending.rename(output)
    return release


def build_nvfp4_release(config: dict, output: Path) -> dict:
    """Build a local candidate, or seal an ordered pair identity from verified bytes."""
    if not isinstance(config, dict) or config.get("mode") not in ("local", "pair"):
        raise BuildError("mode must be local or pair")
    output = Path(output).expanduser().resolve()
    if config["mode"] == "local":
        return _local(config, output)
    return _pair(config, output)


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
