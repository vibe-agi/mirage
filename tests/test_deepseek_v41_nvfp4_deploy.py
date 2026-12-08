"""Public local-build and ordered candidate-release CPU contract checks."""
import hashlib
import gzip
import json
import os
import signal
from pathlib import Path
import struct
import subprocess

import pytest

from runtime.experiments.deepseek_v41.nvfp4 import build
from runtime.experiments.deepseek_v41.nvfp4.build import (
    BuildError, build_nvfp4_release, canonical_digest, derive_target, verify_file, verify_tree,
)


def _file(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _json_file(path: Path, value) -> dict:
    return _file(path, (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode())


def _desc(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _target_base():
    return {"schema_version": 1, "kind": "mirage.v41.target",
            "source_revision": "3431dde3247c13b5957f682b1e3c6fcae2566079",
            "overlay_sha256": "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5",
            "build_id": "a" * 64,
            "layout_sha256": "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510",
            "package_sha256": ["b" * 64, "c" * 64],
            "activation_sha256": ["d" * 64, "e" * 64],
            "model_id": "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "kernel_id": "deepseek_v41.nvfp4_routed_expert.v1", "target_sm": "sm_121",
            "code_arch": "sm_121a", "quantization_id": "nvfp4-e2m1-e4m3-group16-w4a4-v1",
            "served_model": "deepseek-v4.1-flash", "block_bytes": 19_910_656,
            "workspace_bytes_per_token": 11_149_568}


def _cuda_test_elf(entries):
    names = b"\0" + b"".join(name.encode() + b"\0" for name in entries)
    offsets = {}
    offset = 1
    for name in entries:
        offsets[name] = offset
        offset += len(name.encode()) + 1
    symbols = b"\0" * 24 + b"".join(struct.pack("<IBBHQQ", offsets[name], 0x12,
        0x10, 1, 0, 0) for name in entries)
    strings_at = 64 + 4 * 64
    symbols_at = strings_at + len(names)
    code_at = symbols_at + len(symbols)
    ident = b"\x7fELF\x02\x01\x01\x41\x08" + b"\0" * 7
    header = struct.pack("<16sHHIQQQIHHHHHH", ident, 2, 190, 1, 0, 0, 64,
                         0x06007902, 64, 0, 0, 64, 4, 0)
    section = lambda typ, flags, loc, size, link=0, ent=0: struct.pack(
        "<IIQQQQIIQQ", 0, typ, flags, 0, loc, size, link, 0, 1, ent)
    sections = (b"\0" * 64 + section(1, 4, code_at, 1) +
                section(3, 0, strings_at, len(names)) +
                section(2, 0, symbols_at, len(symbols), 2, 24))
    return header + sections + names + symbols + b"\0"


def _aot_output(root):
    from runtime.backends.deepseek_v41_ffn.aot import generate
    for name in build.NATIVE_TARGETS:
        _file(root / "native/bin" / name, name.encode())
    _file(root / "target/release/mirage-model-server", b"release-frontend")
    _file(root / "target/debug/mirage-model-server", b"unselected-debug-frontend")
    fixture = Path(__file__).parent / "fixtures/v41_nvfp4_public_aot_receipt.json.gz"
    receipt = json.loads(gzip.decompress(fixture.read_bytes()))
    for row in receipt["artifacts"]:
        entries = list(row["entries"].values())
        pin = _file(root / f"native/resident-aot/{row['relative_path']}", _cuda_test_elf(entries))
        row.update(bytes=pin["bytes"], cubin_sha256=pin["sha256"])
    receipt["artifact_set_id"] = canonical_digest(
        {"recipe_id": receipt["recipe_id"], "artifacts": receipt["artifacts"]}, generate.SCHEMA)
    _json_file(root / "native/resident-aot/artifacts.json", receipt)
    return build._output_artifacts(root)


def _library_output(root, artifacts):
    names = ("libnccl.so.2", "libcudart.so.13", "libcublas.so.13", "libcrypto.so.3",
             "libstdc++.so.6", "libgcc_s.so.1", "libc.so.6")
    libraries = {}
    for name in names:
        absolute = "/usr/lib/" + name
        stored = "runtime-libraries/usr/lib/" + name
        pin = _file(root / stored, name.encode())
        libraries[absolute] = {"soname_path": absolute, "stored_path": stored,
                               **pin, "dpkg_owner": "libc6: " + absolute}
    _json_file(root / "runtime-closure.json", {"schema_version": 1,
        "binaries": [{"name": row["name"], "needed": list(names),
                      "resolved": [{"soname": name, "resolved_path": "/usr/lib/" + name}
                                   for name in names]} for row in artifacts],
        "libraries": libraries, "missing_host_driver": ["libcuda.so.1"]})
    _json_file(root / "runtime-ldd-observation.json", {"address": "0x1234"})
    return build._runtime_closure(root, artifacts, {"libc6": "2.39"})


def _execution():
    output = {}
    for group, commands in (("native", build._native_commands()), ("rust", build._cargo_commands()),
                            ("elf", [["elf-inventory", ["python3", "-c", build._ELF_INVENTORY], 120]])):
        output[group] = {"outer_exit_code": 0, "launch_sha256": "a" * 64,
                         "phases": [{"argv": argv, "exit_code": 0, "timeout": False,
                                     "elapsed_s": 0.1} for _, argv, _ in commands]}
    return output


def _local_fixture(tmp_path, rank):
    root = tmp_path / f"rank{rank}-build"
    artifacts, aot = _aot_output(root)
    libraries = _library_output(root, artifacts)
    expected = {row["Package"]: row["Version"] for name in
                ("cuda-selected-closure.json", "ubuntu-selected-closure.json")
                for row in build._json(build.AUTHORITY.parent / name)["records"]}
    libc = next(row for row in build._json(build.AUTHORITY.parent / "ubuntu-selected-closure.json")["records"]
                if row["Package"] == "libc6")
    origin = {path: {"identity": {key: row[key] for key in ("bytes", "sha256")},
                     "origins": [{"package": "libc6", "version": libc["Version"],
                                  "archive_sha256": libc["SHA256"]}]}
              for path, row in libraries["libraries"].items()}
    source_aot = build._json(root / "native/resident-aot/artifacts.json")
    tools = source_aot["recipe"]["tools"]
    needed = [tools["nvcc"], tools["host_cxx"], *tools["toolkit_executables"],
              *tools["host_helpers"], *(row for row in source_aot["recipe"]["consumed_headers"]
                                           if row["role"] in ("host_0", "host_1", "toolkit"))]
    for index, item in enumerate(needed):
        origin[f"/usr/fixture-native/{index}"] = {
            "identity": {key: item[key] for key in ("bytes", "sha256")},
            "origins": [{"package": "libc6", "version": libc["Version"],
                         "archive_sha256": libc["SHA256"]}]}
    native_files = {path: {**row["identity"], "owners": ["libc6"]} for path, row in origin.items()}
    native_pin = _json_file(root / "native-consumed-files.json",
                            {"schema_version": 1, "files": native_files})
    identity = {"host_id": f"host{rank}", "rank": rank,
                "inputs": {"source": {"revision": "source-revision", "tree_id": "a" * 64},
                           "authority_index_sha256": build._sha(build.AUTHORITY),
                           "toolchain": {"base_image_id": build._json(build.AUTHORITY.parent / "cuda-base-image-authority.json")["config_digest"],
                                         "image_id": "sha256:" + "a" * 64,
                                         "dpkg_inventory_sha256": build._json(
                                             root / "native/resident-aot/artifacts.json")
                                             ["provenance"]["toolchain"]["observed_dpkg_inventory_sha256"],
                                         "selected_package_count": 156, "selected_packages": expected,
                                         "installed_packages": expected},
                           "dependencies": {"wheel": "pin", "provenance": {
                               "sha256": build._json(root / "native/resident-aot/artifacts.json")
                               ["recipe"]["toolchain_provenance_sha256"]}},
                           "language": {"rust_tree_id": "c" * 64}},
                "artifacts": artifacts, "aot": aot, "runtime_libraries": libraries,
                "native_file_origins": {"receipt": native_pin, "files": origin},
                "required_cpu_gates": ["cpu-ctest", "cargo-schema-test", "cargo-health-test"]}
    receipt = {"schema_version": 1, "kind": "mirage.v41.nvfp4.local-build", "state": "candidate",
               "local_build_id": canonical_digest(identity, "mirage.v41.nvfp4.local-build.v1"),
               "identity": identity, "execution": _execution(), "gpu_evidence": "not_run",
               "observations": {"ldd": build._artifact(root / "runtime-ldd-observation.json", root)},
               "runtime_prerequisite": "host-injected libcuda/driver required at deployment"}
    receipt_path = tmp_path / f"local{rank}.json"
    _json_file(receipt_path, receipt)
    records = (artifacts + aot["cubins"] + [aot["receipt"], libraries["receipt"]] +
               libraries["files"] + [build._artifact(root / "native-consumed-files.json", root)])
    records = [{key: row[key] for key in ("path", "bytes", "sha256")} for row in records]
    inventory_path = tmp_path / f"bundle{rank}.json"
    _json_file(inventory_path, {"schema_version": 1, "files": sorted(records, key=lambda x: x["path"])})
    return {"host_id": f"host{rank}", "rank": rank, "local_receipt": _desc(receipt_path),
            "artifact_bundle": {"root": str(root), "inventory": _desc(inventory_path)}}


def _pair_fixture(tmp_path, monkeypatch):
    # Pair tests isolate host-byte admission; portable package joins get their own test.
    hosts = [_local_fixture(tmp_path, rank) for rank in (0, 1)]
    packages = []
    for rank in (0, 1):
        root = tmp_path / f"stage{rank}/model"
        model = {"schema_version": 1, "package_kind": "mirage-model-execution-package",
                 "identity": {"model_id": "nvidia/DeepSeek-V4.1-Flash-NVFP4",
                              "revision": "3431dde3247c13b5957f682b1e3c6fcae2566079",
                              "graph_variant": f"tp2-rank{rank}"},
                 "experts": [{"owner": f"rank{rank}"}]}
        pin = _json_file(root / "model.index.json", model)
        inventory = tmp_path / f"package{rank}.json"
        _json_file(inventory, {"schema_version": 1, "files": [{"path": "model.index.json", **pin}]})
        packages.append({"rank": rank, "root": str(root), "inventory": _desc(inventory),
                         "build_id": "f" * 64, "package_sha256": pin["sha256"]})
    common = {}
    for name in ("source", "layout", "overlay", "tokenizer"):
        path = tmp_path / f"common-{name}.json"
        _json_file(path, {"kind": name})
        common[name] = _desc(path)
    comparison = tmp_path / "comparison.json"
    _json_file(comparison, {"status": "pending", "exact_artifacts": True})
    def checked_package(item, rank, common_pins, source_path):
        if item["rank"] != rank:
            raise BuildError("package rank differs")
        root = Path(item["root"])
        inventory = build._json(Path(item["inventory"]["path"]))
        tree = verify_tree(root, inventory["files"])
        if build._sha(root / "model.index.json") != item["package_sha256"]:
            raise BuildError("package SHA differs")
        model = build._json(root / "model.index.json")
        if model["experts"][0]["owner"] != f"rank{rank}":
            raise BuildError("package owner differs")
        return {"rank": rank, "build_id": item["build_id"], "package_sha256": item["package_sha256"],
                "inventory": {k: item["inventory"][k] for k in ("bytes", "sha256")}, "tree_id": tree}, {
                "overlay_id": "a" * 64, "source_revision": _target_base()["source_revision"],
                "layout_sha256": _target_base()["layout_sha256"],
                "model_identity": {"model_id": model["identity"]["model_id"],
                                   "graph_variant": model["identity"]["graph_variant"]},
                "plan": {"routed_domains": [{"expert_id_start": 0, "expert_count": 2,
                    "owned_expert_start": rank, "owned_expert_count": 1}]}}
    monkeypatch.setattr(build, "_package_mapping", checked_package)
    return {"schema_version": 1, "mode": "pair", "hosts": hosts, "packages": packages,
            "common": common, "comparison": {"status": "pending", "evidence": _desc(comparison)},
            "target_inputs": None}


def test_build_file_and_tree_byte_checks(tmp_path):
    tree = tmp_path / "tree"
    a = _file(tree / "a", b"alpha")
    b = _file(tree / "nested/b", b"beta")
    rows = [{"path": "a", **a}, {"path": "nested/b", **b}]
    assert verify_tree(tree, rows) == canonical_digest(rows, "mirage.v41.nvfp4.tree.v1")
    assert verify_file(tree / "a", a) == a
    (tree / "extra").write_text("x")
    with pytest.raises(BuildError, match="tree"):
        verify_tree(tree, rows)
    (tree / "extra").unlink()
    (tree / "a").write_text("changed")
    with pytest.raises(BuildError, match="hash"):
        verify_tree(tree, rows)


def test_build_rejects_nonfinite_or_unsafe_identity(tmp_path):
    with pytest.raises(BuildError, match="finite"):
        canonical_digest({"x": float("nan")})
    tree = tmp_path / "tree"
    tree.mkdir()
    with pytest.raises(BuildError, match="path"):
        verify_tree(tree, [{"path": "../elsewhere", "bytes": 0, "sha256": "0" * 64}])


def test_release_requires_exact_two_rank_artifact_bundles(tmp_path):
    with pytest.raises(BuildError, match="rank"):
        build_nvfp4_release({"schema_version": 1, "mode": "pair", "hosts": [], "packages": [],
                             "common": {}, "comparison": {}, "target_inputs": None}, tmp_path / "out")


def test_target_derivation_validates_complete_native_contract():
    base = _target_base()
    value = derive_target(base, "f" * 64)
    assert value["schema_version"] == 2 and value["release_build_id"] == "f" * 64
    assert value["build_id"] == base["build_id"] and "release_build_id" not in base
    for bad in ({"schema_version": 1, "build_id": "a" * 64},
                {**base, "target_sm": "sm_90"}, {**base, "package_sha256": ["b" * 64]}):
        with pytest.raises(BuildError):
            derive_target(bad, "f" * 64)


def test_release_ordered_pair_identity_ignores_observation_clocks(tmp_path, monkeypatch):
    config = _pair_fixture(tmp_path, monkeypatch)
    first = build_nvfp4_release(config, tmp_path / "first")
    assert (tmp_path / "first/release.json").is_file()
    assert build._json(tmp_path / "first/target-contract.json")["release_build_id"] == first["build_id"]
    receipt_path = Path(config["hosts"][0]["local_receipt"]["path"])
    receipt = build._json(receipt_path)
    receipt["execution"]["native"]["phases"][0]["elapsed_s"] = 999
    receipt["observations"]["toolchain_install_receipt"] = {"bytes": 7, "sha256": "a" * 64}
    _json_file(receipt_path, receipt)
    config["hosts"][0]["local_receipt"] = _desc(receipt_path)
    second = build_nvfp4_release(config, tmp_path / "second")
    assert second["build_id"] == first["build_id"]
    assert second["execution_receipt_sha256"] != first["execution_receipt_sha256"]


def test_release_rejects_actual_executable_and_library_byte_swaps(tmp_path, monkeypatch):
    config = _pair_fixture(tmp_path, monkeypatch)
    root = Path(config["hosts"][1]["artifact_bundle"]["root"])
    (root / "native/bin/mirage_deepseek_v41_serve").write_bytes(b"swapped")
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "bad-exe")
    config = _pair_fixture(tmp_path / "next", monkeypatch)
    root = Path(config["hosts"][0]["artifact_bundle"]["root"])
    (root / "runtime-libraries/usr/lib/libnccl.so.2").write_bytes(b"swapped")
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "bad-library")
    assert not (tmp_path / "bad-library").exists()


def test_release_rejects_wrong_rank_source_and_package_bytes(tmp_path, monkeypatch):
    config = _pair_fixture(tmp_path, monkeypatch)
    config["hosts"][1]["host_id"] = config["hosts"][0]["host_id"]
    with pytest.raises(BuildError):
        build_nvfp4_release(config, tmp_path / "duplicate")
    config = _pair_fixture(tmp_path / "source", monkeypatch)
    path = Path(config["hosts"][1]["local_receipt"]["path"])
    receipt = build._json(path)
    receipt["identity"]["inputs"]["source"]["revision"] = "different"
    receipt["local_build_id"] = canonical_digest(receipt["identity"], "mirage.v41.nvfp4.local-build.v1")
    _json_file(path, receipt)
    config["hosts"][1]["local_receipt"] = _desc(path)
    with pytest.raises(BuildError, match="source/dependencies"):
        build_nvfp4_release(config, tmp_path / "source-bad")
    config = _pair_fixture(tmp_path / "package", monkeypatch)
    Path(config["packages"][0]["root"], "model.index.json").write_bytes(b"swapped")
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "package-bad")


def test_release_rejects_malformed_aot_and_missing_cpu_gate(tmp_path, monkeypatch):
    config = _pair_fixture(tmp_path, monkeypatch)
    path = Path(config["hosts"][0]["local_receipt"]["path"])
    receipt = build._json(path)
    receipt["execution"]["native"]["phases"][2]["exit_code"] = 1
    _json_file(path, receipt)
    config["hosts"][0]["local_receipt"] = _desc(path)
    with pytest.raises(BuildError, match="CPU"):
        build_nvfp4_release(config, tmp_path / "cpu-bad")
    config = _pair_fixture(tmp_path / "aot", monkeypatch)
    root = Path(config["hosts"][0]["artifact_bundle"]["root"])
    aot = build._json(root / "native/resident-aot/artifacts.json")
    aot["validation"]["gpu_execution"] = "passed"
    _json_file(root / "native/resident-aot/artifacts.json", aot)
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "aot-bad")


def test_build_local_unknown_key_rejected_without_effect(tmp_path):
    output = tmp_path / "out"
    with pytest.raises(BuildError, match="local config"):
        build_nvfp4_release({"schema_version": 1, "mode": "local", "fallback": "fetch"}, output)
    assert not output.exists()


def test_build_docker_argv_environment_failure_and_timeout(tmp_path, monkeypatch):
    called = []
    def failed(argv, **kwargs):
        called.append(argv)
        if argv[:2] == ["docker", "run"]:
            _json_file(tmp_path / "configure.json", {"argv": ["cmake"], "exit_code": 2,
                                                     "timeout": False, "elapsed_s": 0.1})
            return subprocess.CompletedProcess(argv, 2)
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(build.subprocess, "run", failed)
    with pytest.raises(BuildError, match="configure failed"):
        build._docker_run("sha256:" + "a" * 64, "owned-cid", [], tmp_path,
                          [["configure", ["cmake"], 120]], {"PATH": "/usr/bin"}, 180, "4g")
    argv = called[0]
    assert argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv and "--gpus" not in argv
    assert all("LD_LIBRARY_PATH" not in str(arg) for arg in argv)
    assert "PATH=/usr/bin" in argv
    def timeout(argv, **kwargs):
        called.append(argv)
        if argv[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(argv, 1)
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(build.subprocess, "run", timeout)
    with pytest.raises(BuildError, match="outer timeout"):
        build._docker_run("sha256:" + "a" * 64, "exact-owned-name", [], tmp_path,
                          [["configure", ["cmake"], 120]], {}, 1, "4g")
    assert called[-1] == ["docker", "kill", "exact-owned-name"]


def test_build_local_fake_atomic_publication_and_phase_inventory(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("cutlass", "json", "wheel", "provenance", "rust", "vendor")}
    for p in paths.values():
        p.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(build, "_preflight_local", lambda _: (
        {"source": source, "paths": paths, "image": "sha256:" + "a" * 64,
         "bounds": {"native_outer_seconds": 1800, "rust_outer_seconds": 1800},
         "observations": {}, "deb_roots": {}},
        {"source": "pinned", "toolchain": {"installed_packages": {"libc6": "2.39"}}}))
    calls = []
    def fake_docker(image, name, mounts, output, phases, env, timeout, memory):
        calls.append((name, phases, env, mounts))
        assert not (tmp_path / "out/local-build.json").exists()
        if name.endswith("-elf"):
            _library_output(output, [{"name": "serve"}])
            _json_file(output / "native-consumed-files.json", {"schema_version": 1, "files": {}})
        for phase, _, _ in phases:
            if phase == "cpu-ctest":
                (output / (phase + ".stdout")).write_text("100% tests passed, 0 tests failed out of 3")
            if phase.startswith("cargo-") and phase.endswith("-test"):
                (output / (phase + ".stdout")).write_text("test result: ok. 1 passed; 0 failed; 0 ignored")
        return {"outer_exit_code": 0, "phases": [{"argv": argv, "exit_code": 0, "timeout": False}
                                                  for _, argv, _ in phases]}
    def fake_artifacts(output, inputs):
        binary = _file(output / "native/serve", b"exe")
        aot = _file(output / "native/resident-aot/artifacts.json", b"aot")
        return ([{"name": "serve", "path": "native/serve", **binary}],
                {"receipt": {"path": "native/resident-aot/artifacts.json", **aot},
                 "artifact_set_id": "b" * 64, "cubins": []})
    monkeypatch.setattr(build, "_docker_run", fake_docker)
    monkeypatch.setattr(build, "_output_artifacts", fake_artifacts)
    monkeypatch.setattr(build, "_archive_file_origins", lambda roots, path: {
        "receipt": {"bytes": path.stat().st_size, "sha256": build._sha(path)}, "files": {}})
    result = build._local({"host_id": "host0", "rank": 0}, tmp_path / "out")
    assert result["local_build_id"] == canonical_digest(result["identity"], "mirage.v41.nvfp4.local-build.v1")
    assert (tmp_path / "out/local-build.json").is_file()
    assert not (tmp_path / ".out.pending").exists()
    assert [[row[0] for row in call[1]] for call in calls] == [
        ["configure", "build", "aot-verify", "cpu-ctest"],
        ["cargo-build", "cargo-schema-test", "cargo-health-test"], ["elf-inventory"]]
    assert all("LD_LIBRARY_PATH" not in call[2] for call in calls)
    assert all(all(mode == "ro" for _, _, mode in call[3]) for call in calls)


def test_build_local_failure_keeps_diagnostics_without_publication(tmp_path, monkeypatch):
    paths = {name: tmp_path for name in ("cutlass", "json", "wheel", "provenance", "rust", "vendor")}
    monkeypatch.setattr(build, "_preflight_local", lambda _: (
        {"source": tmp_path, "paths": paths, "image": "sha256:" + "a" * 64,
         "bounds": {"native_outer_seconds": 1800, "rust_outer_seconds": 1800}}, {}))
    monkeypatch.setattr(build, "_docker_run", lambda *args, **kwargs: (_ for _ in ()).throw(BuildError("compile failed")))
    with pytest.raises(BuildError, match="compile failed"):
        build._local({"host_id": "host0", "rank": 0}, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert (tmp_path / ".out.pending/vendor-config.toml").is_file()


def test_build_output_race_preserves_existing_directory(tmp_path):
    pending = tmp_path / ".out.pending"
    pending.mkdir()
    _file(pending / "release.json", b"candidate")
    output = tmp_path / "out"
    output.mkdir()
    _file(output / "already-here", b"original")
    with pytest.raises(BuildError, match="appeared"):
        build._publish_pending(pending, output)
    assert (output / "already-here").read_bytes() == b"original"
    assert (pending / "release.json").read_bytes() == b"candidate"


def test_build_public_authority_closure_and_inventory(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4.toolchain import selected_debs
    from runtime.experiments.deepseek_v41.nvfp4.inventory import inventory_tree
    records = selected_debs()
    assert sum(group == "nvidia" for group, _ in records) == 19
    assert sum(group == "ubuntu" for group, _ in records) == 137
    assert all(row["public_url"].startswith("https://") for _, row in records)
    root = tmp_path / "input"
    _file(root / "a", b"one")
    _file(root / "b", b"two")
    manifest = inventory_tree(root)
    assert verify_tree(root, manifest["files"])
    (root / "c").symlink_to(root / "a")
    with pytest.raises(BuildError, match="symlink"):
        inventory_tree(root)


def test_build_output_inventory_selects_release_cargo_and_aot_identity(tmp_path):
    artifacts, aot = _aot_output(tmp_path)
    assert len(artifacts) == 10 and len(aot["cubins"]) == 27
    assert artifacts[-1]["path"] == "target/release/mirage-model-server"
    assert artifacts[-1]["sha256"] == hashlib.sha256(b"release-frontend").hexdigest()
    path = tmp_path / "native/resident-aot/artifacts.json"
    altered = build._json(path)
    altered["recipe_id"] = "0" * 64
    _json_file(path, altered)
    with pytest.raises(BuildError, match="AOT"):
        build._output_artifacts(tmp_path)


@pytest.mark.parametrize("mutation", ["missing-tools", "missing-header", "wrong-toolchain-pin",
                                      "changed-entry", "non-elf"])
def test_release_rechecks_source_aot_recipe_entry_and_elf_after_resealing(tmp_path, mutation):
    root = tmp_path / "candidate"
    _aot_output(root)
    receipt_path = root / "native/resident-aot/artifacts.json"
    receipt = build._json(receipt_path)
    if mutation == "missing-tools":
        del receipt["recipe"]["tools"]
        receipt["recipe_id"] = canonical_digest(receipt["recipe"], "mirage.v41.resident-aot-recipe.v1")
    elif mutation == "missing-header":
        receipt["recipe"]["headers"].pop()
        receipt["recipe_id"] = canonical_digest(receipt["recipe"], "mirage.v41.resident-aot-recipe.v1")
    elif mutation == "wrong-toolchain-pin":
        receipt["provenance"]["toolchain"]["inputs"][0]["sha256"] = "0" * 64
    elif mutation == "changed-entry":
        receipt["artifacts"][0]["entries"] = {"invented": "invented"}
    else:
        record = receipt["artifacts"][0]
        changed = _file(root / "native/resident-aot" / record["relative_path"], b"not a CUDA ELF")
        record.update(bytes=changed["bytes"], cubin_sha256=changed["sha256"])
    receipt["artifact_set_id"] = canonical_digest(
        {"recipe_id": receipt["recipe_id"], "artifacts": receipt["artifacts"]},
        receipt["schema"])
    _json_file(receipt_path, receipt)
    with pytest.raises(BuildError, match="AOT"):
        build._output_artifacts(root)


def test_build_real_preflight_rejects_false_base_receipt(tmp_path):
    """Exercise the real preflight through source/export/manifest admission."""
    import io
    import tarfile
    source = tmp_path / "source"
    pin = _file(source / "one.txt", b"immutable source")
    inventory = tmp_path / "source-inventory.json"
    _json_file(inventory, {"schema_version": 1, "files": [{"path": "one.txt", **pin}]})
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        info = tarfile.TarInfo("one.txt")
        info.size = pin["bytes"]
        stream.addfile(info, io.BytesIO(b"immutable source"))
    dpkg = tmp_path / "dpkg.tsv"
    _file(dpkg, b"libc6\t2.39\n")
    tool = tmp_path / "tool.json"
    _json_file(tool, {"installed_image_id": "sha256:" + "a" * 64,
                      "base_image_id": "sha256:" + "0" * 64,
                      "dpkg_inventory_sha256": build._sha(dpkg), "offline": True,
                      "gpu_used": False, "verified_selected_packages": 156})
    manifest = tmp_path / "inputs.json"
    _json_file(manifest, {"schema_version": 1,
                          "authority_index_sha256": build._sha(build.AUTHORITY),
                          "source_inventory_sha256": build._sha(inventory),
                          "dependency_identities": {}, "toolchain_receipt_sha256": build._sha(tool)})
    launch = tmp_path / "launch.json"
    _json_file(launch, {"command": ["docker", "create", "--network", "none"]})
    config = {"schema_version": 1, "mode": "local", "host_id": "host0", "rank": 0,
              "source": {"origin": "local immutable export", "revision": "a" * 40,
                         "export": _desc(archive),
                         "tree": {"root": str(source), "inventory": _desc(inventory)}},
              "inputs_manifest": _desc(manifest),
              "toolchain": {"image_id": "sha256:" + "a" * 64, "receipt": _desc(tool),
                            "dpkg_inventory": _desc(dpkg), "install_launch": _desc(launch),
                            "deb_roots": {"nvidia": str(tmp_path), "ubuntu": str(tmp_path)}},
              "dependencies": {}, "bounds": {"native_outer_seconds": 1200,
                                              "rust_outer_seconds": 1200}}
    with pytest.raises(BuildError, match="installation receipt"):
        build._preflight_local(config)


def test_build_live_image_versions_reject_unlisted_package(monkeypatch, tmp_path):
    official = build._json(build.AUTHORITY.parent / "cuda-base-image-arm64-config.json")
    base_id = build._json(build.AUTHORITY.parent / "cuda-base-image-authority.json")["config_digest"]
    image = "sha256:" + "a" * 64
    inventory = tmp_path / "dpkg.tsv"
    _file(inventory, b"libc6\twrong-version\n")
    def fake_run(argv, **kwargs):
        if argv[:3] == ["docker", "image", "inspect"]:
            body = [{"Id": image, "Architecture": "arm64", "Os": "linux",
                     "RootFS": {"Layers": official["rootfs"]["diff_ids"] + ["sha256:" + "f" * 64]}}]
            return subprocess.CompletedProcess(argv, 0, json.dumps(body), "")
        return subprocess.CompletedProcess(argv, 0, inventory.read_bytes(), b"")
    monkeypatch.setattr(build.subprocess, "run", fake_run)
    with pytest.raises(BuildError, match="versions"):
        build._installed_image(image, base_id, inventory, {"libc6": "2.39-0ubuntu8.9"})


def test_build_consumed_image_file_must_match_selected_archive_bytes(monkeypatch, tmp_path):
    package = tmp_path / "package"
    _file(package / "usr/bin/native-compiler", b"official-compiler")
    _file(package / "DEBIAN/control",
          b"Package: test-native\nVersion: 1.0\nArchitecture: all\nMaintainer: Test <test@example.org>\nDescription: Native fixture\n")
    archive = tmp_path / "test-native.deb"
    subprocess.run(["dpkg-deb", "--build", "--root-owner-group", str(package), str(archive)],
                   capture_output=True, check=True, timeout=30)
    monkeypatch.setattr(build, "_selected_deb_records", lambda roots: {
        "test-native": {"version": "1.0", "archive": archive, "sha256": build._sha(archive)}})
    receipt = tmp_path / "consumed.json"
    official = _file(tmp_path / "official", b"official-compiler")
    body = {"schema_version": 1, "files": {"/usr/bin/native-compiler": {
        **official, "owners": ["test-native"]}}}
    _json_file(receipt, body)
    assert build._archive_file_origins({}, receipt)["files"]["/usr/bin/native-compiler"]["origins"][0]["package"] == "test-native"
    body["files"]["/usr/bin/native-compiler"]["sha256"] = hashlib.sha256(b"modified-compiler").hexdigest()
    _json_file(receipt, body)
    with pytest.raises(BuildError, match="differs from selected public packages"):
        build._archive_file_origins({}, receipt)


def test_release_incomplete_target_cannot_publish(tmp_path, monkeypatch):
    config = _pair_fixture(tmp_path, monkeypatch)
    indices = [_desc(Path(item["root"]) / "model.index.json") for item in config["packages"]]
    activations = []
    for rank in (0, 1):
        path = tmp_path / f"activation{rank}.json"
        _json_file(path, {"schema_version": 1, "target": {}, "model_index_sha256": indices[rank]["sha256"]})
        activations.append(_desc(path))
    base = tmp_path / "target-base.json"
    _json_file(base, {"schema_version": 1, "build_id": "f" * 64,
                      "package_sha256": [x["sha256"] for x in indices],
                      "activation_sha256": [x["sha256"] for x in activations]})
    config["target_inputs"] = {"target": _desc(base), "model_indices": indices,
                               "activations": activations}
    with pytest.raises(BuildError, match="target base"):
        build_nvfp4_release(config, tmp_path / "invalid-completion")
    assert not (tmp_path / "invalid-completion").exists()
    assert (tmp_path / ".invalid-completion.pending/release.json").is_file()


@pytest.mark.parametrize("field,value", [
    ("schema_version", True), ("schema_version", 1.0),
    ("block_bytes", 19_910_656.0), ("block_bytes", True),
    ("workspace_bytes_per_token", 11_149_568.0),
    ("workspace_bytes_per_token", True),
])
def test_release_target_native_integer_fields_are_exact(field, value):
    base = _target_base()
    base[field] = value
    with pytest.raises(BuildError, match="allow-list"):
        derive_target(base, "f" * 64)


def test_build_language_preparation_rejects_unpinned_rust_archive(tmp_path):
    pins = build._json(build.AUTHORITY.parent / "language-tree-pins.json")
    json_tree = {"tree_id": pins["json_tree_id"], "file_count": pins["json_file_count"]}
    rust_tree = {"tree_id": pins["rust_tree_id"], "file_count": pins["rust_file_count"]}
    authority = build._authority()
    rust = build._json(build.AUTHORITY.parent / "rust-public-authority.json")
    identities = {"json": json_tree, "rust": rust_tree,
                  "json_archive": {"sha256": authority["json_source"]["sha256"]},
                  **{name + "_archive": {"sha256": rust["artifacts"][name]["xz_hash"]}
                     for name in ("rustc", "rust-std", "cargo")}}
    identities["cargo_archive"]["sha256"] = "0" * 64
    with pytest.raises(BuildError, match="official Rust archive"):
        build._verify_language({}, identities, "sha256:" + "a" * 64)


@pytest.mark.parametrize("manifest_format", ["producer_pretty", "compact"])
def test_release_portable_package_joins_native_documents(tmp_path, monkeypatch, manifest_format):
    """The package join reads native records, not the caller's build ID alone."""
    from types import SimpleNamespace
    from mirage.adapters import deepseek_v41_native_overlay as overlay_module
    from mirage.adapters import deepseek_v41_nvfp4_pack as pack_module
    from mirage import model_package
    from mirage.resident_build import _canonical_sha256, _write_json_atomic
    patch = tmp_path / "overlay.safetensors"
    patch_pin = _file(patch, b"bounded-test-patch")
    monkeypatch.setattr(overlay_module, "PATCH_SHA256", patch_pin["sha256"])
    layout = SimpleNamespace(layout_sha256="a" * 64, scratch_bytes=11_149_568, alignment=256)
    monkeypatch.setattr(pack_module, "load_nvfp4_kernel_layout", lambda _: layout)
    checked = []
    def native_validator(root, *, payload_hashes):
        checked.append((root, payload_hashes))
        return SimpleNamespace(package_sha256=build._sha(root / "model.index.json"))
    monkeypatch.setattr(model_package, "verify_model_package", native_validator)
    monkeypatch.setattr(model_package, "describe_model_package_files", lambda root: tuple(
        SimpleNamespace(relative_path=row["path"], bytes=row["bytes"], sha256=row["sha256"])
        for row in build._json(tmp_path / "model-inventory.json")["files"]))
    stage = tmp_path / "stage0"
    model = stage / "model"
    source_layout = "b" * 64
    source_doc = {"schema_version": 1, "model_id": "nvidia/DeepSeek-V4.1-Flash-NVFP4",
                  "revision": _target_base()["source_revision"],
                  "normalized_source_layout_sha256": source_layout,
                  "acquisition_sha256": "c" * 64, "gate_sha256": "d" * 64}
    source_path = tmp_path / "source-verification.json"
    _json_file(source_path, source_doc)
    _json_file(stage / "kernel-layout.json", {"layout_sha256": layout.layout_sha256})
    token = tmp_path / "tokenizer.json"
    token_pin = _json_file(token, {"tokenizer": "native-content"})
    manifest = {"schema_version": 1, "kind": "deepseek-v41-native-overlay-content",
                "base_identity": {"revision": source_doc["revision"],
                                  "source_layout_sha256": source_layout},
                "patch": {"sha256": patch_pin["sha256"]},
                "transform": {"id": "tp2-rowwise-column-halves-v1", "world_size": 2,
                              "affected_tensors": ["café"]}}
    manifest_path = stage / "overlay-manifest.json"
    if manifest_format == "producer_pretty":
        _write_json_atomic(manifest_path, manifest)
    else:
        _json_file(manifest_path, manifest)
    raw_manifest_sha = build._sha(manifest_path)
    manifest_sha = _canonical_sha256(manifest)
    pretty_bytes = (json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    compact_bytes = (json.dumps(manifest, allow_nan=False, sort_keys=True) + "\n").encode()
    assert pretty_bytes != compact_bytes
    assert manifest_path.read_bytes() == (pretty_bytes if manifest_format == "producer_pretty" else compact_bytes)
    assert hashlib.sha256(pretty_bytes).hexdigest() != hashlib.sha256(compact_bytes).hexdigest()
    assert raw_manifest_sha != manifest_sha
    assert hashlib.sha256(build._canonical(manifest)).hexdigest() != manifest_sha
    provenance_path = stage / "overlay-provenance.json"
    provenance = {"manifest_sha256": manifest_sha, "tp_rank": 0}
    _json_file(provenance_path, provenance)
    overlay_id = manifest_sha
    overlay_layout = _canonical_sha256({"base_layout": source_layout,
        "patch": manifest["patch"], "transform": manifest["transform"]})
    model_identity = {"model_id": overlay_module.OVERLAY_MODEL,
                      "revision": f"{overlay_module.OVERLAY_REVISION}+native.{overlay_id}",
                      "source_layout_sha256": overlay_layout,
                      "tokenizer_sha256": token_pin["sha256"],
                      "graph_variant": "native-tp2-rank0"}
    _json_file(model / "plan.json", {"identity": model_identity,
                                     "routed_domains": [{"expert_id_start": 0, "expert_count": 2,
                                                         "owned_expert_start": 0,
                                                         "owned_expert_count": 1}]})
    _json_file(model / "resident/index.json", {"pack_sha256": "e" * 64})
    index_pin = _json_file(model / "model.index.json", {"schema_version": 1,
        "package_kind": "mirage-model-execution-package", "identity": model_identity,
        "experts": [{"owner": "rank0"}]})
    build_id = hashlib.sha256(build._canonical({"compiler_id": "mirage.deepseek_v41.nvfp4.v1",
        "package_schema_version": 1, "target_sm": "sm_121",
        "kernel_id": pack_module.KERNEL_ID, "quantization_id": pack_module.QUANTIZATION_ID,
        "kernel_layout_sha256": layout.layout_sha256,
        "scratch_bytes": layout.scratch_bytes, "alignment": layout.alignment})).hexdigest()
    _json_file(stage / "package-identity.json", {"schema_version": 1, "tp_rank": 0,
        "build_identity_sha256": build_id, "kernel_layout_sha256": layout.layout_sha256,
        "model_id": source_doc["model_id"], "revision": source_doc["revision"],
        "source_layout_sha256": source_layout, "kernel_id": pack_module.KERNEL_ID,
        "quantization_id": pack_module.QUANTIZATION_ID,
        "source_receipt_sha256": source_doc["acquisition_sha256"],
        "gate_sha256": source_doc["gate_sha256"], "tokenizer_sha256": token_pin["sha256"]})
    verification_path = stage / "overlay-verification.json"
    verification = {"manifest_sha256": manifest_sha,
        "tp_rank": 0, "model_index_sha256": index_pin["sha256"], "pack_sha256": "e" * 64,
        "payload_verified": True, "model_executed": False, "model_quality_verified": False}
    _json_file(verification_path, verification)
    inventory = tmp_path / "model-inventory.json"
    _json_file(inventory, {"schema_version": 1, "files": [
        {"path": "model.index.json", **index_pin},
        {"path": "plan.json", "bytes": (model / "plan.json").stat().st_size,
         "sha256": build._sha(model / "plan.json")},
        {"path": "resident/index.json", "bytes": (model / "resident/index.json").stat().st_size,
         "sha256": build._sha(model / "resident/index.json")},
    ]})
    item = {"rank": 0, "root": str(model), "inventory": _desc(inventory),
            "build_id": build_id, "package_sha256": index_pin["sha256"]}
    common = {"source": {k: _desc(source_path)[k] for k in ("bytes", "sha256")},
              "layout": {k: _desc(stage / "kernel-layout.json")[k] for k in ("bytes", "sha256")},
              "overlay": patch_pin, "tokenizer": token_pin}
    record, facts = build._package_mapping(item, 0, common, source_path)
    assert record["build_id"] == build_id and facts["model_identity"] == model_identity
    assert facts["overlay_id"] == manifest_sha
    assert record["metadata"]["overlay-manifest.json"]["sha256"] == raw_manifest_sha
    assert checked == [(model, False)]
    for receipt_path, receipt in ((provenance_path, provenance), (verification_path, verification)):
        for wrong_sha in (raw_manifest_sha, "0" * 64):
            _json_file(receipt_path, {**receipt, "manifest_sha256": wrong_sha})
            with pytest.raises(BuildError, match="verification/provenance"):
                build._package_mapping(item, 0, common, source_path)
        _json_file(receipt_path, receipt)
    for receipt_path, receipt, changes in (
            (provenance_path, provenance, {"tp_rank": 1}),
            (verification_path, verification, {"tp_rank": 1}),
            (verification_path, verification, {"model_index_sha256": "0" * 64}),
            (verification_path, verification, {"pack_sha256": "0" * 64}),
            (verification_path, verification, {"payload_verified": False}),
            (verification_path, verification, {"model_executed": True}),
            (verification_path, verification, {"model_quality_verified": True})):
        _json_file(receipt_path, {**receipt, **changes})
        with pytest.raises(BuildError, match="verification/provenance"):
            build._package_mapping(item, 0, common, source_path)
        _json_file(receipt_path, receipt)
    with pytest.raises(BuildError, match="producer"):
        build._package_mapping({**item, "build_id": "f" * 64}, 0, common, source_path)
    bad_source = tmp_path / "source-bad.json"
    _json_file(bad_source, {**source_doc, "revision": "wrong"})
    with pytest.raises(BuildError, match="producer"):
        build._package_mapping(item, 0, common, bad_source)
    changed_manifest = {**manifest, "transform": {**manifest["transform"], "world_size": 4}}
    if manifest_format == "producer_pretty":
        _write_json_atomic(manifest_path, changed_manifest)
    else:
        _json_file(manifest_path, changed_manifest)
    with pytest.raises(BuildError, match="overlay/model/package content"):
        build._package_mapping(item, 0, common, source_path)


def test_release_native_pack_inventory_must_match_native_declared_hash(tmp_path):
    from test_model_package import _build_package
    from mirage.model_package import describe_model_package_files, verify_model_package
    from runtime.experiments.deepseek_v41.nvfp4.inventory import inventory_tree
    root = tmp_path / "model"
    _build_package(root)
    assert verify_model_package(root, payload_hashes=False)
    original = inventory_tree(root)["files"]
    build._join_native_package_inventory(root, original)
    pack = next(row for row in describe_model_package_files(root) if row.role == "resident-pack")
    payload = root / pack.relative_path
    data = bytearray(payload.read_bytes())
    data[0] ^= 1
    payload.write_bytes(data)
    changed = inventory_tree(root)["files"]
    verify_tree(root, changed)
    assert verify_model_package(root, payload_hashes=False)
    with pytest.raises(BuildError, match="payload identity"):
        build._join_native_package_inventory(root, changed)


def test_build_public_language_helper_uses_fixed_inner_rust_prefix(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import toolchain
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    authority = build._json(build.AUTHORITY.parent / "rust-public-authority.json")
    hashes = {}
    for name in ("rustc", "rust-std", "cargo"):
        record = authority["artifacts"][name]
        archive = downloads / Path(record["xz_url"]).name
        _file(archive, name.encode())
        hashes[archive] = record["xz_hash"]
    json_archive = downloads / "json.tar.xz"
    _file(json_archive, b"json")
    hashes[json_archive] = build._authority()["json_source"]["sha256"]
    monkeypatch.setattr(toolchain, "verify_downloads", lambda _: {"schema_version": 1})
    monkeypatch.setattr(toolchain, "_sha", lambda path: hashes.get(path, build._sha(path)))
    launched = []
    def fake_command(argv, timeout, output, name):
        if name == "extract-json":
            _file(output / "json/json/CMakeLists.txt", b"project(json)")
        if name == "install-rust":
            launched.append(argv)
            _file(output / "rust-1.93.1/bin/cargo", b"cargo")
            (output / "install-rust.stdout").write_text(
                "rustc 1.93.1 (01f6ddf75 2026-02-11)\ncargo 1.93.1 (083ac5135 2025-12-15)\n")
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(toolchain, "_command", fake_command)
    output = tmp_path / "arbitrary-host-directory/language"
    receipt = toolchain.prepare_language(downloads, "sha256:" + "a" * 64, output)
    assert receipt["exit_code"] == 0 and len(receipt["components"]) == 3
    assert toolchain.RUST_CONTAINER_PREFIX == "/opt/rust-1.93.1"
    assert f"{output}/rust-1.93.1:{toolchain.RUST_CONTAINER_PREFIX}:rw" in launched[0]
    assert f"--prefix={toolchain.RUST_CONTAINER_PREFIX}" in launched[0][-1]
    assert str(output) not in launched[0][-1]

# Task 7d3 lifecycle contracts below are CPU fake: no host, Docker or GPU adapter.
def _guard_sample(**changes):
    value = dict(now=10.0, observed_at=10.0, boot_id='boot-a', expected_boot_id='boot-a',
                 gpu_temperature_c=50, mem_available_bytes=9 * 2**30,
                 hardware_throttle_count=7, links={'data': True})
    value.update(changes)
    return value


def test_guard_generation_boundaries_cpu_fake():
    from runtime.experiments.deepseek_v41.nvfp4.guard import qualification_stop_reason as check
    sample = _guard_sample()
    assert check(sample, None) is None
    assert check(_guard_sample(gpu_temperature_c=85), sample) == 'gpu_temperature'
    assert check(_guard_sample(mem_available_bytes=8 * 2**30), sample) == 'mem_available'
    assert check(_guard_sample(now=30), sample) is None
    assert check(_guard_sample(now=30.00001), sample) == 'telemetry_stale'
    assert check(_guard_sample(hardware_throttle_count=8), sample) == 'hardware_thermal_throttle'
    assert check(_guard_sample(hardware_throttle_count=None), sample) is None
    assert check(_guard_sample(hardware_throttle_count=None), None) == 'telemetry_unknown'
    assert check(_guard_sample(now=29.999, hardware_throttle_count=None), sample) is None
    assert check(_guard_sample(now=30.001, hardware_throttle_count=None), sample) == 'telemetry_stale'
    assert check(_guard_sample(hardware_throttle_count=6), sample) == 'telemetry_counter_reset'
    assert check(_guard_sample(boot_id='reboot'), sample) == 'host_reboot'
    assert check(_guard_sample(links={'data': False}), sample) == 'required_link_lost'


def test_lease_generation_authenticated_terminal_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    state = tmp_path / 'protected'
    guard.protect_directory(state, create=True)
    intent = {'generation_id': 'a' * 64, 'controller_id': 'b' * 64, 'boot_id': 'boot-a'}
    guard.put(state / 'intent.json', intent)
    secret = b'c' * 32
    guard.initialize_lease(state, intent, now=0)
    packet = guard.lease_packet(intent, 1, secret)
    assert guard.accept_lease(state, packet, secret, now=29.999, boot_id='boot-a')['sequence'] == 1
    with pytest.raises(guard.GuardError):
        guard.accept_lease(state, packet, secret, now=30, boot_id='boot-a')
    packet = guard.lease_packet(intent, 2, secret)
    with pytest.raises(guard.GuardError):
        guard.accept_lease(state, packet, b'wrong', now=30, boot_id='boot-a')
    with pytest.raises(guard.GuardError):
        guard.accept_lease(state, packet, secret, now=59.999, boot_id='boot-a')
    assert guard.get(state / 'cancel.json')['cancelled'] is True
    with pytest.raises(guard.GuardError):
        guard.accept_lease(state, packet, secret, now=60, boot_id='boot-a')


def test_lease_accepts_skipped_sequence_rejects_replay_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    state = tmp_path / 'protected'
    guard.protect_directory(state, create=True)
    intent = {'generation_id': 'a' * 64, 'controller_id': 'b' * 64, 'boot_id': 'boot-a'}
    guard.put(state / 'intent.json', intent)
    secret = b'c' * 32
    guard.initialize_lease(state, intent, now=0)
    assert guard.accept_lease(state, guard.lease_packet(intent, 1, secret), secret,
                              now=1, boot_id='boot-a')['sequence'] == 1
    # Sequence 2 was lost (the controller timed out before the guard ran).
    assert guard.accept_lease(state, guard.lease_packet(intent, 3, secret), secret,
                              now=2, boot_id='boot-a')['sequence'] == 3
    for stale in (1, 3):
        with pytest.raises(guard.GuardError):
            guard.accept_lease(state, guard.lease_packet(intent, stale, secret), secret,
                               now=3, boot_id='boot-a')
    with pytest.raises(guard.GuardError):
        guard.accept_lease(state, guard.lease_packet(intent, 3 + guard.LEASE_SEQUENCE_WINDOW + 1,
                                                     secret), secret, now=3, boot_id='boot-a')
    forged = dict(guard.lease_packet(intent, 4, secret), sequence=5)
    with pytest.raises(guard.GuardError):
        guard.accept_lease(state, forged, secret, now=3, boot_id='boot-a')
    assert guard.accept_lease(state, guard.lease_packet(intent, 4, secret), secret,
                              now=4, boot_id='boot-a')['sequence'] == 4


def test_stop_generation_single_deadline_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    guard.protect_directory(tmp_path)
    first = guard.cancel(tmp_path, 'first', now=12, boot_id='boot-a')
    later = guard.cancel(tmp_path, 'second', now=99, boot_id='boot-a')
    assert first == later
    assert later['deadline'] == 142
    assert guard.remaining(later, now=140, boot_id='boot-a') == 2
    assert guard.remaining(later, now=140, boot_id='boot-b') == 0


def test_stop_reused_process_identity_cpu_fake(monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    original = {'pid': 123, 'boot_id': 'a', 'start_ticks': 1, 'exe_sha256': 'x'}
    monkeypatch.setattr(guard, 'process_identity', lambda pid: dict(original, start_ticks=2))
    monkeypatch.setattr(os, 'pidfd_open', lambda *a: pytest.fail('must not open reused PID'))
    assert guard.signal_owned(original, signal.SIGTERM) == 'identity_changed'


def test_prepare_generation_mount_rejects_escape_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    stage = tmp_path/'stage'; stage.mkdir()
    source = tmp_path/'input'; source.write_bytes(b'payload')
    row = {**_desc(source), 'source':str(source), 'target':'../escape'}
    with pytest.raises(deploy.DeployError):
        deploy.materialize_stage(stage, [row])
    assert not (tmp_path/'escape').exists()


def test_prepare_generation_mount_independent_copy_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    stage = tmp_path/'stage'; stage.mkdir()
    source = tmp_path/'input'; source.write_bytes(b'payload')
    row = {'source':str(source), 'target':'model/payload', **_desc(source)}
    deploy.materialize_stage(stage, [row])
    assert (stage/'model/payload').read_bytes() == b'payload'
    assert (stage/'model/payload').stat().st_ino != source.stat().st_ino
    with pytest.raises(deploy.DeployError):
        deploy.materialize_stage(stage, [row, row])


def test_generation_runtime_exact_controls_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    host = {'rank':0, 'stage':'/rank', 'native':'/build/serve', 'local_address':'198.51.100.11',
            'peer_address':'198.51.100.21','peer_key_file':'/secret/peer','tokenizer':'/tokenizer',
            'frontend':'/build/frontend','server_addr':'127.0.0.1:18972','network_env':{}}
    manifest = {'generation_id':'a'*64,'connection_id':'b'*64,'resident_states':4,
                'active_limit':3,'tp_port':19000,'scheduling':dict(deploy.prepare.SCHEDULING),'bounds':{'activation_seconds':90,
                'request_seconds':30,'ready_seconds':90}}
    native, env, frontend = deploy.runtime_commands(manifest, host, Path('/owned'))
    assert native == ['/build/serve','/rank/activation.json','--serve-session','--cluster',
                      '198.51.100.11','198.51.100.21','19000','/secret/peer','a'*64,'b'*64]
    assert env['MIRAGE_SESSION_SIDE_SLOTS'] == env['MIRAGE_SESSION_AUX_POSITIONS'] == '0'
    assert env['MIRAGE_SESSION_RESIDENT_STATES'] == '4'
    assert env['MIRAGE_SESSION_CHECKPOINTS'] == '8'
    assert env['MIRAGE_SESSION_AUX_CHECKPOINTS'] == '4'
    assert env['MIRAGE_SESSION_CHECKPOINT_INTERVAL'] == '8192'
    assert env['MIRAGE_V41_PREFILL_OVERLAP'] == '0'
    assert env['MIRAGE_V41_JOINT_ROWS'] == frontend['MIRAGE_CURSOR_JOINT_ROWS'] == '0'
    assert frontend['MIRAGE_CURSOR_PREFILL_SCHEDULING'] == 'fixed'
    assert frontend['MIRAGE_CURSOR_PREFILL_DUTY_PERCENT'] == '50'
    assert frontend['MIRAGE_CURSOR_MAX_ACTIVE'] == '3'
    assert frontend['MIRAGE_BACKEND'] == '/owned/attach'
    assert 'MIRAGE_API_KEY' not in frontend


def test_generation_runtime_session_policy_is_immutable_and_bounded_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    host = {'rank':0, 'stage':'/rank', 'native':'/build/serve', 'local_address':'198.51.100.11',
            'peer_address':'198.51.100.21','peer_key_file':'/secret/peer','tokenizer':'/tokenizer',
            'frontend':'/build/frontend','server_addr':'127.0.0.1:18972','network_env':{}}
    manifest = {'generation_id':'a'*64,'connection_id':'b'*64,'resident_states':4,
                'active_limit':3,'tp_port':19000,'scheduling':dict(deploy.prepare.SCHEDULING),
                'session_policy':{'side_slots':0,'side_positions':0,'checkpoints':4,
                                  'aux_checkpoints':2,'checkpoint_interval':4096},
                'bounds':{'activation_seconds':90,'request_seconds':30,'ready_seconds':90}}
    _, env, _ = deploy.runtime_commands(manifest, host, Path('/owned'))
    assert env['MIRAGE_SESSION_SIDE_SLOTS'] == '0'
    assert env['MIRAGE_SESSION_AUX_POSITIONS'] == '0'
    assert env['MIRAGE_SESSION_CHECKPOINTS'] == '4'
    assert env['MIRAGE_SESSION_AUX_CHECKPOINTS'] == '2'
    assert env['MIRAGE_SESSION_CHECKPOINT_INTERVAL'] == '4096'
    manifest['session_policy'] = {'side_slots':1,'side_positions':2}
    with pytest.raises(deploy.DeployError, match='resident serving'):
        deploy.runtime_commands(manifest, host, Path('/owned'))


class _CpuFakeGenerationAdapter:
    """Complete injection boundary: this class has no LinuxAdapter fallback."""
    def __init__(self, observations=()):
        self.observations = observations
        self.stops = []
        self.fail_rank = None
    def observe(self,host,manifest,release):
        return self.observations[host['rank']]
    def stop(self,host,generation_id,remaining):
        self.stops.append((host['rank'],generation_id,remaining))
        if host['rank'] == self.fail_rank:
            raise OSError('CPU fake unreachable host')
        return {'confirmed_stopped':True,'cid':str(host['rank'])*64}


def _generation_fixture(tmp_path, monkeypatch, n=4, active=4):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy, prepare
    hosts=[]; observations=[]; packages=[]
    for rank in (0,1):
        package={'rank':rank,'build_id':'a'*64}
        packages.append(package)
        acceptance={'documents':{'model/model.index.json':{'bytes':10,'sha256':str(rank+1)*64},
                                 'activation.json':{'bytes':11,'sha256':str(rank+3)*64}},
                    'package':package,'mem_total_bytes':100000+rank,
                    'plan':{'overlay_id':'overlay','source_revision':'revision','layout_sha256':'layout',
                            'model_identity':{'graph_variant':str(rank)},'plan':{'routed_domains':[
                                {'expert_id_start':0,'expert_count':4,'owned_expert_start':rank*2,'owned_expert_count':2}]}}}
        host={'rank':rank,'host_id':'host'+str(rank),'stage':'/stage'+str(rank),
              'native':'/build/serve','frontend':'/build/frontend','artifact_root':'/build',
              'state_root':'/state','python':'/usr/bin/python3','source_root':'/source',
              'tokenizer':'/tokenizer','peer_key_file':'/peer','api_token_file':'/token',
              'local_address':'10.0.0.'+str(rank+1),'peer_address':'10.0.0.'+str(2-rank),
              'network_env':{'NCCL_IB_DISABLE':'1'},'image_id':'sha256:'+'a'*64,'links':['data'],
              'transport':{'kind':'local'},'server_addr':'127.0.0.1:18972','boot_id':'boot-a',
              'acceptance':acceptance,'guard_program':'/state/guard.py',
              'seccomp_policy':{'path':'/state/seccomp.json','bytes':len(deploy._seccomp_bytes()),
                                'sha256':hashlib.sha256(deploy._seccomp_bytes()).hexdigest()}}
        hosts.append(host)
        observations.append({'acceptance':acceptance,'local_build':{'rank':rank,'host_id':host['host_id']},
                             'boot_id':'boot-a','telemetry':_guard_sample()})
    identity={'hosts':[o['local_build'] for o in observations],'packages':packages}
    release={'schema_version':1,'kind':'mirage.v41.nvfp4.pair-release','identity':identity,
             'build_id':build.canonical_digest(identity,'mirage.v41.nvfp4.ordered-pair-release.v1')}
    release_path=tmp_path/'release.json'; _json_file(release_path,release)
    target=_target_base(); target.update(package_sha256=['1'*64,'2'*64],activation_sha256=['3'*64,'4'*64])
    manifest={'schema_version':1,'kind':deploy.DOMAIN,'generation_id':'5'*64,'connection_id':'6'*64,
              'release':_desc(release_path),'hosts':hosts,'target':build.derive_target(target,release['build_id']),
              'resident_states':n,'active_limit':active,'positions':[1048576]*n,'physical_lanes':1,
              'scheduling':prepare.SCHEDULING,'tp_port':19000,
              'bounds':{'activation_seconds':90,'ready_seconds':120,'request_seconds':30,'qualification_seconds':180},
              'request':{'prompt':'Say OK.','max_tokens':4},'purpose':'candidate','qualification':None,'component_evidence':None}
    manifest['generation_sha256']=deploy.digest(manifest)
    fake=_CpuFakeGenerationAdapter(observations)
    monkeypatch.setattr(deploy,'ADAPTER',fake)
    # This fixture isolates generation joins; actual component evidence gets its own tests.
    monkeypatch.setattr(deploy,'validate_component_evidence',lambda *a:None)
    return manifest,fake


@pytest.mark.parametrize('purpose,value,accepted',[
    ('diagnostic','0',True), ('diagnostic','1',True),
    ('candidate','0',False), ('candidate','1',True),
    ('diagnostic','01',False), ('diagnostic','',False),
    ('diagnostic',None,False), ('diagnostic',0,False),
])
def test_generation_rdma_policy_is_explicit_and_diagnostic_only_cpu_fake(
        tmp_path,monkeypatch,purpose,value,accepted):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch)
    manifest['purpose']=purpose
    if purpose=='diagnostic': manifest['bounds']['qualification_seconds']=None
    for host in manifest['hosts']:
        host['network_env']['NCCL_IB_DISABLE']=value
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    if accepted:
        deploy._shape(manifest)
    else:
        with pytest.raises(deploy.DeployError): deploy._shape(manifest)


@pytest.mark.parametrize('purpose,changes,accepted',[
    ('diagnostic',{'prefill_mode':'adaptive'},True),
    ('diagnostic',{'prefill_overlap':True},True),
    ('diagnostic',{'prefill_overlap':False},True),
    ('diagnostic',{'prefill_overlap':1},False),
    ('diagnostic',{'prefill_overlap':0},False),
    ('diagnostic',{'prefill_overlap':'true'},False),
    ('diagnostic',{'prefill_overlap':None},False),
    ('candidate',{'prefill_overlap':True},False),
    ('diagnostic',{'duty_percent':1},True),
    ('diagnostic',{'duty_percent':100},True),
    ('candidate',{'prefill_mode':'adaptive'},False),
    ('candidate',{'duty_percent':49},False),
    ('diagnostic',{'prefill_mode':'unknown'},False),
    ('diagnostic',{'prefill_mode':None},False),
    ('diagnostic',{'duty_percent':0},False),
    ('diagnostic',{'duty_percent':101},False),
    ('diagnostic',{'duty_percent':True},False),
    ('diagnostic',{'duty_percent':'50'},False),
    ('diagnostic',{'duty_percent':50.0},False),
    ('diagnostic',{'quantum':1},True),
    ('diagnostic',{'speculation':True},False),
    ('diagnostic',{'extra':'policy'},False),
])
def test_generation_diagnostic_prefill_policy_and_runtime_controls_cpu_fake(
        tmp_path,monkeypatch,purpose,changes,accepted):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch)
    manifest['purpose']=purpose
    if purpose=='diagnostic': manifest['bounds']['qualification_seconds']=None
    manifest['scheduling']={**manifest['scheduling'],**changes}
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    if not accepted:
        with pytest.raises(deploy.DeployError,match='generation scheduling differs'): deploy._shape(manifest)
        return
    deploy._shape(manifest)
    _,native_env,frontend=deploy.runtime_commands(manifest,manifest['hosts'][0],Path('/owned'))
    policy=manifest['scheduling']
    assert native_env['MIRAGE_V41_PREFILL_OVERLAP']==('1' if policy['prefill_overlap'] else '0')
    assert native_env['MIRAGE_V41_LOOKAHEAD']==native_env['MIRAGE_V41_SPECULATE']=='0'
    assert frontend['MIRAGE_CURSOR_PREFILL_SCHEDULING']==policy['prefill_mode']
    assert frontend['MIRAGE_CURSOR_PREFILL_DUTY_PERCENT']==str(policy['duty_percent'])
    assert frontend['MIRAGE_CURSOR_QUANTUM']==str(policy['quantum'])
    assert 'MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM' not in frontend
    health={'status':'ok','model':'deepseek-v4.1-flash','provenance':manifest['target'],
        'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':policy['quantum'],
                    'prefill_duty_percent':policy['duty_percent'],'prefill_scheduling':policy['prefill_mode']}}
    deploy._check_health(health,manifest)
    health['resident']['prefill_scheduling']='wrong'
    with pytest.raises(deploy.DeployError,match='health allocation/scheduling differs'):
        deploy._check_health(health,manifest)


def test_host_prefill_policy_reaches_runtime_and_health_contract(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    from runtime.experiments.deepseek_v41.nvfp4.ops.mirage_prefill_policy import apply_prefill_policy
    manifest, _ = _generation_fixture(tmp_path, monkeypatch)
    manifest['purpose'] = 'diagnostic'
    manifest['bounds']['qualification_seconds'] = None
    manifest['scheduling'] = {**manifest['scheduling'], 'prefill_mode':'adaptive',
                              'contended_quantum':8192, 'duty_percent':100}
    path = tmp_path/'prefill-policy.json'
    path.write_text('{"prefill_mode":"fixed","quantum":8192,"duty_percent":50}')
    apply_prefill_policy(manifest, path)
    manifest['generation_sha256'] = deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    deploy._shape(manifest)
    _, _, frontend = deploy.runtime_commands(manifest, manifest['hosts'][0], Path('/owned'))
    assert frontend['MIRAGE_CURSOR_PREFILL_SCHEDULING'] == 'fixed'
    assert frontend['MIRAGE_CURSOR_QUANTUM'] == '8192'
    assert frontend['MIRAGE_CURSOR_PREFILL_DUTY_PERCENT'] == '50'
    assert 'MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM' not in frontend
    health = {'status':'ok', 'model':'deepseek-v4.1-flash', 'provenance':manifest['target'],
              'resident':{'slot_count':4, 'active_limit':4, 'capacity':1048576, 'quantum':8192,
                          'prefill_duty_percent':50, 'prefill_scheduling':'fixed'}}
    deploy._check_health(health, manifest)


@pytest.mark.parametrize('purpose,n,active,width,accepted',[
    ('diagnostic',4,4,0,True), ('diagnostic',4,4,2,True),
    ('diagnostic',4,4,4,True), ('diagnostic',8,8,8,True),
    ('diagnostic',2,2,2,True), ('diagnostic',4,1,0,True),
    ('diagnostic',4,1,2,False), ('diagnostic',4,3,4,False),
    ('diagnostic',4,4,1,False), ('diagnostic',4,4,-1,False),
    ('diagnostic',8,8,9,False), ('diagnostic',4,4,False,False),
    ('diagnostic',4,4,True,False), ('diagnostic',4,4,2.0,False),
    ('diagnostic',4,4,'2',False), ('diagnostic',4,4,None,False),
    ('candidate',4,4,2,False), ('candidate',4,4,0,True),
])
def test_generation_diagnostic_joint_width_env_and_health_cpu_fake(
        tmp_path,monkeypatch,purpose,n,active,width,accepted):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch,n=n,active=active)
    manifest['purpose']=purpose
    if purpose=='diagnostic': manifest['bounds']['qualification_seconds']=None
    manifest['scheduling']={**manifest['scheduling'],'joint_decode':width}
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    if not accepted:
        with pytest.raises(deploy.DeployError,match='generation scheduling differs'): deploy._shape(manifest)
        return
    deploy._shape(manifest)
    _,native_env,frontend=deploy.runtime_commands(manifest,manifest['hosts'][0],Path('/owned'))
    assert native_env['MIRAGE_V41_JOINT_ROWS']==frontend['MIRAGE_CURSOR_JOINT_ROWS']==str(width)
    health={'status':'ok','model':'deepseek-v4.1-flash','provenance':manifest['target'],
        'resident':{'slot_count':n,'active_limit':active,'capacity':1048576,'quantum':4096,
                    'prefill_duty_percent':50,'prefill_scheduling':'fixed'}}
    if width:
        health['resident']['joint']={'effective_limit':width}
        deploy._check_health(health,manifest)
        for reported in (0,width-1,float(width),None):
            health['resident']['joint']={'effective_limit':reported}
            with pytest.raises(deploy.DeployError,match='health joint negotiation differs'):
                deploy._check_health(health,manifest)
        health['resident'].pop('joint')
        with pytest.raises(deploy.DeployError,match='health joint negotiation differs'):
            deploy._check_health(health,manifest)
    else:
        # Existing scalar health has no joint metadata and remains compatible.
        deploy._check_health(health,manifest)


@pytest.mark.parametrize('accepted_zero',[False,0.0])
def test_generation_candidate_accepted_joint_zero_keeps_canonical_env_cpu_fake(
        tmp_path,monkeypatch,accepted_zero):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch)
    manifest['scheduling']={**manifest['scheduling'],'joint_decode':accepted_zero}
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    # Existing candidate dict equality admits these zero-equivalent values.
    deploy._shape(manifest)
    _,native_env,frontend=deploy.runtime_commands(manifest,manifest['hosts'][0],Path('/owned'))
    assert native_env['MIRAGE_V41_JOINT_ROWS']==frontend['MIRAGE_CURSOR_JOINT_ROWS']=='0'


def test_generation_candidate_accepted_float_duty_keeps_canonical_env_cpu_fake(
        tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch)
    manifest['scheduling']={**manifest['scheduling'],'duty_percent':50.0}
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    # Candidate dictionary equality historically admits 50.0 as duty 50.
    deploy._shape(manifest)
    _,_,frontend=deploy.runtime_commands(manifest,manifest['hosts'][0],Path('/owned'))
    assert frontend['MIRAGE_CURSOR_PREFILL_DUTY_PERCENT']=='50'


@pytest.mark.parametrize('purpose,quantum,accepted',[
    ('diagnostic',1,True), ('diagnostic',4096,True),
    ('diagnostic',8192,True), ('diagnostic',32768,True),
    ('diagnostic',True,False), ('diagnostic',False,False),
    ('diagnostic',4096.0,False), ('diagnostic','4096',False),
    ('diagnostic',None,False), ('diagnostic',0,False),
    ('diagnostic',-1,False), ('diagnostic',32769,False),
    ('candidate',8192,False), ('candidate',32768,False),
    ('candidate',4096,True), ('candidate',4096.0,True),
])
def test_generation_diagnostic_prefill_quantum_runtime_and_health_cpu_fake(
        tmp_path,monkeypatch,purpose,quantum,accepted):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch)
    manifest['purpose']=purpose
    if purpose=='diagnostic': manifest['bounds']['qualification_seconds']=None
    manifest['scheduling']={**manifest['scheduling'],'quantum':quantum}
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    if not accepted:
        with pytest.raises(deploy.DeployError,match='generation scheduling differs'): deploy._shape(manifest)
        return
    deploy._shape(manifest)
    _,_,frontend=deploy.runtime_commands(manifest,manifest['hosts'][0],Path('/owned'))
    effective=quantum if purpose=='diagnostic' else 4096
    assert frontend['MIRAGE_CURSOR_QUANTUM']==str(effective)
    health={'status':'ok','model':'deepseek-v4.1-flash','provenance':manifest['target'],
        'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':effective,
                    'prefill_duty_percent':50,'prefill_scheduling':'fixed'}}
    deploy._check_health(health,manifest)
    if purpose=='diagnostic':
        for wrong in (effective+1,float(effective),str(effective),None,True):
            health['resident']['quantum']=wrong
            with pytest.raises(deploy.DeployError,match='health allocation/scheduling differs'):
                deploy._check_health(health,manifest)
    else:
        # Candidate health keeps its existing numeric-equality compatibility.
        health['resident']['quantum']=4096.0
        deploy._check_health(health,manifest)


@pytest.mark.parametrize('purpose,mode,quantum,contended,accepted',[
    ('diagnostic','adaptive',32768,8192,True),
    ('diagnostic','adaptive',32768,32768,True),
    ('diagnostic','adaptive',1,1,True),
    ('diagnostic','adaptive',32768,0,False),
    ('diagnostic','adaptive',32768,-1,False),
    ('diagnostic','adaptive',32768,32769,False),
    ('diagnostic','adaptive',4096,8192,False),
    ('diagnostic','adaptive',32768,True,False),
    ('diagnostic','adaptive',32768,False,False),
    ('diagnostic','adaptive',32768,8192.0,False),
    ('diagnostic','adaptive',32768,'8192',False),
    ('diagnostic','adaptive',32768,None,False),
    ('diagnostic','fixed',32768,8192,False),
    ('candidate','fixed',4096,1,False),
    ('candidate','adaptive',32768,8192,False),
])
def test_generation_contended_quantum_policy_runtime_and_health_cpu_fake(
        tmp_path,monkeypatch,purpose,mode,quantum,contended,accepted):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch)
    manifest['purpose']=purpose
    if purpose=='diagnostic': manifest['bounds']['qualification_seconds']=None
    manifest['scheduling']={**manifest['scheduling'],'prefill_mode':mode,
                            'quantum':quantum,'contended_quantum':contended}
    manifest['generation_sha256']=deploy.digest({k:v for k,v in manifest.items() if k!='generation_sha256'})
    if not accepted:
        with pytest.raises(deploy.DeployError): deploy._shape(manifest)
        return
    deploy._shape(manifest)
    _,native,frontend=deploy.runtime_commands(manifest,manifest['hosts'][0],Path('/owned'))
    assert frontend['MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM']==str(contended)
    assert 'MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM' not in native
    health={'status':'ok','model':'deepseek-v4.1-flash','provenance':manifest['target'],
        'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':quantum,
                    'prefill_duty_percent':50,'prefill_scheduling':'adaptive',
                    'adaptive_prefill':{'fixed_contended_tokens':contended,
                        'min_tokens':contended,'contended_max_tokens':contended,
                        'bulk_max_tokens':quantum,'target_ms':1500}}}
    deploy._check_health(health,manifest)
    for wrong in (contended+1,float(contended),str(contended),None,True):
        health['resident']['adaptive_prefill']['fixed_contended_tokens']=wrong
        with pytest.raises(deploy.DeployError,match='health contended quantum differs'):
            deploy._check_health(health,manifest)
    for missing in ({},None):
        health['resident']['adaptive_prefill']=missing
        with pytest.raises(deploy.DeployError,match='health contended quantum differs'):
            deploy._check_health(health,manifest)


def test_generation_validate_separate_memory_and_actual_artifacts_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,fake=_generation_fixture(tmp_path,monkeypatch)
    assert deploy.validate_generation(manifest)['valid']
    assert manifest['hosts'][0]['acceptance']['mem_total_bytes'] != manifest['hosts'][1]['acceptance']['mem_total_bytes']
    fake.observations[1]['local_build']={'rank':1,'host_id':'swapped'}
    with pytest.raises(deploy.DeployError,match='actual host'):
        deploy.validate_generation(manifest)

def test_diagnostic_lifetime_is_unqualified_and_keeps_other_guards_cpu_fake(tmp_path,monkeypatch):
    import copy
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    manifest,fake = _generation_fixture(tmp_path,monkeypatch)
    def signed(value):
        value.pop('generation_sha256',None)
        value['generation_sha256'] = deploy.digest(value)
        return value
    manifest['bounds']['qualification_seconds'] = 900
    manifest = signed(manifest)
    assert deploy.validate_generation(manifest)['valid']
    assert deploy._qualification_deadline(manifest) > guard.boottime()
    candidate = copy.deepcopy(manifest)
    candidate['bounds']['qualification_seconds'] = None
    with pytest.raises(deploy.DeployError,match='qualification bound'):
        deploy.validate_generation(signed(candidate))
    candidate = copy.deepcopy(manifest)
    candidate['bounds']['request_seconds'] = 121
    with pytest.raises(deploy.DeployError,match='request/qualification'):
        deploy.validate_generation(signed(candidate))
    manifest['purpose'] = 'diagnostic'
    manifest['bounds'].update(qualification_seconds=None,request_seconds=3600)
    manifest = signed(manifest)
    monkeypatch.setattr(deploy,'validate_component_evidence',lambda *args:pytest.fail('diagnostic evidence admission forbidden'))
    assert deploy.validate_generation(manifest)['valid']
    assert deploy._qualification_deadline(manifest) is None
    for key,value in (('request_seconds',3601),('activation_seconds',None),('ready_seconds',0)):
        invalid = copy.deepcopy(manifest)
        invalid['bounds'][key] = value
        with pytest.raises(deploy.DeployError):
            deploy.validate_generation(signed(invalid))
    for key in ('component_evidence','qualification'):
        invalid = copy.deepcopy(manifest)
        invalid[key] = {'unsupported':'qualification claim'}
        with pytest.raises(deploy.DeployError,match='diagnostic mode must remain unqualified'):
            deploy.validate_generation(signed(invalid))
    fake.observations[1]['boot_id'] = 'reboot'
    with pytest.raises(deploy.DeployError,match='host reboot'):
        deploy.validate_generation(manifest)
    fake.observations[1]['boot_id'] = 'boot-a'
    for changes,reason in (({'gpu_temperature_c':85},'gpu_temperature'),
                           ({'mem_available_bytes':8*2**30},'mem_available'),
                           ({'now':121,'observed_at':100},'telemetry_stale')):
        sample = _guard_sample(**changes)
        assert guard.qualification_stop_reason(sample,None) == reason
        fake.observations[1]['telemetry'] = sample
        with pytest.raises(deploy.DeployError,match='usable admission telemetry'):
            deploy.validate_generation(manifest)
    assert guard.LEASE_SECONDS == 30


@pytest.mark.parametrize('n',range(1,9))
def test_generation_public_allocation_range_cpu_fake(tmp_path,monkeypatch,n):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,_=_generation_fixture(tmp_path,monkeypatch,n,n)
    assert deploy.validate_generation(manifest)['valid']


@pytest.mark.parametrize('mutation', ['schema1','activation_canonical','port_collision','wrong_boot','immutable','promotion'])
def test_generation_rejects_false_joins_cpu_fake(tmp_path,monkeypatch,mutation):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,fake=_generation_fixture(tmp_path,monkeypatch)
    if mutation == 'schema1': manifest['target']['schema_version']=1
    if mutation == 'activation_canonical': manifest['target']['activation_sha256'][0]='9'*64
    if mutation == 'port_collision': manifest['hosts'][0]['server_addr']='127.0.0.1:19001'
    if mutation == 'wrong_boot': fake.observations[1]['boot_id']='reboot'
    if mutation == 'promotion': manifest['purpose']='promoted'
    if mutation == 'immutable': manifest['active_limit']=2
    else:
        manifest.pop('generation_sha256'); manifest['generation_sha256']=deploy.digest(manifest)
    with pytest.raises(deploy.DeployError): deploy.validate_generation(manifest)


def test_stop_generation_dispatches_other_host_and_preserves_deadline_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    state=tmp_path/'state'; guard.protect_directory(state,create=True)
    guard.put(state/'ownership.json',{'generation_id':'a'*64,'hosts':[{'rank':0},{'rank':1}]})
    fake=_CpuFakeGenerationAdapter(); fake.fail_rank=0
    monkeypatch.setattr(deploy,'ADAPTER',fake)
    monkeypatch.setattr(guard,'boottime',lambda:100.0)
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    result=deploy.stop_generation(state,'CPU fake frontend capture failed')
    assert result['state']=='stop_unconfirmed'
    assert sorted(row[0] for row in fake.stops)==[0,1]
    assert all(row[2]<=130 for row in fake.stops)
    fake.fail_rank=None
    monkeypatch.setattr(guard,'boottime',lambda:120.0)
    result=deploy.stop_generation(state,'repeat')
    assert result['confirmed_stopped'] and result['deadline']==230
    assert all(row[2]<=110 for row in fake.stops[2:])


def test_generation_status_never_renews_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    guard.protect_directory(tmp_path)
    guard.put(tmp_path/'status.json',{'state':'verifying','ready':False})
    monkeypatch.setattr(deploy,'ADAPTER',object())
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    assert deploy.generation_status(tmp_path)['state']=='verifying'
    assert before=={p.name:p.read_bytes() for p in tmp_path.iterdir()}


def test_generation_late_init_terminal_tombstone_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    guard.protect_directory(tmp_path)
    state=tmp_path/('a'*64)
    monkeypatch.setattr(guard,'run',lambda *a,**k:pytest.fail('CPU fake must not run real process'))
    receipt=guard.tombstone_cleanup(state,'cancel before delayed init')
    assert receipt['confirmed_stopped']
    with pytest.raises(guard.GuardError,match='cannot be reused'):
        guard.initialize(state,{})


def test_guard_grace_retains_last_valid_timestamp_cpu_fake():
    from runtime.experiments.deepseek_v41.nvfp4.guard import qualification_stop_reason as check
    old=_guard_sample()
    missing=_guard_sample(now=14,observed_at=14,gpu_temperature_c=None)
    assert check(missing,old) is None
    assert check(_guard_sample(now=29.99,observed_at=29.99,gpu_temperature_c=None),old) is None
    assert check(_guard_sample(now=30.01,observed_at=30.01,gpu_temperature_c=None),old)=='telemetry_stale'
    assert check(_guard_sample(now=14,observed_at=14,gpu_temperature_c=None,mem_available_bytes=8*2**30),old)=='mem_available'


def test_prepare_public_literals_unchanged_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import literals
    from runtime.experiments.deepseek_v41.full_target_build.build_package import ROPE_PREFIXES
    output=tmp_path/'literals'
    receipt=literals.prepare_fixtures(output)
    assert receipt['full_rope_sha256']==literals.FULL_SHA
    for name,size,sha in ROPE_PREFIXES:
        assert (output/name).stat().st_size==size
        assert hashlib.sha256((output/name).read_bytes()).hexdigest()==sha
    wheels=json.loads(literals.WHEELS.read_text())['wheels']
    assert len(wheels)==29 and sum(r['bytes'] for r in wheels)==2862299923


def _owned_container_fixture(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    guard.protect_directory(tmp_path)
    intent={'generation_id':'a'*64,'rank':1,'boot_id':'boot-a','image':'sha256:'+'b'*64,
            'name':'owned','labels':{'mirage.rank':'1'},'entrypoint':'/python',
            'container_args':['entry'],'network':'host','mounts':[]}
    intent['image_labels']={'image_id':intent['image'],'labels':{}}
    row={'id':'c'*64,'image':intent['image'],'name':'/owned','labels':intent['labels'],
         'path':'/python','args':['entry'],'network':'host','restart':'no','mounts':[],
         'running':True,'pid':123}
    guard.put(tmp_path/'intent.json',intent)
    guard.put(tmp_path/'container.json',{'cid':row['id']})
    guard.put(tmp_path/'create-intent.json',{'pending':True})
    guard.put(tmp_path/'create-terminal.json',{'cid':row['id']})
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    return intent,row


@pytest.mark.parametrize('change',[{'id':'d'*64},{'labels':{'mirage.rank':'0'}},{'image':'sha256:'+'e'*64}])
def test_stop_reused_container_or_wrong_rank_never_removed_cpu_fake(tmp_path,monkeypatch,change):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:dict(row,**change))
    monkeypatch.setattr(guard,'run',lambda *a,**k:pytest.fail('unrelated container must not be removed'))
    result=guard.cleanup(tmp_path,'CPU fake wrong identity')
    assert not result['confirmed_stopped'] and result['errors']


def test_stop_frontend_signal_failure_does_not_suppress_container_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    guard.put(tmp_path/'frontend.json',{'pid':321})
    monkeypatch.setattr(guard,'signal_owned',lambda *a:(_ for _ in ()).throw(PermissionError()))
    reads=iter((row,None))
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:next(reads))
    removed=[]
    monkeypatch.setattr(guard,'run',lambda argv,**k:(removed.append(argv) or subprocess.CompletedProcess(argv,0)))
    monkeypatch.setattr(guard,'process_identity',lambda pid:{'pid':pid})
    result=guard.cleanup(tmp_path,'CPU fake frontend failure')
    assert removed==[['docker','rm','--force','c'*64]]
    assert not result['confirmed_stopped']


def test_stop_uncertain_create_remains_unconfirmed_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _owned_container_fixture(tmp_path,monkeypatch)
    (tmp_path/'create-terminal.json').unlink()
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:None)
    result=guard.cleanup(tmp_path,'CPU fake lost daemon response')
    assert not result['confirmed_stopped'] and result['pending_launch']


def test_stop_confirmed_is_not_downgraded_by_overlapping_cleanup_cpu_fake(tmp_path,monkeypatch):
    # ExecStopPost and a controller stop overlap: the loser sees the container
    # mid-removal. A stop already confirmed on this boot must survive it.
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    reads=iter((row,None))
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:next(reads))
    monkeypatch.setattr(guard,'run',lambda argv,**k:subprocess.CompletedProcess(argv,0))
    first=guard.cleanup(tmp_path,'runner ExecStopPost')
    assert first['confirmed_stopped']
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:dict(row,running=False))
    monkeypatch.setattr(guard,'run',lambda *a,**k:pytest.fail('confirmed stop must not be redone'))
    second=guard.cleanup(tmp_path,'controller stop')
    assert second==first and guard.get(tmp_path/'stop.json')['confirmed_stopped']


def test_stop_confirmed_on_previous_boot_is_reevaluated_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    guard.put(tmp_path/'stop.json',{'confirmed_stopped':True,'boot_id':'boot-old'})
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:row)
    monkeypatch.setattr(guard,'run',lambda argv,**k:subprocess.CompletedProcess(argv,1))
    result=guard.cleanup(tmp_path,'after reboot')
    assert not result['confirmed_stopped'] and result['boot_id']=='boot-a'


def test_stop_after_reboot_removes_exited_container_and_confirms_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(guard,'boot',lambda:'boot-b')
    reads=iter((dict(row,running=False),None))
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:next(reads))
    removed=[]
    monkeypatch.setattr(guard,'run',lambda argv,**k:(removed.append(argv) or subprocess.CompletedProcess(argv,0)))
    result=guard.cleanup(tmp_path,'after reboot')
    assert removed==[['docker','rm','--force','c'*64]]
    assert result['confirmed_stopped'] and result['previous_boot']=='boot-a'


@pytest.mark.parametrize('change',[{'running':True},{'id':'d'*64},{'restart':'always'}])
def test_stop_after_reboot_never_touches_running_or_foreign_container_cpu_fake(tmp_path,monkeypatch,change):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(guard,'boot',lambda:'boot-b')
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:dict(row,running=False,**change))
    monkeypatch.setattr(guard,'run',lambda *a,**k:pytest.fail('must not remove'))
    result=guard.cleanup(tmp_path,'after reboot')
    assert not result['confirmed_stopped'] and result['errors']


def test_generation_entry_after_cancel_cannot_exec_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _owned_container_fixture(tmp_path,monkeypatch)
    guard.cancel(tmp_path,'late daemon cancellation')
    monkeypatch.setattr(os,'execve',lambda *a:pytest.fail('late native exec forbidden'))
    with pytest.raises(guard.GuardError,match='terminal cancellation'):
        guard.entry(tmp_path)


def test_generation_http_success_without_tokens_fails_cpu_fake():
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    response={'type':'message','role':'assistant','model':'deepseek-v4.1-flash',
              'stop_reason':'end_turn','usage':{'output_tokens':0}}
    with pytest.raises(deploy.DeployError,match='nonzero'):
        deploy._check_real_response(response,{'request':{'max_tokens':4},'target':_target_base()})


def test_generation_controller_orders_ranks_and_requires_real_proof_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    manifest,fake=_generation_fixture(tmp_path,monkeypatch)
    state=tmp_path/'state'; guard.protect_directory(state,create=True)
    guard.put(state/'manifest.json',manifest)
    guard.put(state/'controller-intent.json',{'controller_id':'b'*64,'boot_id':'boot-a','qualification_deadline':140.0})
    guard.put(state/'ownership.json',{'generation_id':manifest['generation_id'],'hosts':manifest['hosts']})
    (state/'lease.key').write_bytes(b'a'*32)
    clock=[100.0]
    monkeypatch.setattr(guard,'boottime',lambda:clock[0])
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    def tick(seconds): clock[0]+=seconds
    monkeypatch.setattr(deploy.time,'sleep',tick)
    events=[]
    fake.initialize=lambda host,*args:events.append(('owner',host['rank']))
    fake.launch=lambda host,*args:events.append(('launch',host['rank']))
    fake.renew=lambda host,*args:events.append(('renew',host['rank']))
    fake.status=lambda host,*args:{'owned_running':True,'artifacts_verified':True,
                                 'telemetry':_guard_sample(now=clock[0],observed_at=clock[0])}
    fake.health=lambda *args:{'status':'ok','provenance':manifest['target'],'model':'deepseek-v4.1-flash',
                 'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':4096,
                             'prefill_duty_percent':50,'prefill_scheduling':'fixed'}}
    fake.request=lambda *args:{'type':'message','role':'assistant','model':'deepseek-v4.1-flash',
                              'stop_reason':'end_turn','usage':{'output_tokens':2}}
    deploy.controller(state)
    assert events[:4]==[('owner',0),('owner',1),('launch',1),('launch',0)]
    assert guard.get(state/'request.json')['response']['usage']['output_tokens']==2
    assert guard.get(state/'stop.json')['confirmed_stopped']
    assert sorted(row[0] for row in fake.stops)==[0,1]


def _renew_controller_cpu_fake(tmp_path,monkeypatch,fail):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    manifest,fake=_generation_fixture(tmp_path,monkeypatch)
    state=tmp_path/'state'; guard.protect_directory(state,create=True)
    guard.put(state/'manifest.json',manifest)
    guard.put(state/'controller-intent.json',{'controller_id':'b'*64,'boot_id':'boot-a','qualification_deadline':140.0})
    guard.put(state/'ownership.json',{'generation_id':manifest['generation_id'],'hosts':manifest['hosts']})
    (state/'lease.key').write_bytes(b'a'*32)
    clock=[100.0]
    monkeypatch.setattr(guard,'boottime',lambda:clock[0])
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    def tick(seconds): clock[0]+=seconds
    monkeypatch.setattr(deploy.time,'sleep',tick)
    renewals=[]
    fake.initialize=lambda *args:None
    fake.launch=lambda *args:None
    def renew(host,manifest,controller_id,sequence,secret):
        renewals.append((host['rank'],sequence))
        if fail(host['rank'],sequence):
            clock[0]+=8  # the call's timeout elapses
            raise subprocess.TimeoutExpired('renew',8)
    fake.renew=renew
    fake.status=lambda host,*args:{'owned_running':True,'artifacts_verified':True,
                                 'telemetry':_guard_sample(now=clock[0],observed_at=clock[0])}
    fake.health=lambda *args:{'status':'ok','provenance':manifest['target'],'model':'deepseek-v4.1-flash',
                 'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':4096,
                             'prefill_duty_percent':50,'prefill_scheduling':'fixed'}}
    fake.request=lambda *args:{'type':'message','role':'assistant','model':'deepseek-v4.1-flash',
                              'stop_reason':'end_turn','usage':{'output_tokens':2}}
    deploy.controller(state)
    return state,renewals


def test_controller_survives_one_timed_out_renewal_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    state,renewals=_renew_controller_cpu_fake(tmp_path,monkeypatch,lambda rank,sequence:rank==0 and sequence==1)
    assert guard.get(state/'request.json')['response']['usage']['output_tokens']==2
    assert not (state/'controller-failure.json').exists()
    assert (0,2) in renewals  # the next renewal skips the lost sequence


def test_controller_stops_after_renewals_fail_for_half_the_lease_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    state,renewals=_renew_controller_cpu_fake(tmp_path,monkeypatch,lambda rank,sequence:rank==0)
    assert guard.get(state/'controller-failure.json')=={'error':'TimeoutExpired'}
    assert [row for row in renewals if row[0]==0]==[(0,1),(0,2)]
    assert guard.get(state/'stop.json')['confirmed_stopped']


def test_prepare_destination_writes_derived_files_before_completion_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard,prepare
    from mirage import model_binding,model_activation,rule_h
    from mirage.adapters import deepseek_v41_nvfp4_pack
    source=tmp_path/'source'; source.mkdir()
    for name in deploy.DOCUMENTS:
        _json_file(source/name,{'old':name})
    _json_file(source/'activation.json',{'model_package_dir':'model','binding_receipt':'binding.json'})
    _file(source/'model/payload',b'CPU fake verified portable bytes')
    _json_file(source/'publication.json',{'old_sealed_completion':True})
    receipt_path=tmp_path/'source-verification.json'; _json_file(receipt_path,{})
    package={'package_sha256':'a'*64}
    monkeypatch.setattr(deploy,'_package_observation',lambda *a:(package,{'synthetic':'CPU fake'}))
    monkeypatch.setattr(deploy,'_fast_package',lambda *a:(package,{'synthetic':'CPU fake'}))
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:123456)
    monkeypatch.setattr(deepseek_v41_nvfp4_pack,'load_nvfp4_kernel_layout',lambda path:object())
    def bind(model,path,**kw):
        guard.put(path,{'new_inode':(model/'payload').stat().st_ino})
    monkeypatch.setattr(model_binding,'bind_model_package',bind)
    def derive(stage,**kw):
        activation={'model_package_dir':'model','binding_receipt':'binding.json','slots':23}
        budget={'MemTotal':kw['mem_total_bytes']}
        return {'rank':kw['rank'],'resident_states':kw['resident_states'],'active_limit':4,
                'mem_total_bytes':kw['mem_total_bytes'],'activation':activation,'memory_budget':budget,
                'activation_sha256':prepare._digest(activation),'memory_budget_sha256':prepare._digest(budget),
                'profile_sha256':'old'}
    monkeypatch.setattr(prepare,'prepare_nvfp4_profile',derive)
    checks=[]
    def validate(stage,profile,**kw):
        assert guard.get(stage/'activation.json')==profile['activation']
        assert guard.get(stage/'memory-budget.json')==profile['memory_budget']
        checks.append((stage,(stage/'destination-completion.json').exists()))
    monkeypatch.setattr(prepare,'validate_nvfp4_profile',validate)
    monkeypatch.setattr(model_activation,'parse_model_activation_manifest',lambda *a,**k:None)
    monkeypatch.setattr(model_activation,'validate_model_activation',lambda *a:None)
    destination=tmp_path/'destination'
    config={'source_stage':str(source),'stage':str(destination),'rank':1,'resident_states':4,
            'active_limit':2,'mem_total_bytes':123456,'common':{},'source_verification':_desc(receipt_path),
            'package':{},'expected_package':package}
    result=deploy.finalize_rank(config)
    assert checks[0][1] is False and checks[-1]==(destination,True)
    assert not (destination/'publication.json').exists()
    assert guard.get(destination/'destination-completion.json')==result
    assert guard.get(destination/'nvfp4-profile.json')['active_limit']==2
    assert guard.get(source/'binding.json')=={'old':'binding.json'}
    assert (source/'model/payload').stat().st_ino!=(destination/'model/payload').stat().st_ino
    assert result['documents']['activation.json']['sha256'] != result['activation_canonical_sha256']


def _component_fixture_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,literals
    hosts=[]; evidence={'schema_version':1,'kind':'mirage.v41.nvfp4.component-admission','hosts':[]}
    fixture_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (literals.FIXTURES/'deepseek_v41_engram_hash').iterdir() if p.name!='README.md'}
    for rank in (0,1):
        root=tmp_path/str(rank)
        artifacts=[]
        for binary,_ in set(deploy.COMPONENT_GATES.values()):
            _file(root/binary,b'CPU fake '+binary.encode())
            artifacts.append({'name':binary,'path':binary,**{k:v for k,v in _desc(root/binary).items() if k!='path'}})
        host={'host_id':'host'+str(rank),'rank':rank,'local_build_id':str(rank+1)*64,
              'artifact_bundle':{'bundle_id':'b'*64},'aot':{'artifact_set_id':'c'*64,
               'cubins':[{'path':'cubins/engram_hash.cubin','sha256':'d'*64}]},'artifacts':artifacts}
        hosts.append(host)
        record={'host_id':host['host_id'],'rank':rank,'local_build_id':host['local_build_id'],
                'artifact_bundle_id':'b'*64,'aot_artifact_set_id':'c'*64,'gates':{}}
        evidence['hosts'].append(record)
        for name,(binary,exit_code) in deploy.COMPONENT_GATES.items():
            directory=root/name; directory.mkdir()
            artifact=next(a for a in artifacts if a['name']==binary)
            argv=[str(root/binary)]
            if name=='fp8': argv+=['--repeats=1','--plugin-cases=3']
            if name=='engram-negative': argv+=['--negative']
            launch={k:v for k,v in record.items() if k!='gates'}
            launch.update(executable_sha256=artifact['sha256'],argv=argv,cid='e'*64,boot_id='boot-a',started_at=10)
            documents={'launch':launch,'completion':{'container_exit_code':exit_code,'oom_killed':False,
                        'container_stopped':True,'executed':True,'ended_at':11},
                       'guard':{'exit_code':exit_code,'child_stopped':True,'stop_reason':None,'timeout':False},
                       'stop':{'confirmed_stopped':True,'cid':'e'*64}}
            row={'executable':_desc(root/binary),'summary':None}
            for key,value in documents.items():
                path=directory/(key+'.json'); _json_file(path,value); row[key]=_desc(path)
            telemetry=directory/'telemetry.jsonl'
            _file(telemetry,(''.join(json.dumps(_guard_sample(now=t,observed_at=t))+'\n' for t in (10,11))).encode())
            row['telemetry']=_desc(telemetry)
            stdout=b''
            if name=='fp8':
                stdout=(''.join('cases=12 failed=0 values='+str(n)+' mismatched=0 guard_violations=0\n' for n in [1]*7+[700409])+
                        'cases=96 values=700416 mismatched=0\ncases=3 values=15360 mismatched=0\n').encode()
            elif name.startswith('engram'):
                summary={'schema':'mirage.v41.engram-hash-driver-test.v1','cases':2,'module_load_count':1,
                      'function_load_count':2,'executed_kernel_count':4,'update_cache_launches':2,'hash_ngrams_launches':2,
                      'hash_values_checked':528,'cache_values_checked':64,'guard_checks':8,'guard_violations':0,
                      'cache_mismatches':0,'hash_mismatches':1 if name=='engram-negative' else 0,
                      'negative_reference':name=='engram-negative','skipped':False,'fixture_sha256':fixture_hashes,
                      'cubin_sha256':'d'*64}
                _json_file(directory/'summary.json',summary); row['summary']=_desc(directory/'summary.json')
            else: stdout=(binary+': PASS\n').encode()
            for key,data in [('stdout',stdout),('stderr',b'')]:
                _file(directory/(key+'.log'),data); row[key]=_desc(directory/(key+'.log'))
            record['gates'][name]=row
    path=tmp_path/'components.json'; _json_file(path,evidence)
    return path,{'identity':{'hosts':hosts}}


@pytest.mark.parametrize('fault',[None,'exit','oom','skipped','stop','artifact','gate_missing','only_passed','raw_swap'])
def test_generation_component_admission_requires_raw_actual_contract_cpu_fake(tmp_path,fault):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    path,release=_component_fixture_cpu_fake(tmp_path)
    value=json.loads(path.read_text()); gate=value['hosts'][1]['gates']['engram']
    if fault in ('exit','oom','skipped','stop'):
        key='stop' if fault=='stop' else ('summary' if fault=='skipped' else 'completion')
        target=Path(gate[key]['path']); raw=json.loads(target.read_text())
        raw.update({'exit':{'container_exit_code':7},'oom':{'oom_killed':True},
                    'skipped':{'skipped':True},'stop':{'confirmed_stopped':False}}[fault])
        _json_file(target,raw); gate[key]=_desc(target)
    if fault=='artifact': release['identity']['hosts'][1]['local_build_id']='f'*64
    if fault=='gate_missing': value['hosts'][1]['gates'].pop('engram-negative')
    if fault=='only_passed': value={'passed':True}
    if fault=='raw_swap': Path(gate['stdout']['path']).write_text('forged')
    _json_file(path,value)
    if fault:
        with pytest.raises(deploy.DeployError): deploy.validate_component_evidence(_desc(path),release)
    else:
        assert deploy.validate_component_evidence(_desc(path),release)['hosts'][1]['rank']==1


@pytest.mark.parametrize('change',[None,'payload','binding','metadata'])
def test_generation_repeat_admission_checks_binding_without_payload_reads_cpu_fake(tmp_path,monkeypatch,change):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    from mirage.model_binding import bind_model_package,validate_model_binding,ModelLocalBindingReceipt
    from test_model_package import _build_package
    stage=tmp_path/'stage'; model=stage/'model'; model.mkdir(parents=True)
    _build_package(model)
    sha=hashlib.sha256((model/'model.index.json').read_bytes()).hexdigest()
    bind_model_package(model,stage/'binding.json',expected_model_index_sha256=sha)
    acceptance={'package':{},'documents':{name:{k:v for k,v in _desc(stage/name).items() if k!='path'}
                 for name in ('binding.json','model/model.index.json')}}
    def recheck(stage,config,expected):
        receipt=ModelLocalBindingReceipt.from_dict(guard.get(stage/'binding.json'))
        validate_model_binding(model,receipt,expected_model_index_sha256=sha)
        return acceptance
    # CPU fake profile boundary; actual production binding validator and local file identities.
    monkeypatch.setattr(deploy,'_rank_acceptance',recheck)
    real_sha=guard.sha
    def metadata_only(path):
        assert not str(path).endswith('.pack'),'repeat admission read payload bytes'
        return real_sha(path)
    monkeypatch.setattr(guard,'sha',metadata_only)
    if change=='payload':
        path=model/'resident/resident.pack'; data=path.read_bytes(); path.write_bytes(b'X'+data[1:])
    elif change=='binding':
        value=guard.get(stage/'binding.json'); value['content_verified']=False; guard.put(stage/'binding.json',value)
    elif change=='metadata': (model/'model.index.json').write_text('{}')
    if change:
        with pytest.raises(Exception): deploy.observe_rank(stage,{},acceptance)
    else:
        assert deploy.observe_rank(stage,{},acceptance)==acceptance
        assert deploy.observe_rank(stage,{},acceptance)==acceptance


def test_generation_fast_package_metadata_path_never_rehashes_payload_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    from test_model_package import _build_package
    stage=tmp_path/'stage'; model=stage/'model'; model.mkdir(parents=True)
    _build_package(model)
    _json_file(stage/'package-identity.json',{'tp_rank':0,'build_identity_sha256':'a'*64,
                    'revision':'source','kernel_layout_sha256':'layout'})
    _json_file(stage/'overlay-manifest.json',{'synthetic':'CPU fake immutable-release anchor'})
    source=tmp_path/'source.json'; _json_file(source,{})
    inventory=tmp_path/'inventory.json'
    _json_file(inventory,{'schema_version':1,'files':[dict(path=p.relative_to(model).as_posix(),
          bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(model.rglob('*')) if p.is_file()]})
    expected={'inventory':{k:v for k,v in _desc(inventory).items() if k!='path'},
              'package_sha256':guard.sha(model/'model.index.json'),'build_id':'a'*64,
              'metadata':{name:_desc(stage/name) for name in ('package-identity.json','overlay-manifest.json')}}
    original_open=Path.open
    def no_payload_open(path,*args,**kwargs):
        assert not str(path).endswith('.pack'),'fast path must not read pack payload'
        return original_open(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',no_payload_open)
    monkeypatch.setattr(build,'verify_tree',lambda *a:pytest.fail('fast path used full tree hashing'))
    result,_=deploy._fast_package(stage,0,{'inventory':_desc(inventory)},
                    {'source':{k:v for k,v in _desc(source).items() if k!='path'}},source,expected)
    assert result==expected


def test_prepare_public_declared_layout_is_pinned_consumable_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import literals
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    output=tmp_path/'layout.json'
    receipt=literals.publish_layout(output)
    assert receipt['gpu_executed'] is False
    assert load_nvfp4_kernel_layout(output).layout_sha256=='297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510'
    with pytest.raises(FileExistsError): literals.publish_layout(output)


def test_prepare_generation_publication_never_overwrites_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    output=tmp_path/'generation.json'
    deploy.publish_json(output,{'generation':1})
    before=output.read_bytes()
    with pytest.raises(FileExistsError): deploy.publish_json(output,{'generation':2})
    assert output.read_bytes()==before
    assert output.stat().st_mode & 0o777 == 0o600


def test_stop_duplicate_generation_wrong_controller_cannot_cancel_original_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    guard.protect_directory(tmp_path)
    state=tmp_path/('a'*64); guard.protect_directory(state,create=True)
    guard.put(state/'intent.json',{'controller_id':'original'})
    monkeypatch.setattr(guard,'cleanup',lambda *a,**k:pytest.fail('wrong controller must not stop original'))
    with pytest.raises(guard.GuardError,match='controller ownership differs'):
        guard.tombstone_cleanup(state,'duplicate attempt',controller_id='different')
    assert not (state/'cancel.json').exists()


def test_prepare_frontend_retained_loader_and_resolution_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    root=tmp_path/'artifacts'; root.mkdir()
    binary=root/'frontend'; binary.write_bytes(b'CPU fake frontend')
    libraries={}
    resolved=[]
    for name in ('ld-linux-aarch64.so.1','libc.so.6','libstdc++.so.6'):
        actual='/usr/lib/'+name+'.actual'
        stored='runtime-libraries'+actual
        p=root/stored; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(name.encode())
        libraries[actual]={'stored_path':stored,'bytes':p.stat().st_size,'sha256':guard.sha(p)}
        resolved.append({'soname':name,'resolved_path':actual})
    closure=root/'runtime-closure.json'
    guard.put(closure,{'binaries':[{'name':'mirage-model-server','resolved':resolved}],'libraries':libraries})
    assigned={'runtime_libraries':{'receipt':dict(path='runtime-closure.json',bytes=closure.stat().st_size,sha256=guard.sha(closure)),
                                    'libraries':libraries}}
    host={'rank':0,'state_root':str(tmp_path/'state'),'artifact_root':str(root),'frontend':str(binary)}
    deploy._install_guard(host)
    runtime=deploy._frontend_runtime(host,assigned,install=True)
    assert deploy._frontend_runtime(host,assigned,install=True)==runtime
    assert runtime['argv'][1:3]==['--inhibit-cache','--library-path']
    assert runtime['argv'][-1]==str(binary)
    assert Path(runtime['argv'][0]).name=='ld-linux-aarch64.so.1'
    fake=type('Result',(),{})(); fake.returncode=0
    fake.stdout='\n'.join(row['path']+' (0x123)' for row in runtime['files'])
    monkeypatch.setattr(guard,'run',lambda *a,**k:fake)
    assert deploy._frontend_runtime(host,assigned,check=True)==runtime
    fake.stdout='/lib/foreign-libc.so.6 (0x123)'
    with pytest.raises(deploy.DeployError,match='frontend loader resolution differs'):
        deploy._frontend_runtime(host,assigned,check=True)
    Path(runtime['files'][0]['path']).chmod(0o600)
    Path(runtime['files'][0]['path']).write_bytes(b'changed')
    with pytest.raises(deploy.DeployError,match='retained frontend runtime differs'):
        deploy._frontend_runtime(host,assigned)


def test_guard_frontend_launch_pins_loader_argv_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    state=tmp_path/'state'; guard.protect_directory(state,create=True)
    token=tmp_path/'token'; token.write_text('CPU-fake-secret'); token.chmod(0o600)
    frontend=tmp_path/'frontend'; frontend.write_bytes(b'CPU fake frontend')
    loader=tmp_path/'loader'; loader.write_bytes(b'CPU fake loader')
    runtime={'argv':[str(loader),'--inhibit-cache','--library-path',str(tmp_path),str(frontend)],
             'loader_sha256':guard.sha(loader),'files':[_desc(loader)]}
    intent={'rank':0,'api_token_file':str(token),'frontend_env':{'PATH':'/usr/bin:/bin'},
            'frontend':str(frontend),'frontend_sha256':guard.sha(frontend),'frontend_runtime':runtime}
    calls=[]
    child=type('Child',(),{'pid':123})()
    def spawn(argv,**kwargs):
        assert kwargs['env']['MIRAGE_API_KEY']=='CPU-fake-secret'
        calls.append(argv); return child
    monkeypatch.setattr(guard,'authority',lambda *a,**k:None)
    monkeypatch.setattr(guard.subprocess,'Popen',spawn)
    identity={'pid':123,'exe_sha256':guard.sha(loader),'start_ticks':1,'boot_id':'CPU fake'}
    monkeypatch.setattr(guard,'process_identity',lambda *a:identity)
    assert guard.start_frontend(state,intent) is child
    assert calls==[runtime['argv']]
    assert guard.get(state/'frontend.json')==identity
    assert 'CPU-fake-secret' not in (state/'frontend-intent.json').read_text()


@pytest.mark.parametrize('submitter_alive',[False,True])
def test_stop_recovers_exact_delayed_create_only_after_submitter_closed_cpu_fake(tmp_path,monkeypatch,submitter_alive):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    _,row=_owned_container_fixture(tmp_path,monkeypatch)
    (tmp_path/'create-terminal.json').unlink(); (tmp_path/'container.json').unlink()
    original={'pid':123,'boot_id':'boot-a','start_ticks':4,'exe_sha256':'f'*64}
    guard.put(tmp_path/'create-intent.json',{'process':original,'at':1})
    monkeypatch.setattr(guard,'process_identity',lambda pid: original if submitter_alive else None)
    reads=iter((row,None))
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:next(reads))
    removed=[]
    monkeypatch.setattr(guard,'run',lambda argv,**k:(removed.append(argv) or subprocess.CompletedProcess(argv,0)))
    result=guard.cleanup(tmp_path,'CPU fake delayed successful create')
    assert removed==[['docker','rm','--force',row['id']]]
    assert result['confirmed_stopped'] is (not submitter_alive)
    assert result['pending_launch'] is submitter_alive
    if submitter_alive:
        monkeypatch.setattr(guard,'process_identity',lambda pid:None)
        monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:None)
        assert guard.cleanup(tmp_path,'CPU fake submitter now closed')['confirmed_stopped']
    terminal=guard.get(tmp_path/'create-terminal.json')
    assert terminal['cid']==row['id'] and terminal['reconciled'] is True


def test_guard_frontend_cancel_between_authority_and_intent_cannot_confirm_then_spawn_cpu_fake(tmp_path,monkeypatch):
    import threading
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    intent,_=_owned_container_fixture(tmp_path,monkeypatch)
    token=tmp_path/'token'; token.write_text('CPU-fake-secret'); token.chmod(0o600)
    binary=tmp_path/'frontend'; binary.write_bytes(b'CPU fake')
    intent.update(rank=0,api_token_file=str(token),frontend_env={},frontend=str(binary),
        frontend_sha256=guard.sha(binary),frontend_runtime={'files':[_desc(binary)],'argv':[str(binary)]})
    guard.put(tmp_path/'intent.json',intent)
    guard.put(tmp_path/'lease.json',{'boot_id':'boot-a','received_at':guard.boottime()})
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:None)
    monkeypatch.setattr(guard,'run',lambda *a,**k:pytest.fail('CPU fake must not invoke Docker'))
    reached=threading.Event(); resume=threading.Event(); stopped=threading.Event()
    original=guard.authority; count=0
    def authority(*args,**kwargs):
        nonlocal count
        result=original(*args,**kwargs); count+=1
        if count==2:
            reached.set(); assert resume.wait(2)
        return result
    monkeypatch.setattr(guard,'authority',authority)
    identity={'pid':333,'exe_sha256':guard.sha(binary),'start_ticks':7,'boot_id':'boot-a'}
    live={}; launches=[]; failures=[]; reports=[]
    monkeypatch.setattr(guard,'process_identity',lambda pid:live.get(pid))
    def spawn(argv,**kwargs):
        assert stopped.wait(2)
        assert reports and not reports[0]['confirmed_stopped']
        assert reports[0]['frontend_pending']
        launches.append(argv); live[333]=identity
        return type('Child',(),{'pid':333})()
    monkeypatch.setattr(guard.subprocess,'Popen',spawn)
    monkeypatch.setattr(guard,'signal_owned',lambda identity,sig:live.pop(identity['pid'],None))
    def launch():
        try: guard.start_frontend(tmp_path,intent)
        except Exception as exc: failures.append(exc)
    def stop():
        try: reports.append(guard.cleanup(tmp_path,'CPU fake interleaved cancel'))
        finally: stopped.set()
    launcher=threading.Thread(target=launch); launcher.start(); assert reached.wait(2)
    stopper=threading.Thread(target=stop); stopper.start()
    try:
        assert not stopped.wait(.08),'cleanup must serialize with authority and intent publication'
    finally:
        resume.set(); launcher.join(3); stopper.join(3)
    assert not launcher.is_alive() and not stopper.is_alive()
    assert launches and failures and isinstance(failures[0],guard.GuardError)
    assert guard.cleanup(tmp_path,'CPU fake final reconciliation')['confirmed_stopped']
    assert not live


def test_prepare_seccomp_pinned_stock_policy_only_adds_three_syscalls_cpu_fake(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    host={'state_root':str(tmp_path/'state')}
    deploy._install_guard(host)
    pin=deploy._seccomp_policy(host,install=True)
    assert deploy._seccomp_policy(host,install=True)==pin
    original=guard.get(Path(deploy.__file__).parent/'seccomp/moby-default.json')
    derived=guard.get(pin['path'])
    added=derived['syscalls'].pop()
    assert added=={'names':['io_uring_setup','io_uring_enter','io_uring_register'],'action':'SCMP_ACT_ALLOW'}
    assert derived==original and original['defaultAction']=='SCMP_ACT_ERRNO'
    host['seccomp_policy']=pin
    assert deploy._seccomp_policy(host)==pin
    Path(pin['path']).write_text('{}')
    with pytest.raises(deploy.DeployError,match='seccomp policy differs'):
        deploy._seccomp_policy(host)


@pytest.mark.parametrize('denied',[None,425,426,427,'timeout'])
def test_guard_bounded_io_uring_prerequisite_cpu_fake(monkeypatch,denied):
    import ctypes,platform
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    calls=[]; closed=[]; handlers={}
    class FakeSyscall:
        restype=None
        def __call__(self,number,*args):
            calls.append(number)
            if denied=='timeout': handlers[signal.SIGALRM](signal.SIGALRM,None)
            if number==denied:
                ctypes.set_errno(1); return -1
            return 333 if number==425 else 0
    fake=type('Libc',(),{'syscall':FakeSyscall()})()
    monkeypatch.setattr(ctypes,'CDLL',lambda *a,**k:fake)
    monkeypatch.setattr(platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(os,'open',lambda *a,**k:444)
    monkeypatch.setattr(os,'close',closed.append)
    timers=[]
    monkeypatch.setattr(signal,'setitimer',lambda *a:timers.append(a))
    monkeypatch.setattr(signal,'signal',lambda sig,handler:handlers.update({sig:handler}))
    monkeypatch.setattr(signal,'getsignal',lambda *a:None)
    if denied:
        with pytest.raises(guard.GuardError,match='io_uring prerequisite'):
            guard.io_uring_probe()
    else:
        proof=guard.io_uring_probe()
        assert proof['setup']==proof['enter']==proof['register']==proof['unregister']==0
        assert calls==[425,427,426,427]
    assert 444 in closed or denied in (425,'timeout')
    assert (333 in closed)==(denied not in (425,'timeout'))
    assert timers[0]==(signal.ITIMER_REAL,5) and timers[-1]==(signal.ITIMER_REAL,0)


def test_generation_entry_io_uring_failure_prevents_native_exec_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    guard.put(tmp_path/'intent.json',{'verify_files':[],'native_argv':['CPU-fake-native'],'native_env':{}})
    monkeypatch.setattr(guard,'authority',lambda *a,**k:None)
    monkeypatch.setattr(guard,'io_uring_probe',lambda:(_ for _ in ()).throw(guard.GuardError('CPU fake EPERM')))
    monkeypatch.setattr(os,'execve',lambda *a:pytest.fail('model must not launch after prerequisite failure'))
    with pytest.raises(guard.GuardError,match='EPERM'): guard.entry(tmp_path)


@pytest.mark.parametrize('pin_device_nodes',[False,True])
def test_generation_initialize_pins_seccomp_in_create_and_actual_inspection_cpu_fake(
        tmp_path,monkeypatch,pin_device_nodes):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy,guard
    host={'rank':1,'state_root':str(tmp_path/'state'),'artifact_root':'/CPU-fake-build',
        'native':'/CPU-fake-build/serve','frontend':'/CPU-fake-build/frontend','stage':'/CPU-fake-stage',
        'local_address':'10.0.0.2','peer_address':'10.0.0.1','peer_key_file':'/CPU-fake-peer',
        'network_env':{},'tokenizer':'/CPU-fake-tokenizer','acceptance':{'documents':{}},
        'image_id':'sha256:'+'b'*64,'boot_id':'boot-a','container_python':'/usr/bin/python3',
        'python':'/usr/bin/python3','links':['CPU-fake-link'],
        'driver':{'bytes':1,'sha256':'d'*64},'runtime_driver':{'path':'/lib/libcuda.so.1','bytes':1,'sha256':'d'*64}}
    host['guard_program']=deploy._install_guard(host); host['guard_sha256']=guard.sha(host['guard_program'])
    host['seccomp_policy']=deploy._seccomp_policy(host,install=True)
    artifacts=[{'name':name,'path':path,'bytes':1,'sha256':'e'*64} for name,path in
               [('mirage_deepseek_v41_serve','serve'),('mirage-model-server','frontend')]]
    local={'artifacts':artifacts,'aot':{'cubins':[]},'runtime_libraries':{'libraries':{}}}
    release={'build_id':'f'*64,'identity':{'hosts':[{},local]}}
    manifest={'target':{'release_build_id':'f'*64},'generation_id':'a'*64,'connection_id':'c'*64,
        'resident_states':4,'active_limit':4,'tp_port':19000,'scheduling':dict(deploy.prepare.SCHEDULING),'bounds':{'activation_seconds':30,
        'ready_seconds':30,'request_seconds':10,'qualification_seconds':60}}
    captured=[]
    monkeypatch.setattr(guard,'initialize',lambda state,spec:(captured.append(spec) or {'CPU fake':True}))
    deploy._initialize_local({'host':host,'manifest':manifest,'release':release,'controller_id':'c'*64,'lease_key':'0'*64})
    intent=captured[0]['intent']; argv=intent['create_argv']
    # This test fakes initialize; production initialize supplies observed image metadata.
    intent['image_labels']={'image_id':intent['image'],'labels':{}}
    assert argv[argv.index('--security-opt')+1]=='no-new-privileges'
    assert 'seccomp='+host['seccomp_policy']['path'] in argv
    assert '--privileged' not in argv and 'seccomp=unconfined' not in argv
    assert host['seccomp_policy'] in intent['verify_files']
    security=intent['container_security']
    device_nodes=[{'PathOnHost':'/dev/infiniband/rdma_cm',
                   'PathInContainer':'/dev/infiniband/rdma_cm','CgroupPermissions':'rw'}]
    ulimits=[{'Name':'memlock','Hard':-1,'Soft':-1}]
    if pin_device_nodes: security.update(device_nodes=device_nodes,ulimits=ulimits)
    assert '"ulimits":{{json .HostConfig.Ulimits}}' in guard.INSPECT
    assert '"device_nodes":{{json .HostConfig.Devices}}' in guard.INSPECT
    assert security['readonly'] and security['cap_drop']==['ALL']
    assert security['security_opt'][1]=='seccomp='+Path(host['seccomp_policy']['path']).read_text().strip()
    row={'id':'9'*64,'image':intent['image'],'name':'/'+intent['name'],'labels':intent['labels'],
         'path':intent['entrypoint'],'args':intent['container_args'],'network':'host','restart':'no',
         'mounts':[{'Source':r['source'],'Destination':r['target'],'RW':False} for r in intent['mounts']],**security}
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    guard.check_container(row,intent)
    row['device_nodes']=[]
    if pin_device_nodes:
        with pytest.raises(guard.GuardError,match='security ownership'): guard.check_container(row,intent)
        row['device_nodes']=device_nodes
        row['ulimits']=[{'Name':'memlock','Hard':65536,'Soft':65536}]
        with pytest.raises(guard.GuardError,match='security ownership'): guard.check_container(row,intent)
        row['ulimits']=ulimits
    else:
        # Existing intents accept additional observed device metadata.
        guard.check_container(row,intent)
    row['security_opt']=['no-new-privileges']
    with pytest.raises(guard.GuardError,match='security ownership'): guard.check_container(row,intent)


def test_guard_expired_authority_inside_launch_lock_cancels_without_relocking_cpu_fake(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    guard.put(tmp_path/'lease.json',{'boot_id':'boot-a','received_at':0})
    monkeypatch.setattr(guard,'boottime',lambda:31)
    monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    with guard.locked(tmp_path):
        with pytest.raises(guard.GuardError,match='lease expired'):
            guard.authority(tmp_path,lock_held=True)
    assert guard.get(tmp_path/'cancel.json')['reason']=='lease_expired'


@pytest.mark.parametrize('mutation',[None,'null-labels','wrong-image','extra-field','bad-label','daemon-failure'])
def test_guard_observe_immutable_image_labels_no_environment_cpu_fake(monkeypatch,mutation):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    image='sha256:'+'b'*64
    body={'image_id':image,'labels':{'mirage.job':'public-toolchain-install-r2','org.opencontainers.image.title':'CUDA'}}
    if mutation=='null-labels': body['labels']=None
    if mutation=='wrong-image': body['image_id']='sha256:'+'c'*64
    if mutation=='extra-field': body['environment']=[]
    if mutation=='bad-label': body['labels']['mirage.job']=False
    calls=[]
    def run(argv,**kwargs):
        calls.append((argv,kwargs)); return subprocess.CompletedProcess(argv,1 if mutation=='daemon-failure' else 0,json.dumps(body),'')
    monkeypatch.setattr(guard,'run',run)
    if mutation not in (None,'null-labels'):
        with pytest.raises(guard.GuardError,match='image label'): guard.observe_image_labels(image)
    else:
        expected=dict(body,labels=body['labels'] or {})
        assert guard.observe_image_labels(image)==expected
    assert len(calls)==1 and calls[0][0][:3]==['docker','image','inspect']
    assert calls[0][0][-1]==image and 'Config.Env' not in calls[0][0][-2]
    assert calls[0][1]['seconds']==3


@pytest.mark.parametrize('mutation',[None,'missing-job','wrong-rank','wrong-generation','wrong-boot','wrong-release','foreign-owner','wrong-provenance','vendor-extra'])
def test_guard_inherited_image_ownership_merge_and_cleanup_cpu_fake(tmp_path,monkeypatch,mutation):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    intent,row=_owned_container_fixture(tmp_path,monkeypatch)
    intent['labels'].update({'mirage.generation':intent['generation_id'],'mirage.boot':intent['boot_id'],
                             'mirage.release':'d'*64})
    inherited={'mirage.job':'public-toolchain-install-r2','mirage.rank':'image-default',
               'org.opencontainers.image.title':'CUDA'}
    intent['image_labels']={'image_id':intent['image'],'labels':inherited}
    row['labels']=dict(inherited,**intent['labels'])
    if mutation=='missing-job': del row['labels']['mirage.job']
    if mutation=='wrong-rank': row['labels']['mirage.rank']='image-default'
    if mutation in ('wrong-generation','wrong-boot','wrong-release'):
        row['labels']['mirage.'+mutation.removeprefix('wrong-')]='foreign'
    if mutation=='foreign-owner': row['labels']['mirage.foreign']='other-generation'
    if mutation=='wrong-provenance': intent['image_labels']['image_id']='sha256:'+'9'*64
    if mutation=='vendor-extra': row['labels']['vendor.runtime']='unchanged namespace boundary'
    guard.put(tmp_path/'intent.json',intent)
    (tmp_path/'container.json').unlink()  # exercise exact-CID recovery by declared name
    calls=[]; reads=iter((row,None))
    monkeypatch.setattr(guard,'inspect_container',lambda *a,**k:next(reads))
    monkeypatch.setattr(guard,'run',lambda argv,**kwargs:(calls.append(argv) or subprocess.CompletedProcess(argv,0)))
    result=guard.cleanup(tmp_path,'CPU fake inherited image label')
    if mutation in (None,'vendor-extra'):
        assert result['confirmed_stopped']
        assert calls==[['docker','rm','--force',row['id']]]
        assert guard.get(tmp_path/'container.json')=={'cid':row['id'],'recovered':True}
    else:
        assert not result['confirmed_stopped'] and result['errors']
        assert calls==[] and not (tmp_path/'container.json').exists()


@pytest.mark.parametrize('supplied',[None,'matching','wrong'])
def test_guard_initialize_freezes_actual_image_labels_before_unit_cpu_fake(tmp_path,monkeypatch,supplied):
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    state=tmp_path/('a'*64)
    image='sha256:'+'b'*64
    intent={'image':image,'boot_id':'boot-a','generation_id':state.name,'controller_id':'c'*64,
            'python':'/usr/bin/python3','guard_program':'/CPU-fake-guard.py','unit':'CPU-fake.service',
            'labels':{'mirage.rank':'1','mirage.generation':state.name}}
    observed={'image_id':image,'labels':{'mirage.job':'public-toolchain-install-r2'}}
    if supplied:
        intent['image_labels']=dict(observed,labels={'mirage.job':'wrong'} if supplied=='wrong' else observed['labels'])
    calls=[]
    def run(argv,**kwargs):
        calls.append(argv)
        if argv[:3]==['docker','image','inspect']:
            assert not state.exists(),'image provenance must be observed before generation effects'
            return subprocess.CompletedProcess(argv,0,json.dumps(observed),'')
        assert argv[0]=='systemd-run'
        assert guard.get(state/'intent.json')['image_labels']==observed
        return subprocess.CompletedProcess(argv,0,'','')
    monkeypatch.setattr(guard,'run',run); monkeypatch.setattr(guard,'boot',lambda:'boot-a')
    specification={'intent':intent,'lease_key':'01'*32,'target':{'CPU fake':True}}
    if supplied=='wrong':
        with pytest.raises(guard.GuardError,match='supplied image label'):
            guard.initialize(state,specification)
        assert len(calls)==1 and not state.exists()
    else:
        guard.initialize(state,specification)
        assert len(calls)==2 and calls[0][:3]==['docker','image','inspect']
    assert ('image_labels' in intent)==bool(supplied),'caller input must remain unchanged'


def _composition_target(patched=False):
    from mirage.model_composition import (BaseIdentity, CompositionRecipe, CompositionLock,
        Nvfp4SourceLock, SourceAudit, OverlayRecipe, ReplacementLock, FileLock)
    base = BaseIdentity('compatible/base', '1'*40)
    source = Nvfp4SourceLock(base.model_id, base.revision,
        SourceAudit(base.model_id,base.revision,'a'*64,'a'*64,'b'*64,1,1,{},'c'*64),
        (), 'd'*64,'e'*64,'f'*64)
    patch = OverlayRecipe('tensor-replace','compatible/patch','2'*40,'patch.safetensors','3'*64) if patched else None
    replacement = ReplacementLock(FileLock('patch.safetensors',1,'3'*64),'4'*64,()) if patched else None
    return CompositionLock(CompositionRecipe('deepseek-v41-flash-nvfp4-sm121a-v1','custom/model',base,patch),source,replacement)


@pytest.mark.parametrize('patched',[False,True])
def test_composition_target_derivation(patched):
    lock = _composition_target(patched)
    base = _target_base()
    base.update(model_id=lock.source.model_id,source_revision=lock.source.revision,
                served_model=lock.recipe.served_model,overlay_sha256=lock.recipe.overlay.sha256 if patched else None)
    result = derive_target(base,'f'*64,composition=lock)
    assert result == dict(base,schema_version=3,release_build_id='f'*64,
        architecture_profile=lock.recipe.architecture_profile,composition_sha256=lock.composition_sha256,
        source_layout_sha256=lock.source.normalized_layout_sha256)
    assert len(result)==20
    for key,value in [('model_id','wrong/base'),('source_revision','2'*40),('served_model','wrong'),
                      ('overlay_sha256','5'*64),('layout_sha256','6'*64),('block_bytes',1)]:
        with pytest.raises(BuildError): derive_target(dict(base,**{key:value}),'f'*64,composition=lock)
    missing = dict(base); missing.pop('overlay_sha256')
    with pytest.raises(BuildError): derive_target(missing,'f'*64,composition=lock)
    with pytest.raises(BuildError): derive_target(base,'f'*64)


def test_composition_deployment_probes_select_api_name(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    manifest,fake=_generation_fixture(tmp_path,monkeypatch)
    manifest['target']['served_model']='custom/model'
    health={'status':'ok','model':'custom/model','provenance':manifest['target'],
            'resident':{'slot_count':4,'active_limit':4,'capacity':1048576,'quantum':4096,
                        'prefill_duty_percent':50,'prefill_scheduling':'fixed'}}
    deploy._check_health(health,manifest)
    with pytest.raises(deploy.DeployError):deploy._check_health(dict(health,model='deepseek-v4.1-flash'),manifest)
    response={'type':'message','role':'assistant','model':'custom/model','stop_reason':'end_turn',
              'usage':{'output_tokens':1}}
    deploy._check_real_response(response,manifest)
    with pytest.raises(deploy.DeployError):deploy._check_real_response(dict(response,model='deepseek-v4.1-flash'),manifest)
    token=tmp_path/'token';token.write_text('test-token');token.chmod(0o600)
    host=dict(manifest['hosts'][0],api_token_file=str(token))
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,n):return b'{}'
    def request(req,**kwargs):
        assert json.loads(req.data)['model']=='custom/model'
        return Response()
    monkeypatch.setattr(deploy.urllib.request,'urlopen',request)
    deploy._http_local({'host':host,'manifest':manifest},request=True)


def test_native_release_dispatch_preserves_legacy_cpu_command_bytes():
    # Pinned from the pre-native-promotion command vectors and ELF program.
    commands=[build._native_commands(),build._cargo_commands()]
    assert hashlib.sha256(build._canonical(commands)).hexdigest() == '11b473b3891c97e3afff202d4f6e759872617322f6a7693c320f450d2c1fbe8f'
    assert hashlib.sha256(build._canonical(build._ELF_INVENTORY)).hexdigest() == '94af94128d14ad9044e45f8f5ac0e463e25f6d7a708064945d02bc949800eb3f'
    assert build._elf_inventory() == build._ELF_INVENTORY
