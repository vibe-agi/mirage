"""Public local-build and ordered candidate-release CPU contract checks."""
import hashlib
import gzip
import json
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


def test_release_portable_package_joins_native_documents(tmp_path, monkeypatch):
    """The package join reads native records, not the caller's build ID alone."""
    from types import SimpleNamespace
    from mirage.adapters import deepseek_v41_native_overlay as overlay_module
    from mirage.adapters import deepseek_v41_nvfp4_pack as pack_module
    from mirage import model_package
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
                "transform": {"id": "tp2-rowwise-column-halves-v1", "world_size": 2}}
    _json_file(stage / "overlay-manifest.json", manifest)
    manifest_sha = build._sha(stage / "overlay-manifest.json")
    _json_file(stage / "overlay-provenance.json", {"manifest_sha256": manifest_sha, "tp_rank": 0})
    overlay_id = hashlib.sha256(build._canonical(manifest)).hexdigest()
    overlay_layout = hashlib.sha256(build._canonical({"base_layout": source_layout,
        "patch": manifest["patch"], "transform": manifest["transform"]})).hexdigest()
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
    _json_file(stage / "overlay-verification.json", {"manifest_sha256": manifest_sha,
        "tp_rank": 0, "model_index_sha256": index_pin["sha256"], "pack_sha256": "e" * 64,
        "payload_verified": True, "model_executed": False, "model_quality_verified": False})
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
    assert checked == [(model, False)]
    with pytest.raises(BuildError, match="producer"):
        build._package_mapping({**item, "build_id": "f" * 64}, 0, common, source_path)
    bad_source = tmp_path / "source-bad.json"
    _json_file(bad_source, {**source_doc, "revision": "wrong"})
    with pytest.raises(BuildError, match="producer"):
        build._package_mapping(item, 0, common, bad_source)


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
