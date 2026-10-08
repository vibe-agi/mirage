"""Offline local compilation and ordered release identity checks."""
import hashlib
import json
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.nvfp4.build import (
    BuildError, canonical_digest, derive_target, verify_file, verify_tree,
    build_nvfp4_release,
)


def _file(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_build_file_and_tree_byte_checks(tmp_path):
    tree = tmp_path / "tree"
    a = _file(tree / "a", b"alpha")
    b = _file(tree / "nested/b", b"beta")
    records = [{"path": "a", **a}, {"path": "nested/b", **b}]
    assert verify_tree(tree, records) == canonical_digest(records, "mirage.v41.nvfp4.tree.v1")
    assert verify_file(tree / "a", a) == a
    (tree / "extra").write_text("x")
    with pytest.raises(BuildError, match="tree"):
        verify_tree(tree, records)
    (tree / "extra").unlink()
    (tree / "a").write_text("changed")
    with pytest.raises(BuildError, match="hash"):
        verify_tree(tree, records)


def test_build_rejects_nonfinite_or_unsafe_identity(tmp_path):
    with pytest.raises(BuildError, match="finite"):
        canonical_digest({"x": float("nan")})
    tree = tmp_path / "tree"
    tree.mkdir()
    with pytest.raises(BuildError, match="path"):
        verify_tree(tree, [{"path": "../elsewhere", "bytes": 0, "sha256": "0" * 64}])


def test_release_requires_exact_two_rank_artifact_bundles(tmp_path):
    with pytest.raises(BuildError, match="rank"):
        build_nvfp4_release({"schema_version": 1, "mode": "pair", "hosts": [], "packages": [], "common": {}, "comparison": {}, "target_inputs": None}, tmp_path / "out")


def test_target_derivation_keeps_package_id_and_binds_release():
    target = {"schema_version": 1, "build_id": "a" * 64, "activation_sha256": ["b" * 64, "c" * 64]}
    value = derive_target(target, "d" * 64)
    assert value["schema_version"] == 2
    assert value["build_id"] == target["build_id"]
    assert value["release_build_id"] == "d" * 64
    assert target["schema_version"] == 1


def _json_file(path: Path, value) -> dict:
    return _file(path, (json.dumps(value, sort_keys=True) + "\n").encode())


def _desc(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _pair_fixture(tmp_path):
    source = tmp_path / "source.json"
    layout = tmp_path / "layout.json"
    overlay = tmp_path / "overlay.json"
    tokenizer = tmp_path / "tokenizer.json"
    evidence = tmp_path / "comparison.json"
    for p in (source, layout, overlay, tokenizer, evidence):
        _json_file(p, {"name": p.name})
    hosts, packages = [], []
    for rank in (0, 1):
        root = tmp_path / f"rank{rank}-build"
        output = root / "native/serve"
        artifact = _file(output, f"exe-{rank}".encode())
        aot_path = root / "native/resident-aot/artifacts.json"
        aot = _file(aot_path, b"aot")
        lib_path = root / "runtime-closure.json"
        lib = _file(lib_path, b"libs")
        identity = {"host_id": f"host{rank}", "rank": rank,
                    "inputs": {"source": {"revision": "abc"}, "authority_index_sha256": "a" * 64,
                               "dependencies": {"wheel": "pin"}},
                    "artifacts": [{"name": "serve", "path": "native/serve", **artifact}],
                    "aot": {"cubins": [], "receipt": {"path": "native/resident-aot/artifacts.json", **aot}},
                    "runtime_libraries": {"receipt": {"path": "runtime-closure.json", **lib}}}
        from runtime.experiments.deepseek_v41.nvfp4.build import canonical_digest
        receipt = {"state": "candidate", "gpu_evidence": "not_run", "identity": identity,
                   "local_build_id": canonical_digest(identity, "mirage.v41.nvfp4.local-build.v1"),
                   "execution": {"elapsed_s": rank}}
        receipt_path = tmp_path / f"local{rank}.json"
        _json_file(receipt_path, receipt)
        bundle_path = tmp_path / f"bundle{rank}.json"
        bundle = [dict(path="native/serve", **artifact),
                  dict(path="native/resident-aot/artifacts.json", **aot),
                  dict(path="runtime-closure.json", **lib)]
        _json_file(bundle_path, {"schema_version": 1, "files": sorted(bundle, key=lambda r: r["path"])})
        hosts.append({"host_id": f"host{rank}", "rank": rank,
                      "local_receipt": _desc(receipt_path),
                      "artifact_bundle": {"root": str(root), "inventory": _desc(bundle_path)}})
        package_root = tmp_path / f"package{rank}"
        package_file = _file(package_root / "model.index.json", f"package-{rank}".encode())
        package_inv = tmp_path / f"package{rank}-inventory.json"
        _json_file(package_inv, {"schema_version": 1,
                                 "files": [{"path": "model.index.json", **package_file}]})
        packages.append({"rank": rank, "root": str(package_root), "inventory": _desc(package_inv),
                         "build_id": "f" * 64, "package_sha256": package_file["sha256"]})
    config = {"schema_version": 1, "mode": "pair", "hosts": hosts, "packages": packages,
              "common": {name: _desc(path) for name, path in
                         (("source", source), ("layout", layout), ("overlay", overlay), ("tokenizer", tokenizer))},
              "comparison": {"status": "pending", "evidence": _desc(evidence)}, "target_inputs": None}
    return config


def test_release_ordered_pair_identity_ignores_execution_clock(tmp_path):
    config = _pair_fixture(tmp_path)
    first = build_nvfp4_release(config, tmp_path / "first")
    assert (tmp_path / "first/release.json").is_file()
    contract = json.loads((tmp_path / "first/target-contract.json").read_text())
    assert contract["release_build_id"] == first["build_id"]
    receipt_path = Path(config["hosts"][0]["local_receipt"]["path"])
    receipt = json.loads(receipt_path.read_text())
    receipt["execution"]["elapsed_s"] = 999
    _json_file(receipt_path, receipt)
    config["hosts"][0]["local_receipt"] = _desc(receipt_path)
    second = build_nvfp4_release(config, tmp_path / "second")
    assert second["build_id"] == first["build_id"]
    assert second["execution_receipt_sha256"] != first["execution_receipt_sha256"]


def test_release_rejects_swapped_artifact_bytes_and_duplicate_host(tmp_path):
    config = _pair_fixture(tmp_path)
    Path(config["hosts"][1]["artifact_bundle"]["root"], "native/serve").write_bytes(b"swapped")
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    config = _pair_fixture(tmp_path / "other")
    config["hosts"][1]["host_id"] = config["hosts"][0]["host_id"]
    with pytest.raises(BuildError):
        build_nvfp4_release(config, tmp_path / "bad2")


def test_build_local_unknown_key_rejected_without_effect(tmp_path):
    output = tmp_path / "out"
    with pytest.raises(BuildError, match="local config"):
        build_nvfp4_release({"schema_version": 1, "mode": "local", "fallback": "fetch"}, output)
    assert not output.exists()


def test_build_docker_argv_environment_failure_and_timeout(tmp_path, monkeypatch):
    import subprocess
    from runtime.experiments.deepseek_v41.nvfp4 import build
    called = []

    def failed(argv, **kwargs):
        called.append(argv)
        if argv[:2] == ["docker", "run"]:
            (tmp_path / "configure.json").write_text(json.dumps({"argv": ["cmake"], "exit_code": 2,
                                                                     "timeout": False, "elapsed_s": 0.1}))
            return subprocess.CompletedProcess(argv, 2)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(build.subprocess, "run", failed)
    with pytest.raises(BuildError, match="configure failed"):
        build._docker_run("sha256:" + "a" * 64, "owned-cid", [], tmp_path,
                          [["configure", ["cmake"], 120]], {"PATH": "/usr/bin"}, 180, "4g")
    argv = called[0]
    assert ["--network", "none"] == argv[argv.index("--network"):argv.index("--network") + 2]
    assert "--read-only" in argv and "--gpus" not in argv
    assert all("LD_LIBRARY_PATH" not in str(arg) for arg in argv)
    assert "-e" in argv and "PATH=/usr/bin" in argv
    assert not (tmp_path / "local-build.json").exists()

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


def test_release_rejects_source_library_and_package_swaps(tmp_path):
    config = _pair_fixture(tmp_path)
    config["packages"][0]["rank"] = 1
    with pytest.raises(BuildError, match="package rank"):
        build_nvfp4_release(config, tmp_path / "rank-bad")
    config = _pair_fixture(tmp_path / "source")
    receipt_path = Path(config["hosts"][1]["local_receipt"]["path"])
    receipt = json.loads(receipt_path.read_text())
    receipt["identity"]["inputs"]["source"]["revision"] = "different"
    receipt["local_build_id"] = canonical_digest(receipt["identity"], "mirage.v41.nvfp4.local-build.v1")
    _json_file(receipt_path, receipt)
    config["hosts"][1]["local_receipt"] = _desc(receipt_path)
    with pytest.raises(BuildError, match="source/dependencies"):
        build_nvfp4_release(config, tmp_path / "source-bad")
    config = _pair_fixture(tmp_path / "library")
    Path(config["hosts"][0]["artifact_bundle"]["root"], "runtime-closure.json").write_bytes(b"changed-lib")
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "library-bad")
    config = _pair_fixture(tmp_path / "package")
    Path(config["packages"][0]["root"], "model.index.json").write_bytes(b"changed-model-index")
    with pytest.raises(BuildError, match="hash"):
        build_nvfp4_release(config, tmp_path / "package-bad")


def test_release_full_executable_hash_changes_pair_id(tmp_path):
    config = _pair_fixture(tmp_path)
    old = build_nvfp4_release(config, tmp_path / "old")["build_id"]
    host = config["hosts"][0]
    root = Path(host["artifact_bundle"]["root"])
    updated = _file(root / "native/serve", b"different exact executable")
    receipt_path = Path(host["local_receipt"]["path"])
    receipt = json.loads(receipt_path.read_text())
    receipt["identity"]["artifacts"][0].update(updated)
    receipt["local_build_id"] = canonical_digest(receipt["identity"], "mirage.v41.nvfp4.local-build.v1")
    _json_file(receipt_path, receipt)
    host["local_receipt"] = _desc(receipt_path)
    inventory_path = Path(host["artifact_bundle"]["inventory"]["path"])
    inventory = json.loads(inventory_path.read_text())
    next(row for row in inventory["files"] if row["path"] == "native/serve").update(updated)
    _json_file(inventory_path, inventory)
    host["artifact_bundle"]["inventory"] = _desc(inventory_path)
    new = build_nvfp4_release(config, tmp_path / "new")["build_id"]
    assert new != old


def test_build_local_fake_atomic_publication_and_phase_inventory(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import build
    paths = {name: tmp_path / name for name in ("cutlass", "json", "wheel", "provenance", "rust", "vendor")}
    for p in paths.values():
        p.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(build, "_preflight_local", lambda _: (
        {"source": source, "paths": paths, "image": "sha256:" + "a" * 64,
         "bounds": {"native_outer_seconds": 1800, "rust_outer_seconds": 1800}},
        {"source": "pinned"}))
    calls = []

    def fake_docker(image, name, mounts, output, phases, env, timeout, memory):
        calls.append((name, phases, env, mounts))
        assert not (tmp_path / "out/local-build.json").exists()
        if name.endswith("-elf"):
            libraries = {"/lib/" + lib + ".so": {"bytes": 1, "sha256": "a" * 64}
                         for lib in ("libnccl", "libcudart", "libcublas", "libcrypto",
                                     "libstdc++", "libgcc_s", "libc")}
            _json_file(output / "runtime-closure.json", {"libraries": libraries,
                "binaries": [{}], "missing_host_driver": ["libcuda.so.1"]})
        for phase, _, _ in phases:
            if phase == "cpu-ctest":
                (output / (phase + ".stdout")).write_text("100% tests passed, 0 tests failed out of 3")
            if phase.startswith("cargo-") and phase.endswith("-test"):
                (output / (phase + ".stdout")).write_text("test result: ok. 1 passed; 0 failed; 0 ignored")
        return {"outer_exit_code": 0, "phases": [{"exit_code": 0} for _ in phases]}

    def fake_artifacts(output):
        binary = _file(output / "native/serve", b"exe")
        aot = _file(output / "native/resident-aot/artifacts.json", b"aot")
        return ([{"name": "serve", "path": "native/serve", **binary}],
                {"receipt": {"path": "native/resident-aot/artifacts.json", **aot},
                 "artifact_set_id": "b" * 64, "cubins": []})

    monkeypatch.setattr(build, "_docker_run", fake_docker)
    monkeypatch.setattr(build, "_output_artifacts", fake_artifacts)
    result = build._local({"host_id": "host0", "rank": 0}, tmp_path / "out")
    assert result["local_build_id"] == canonical_digest(result["identity"], "mirage.v41.nvfp4.local-build.v1")
    assert (tmp_path / "out/local-build.json").is_file()
    assert not (tmp_path / ".out.pending").exists()
    assert [[row[0] for row in call[1]] for call in calls] == [
        ["configure", "build", "cpu-ctest"],
        ["cargo-build", "cargo-schema-test", "cargo-health-test"], ["elf-inventory"]]
    assert all("LD_LIBRARY_PATH" not in call[2] for call in calls)
    assert all(all(mode == "ro" for _, _, mode in call[3]) for call in calls)


def test_build_local_failure_keeps_diagnostics_without_publication(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import build
    paths = {name: tmp_path for name in ("cutlass", "json", "wheel", "provenance", "rust", "vendor")}
    monkeypatch.setattr(build, "_preflight_local", lambda _: (
        {"source": tmp_path, "paths": paths, "image": "sha256:" + "a" * 64,
         "bounds": {"native_outer_seconds": 1800, "rust_outer_seconds": 1800}}, {}))
    monkeypatch.setattr(build, "_docker_run", lambda *args, **kwargs: (_ for _ in ()).throw(BuildError("compile failed")))
    with pytest.raises(BuildError, match="compile failed"):
        build._local({"host_id": "host0", "rank": 0}, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert (tmp_path / ".out.pending/vendor-config.toml").is_file()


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


def test_release_target_finalization_excludes_target_from_pair_identity(tmp_path):
    config = _pair_fixture(tmp_path)
    provisional = build_nvfp4_release(config, tmp_path / "provisional")
    activations = []
    indices = []
    for rank in (0, 1):
        activation = tmp_path / f"activation-{rank}.json"
        _json_file(activation, {"rank": rank, "final": True})
        activations.append(_desc(activation))
        indices.append(_desc(Path(config["packages"][rank]["root"]) / "model.index.json"))
    target = tmp_path / "target-base.json"
    _json_file(target, {"schema_version": 1, "build_id": "f" * 64,
                        "package_sha256": [x["sha256"] for x in indices],
                        "activation_sha256": [x["sha256"] for x in activations]})
    config["target_inputs"] = {"target": _desc(target), "model_indices": indices,
                               "activations": activations}
    finalized = build_nvfp4_release(config, tmp_path / "finalized")
    emitted = json.loads((tmp_path / "finalized/target.json").read_text())
    assert finalized["build_id"] == provisional["build_id"]
    assert emitted["schema_version"] == 2
    assert emitted["release_build_id"] == finalized["build_id"]
    assert emitted["build_id"] == "f" * 64
    assert emitted["activation_sha256"] == [x["sha256"] for x in activations]


def test_build_output_inventory_selects_release_cargo_and_public_source_aot(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4.build import NATIVE_TARGETS, _output_artifacts
    for target in NATIVE_TARGETS:
        _file(tmp_path / "native/bin" / target, target.encode())
    _file(tmp_path / "target/debug/mirage-model-server", b"debug-executable")
    release = _file(tmp_path / "target/release/mirage-model-server", b"release-executable")
    cubins = []
    for index in range(27):
        rel = f"cubins/resident-{index:02d}.cubin"
        pin = _file(tmp_path / "native/resident-aot" / rel, f"cubin-{index}".encode())
        cubins.append({"relative_path": rel, "bytes": pin["bytes"], "cubin_sha256": pin["sha256"]})
    _json_file(tmp_path / "native/resident-aot/artifacts.json", {
        "mode": "public-source", "artifact_set_id": "a" * 64, "artifacts": cubins})
    artifacts, aot = _output_artifacts(tmp_path)
    assert len(artifacts) == len(NATIVE_TARGETS) + 1
    assert artifacts[-1]["path"] == "target/release/mirage-model-server"
    assert artifacts[-1]["sha256"] == release["sha256"]
    assert len(aot["cubins"]) == 27
