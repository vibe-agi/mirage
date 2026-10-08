"""Exact dpkg-query ownership forms admitted by the public runtime closure."""
import hashlib
import json
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.nvfp4 import build


DIVERTED_LOADER = "/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1"
LOADER_OWNER = (
    "diversion by libc6 from: /lib/ld-linux-aarch64.so.1\n"
    "diversion by libc6 to: /lib/ld-linux-aarch64.so.1.usr-is-merged"
)


def _closure(root: Path) -> tuple[list[dict], Path]:
    names = (
        "libnccl.so.2", "libcudart.so.13", "libcublas.so.13", "libcrypto.so.3",
        "libstdc++.so.6", "libgcc_s.so.1", "libc.so.6",
    )
    paths = [DIVERTED_LOADER, *("/usr/lib/" + name for name in names)]
    libraries = {}
    for absolute in paths:
        stored = "runtime-libraries/" + absolute.lstrip("/")
        payload = absolute.encode()
        file = root / stored
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(payload)
        libraries[absolute] = {
            "soname_path": absolute, "stored_path": stored, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "dpkg_owner": LOADER_OWNER if absolute == DIVERTED_LOADER else
                          "libc6:arm64: " + absolute,
        }
    artifacts = [{"name": "serve"}]
    closure = {
        "schema_version": 1,
        "binaries": [{"name": "serve", "needed": list(names), "resolved": [
            {"soname": Path(absolute).name, "resolved_path": absolute} for absolute in paths]}],
        "libraries": libraries, "missing_host_driver": ["libcuda.so.1"],
    }
    path = root / "runtime-closure.json"
    path.write_text(json.dumps(closure, sort_keys=True) + "\n")
    return artifacts, path


def test_exact_glibc_loader_diversion_owner_joins_installed_package(tmp_path):
    artifacts, path = _closure(tmp_path)
    result = build._runtime_closure(tmp_path, artifacts, {"libc6": "2.39"})
    assert result["libraries"][DIVERTED_LOADER]["dpkg_owner"] == LOADER_OWNER
    closure = json.loads(path.read_text())
    closure["libraries"][DIVERTED_LOADER]["dpkg_owner"] = LOADER_OWNER.replace("libc6", "unknown-package")
    path.write_text(json.dumps(closure, sort_keys=True) + "\n")
    with pytest.raises(build.BuildError, match="owner absent"):
        build._runtime_closure(tmp_path, artifacts, {"libc6": "2.39"})


@pytest.mark.parametrize("owner", [
    "libc6:arm64: /usr/lib/aarch64-linux-gnu/libc.so.6",
    "diversion by libc6 from: /lib/ld-linux-aarch64.so.1",
])
def test_dpkg_owner_parser_accepts_declared_package_forms(owner):
    assert build._dpkg_owner_packages(owner) == {"libc6"}


def test_dpkg_owner_parser_rejects_unstructured_text():
    with pytest.raises(build.BuildError, match="malformed"):
        build._dpkg_owner_packages("diversion by libc6 via unknown path")
