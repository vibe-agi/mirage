"""Automated repository sanitization / anti-leak CI gate.

Ensures no private hostnames, private Tailscale/RDMA IPs, personal usernames/emails,
private cluster config files, or live API secrets are tracked in git.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_spark_hostname", re.compile(r"\bspark-(?:2a59|33bb|bc70|c4e4)\b")),
    ("bare_spark_suffix", re.compile(r"\b(?:2a59|33bb|bc70|c4e4)\b")),
    ("private_tailscale_ip", re.compile(r"\b100\.64\.0\.\d{1,3}\b")),
    ("private_rdma_subnet", re.compile(r"\b10\.10\.(?:12|23|34|14)\.\d{1,3}\b")),
    ("private_home_path", re.compile(r"/home/null\b")),
    ("private_dev_home_path", re.compile(r"/home/developer\b")),
    ("private_ssh_user", re.compile(r"\bnull@")),
    ("private_ssh_user_var", re.compile(r"""SSH_USER=["']?(?:\$\{SSH_USER:-)?null\b""")),
    ("personal_email", re.compile(r"zeal8421@gmail\.com", re.IGNORECASE)),
    ("personal_handle", re.compile(r"\bxujinzheng\b", re.IGNORECASE)),
    ("private_cluster_file_ref", re.compile(r"\b(?:cluster|backends)\.ours\.json\b")),
    ("real_hf_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("real_gh_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b")),
    ("real_mirage_secret_key", re.compile(r"\bsk-mirage-[0-9a-f]{32,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----")),
]

FORBIDDEN_TRACKED_FILES = {
    "cluster.ours.json",
    "backends.ours.json",
    "production.conf",
    "api-key",
    "upstream.key",
    "stage_hosts",
}


def test_repository_has_no_sensitive_leaks():
    files = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    assert files, "expected git-tracked files"

    bad_files = [f for f in files if Path(f).name in FORBIDDEN_TRACKED_FILES]
    assert not bad_files, f"private config/secret files must not be tracked: {bad_files}"

    self_rel = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    findings: list[str] = []
    for rel in files:
        if rel == self_rel:
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        raw = p.read_bytes()
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for tag, rx in FORBIDDEN_PATTERNS:
                if rx.search(line):
                    findings.append(f"{rel}:{lineno} [{tag}]: {line.strip()[:120]}")
                    if len(findings) >= 30:
                        break
            if len(findings) >= 30:
                break

    assert not findings, "Sensitive data leak(s) detected:\n" + "\n".join(findings)
