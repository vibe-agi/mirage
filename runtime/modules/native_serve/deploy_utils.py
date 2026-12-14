"""Shared SSH stage_hosts, read-only container, RoCE uverbs, and systemd builders."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union


def remote_cmd(
    host: str,
    directory: Union[str, os.PathLike[str]],
    cmd: Sequence[str],
    *,
    hosts_file: str = "stage_hosts",
) -> List[str]:
    """Build a local or pinned-known_hosts SSH command executing `cmd` inside `directory`."""
    argv = list(cmd)
    if host == "-":
        return argv
    known = Path(directory) / hosts_file
    keys = ["-oUserKnownHostsFile=" + str(known)] if known.is_file() else []
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=10",
        "-oServerAliveCountMax=3",
        "-oStrictHostKeyChecking=yes",
        *keys,
        "--",
        host,
        f"cd {shlex.quote(str(directory))} && exec {shlex.join(argv)}",
    ]


def systemd_args(argv: Sequence[str]) -> str:
    """Safely quote argv for a systemd ExecStart=/ExecStopPost= line."""

    def quote(s: str) -> str:
        if any(ord(c) < 32 or ord(c) == 127 for c in s):
            raise ValueError("control character in systemd argument")
        return (
            '"'
            + s.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("%", "%%")
            .replace("$", "$$")
            + '"'
        )

    return " ".join(quote(s) for s in argv)


def discover_roce_uverbs(dev_dir: Path = Path("/dev/infiniband")) -> List[Path]:
    """Return sorted RoCE userspace verbs devices under `/dev/infiniband`."""
    if not dev_dir.is_dir():
        return []
    return sorted(dev_dir.glob("uverbs*"))


def build_readonly_worker_cmd(
    *,
    name: str,
    image: str,
    entrypoint: str,
    args: Sequence[str],
    mounts: Iterable[Tuple[Union[str, os.PathLike[str]], str, str]] = (),
    env: Optional[Mapping[str, str]] = None,
    roce: bool = False,
    roce_devices: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
    uid: Optional[int] = None,
    gid: Optional[int] = None,
    action: str = "create",
    ephemeral: bool = False,
) -> List[str]:
    """Construct a hardened read-only, network-none, log-free Docker command for a GPU worker."""
    if action not in ("create", "run"):
        raise ValueError(f"unsupported docker action: {action}")
    eff_uid = os.getuid() if uid is None else int(uid)
    eff_gid = os.getgid() if gid is None else int(gid)
    options: List[str] = []
    if roce:
        devs = (
            list(roce_devices)
            if roce_devices is not None
            else discover_roce_uverbs()
        )
        if not devs:
            raise ValueError("missing RoCE userspace devices")
        options.extend(["--ulimit", "memlock=-1:-1", "--cap-drop", "ALL"])
        for dev in devs:
            options.extend(["--device", str(dev)])

    cmd: List[str] = ["docker", action]
    if action == "run" and ephemeral:
        cmd.append("--rm")
    cmd.extend(options)
    cmd.extend(
        [
            "--name",
            name,
            "--pull=never",
            "--init",
            "--gpus",
            "all",
            "-i",
            "--read-only",
            "--user",
            f"{eff_uid}:{eff_gid}",
            "--network",
            "none",
            "--log-driver",
            "none",
        ]
    )
    for host_path, container_path, mode in mounts:
        if mode not in ("ro", "rw"):
            raise ValueError(f"invalid mount mode {mode!r} for {container_path}")
        cmd.extend(["-v", f"{host_path}:{container_path}:{mode}"])
    if env:
        for k, v in env.items():
            cmd.extend(["-e", f"{k}={v}"])
    cmd.extend(["--entrypoint", entrypoint, image, *args])
    return cmd


def build_vision_container_cmd(
    *,
    name: str,
    image: str,
    binary_path: Union[str, os.PathLike[str]],
    weight_mounts: Iterable[Tuple[Union[str, os.PathLike[str]], str]] = (),
    cuda_lib_dir: str = "/usr/local/cuda/targets/sbsa-linux/lib",
    extra_args: Sequence[str] = ("/raw",),
    uid: Optional[int] = None,
    gid: Optional[int] = None,
) -> List[str]:
    """Construct a hardened ephemeral read-only GPU container command for an isolated vision worker."""
    mounts: List[Tuple[Union[str, os.PathLike[str]], str, str]] = [
        (binary_path, "/vision", "ro"),
        (cuda_lib_dir, "/cuda", "ro"),
    ]
    for host_path, container_path in weight_mounts:
        mounts.append((host_path, container_path, "ro"))
    return build_readonly_worker_cmd(
        name=name,
        image=image,
        entrypoint="/vision",
        args=extra_args,
        mounts=mounts,
        env={"LD_LIBRARY_PATH": "/cuda", "CUDA_CACHE_DISABLE": "1"},
        roce=False,
        uid=uid,
        gid=gid,
        action="run",
        ephemeral=True,
    )
