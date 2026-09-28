"""Hugging Face byte-range adapter for model inspection."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path, PurePosixPath

from .errors import MirageError
from .inspection import ModelInspection, _classify, inspect_model

_REPO_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_CONTENT_RANGE_PATTERN = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)")
_MAX_HEADER_BYTES = 512 * 1024 * 1024
_DEFAULT_ENDPOINT = "https://huggingface.co"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Add RFC 7538 redirects while preserving Range on safe GET requests."""

    def redirect_request(  # type: ignore[override]
        self,
        request: urllib.request.Request,
        file_pointer: object,
        code: int,
        message: str,
        headers: object,
        new_url: str,
    ) -> urllib.request.Request | None:
        if code == 308:
            if request.get_method() not in {"GET", "HEAD"}:
                return None
            copied_headers = {
                key: value
                for key, value in request.headers.items()
                if key.lower() not in {"content-length", "content-type"}
            }
            redirected = urllib.request.Request(new_url, headers=copied_headers)
        else:
            redirected = super().redirect_request(
                request, file_pointer, code, message, headers, new_url
            )
        if redirected is None:
            return None
        parsed = urllib.parse.urlsplit(redirected.full_url)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise urllib.error.HTTPError(
                redirected.full_url,
                code,
                "unsafe Hugging Face redirect target",
                headers,  # type: ignore[arg-type]
                file_pointer,  # type: ignore[arg-type]
            )
        return redirected

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302


_URL_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _request(url: str, *, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "mirage-runtime/0.1"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    request = urllib.request.Request(url, headers=headers)
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with _URL_OPENER.open(request, timeout=60) as response:
                if byte_range is not None and response.status != 206:
                    raise MirageError(
                        f"server ignored byte range for {url}; refusing full download"
                    )
                return response.read()
        except MirageError:
            raise
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise MirageError(f"failed to download {url}: {last_error}")


def _http_get(url: str) -> bytes:
    return _request(url)


def _http_range(url: str, start: int, end: int) -> tuple[bytes, int]:
    if start < 0 or end < start:
        raise MirageError(f"invalid HTTP byte range: {start}-{end}")
    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": "mirage-runtime/0.1",
    }
    request = urllib.request.Request(url, headers=headers)
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with _URL_OPENER.open(request, timeout=60) as response:
                if response.status != 206:
                    raise MirageError(
                        f"server ignored byte range for {url}; refusing full download"
                    )
                content_range = response.headers.get("Content-Range", "")
                match = _CONTENT_RANGE_PATTERN.fullmatch(content_range)
                if match is None:
                    raise MirageError(
                        f"invalid Content-Range for {url}: {content_range}"
                    )
                actual_start, actual_end, total = (
                    int(value) for value in match.groups()
                )
                if actual_start != start or actual_end != end:
                    raise MirageError(
                        f"server returned unexpected range for {url}: {content_range}"
                    )
                payload = response.read()
                if len(payload) != end - start + 1:
                    raise MirageError(f"short byte-range response for {url}")
                return payload, total
        except MirageError:
            raise
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise MirageError(f"failed to read byte range from {url}: {last_error}")


def _cache_path(cache_dir: Path, url: str, name: str) -> Path:
    return cache_dir / hashlib.sha256(url.encode()).hexdigest() / name


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    temporary.replace(path)


def _cached_get(url: str, cache_dir: Path | None) -> bytes:
    if cache_dir is None:
        return _http_get(url)
    path = _cache_path(cache_dir, url, "full")
    if path.is_file():
        return path.read_bytes()
    payload = _http_get(url)
    _atomic_write(path, payload)
    return payload


def _cached_range(
    url: str, start: int, end: int, cache_dir: Path | None
) -> tuple[bytes, int]:
    if cache_dir is None:
        return _http_range(url, start, end)
    path = _cache_path(cache_dir, url, f"range-{start}-{end}")
    expected = end - start + 1
    if path.is_file():
        raw = path.read_bytes()
        if len(raw) == expected + 8:
            return raw[8:], struct.unpack("<Q", raw[:8])[0]
    payload, total = _http_range(url, start, end)
    _atomic_write(path, struct.pack("<Q", total) + payload)
    return payload, total


def _normalize_endpoint(endpoint: str) -> str:
    parsed = urllib.parse.urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise MirageError(
            "Hugging Face endpoint must be an http(s) origin without credentials, "
            "query, or fragment"
        )
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, path, "", "")
    )


def _resolve_url(
    repo: str,
    revision: str,
    filename: str,
    endpoint: str = _DEFAULT_ENDPOINT,
) -> str:
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        raise MirageError(f"unsafe Hugging Face filename: {filename}")
    encoded_file = "/".join(urllib.parse.quote(part, safe="") for part in path.parts)
    return (
        f"{endpoint}/{repo}/resolve/"
        f"{urllib.parse.quote(revision, safe='')}/{encoded_file}"
    )


def _load_remote_json(
    url: str, kind: str, cache_dir: Path | None
) -> tuple[dict[str, object], bytes]:
    raw = _cached_get(url, cache_dir)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid remote {kind}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise MirageError(f"remote {kind} must be a JSON object")
    return value, raw


def _fetch_header(
    url: str, cache_dir: Path | None
) -> tuple[bytes, dict[str, object], int, int]:
    prefix, total_size = _cached_range(url, 0, 7, cache_dir)
    header_size = struct.unpack("<Q", prefix)[0]
    if header_size <= 1 or header_size > _MAX_HEADER_BYTES:
        raise MirageError(f"invalid remote safetensors header size: {header_size}")
    raw, confirmed_size = _cached_range(url, 0, 7 + header_size, cache_dir)
    if confirmed_size != total_size:
        raise MirageError(f"remote shard size changed while reading {url}")
    try:
        header = json.loads(raw[8:])
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid remote safetensors header: {exc.msg}") from exc
    if not isinstance(header, dict):
        raise MirageError("remote safetensors header must be an object")
    return raw, header, total_size, 8 + header_size


def _router_ranges(
    header: dict[str, object], names: list[str], data_start: int
) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    for name in names:
        if _classify(name)[0] != "router":
            continue
        record = header.get(name)
        offsets = record.get("data_offsets") if isinstance(record, dict) else None
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in offsets
            )
            or offsets[1] <= offsets[0]
        ):
            raise MirageError(f"invalid Router tensor offsets for {name}")
        spans.append((data_start + offsets[0], data_start + offsets[1] - 1))
    if not spans:
        return ()
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 4097:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def inspect_hf_model(
    repo: str,
    revision: str,
    *,
    hash_router: bool = True,
    workers: int = 8,
    cache_dir: Path | None = None,
    endpoint: str = _DEFAULT_ENDPOINT,
) -> ModelInspection:
    """Inspect a pinned public HF model using headers and Router byte ranges."""
    if _REPO_PATTERN.fullmatch(repo) is None:
        raise MirageError(f"invalid Hugging Face repository: {repo}")
    if not revision:
        raise MirageError("Hugging Face revision must be non-empty")
    if workers <= 0 or workers > 32:
        raise MirageError("workers must be between 1 and 32")
    endpoint = _normalize_endpoint(endpoint)
    config_url = _resolve_url(repo, revision, "config.json", endpoint)
    index_url = _resolve_url(
        repo, revision, "model.safetensors.index.json", endpoint
    )
    cache_dir = cache_dir.expanduser().resolve() if cache_dir is not None else None
    _, raw_config = _load_remote_json(config_url, "config", cache_dir)
    index, raw_index = _load_remote_json(index_url, "safetensors index", cache_dir)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise MirageError("remote safetensors index has no weight_map")
    if not all(
        isinstance(name, str) and isinstance(shard, str)
        for name, shard in weight_map.items()
    ):
        raise MirageError("remote weight_map must map strings to strings")
    names_by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        names_by_shard.setdefault(shard, []).append(name)
    shards = tuple(sorted(names_by_shard))

    def fetch(shard: str) -> tuple[str, bytes, dict[str, object], int, int]:
        url = _resolve_url(repo, revision, shard, endpoint)
        raw, header, size, data_start = _fetch_header(url, cache_dir)
        return shard, raw, header, size, data_start

    with ThreadPoolExecutor(max_workers=workers) as executor:
        fetched = tuple(executor.map(fetch, shards))

    with tempfile.TemporaryDirectory(prefix="mirage-hf-inspection-") as raw:
        root = Path(raw)
        (root / "config.json").write_bytes(raw_config)
        (root / "model.safetensors.index.json").write_bytes(raw_index)
        shard_metadata: dict[str, tuple[dict[str, object], int, int]] = {}
        for shard, header_bytes, header, size, data_start in fetched:
            path = root / shard
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                stream.write(header_bytes)
                stream.truncate(size)
            shard_metadata[shard] = (header, size, data_start)

        if hash_router:
            tasks: list[tuple[str, int, int]] = []
            for shard in shards:
                header, _, data_start = shard_metadata[shard]
                tasks.extend(
                    (shard, start, end)
                    for start, end in _router_ranges(
                        header, names_by_shard[shard], data_start
                    )
                )

            def fetch_range(task: tuple[str, int, int]) -> tuple[str, int, bytes]:
                shard, start, end = task
                payload, expected_size = _cached_range(
                    _resolve_url(repo, revision, shard, endpoint),
                    start,
                    end,
                    cache_dir,
                )
                if expected_size != shard_metadata[shard][1]:
                    raise MirageError(f"remote shard size changed: {shard}")
                return shard, start, payload

            with ThreadPoolExecutor(max_workers=workers) as executor:
                ranges = tuple(executor.map(fetch_range, tasks))
            open_files: dict[str, object] = {}
            try:
                for shard, start, payload in ranges:
                    stream = open_files.get(shard)
                    if stream is None:
                        stream = (root / shard).open("r+b")
                        open_files[shard] = stream
                    stream.seek(start)
                    stream.write(payload)
            finally:
                for stream in open_files.values():
                    stream.close()

        result = inspect_model(root, hash_router=hash_router)
    return replace(
        result,
        root=f"hf://{repo}@{revision}",
        model_id=repo,
        revision=revision,
    )
