"""Bounded, public HTTP Range audit of pinned NVFP4 metadata, never weights."""
from __future__ import annotations

import argparse
import json
import re
import struct
import tempfile
from http.client import HTTPException
from dataclasses import asdict
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from mirage.adapters.deepseek_v41_nvfp4 import (
    MODEL_ID, REVISION, MAX_HEADER_BYTES, QUANTIZATION_METADATA_SHA256,
    _canonical, _json, _sha, _safe_shard, audit_nvfp4_index,
    normalized_nvfp4_inspection, _metadata_inspection,
)
from mirage.errors import MirageError

MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_CONFIG_BYTES = 1024 * 1024


def _range(url: str, start: int, end: int) -> tuple[bytes, int]:
    """Require an exact 206 response, limiting even an oversized response body."""
    if type(start) is not int or type(end) is not int or start < 0 or end < start or end-start+1 > MAX_HEADER_BYTES:
        raise MirageError('invalid or excessive NVFP4 HTTP Range')
    request = Request(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
    try:
        with urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise MirageError('NVFP4 header request requires HTTP 206')
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if (match is None or int(match[1]) != start or int(match[2]) != end
                    or int(match[3]) <= end):
                raise MirageError('NVFP4 HTTP Content-Range differs from the exact request')
            if response.headers.get('Content-Encoding', 'identity') != 'identity':
                raise MirageError('encoded NVFP4 HTTP Range response is unsupported')
            size = end - start + 1
            length = response.headers.get('Content-Length')
            if length is not None and length != str(size):
                raise MirageError('NVFP4 HTTP range content length differs')
            raw = response.read(size + 1)
            if len(raw) != size:
                raise MirageError('NVFP4 HTTP range body length differs')
            return raw, int(match[3])
    except (URLError, OSError, HTTPException) as exc:
        raise MirageError(f'cannot fetch NVFP4 public header: {url}') from exc


def _object(url: str, limit: int) -> bytes:
    try:
        with urlopen(Request(url, headers={'Accept-Encoding': 'identity'}), timeout=60) as response:
            if response.status != 200:
                raise MirageError('NVFP4 metadata request requires HTTP 200')
            length = response.headers.get('Content-Length')
            if length is not None and (not length.isdigit() or int(length) > limit):
                raise MirageError('NVFP4 metadata response exceeds bounds')
            raw = response.read(limit + 1)
            if len(raw) > limit:
                raise MirageError('NVFP4 metadata response exceeds bounds')
            _json(raw, 'remote metadata')
            return raw
    except (URLError, OSError, HTTPException) as exc:
        raise MirageError(f'cannot fetch NVFP4 public metadata: {url}') from exc


def _download_metadata(source: str, root: Path) -> None:
    source = source.rstrip('/')
    for name, limit in [('config.json', MAX_CONFIG_BYTES),
                        ('hf_quant_config.json', MAX_CONFIG_BYTES),
                        ('model.safetensors.index.json', MAX_INDEX_BYTES)]:
        (root / name).write_bytes(_object(f'{source}/{name}', limit))
    quant = _json((root / 'hf_quant_config.json').read_bytes(), 'quantization')
    if _sha(_canonical(quant)) != QUANTIZATION_METADATA_SHA256:
        raise MirageError('NVFP4 remote quantization metadata differs from pinned source')
    index = _json((root / 'model.safetensors.index.json').read_bytes(), 'index')
    weight_map = index.get('weight_map')
    if type(weight_map) is not dict or not weight_map:
        raise MirageError('NVFP4 remote index has no tensor mapping')
    shard_files, header_hashes = {}, {}
    (root / 'headers').mkdir()
    for shard in sorted({_safe_shard(value) for value in weight_map.values()}):
        url = f'{source}/{shard}'
        prefix, total = _range(url, 0, 7)
        size = struct.unpack('<Q', prefix)[0]
        if not 0 < size <= MAX_HEADER_BYTES or 8 + size > total:
            raise MirageError('NVFP4 remote header exceeds 8 MiB or file extent')
        raw, next_total = _range(url, 8, 7 + size)
        if total != next_total:
            raise MirageError('NVFP4 remote shard extent changed between requests')
        _json(raw, 'remote shard header')
        (root / 'headers' / f'{shard}.header.json').write_bytes(raw)
        shard_files[shard] = total; header_hashes[shard] = _sha(raw)
    (root / 'receipt.json').write_text(json.dumps({'shard_file_bytes': shard_files,
        'shard_headers_sha256': header_hashes, 'metadata_only': True}, sort_keys=True))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='local snapshot or pinned public resolve URL')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument("--composition-lock",type=Path)
    args = parser.parse_args(argv)
    from mirage.model_composition import load_composition_lock
    source_lock = load_composition_lock(args.composition_lock).source if args.composition_lock else None
    model_id,revision = (source_lock.model_id,source_lock.revision) if source_lock else (MODEL_ID,REVISION)
    try:
        with tempfile.TemporaryDirectory(prefix='mirage-nvfp4-metadata-') as temporary:
            if args.source.startswith(('https://', 'http://')):
                if source_lock is not None:
                    raise MirageError('composition audit requires a complete local snapshot')
                root = Path(temporary); _download_metadata(args.source, root)
            else:
                root = Path(args.source)
            audit = audit_nvfp4_index(root, model_id=model_id, revision=revision,source_lock=source_lock)
            inspection = normalized_nvfp4_inspection(
                _metadata_inspection(root, model_id=model_id, revision=revision), audit,source_lock=source_lock)
            protected = {root/name for name in ('config.json', 'hf_quant_config.json',
                         'model.safetensors.index.json', 'receipt.json')}
            protected.update(root/name for name in inspection.shard_file_bytes)
            protected.update(root/'headers'/f'{name}.header.json' for name in inspection.shard_file_bytes)
            if args.output.resolve() in {path.resolve() for path in protected}:
                raise MirageError('NVFP4 audit output would overwrite source metadata or a shard')
            receipt = dict(asdict(audit), schema_version=1, source=args.source,
                metadata_only=True, payload_verified=False,
                normalized_layout_sha256=inspection.layout_sha256,
                derivation=list(inspection.warnings))
            if source_lock is not None:
                receipt.update(source_lock_sha256=source_lock.source_sha256,
                               source_authority='adopted-local-bytes')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    except MirageError as exc:
        parser.exit(1, f'NVFP4 source audit failed: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
