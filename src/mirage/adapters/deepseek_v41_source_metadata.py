"""Private shared V4.1 index/header scanner; no payload or receipt authority."""
from __future__ import annotations
import hashlib
import json
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from ..errors import MirageError
from ..inspection import (ModelInspection, TensorRecord, TensorCategorySummary, DTypeSummary,
    _CATEGORY_ORDER, _DTYPE_BITS, _classify, _tensor_location)

@dataclass(frozen=True)
class SourceMetadataAudit:
    model_id: str
    revision: str
    original_index_sha256: str
    normalized_index_sha256: str
    source_layout_sha256: str
    declared_bytes: int
    observed_bytes: int
    shard_headers_sha256: dict[str, str]
    inspection_inventory_sha256: str

def scan_source_metadata(root: Path, *, model_id: str, revision: str, native: bool = False):
    """Read only config/index/header bytes; metadata receipts are not payloads."""
    # The two closed source variants share one extent/inventory algorithm.
    from .deepseek_v41_nvfp4 import (
        _read, _json, _safe_shard, _sha, _canonical, _inventory_sha256,
        MAX_HEADER_BYTES, MODEL_ID, REVISION,
    )
    root = root.expanduser().resolve()
    raw_config = _read(root / 'config.json'); config = _json(raw_config, 'config')
    raw_index = _read(root / 'model.safetensors.index.json'); index = _json(raw_index, 'index')
    weight_map = index.get('weight_map')
    metadata = index.get('metadata')
    if (type(weight_map) is not dict or not weight_map or type(metadata) is not dict
            or type(metadata.get('total_size')) is not int or metadata['total_size'] < 0):
        raise MirageError('NVFP4 index requires weight_map and integer total_size')
    by_shard = defaultdict(set)
    for name, shard in weight_map.items():
        if type(name) is not str or not name or name == '__metadata__':
            raise MirageError('NVFP4 weight_map contains an invalid tensor name')
        by_shard[_safe_shard(shard)].add(name)
    metadata_only = (root / 'headers').is_dir()
    if native and (root / 'headers').exists():
        raise MirageError('metadata-only evidence cannot verify native payloads')
    receipt = _json(_read(root / 'receipt.json'), 'receipt') if metadata_only else {}
    file_sizes = receipt.get('shard_file_bytes', {})
    if type(file_sizes) is not dict:
        raise MirageError('NVFP4 receipt shard extents must be a mapping')
    if metadata_only and (model_id != MODEL_ID or revision != REVISION):
        raise MirageError('metadata-only NVFP4 evidence requires pinned source identity')
    if (type(config.get('text_config')) is not dict
            or type(config.get('quantization_config')) is not dict
            or type(config.get('architectures')) is not list
            or any(type(name) is not str for name in config['architectures'])):
        raise MirageError('NVFP4 config has invalid architecture/quantization/topology metadata')
    layers = config['text_config'].get('num_hidden_layers')
    if type(layers) is not int or layers <= 0:
        raise MirageError('NVFP4 config has invalid layer count')
    digest = hashlib.sha256(raw_config + b'\0' + raw_index)
    headers, shard_files, records = {}, {}, []
    categories = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    expert_bytes = defaultdict(int)
    for shard in sorted(by_shard):
        path = root / shard
        if metadata_only:
            raw_header = _read(root / 'headers' / f'{shard}.header.json')
            file_size = file_sizes.get(shard)
            if type(file_size) is not int or file_size <= 8:
                raise MirageError('NVFP4 header receipt has no valid shard file extent')
            data_start = 8 + len(raw_header)
        else:
            try:
                file_size = path.stat().st_size
                with path.open('rb') as stream:
                    prefix = stream.read(8)
                    if len(prefix) != 8:
                        raise MirageError('truncated NVFP4 shard prefix')
                    size = struct.unpack('<Q', prefix)[0]
                    if not 0 < size <= MAX_HEADER_BYTES or size + 8 > file_size:
                        raise MirageError('NVFP4 shard header exceeds bounds')
                    raw_header = stream.read(size)
                    if len(raw_header) != size:
                        raise MirageError('truncated NVFP4 shard header')
                data_start = 8 + size
            except OSError as exc:
                raise MirageError(f'cannot read NVFP4 shard header: {path}') from exc
        if not 0 < len(raw_header) <= MAX_HEADER_BYTES:
            raise MirageError('NVFP4 shard header exceeds 8 MiB')
        header = _json(raw_header, 'shard header')
        if set(header) - {'__metadata__'} != by_shard[shard]:
            raise MirageError('NVFP4 index/header tensor name closure differs')
        headers[shard] = _sha(raw_header); shard_files[shard] = file_size
        digest.update(shard.encode() + b'\0' + str(file_size).encode() + b'\0')
        locations = []
        for name in sorted(by_shard[shard]):
            item = _tensor_location(name, path, data_start, file_size, header[name])
            if item.dtype not in _DTYPE_BITS:
                raise MirageError(f'unsupported NVFP4 source dtype: {item.dtype}')
            locations.append(item)
            digest.update(name.encode() + b'\0' + item.dtype.encode() + b'\0')
            digest.update(json.dumps(item.shape, separators=(',', ':')).encode() + b'\0')
            digest.update(str(item.storage_bytes).encode() + b'\0')
            category, expert = _classify(name, layers)
            records.append(TensorRecord(name, shard, item.absolute_offset,
                item.storage_bytes, item.dtype, item.shape, category, expert))
            stats = categories[category][item.dtype]
            stats[0] += 1; stats[1] += item.storage_bytes
            if expert is not None: expert_bytes[expert] += item.storage_bytes
        cursor = data_start
        for item in sorted(locations, key=lambda item: item.absolute_offset):
            if item.absolute_offset != cursor:
                raise MirageError('NVFP4 shard ranges have a gap or overlap')
            cursor += item.storage_bytes
        if cursor != file_size:
            raise MirageError('NVFP4 shard ranges do not close the file extent')
    if metadata_only and set(file_sizes) != set(shard_files):
        raise MirageError('NVFP4 receipt shard inventory differs')
    summaries = []
    for category in _CATEGORY_ORDER:
        dtypes = tuple(DTypeSummary(dtype, n, size)
                       for dtype, (n, size) in sorted(categories[category].items()))
        summaries.append(TensorCategorySummary(category, sum(d.tensor_count for d in dtypes),
                         sum(d.storage_bytes for d in dtypes), dtypes))
    text = config.get('text_config', {})
    observed = sum(r.storage_bytes for r in records)
    warnings = () if native else ('NVFP4 metadata-only audit; weight contents and scalar finiteness are unverified',)
    inspection = ModelInspection(
        1, str(root), model_id, revision, tuple(config.get('architectures', [])),
        config.get('model_type', ''), config.get('quantization_config', {}).get('quant_method', ''),
        config.get('quantization_config', {}).get('scope', ''), layers,
        text.get('n_routed_experts'), text.get('num_experts_per_tok'), len(weight_map),
        metadata['total_size'], observed, digest.hexdigest(), '', tuple(summaries),
        dict(expert_bytes), shard_files, tuple(sorted(records, key=lambda r: r.name)), warnings,
    )
    corrected = dict(index); corrected['metadata'] = dict(metadata, total_size=observed)
    audit = SourceMetadataAudit(model_id, revision, _sha(raw_index), _sha(_canonical(corrected)),
        inspection.layout_sha256, metadata['total_size'], observed, headers,
        _inventory_sha256(inspection))
    return inspection, audit, config
