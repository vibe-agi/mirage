"""Pinned NVIDIA V4.1 NVFP4 metadata admission; no weight verification."""

from __future__ import annotations

import hashlib
import json
import struct
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..model_composition import Nvfp4SourceLock

from ..errors import MirageError
from ..inspection import (
    ModelInspection, TensorRecord, TensorCategorySummary, DTypeSummary,
    _CATEGORY_ORDER, _DTYPE_BITS, _classify, _tensor_location,
)
from ..model import ExpertKey
from .deepseek_fp4 import DeepseekFp4ExpertSource

MODEL_ID = 'nvidia/DeepSeek-V4.1-Flash-NVFP4'
REVISION = '3431dde3247c13b5957f682b1e3c6fcae2566079'
CONFIG_CANONICAL_SHA256 = '49af5b8b04f4659c7e82dfdcb3cd7335a23732bba5f53d03d991241ac39201df'
QUANTIZATION_METADATA_SHA256 = '8c62df3e948e38583753234c80ded6d05ba574a571acb4290103c2beab9a67a2'
DECLARED_BYTES = 510_286_023_000
OBSERVED_BYTES = 527_273_322_840
MAX_HEADER_BYTES = 8 * 1024 * 1024
SOURCE_INVENTORY_SHA256 = '93b2b435522b32ce4e0304eacbf6dda2f94eb544ada87281e79419270a7f3719'
# Pins from the lossless public-source fixture, never from a caller's receipt.
ORIGINAL_INDEX_SHA256 = '050c4552828f5a7160823fab529d0fa7a8c02651d1e8c9d85eed20017357faa0'
NORMALIZED_INDEX_SHA256 = '72d42cf4c3dd8c7e605331602b92437a26efaeab49765887963a83e052944139'
SOURCE_LAYOUT_SHA256 = 'a2db4ab54f8015ab8fb8a17d420dffad0a9b19d5fc6fd50b12c6fb0c47432840'
SHARD_HEADERS_SHA256 = {'model-00001-of-00048.safetensors': '2a181b0038d7f870193f4cd1df5fc33626afcc45bfb82b41af6fd43aca447b4f',
 'model-00002-of-00048.safetensors': 'd12e3fdffd1199b504f628efad3ffe194a04365beed1234be196c42952af5101',
 'model-00003-of-00048.safetensors': '4077f4877098c114551072414292130c526212357ff90865286773b8afa648ee',
 'model-00004-of-00048.safetensors': '4e1499c9f3ab7fcc89aacc4d5a4bd4583bbfafe5e0745b19f99073d71b696ece',
 'model-00005-of-00048.safetensors': '4d9f437d20360d796c06b4efb55d093367362c517f8a7f45ea50ba06a267ec1a',
 'model-00006-of-00048.safetensors': 'e2d73979b1d19bbba1da08dbcffea8c946b7d75d9678e531014f968a49a55380',
 'model-00007-of-00048.safetensors': 'e6b9419a534bbad3e1360c3ef5b73947e901fac30840344f86ed9be7e887b00a',
 'model-00008-of-00048.safetensors': '8ee26e03c54f6af73c37b7329a263b4e8888d2762c61db4a7e6bb8a8efbd98ca',
 'model-00009-of-00048.safetensors': 'c033a32de3f9335de36560fb0f302f62f1f93d1db4bf7c94ff4e4acef97e0a77',
 'model-00010-of-00048.safetensors': '6ff48a5f6e7b722163e405fa5a06c77768af8a878366e36824da0d241ddd6064',
 'model-00011-of-00048.safetensors': 'b3600dfe3c02e03f42d490643edd0edea3b7acc1996a63482071503a6011c799',
 'model-00012-of-00048.safetensors': '4f8831612d0ba1fba068c9275c3f9f4f8daadd7eb318a489df7d49778e9b4a64',
 'model-00013-of-00048.safetensors': '8d298f80d5fb70035fed5395cbaba798856bf7745256648f3f53f9b75a3703c9',
 'model-00014-of-00048.safetensors': 'ad97074a5de944963432e9ad74d38a68eed97f84ab989605e7a95f5c5785d6dc',
 'model-00015-of-00048.safetensors': '9ee9f7b93a2fc2a56ff3b9a1a6e93c33a1fc0a94036a5dc04bc4a9ca3da85b19',
 'model-00016-of-00048.safetensors': '7274d094f9f51dd50a3ddb641c030063dfd46122d34d8b6fa3dc61729db2d295',
 'model-00017-of-00048.safetensors': '98c0c80cbf063a030d7a720ac9cb69bbe63bc78ee400593e3ed5d38bfbf4d8d9',
 'model-00018-of-00048.safetensors': '0a5ccfe96916aa3a5d2fd0d0a2e6e75ca184dc5b6266c0d0dce938a24f857768',
 'model-00019-of-00048.safetensors': '6371680abb8eebd21834c25634e2199a57d8f7913d79bef3bafa13a69ece2743',
 'model-00020-of-00048.safetensors': '4cd602a997ddcfcddabf493d4ed555b842150acb46d3d4df7ef15a3acf119223',
 'model-00021-of-00048.safetensors': 'e6fe7bcd03964bc8495ea67216b2aa53bb9e4dbf1fa1157b989236d5cd6014cf',
 'model-00022-of-00048.safetensors': '1bde41f7f5dff36063247768777fc80b95fc2537c32a98e3a79a304d58b8fa42',
 'model-00023-of-00048.safetensors': '638a86dfbb3ab9833e7a0d25c03c2e0cb7857a62eb71e97a767747a38d53dbd0',
 'model-00024-of-00048.safetensors': '057b05e32aab4c3c36fdb77dc61f21a9d0dd9ae8ed7dc82c3bec9871113335e1',
 'model-00025-of-00048.safetensors': '116e708f16c1507298638b4cb122de7a8bd2650179f3b03b2ab8ae06e7b8f945',
 'model-00026-of-00048.safetensors': 'aaf3913f07898c77eb7723ad2ba59b506b7278c995e22fdae4d8a8f4fb879e82',
 'model-00027-of-00048.safetensors': '27885ad7d0aa7cd696368a48b00dd05699e10c415006b94f2cccfb27db9dfcea',
 'model-00028-of-00048.safetensors': '42a1546d4839cf772ed720a4e336d85efdcfb9fc2c7554dd890a87b9562e797c',
 'model-00029-of-00048.safetensors': '9614540161a78faca294b4f3d2eaa8684d221b40fcd61ba2afc8d19f86fe1cea',
 'model-00030-of-00048.safetensors': 'b327ae8c86c81e6c53fc169b4d13b2ce303c6069e0f41eddcb900f31cc7aa7ad',
 'model-00031-of-00048.safetensors': 'ec5594a90eac9a574dc15e5a0510ef643c0f132e997e001cb0699735dfc686a2',
 'model-00032-of-00048.safetensors': '6a4ad2a7c1a6566154618d38f09be6d303bf6be45cfce336cbd73b1eebdf462e',
 'model-00033-of-00048.safetensors': '139ece9677add3b6e04b65c3e12ee1a9a492abc0f95a1369ab4b67d4779406b4',
 'model-00034-of-00048.safetensors': '257e11b483fcfea65b2eafb1062887a86969f4dec1367a26d5d784f6cd999290',
 'model-00035-of-00048.safetensors': 'e40df0e45240dbbf8be99598225c7933656abd84450daa67e7f2271497543fff',
 'model-00036-of-00048.safetensors': 'aa58771fbca585a55f7b775746c0822acbe96a0e672e5ffc898d525100a8ab26',
 'model-00037-of-00048.safetensors': 'c1961bbb867139c3a7cfe65ceb0bb88f53c30098f432001803de25897e0dacb4',
 'model-00038-of-00048.safetensors': '76395664d6be10c42f6cbf564be1c9322b1ddac9dc1d58777a23f75fc6e643c1',
 'model-00039-of-00048.safetensors': 'b8abb189a72a305c5cd9b53e8a3e4dbff416fcdce8fb5f40f9061b1cb1fae970',
 'model-00040-of-00048.safetensors': 'fc600c30a5c39dcbebce06ccad0417d68e1b44b33c97a4b274877ea5df7d4abc',
 'model-00041-of-00048.safetensors': '1fb5c9ae3de78b008b84cc5ec8667c6a902a340ce7cab91f2e0a626bf60b8c31',
 'model-00042-of-00048.safetensors': '1e49b2e70d1e235024947ea1275dbff50a01929d27ca1ea03feca78e7237fd51',
 'model-00043-of-00048.safetensors': '9c6d4d664cfd377322e7c1cb1ed248ff1aea586d6f83373f6b5b36d9f7cc1d54',
 'model-00044-of-00048.safetensors': 'bcfa221d7a325e0a910e262d782c0e97bd5e5b7cbde6c9b480bb88ab7c23a36e',
 'model-00045-of-00048.safetensors': 'c8f2cad66c6387793b335cbc10231661b61f2ec7a8c814bccb8d6ae418200675',
 'model-00046-of-00048.safetensors': '1baad4e59ff44a15727f0c294d015da70a90502fd5d1e844c1c0939a8194793e',
 'model-00047-of-00048.safetensors': 'c813d079479bd4d5a66a04a80ce3922093511f06c5633e78fa85722db860340c',
 'model-00048-of-00048.safetensors': '4d329513cd9d5d040446194d8b163c38b42a441092f1e2880bf1ade047cbba67'}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise MirageError('NVFP4 metadata must contain finite JSON') from exc


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise MirageError(f'NVFP4 JSON contains duplicate name: {name}')
        result[name] = value
    return result


def _json(raw: bytes, kind: str) -> dict:
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, UnicodeDecodeError) as exc:
        raise MirageError(f'invalid NVFP4 {kind} JSON') from exc
    if type(value) is not dict:
        raise MirageError(f'NVFP4 {kind} must be an object')
    return value


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise MirageError(f'cannot read NVFP4 metadata: {path}') from exc


def _safe_shard(name: object) -> str:
    if (type(name) is not str or not name or Path(name).name != name
            or '/' in name or '\\' in name or not name.endswith('.safetensors')):
        raise MirageError('NVFP4 index contains an unsafe shard name')
    return name


def _inventory_sha256(inspection: ModelInspection) -> str:
    value = inspection.to_dict(include_experts=True, include_tensors=True)
    for name in ('root', 'model_id', 'revision', 'layout_sha256',
                 'router_content_sha256', 'warnings'):
        value.pop(name)
    # to_dict's shard summary alone does not bind individual file extents.
    value['shard_file_bytes'] = inspection.shard_file_bytes
    return _sha(_canonical(value))


@dataclass(frozen=True)
class Nvfp4IndexAudit:
    model_id: str
    revision: str
    original_index_sha256: str
    normalized_index_sha256: str
    source_layout_sha256: str
    declared_bytes: int
    observed_bytes: int
    shard_headers_sha256: dict[str, str]
    # The generic layout digest omits offsets; this binds the complete inventory.
    inspection_inventory_sha256: str


@dataclass(frozen=True)
class DeepseekV41Nvfp4ExpertContract:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_experts: int
    top_k: int
    swiglu_limit: float
    source_tensors: tuple[DeepseekFp4ExpertSource, ...]
    config_canonical_sha256: str
    source_layout_sha256: str
    quantization_metadata_sha256: str


# Public spelling used by the complete V4.1 contract.  Keeping the source
# admission implementation here avoids making the generic adapter aware of
# NVIDIA's metadata files.
DeepseekV41Nvfp4ExpertContract.__module__ = __name__


def inspect_deepseek_v41_nvfp4(config: dict, inspection: ModelInspection, *,
                               hf_quant_config: dict, source_lock: Nvfp4SourceLock | None = None) -> 'DeepseekV41Contract':
    """Admit the complete V4.1 family with the native NVFP4 expert contract."""
    from .deepseek_v41 import _inspect_deepseek_v41_with_expert
    expert = inspect_deepseek_v41_nvfp4_experts(config, inspection,
                                                hf_quant_config=hf_quant_config, source_lock=source_lock)
    return _inspect_deepseek_v41_with_expert(config, inspection, expert)


def collect_nvfp4_expert_grid(
    inspection: ModelInspection, hidden: int, intermediate: int,
    layers: int, experts: int,
) -> tuple[DeepseekFp4ExpertSource, ...]:
    """Validate physical operands independently of production source admission."""
    if any(type(v) is not int or v <= 0 for v in (hidden, intermediate, layers, experts)):
        raise MirageError('NVFP4 Expert dimensions must be positive integers')
    if hidden % 16 or intermediate % 16:
        raise MirageError('NVFP4 Expert dimensions must use group16')
    inventory = [t for t in inspection.tensor_records if t.category == 'routed_expert']
    records = {tensor.name: tensor for tensor in inventory}
    if len(records) != len(inventory) or len(records) != 12 * layers * experts:
        raise MirageError('NVFP4 routed Expert inventory is incomplete or duplicated')
    sources, expected_bytes = [], {}
    for layer in range(layers):
        for expert in range(experts):
            key = ExpertKey(layer, expert)
            for projection, rows, columns in (
                ('w1', intermediate, hidden), ('w2', hidden, intermediate),
                ('w3', intermediate, hidden),
            ):
                for kind, dtype, shape, size in (
                    ('weight', 'U8', (rows, columns // 2), rows * columns // 2),
                    ('weight_scale', 'F8_E4M3', (rows, columns // 16), rows * columns // 16),
                    ('weight_scale_2', 'F32', (), 4), ('input_scale', 'F32', (), 4),
                ):
                    name = f'layers.{layer}.ffn.experts.{expert}.{projection}.{kind}'
                    tensor = records.pop(name, None)
                    if (tensor is None or tensor.dtype != dtype or tensor.shape != shape
                            or tensor.storage_bytes != size or tensor.expert != key):
                        raise MirageError(f'NVFP4 Expert operand differs: {name}')
                    sources.append(DeepseekFp4ExpertSource(f'{projection}.{kind}', key, tensor))
                    expected_bytes[key] = expected_bytes.get(key, 0) + size
    category = inspection.category('routed_expert')
    if (records or inspection.expert_resident_bytes != expected_bytes
            or category.tensor_count != len(sources)
            or category.storage_bytes != sum(expected_bytes.values())):
        raise MirageError('NVFP4 Expert inventory summary differs')
    return tuple(sources)


def inspect_deepseek_v41_nvfp4_experts(
    config: dict, inspection: ModelInspection, *, hf_quant_config: dict,
    source_lock: Nvfp4SourceLock | None = None,
) -> DeepseekV41Nvfp4ExpertContract:
    """Admit only the pinned 40 x 384 production source contract."""
    if type(config) is not dict or type(hf_quant_config) is not dict or not isinstance(inspection, ModelInspection):
        raise MirageError('NVFP4 admission requires config, quant metadata and inspection')
    if source_lock is not None:
        validate_nvfp4_profile(config, hf_quant_config)
        if (_sha(_canonical(config)) != source_lock.config_sha256 or
                _sha(_canonical(hf_quant_config)) != source_lock.quantization_metadata_sha256):
            raise MirageError('NVFP4 config/quantization differs from selected lock')
        audit = source_lock.audit
        if (inspection.model_id != source_lock.model_id or inspection.revision != source_lock.revision
                or inspection.layout_sha256 != source_lock.normalized_layout_sha256
                or inspection.indexed_storage_bytes != audit.observed_bytes
                or inspection.observed_storage_bytes != audit.observed_bytes
                or _inventory_sha256(replace(inspection,indexed_storage_bytes=audit.declared_bytes)) != audit.inspection_inventory_sha256):
            raise MirageError('NVFP4 inspection differs from selected source lock')
        sources = collect_nvfp4_expert_grid(inspection,5120,2304,40,384)
        return DeepseekV41Nvfp4ExpertContract(5120,2304,40,384,6,10.0,sources,
            source_lock.config_sha256,inspection.layout_sha256,source_lock.quantization_metadata_sha256)
    if _sha(_canonical(config)) != CONFIG_CANONICAL_SHA256:
        raise MirageError('NVFP4 config differs from the pinned source')
    if _sha(_canonical(hf_quant_config)) != QUANTIZATION_METADATA_SHA256:
        raise MirageError('NVFP4 quantization metadata differs from the pinned source')
    expected = {'schema_version': 1, 'model_id': MODEL_ID, 'revision': REVISION,
                'architectures': ('DeepseekV41ForCausalLM',), 'model_type': 'deepseek_v41',
                'quant_method': 'fp8', 'hidden_layers': 40, 'routed_experts': 384,
                'experts_per_token': 6}
    for name, value in expected.items():
        actual = getattr(inspection, name)
        if type(actual) is not type(value) or actual != value:
            raise MirageError(f'NVFP4 inspection {name} differs from pinned config')
    normalized_layout = _normalized_layout(SOURCE_LAYOUT_SHA256, NORMALIZED_INDEX_SHA256)
    if (inspection.layout_sha256 != normalized_layout
            or inspection.indexed_storage_bytes != OBSERVED_BYTES
            or inspection.observed_storage_bytes != OBSERVED_BYTES
            or _inventory_sha256(replace(inspection, indexed_storage_bytes=DECLARED_BYTES)) != SOURCE_INVENTORY_SHA256):
        raise MirageError('NVFP4 production admission requires its audited corrected inspection')
    sources = collect_nvfp4_expert_grid(inspection, 5120, 2304, 40, 384)
    return DeepseekV41Nvfp4ExpertContract(
        5120, 2304, 40, 384, 6, 10.0, sources, CONFIG_CANONICAL_SHA256,
        inspection.layout_sha256, QUANTIZATION_METADATA_SHA256,
    )


def _scan(root: Path, *, model_id: str, revision: str):
    """Read only config/index/header bytes; metadata receipts are not payloads."""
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
    warnings = ('NVFP4 metadata-only audit; weight contents and scalar finiteness are unverified',)
    inspection = ModelInspection(
        1, str(root), model_id, revision, tuple(config.get('architectures', [])),
        config.get('model_type', ''), config.get('quantization_config', {}).get('quant_method', ''),
        config.get('quantization_config', {}).get('scope', ''), layers,
        text.get('n_routed_experts'), text.get('num_experts_per_tok'), len(weight_map),
        metadata['total_size'], observed, digest.hexdigest(), '', tuple(summaries),
        dict(expert_bytes), shard_files, tuple(sorted(records, key=lambda r: r.name)), warnings,
    )
    corrected = dict(index); corrected['metadata'] = dict(metadata, total_size=observed)
    audit = Nvfp4IndexAudit(model_id, revision, _sha(raw_index), _sha(_canonical(corrected)),
        inspection.layout_sha256, metadata['total_size'], observed, headers,
        _inventory_sha256(inspection))
    return inspection, audit, config


def _known_correction(audit: Nvfp4IndexAudit) -> bool:
    return (audit.model_id == MODEL_ID and audit.revision == REVISION
        and audit.original_index_sha256 == ORIGINAL_INDEX_SHA256
        and audit.normalized_index_sha256 == NORMALIZED_INDEX_SHA256
        and audit.source_layout_sha256 == SOURCE_LAYOUT_SHA256
        and audit.shard_headers_sha256 == SHARD_HEADERS_SHA256
        and audit.declared_bytes == DECLARED_BYTES and audit.observed_bytes == OBSERVED_BYTES
        and audit.observed_bytes - audit.declared_bytes == 16_987_299_840)


def audit_nvfp4_index(root: Path, *, model_id: str, revision: str, source_lock: Nvfp4SourceLock | None = None) -> Nvfp4IndexAudit:
    """Audit full index/header closure without reading any tensor payload."""
    _, audit, config = _scan(root, model_id=model_id, revision=revision)
    if source_lock is not None:
        from dataclasses import asdict
        if (model_id != source_lock.model_id or revision != source_lock.revision
                or asdict(audit) != source_lock.audit.to_dict()):
            raise MirageError('NVFP4 audit differs from selected lock')
        quant = _json(_read(root / 'hf_quant_config.json'), 'quantization metadata')
        validate_nvfp4_profile(config,quant)
        if (_sha(_canonical(config)) != source_lock.config_sha256 or
                _sha(_canonical(quant)) != source_lock.quantization_metadata_sha256):
            raise MirageError('NVFP4 source metadata differs from selected lock')
        return audit
    if audit.declared_bytes != audit.observed_bytes and not _known_correction(audit):
        raise MirageError('unpinned or unexplained NVFP4 index total_size mismatch')
    if model_id == MODEL_ID:
        if revision != REVISION or _sha(_canonical(config)) != CONFIG_CANONICAL_SHA256 or not _known_correction(audit):
            raise MirageError('NVFP4 metadata differs from the pinned public source')
        quant = _json(_read(root / 'hf_quant_config.json'), 'quantization metadata')
        if _sha(_canonical(quant)) != QUANTIZATION_METADATA_SHA256:
            raise MirageError('NVFP4 quantization metadata differs from the pinned source')
    return audit


def _metadata_inspection(root: Path, *, model_id: str, revision: str) -> ModelInspection:
    """Internal header-only inspection for frozen metadata and the audit CLI."""
    inspection, _, _ = _scan(root, model_id=model_id, revision=revision)
    return inspection


def _normalized_layout(source_layout: str, normalized_index: str) -> str:
    return _sha(b'mirage.nvfp4.corrected-index.v1\0' + source_layout.encode()
                + b'\0' + normalized_index.encode())


def normalized_nvfp4_inspection(inspection: ModelInspection, audit: Nvfp4IndexAudit, *, source_lock: Nvfp4SourceLock | None = None) -> ModelInspection:
    """Bind the corrected inventory to the original source; preserve raw files."""
    if not isinstance(inspection, ModelInspection) or not isinstance(audit, Nvfp4IndexAudit):
        raise MirageError('NVFP4 normalization requires an inspection and audit')
    if (inspection.model_id != audit.model_id or inspection.revision != audit.revision
            or inspection.layout_sha256 != audit.source_layout_sha256
            or inspection.indexed_storage_bytes != audit.declared_bytes
            or inspection.observed_storage_bytes != audit.observed_bytes
            or _inventory_sha256(inspection) != audit.inspection_inventory_sha256):
        raise MirageError('NVFP4 inspection does not match its audited source inventory')
    if source_lock is not None:
        from dataclasses import asdict
        if asdict(audit) != source_lock.audit.to_dict():
            raise MirageError('NVFP4 correction differs from selected source lock')
    if audit.declared_bytes == audit.observed_bytes:
        return inspection
    if source_lock is None and not _known_correction(audit):
        raise MirageError('unpinned or unexplained NVFP4 correction')
    provenance = (f'NVFP4 metadata-only index correction: original_index_sha256={audit.original_index_sha256}; '
        f'normalized_index_sha256={audit.normalized_index_sha256}; '
        f'source_layout_sha256={audit.source_layout_sha256}; '
        f'shard_headers_sha256={_sha(_canonical(audit.shard_headers_sha256))}; '
        f'declared_bytes={audit.declared_bytes}; observed_bytes={audit.observed_bytes}; '
        'weight contents and scalar finiteness are unverified')
    return replace(inspection, indexed_storage_bytes=audit.observed_bytes,
                   layout_sha256=_normalized_layout(audit.source_layout_sha256, audit.normalized_index_sha256),
                   warnings=inspection.warnings + (provenance,))


def validate_nvfp4_profile(config: dict, quant: dict) -> None:
    """Compare every semantic field; only named provenance metadata may differ."""
    root = Path(__file__).with_name('profiles')
    expected_config = _json(_read(root/'deepseek_v41_nvfp4_config.json'),'registered config')
    expected_quant = _json(_read(root/'deepseek_v41_nvfp4_quant.json'),'registered quantization')
    def semantics(value, *, config=False):
        result = _json(_canonical(value),'profile')
        if config:
            for name in ('_name_or_path','_commit_hash','transformers_version'):
                result.pop(name,None)
            if isinstance(result.get('quantization_config'),dict):
                result['quantization_config'].pop('producer',None)
        else:
            result.pop('producer',None)
        return result
    if _canonical(semantics(config,config=True)) != _canonical(semantics(expected_config,config=True)):
        raise MirageError('unsupported NVFP4 semantic config profile')
    if _canonical(semantics(quant)) != _canonical(semantics(expected_quant)):
        raise MirageError('unsupported NVFP4 quantization profile')
