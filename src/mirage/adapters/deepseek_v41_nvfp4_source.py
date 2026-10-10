"""Installable full-byte NVFP4 source verification for explicit composition locks."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
import stat

from ..errors import MirageError
from ..io_reader import BufferedPreadReader, LocalFileIdentity
from ..model_composition import (
    Nvfp4SourceLock, source_receipt, source_receipt_bytes, verify_source_files,
)
from . import deepseek_v41_nvfp4 as nv
from .deepseek_v41_nvfp4_pack import _scalar

METADATA_WARNING = 'NVFP4 metadata-only audit; weight contents and scalar finiteness are unverified'


def _require(value, reason):
    if not value:
        raise MirageError(reason)


def _identity(path):
    try:
        info = path.lstat()
    except OSError as exc:
        raise MirageError(f'missing source/stage file: {path}') from exc
    _require(stat.S_ISREG(info.st_mode), f'file must be ordinary and not a symlink: {path}')
    return LocalFileIdentity.from_stat(info)


def _observe(root, names):
    return {name: _identity(root / name) for name in names}


def _check_files(root, identities):
    _require(_observe(root, identities) == identities, 'source/input file changed during verification or publication')


@dataclass(frozen=True, init=False)
class VerifiedNvfp4Source:
    """In-process verifier result, never decoded from a payload_verified claim."""
    source_lock: Nvfp4SourceLock | None = None
    root: Path
    inspection: object
    contract: object
    original_inspection: object
    audit: object
    receipt: dict
    gate: dict
    files: dict
    identities: dict
    provenance: dict


def _verify_scalar_operands(root, contract, *, expected_count=40 * 384 * 3 * 2):
    scalars = [item.tensor for item in contract.expert.source_tensors
               if item.role.endswith(('.weight_scale_2', '.input_scale'))]
    _require(len(scalars) == expected_count and len({r.name for r in scalars}) == expected_count,
             'NVFP4 scalar inventory is incomplete')
    with ExitStack() as stack:
        readers = {}
        for record in scalars:
            _require(record.dtype == 'F32' and record.shape == () and record.storage_bytes == 4,
                     'NVFP4 scalar source descriptor differs')
            if record.shard not in readers:
                reader = BufferedPreadReader(root / record.shard)
                stack.callback(reader.close)
                readers[record.shard] = reader
            _scalar(readers[record.shard].read_exact(record.offset, 4, record.name), record.name)
        for reader in readers.values():
            reader.verify_unchanged()
    return len(scalars)


def load_locked_nvfp4_source(source: Path, *, source_lock: Nvfp4SourceLock) -> VerifiedNvfp4Source:
    """Rehash and admit complete adopted payloads using only installable modules.

    This selected-lock path preserves exact metadata/inventory, full family and
    scalar checks. The repository CLI owns legacy publisher authentication.
    """
    root = Path(source).expanduser().resolve()
    names = [f.path for f in source_lock.files]
    before = _observe(root,names)
    verify_source_files(root,source_lock)
    original = nv._metadata_inspection(root,model_id=source_lock.model_id,revision=source_lock.revision)
    audit = nv.audit_nvfp4_index(root,model_id=source_lock.model_id,revision=source_lock.revision,source_lock=source_lock)
    normalized = nv.normalized_nvfp4_inspection(original,audit,source_lock=source_lock)
    _require(original.warnings == (METADATA_WARNING,), 'unexplained NVFP4 metadata warning')
    contract = nv.inspect_deepseek_v41_nvfp4(nv._json(nv._read(root/'config.json'),'config'),normalized,
        hf_quant_config=nv._json(nv._read(root/'hf_quant_config.json'),'quantization'),source_lock=source_lock)
    scalar_count = _verify_scalar_operands(root,contract)
    _check_files(root,before)
    receipt = source_receipt(source_lock)
    inspection = replace(normalized,warnings=())
    files = {row['path']:dict(row) for row in receipt['files']}
    provenance = {'schema_version':1,'kind':'deepseek-v41-nvfp4-source-verification',
        'model_id':source_lock.model_id,'revision':source_lock.revision,
        'source_lock_sha256':source_lock.source_sha256,'source_authority':'adopted-local-bytes',
        'acquisition_sha256':hashlib.sha256(source_receipt_bytes(source_lock)).hexdigest(), 'gate_sha256':None,
        'audit':asdict(audit),'original_warnings':list(normalized.warnings),
        'resolved_warnings':['full locked payload hashes and exact inventory',
            'all source expert F32 scalars finite and positive', 'explicit locked index audit'],
        'scalar_operands_verified':scalar_count,'normalized_source_layout_sha256':inspection.layout_sha256,
        'files':files,'observed_file_identities':{k:asdict(v) for k,v in before.items()},'model_executed':False}
    verified = object.__new__(VerifiedNvfp4Source)
    for name,value in dict(source_lock=source_lock,root=root,inspection=inspection,contract=contract,
            original_inspection=original,audit=audit,receipt=receipt,gate={},files=files,
            identities=before,provenance=provenance).items():object.__setattr__(verified,name,value)
    return verified

