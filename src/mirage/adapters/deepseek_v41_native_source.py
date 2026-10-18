"""Complete-file admission for the closed official 1017 MXFP4 composition."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Union

from ..model_composition import (
    CompositionLock, NativeSourceLock, Nvfp4SourceLock, SourceAudit,
    _require, _source, parse_composition_lock, digest, source_receipt,
    source_receipt_bytes, verify_source_files,
)
from .deepseek_v41_composition_profile import NATIVE_1017_PROFILE, validate_native_profile
from .deepseek_v41_source_metadata import scan_source_metadata
from .deepseek_v41_nvfp4_source import VerifiedNvfp4Source, _observe, _check_files


@dataclass(frozen=True, init=False)
class VerifiedNativeSource:
    """Created only after local byte verification; never decoded from receipts."""
    source_lock: NativeSourceLock
    root: Path
    inspection: object
    contract: object
    audit: SourceAudit
    files: dict
    identities: dict
    receipt: dict
    provenance: dict

    def __init__(self):
        raise TypeError('VerifiedNativeSource must be created by the native verifier')


VerifiedV41Source = Union[VerifiedNvfp4Source, VerifiedNativeSource]


def _admit_native_family(config, inspection):
    from .deepseek_v41 import inspect_deepseek_v41
    return inspect_deepseek_v41(config,inspection)


def _check_native_exclusions(root: Path) -> None:
    """Recheck entries excluded from native sources, including dangling links."""
    for name in ('hf_quant_config.json','headers'):
        path=root/name
        _require(not path.exists() and not path.is_symlink(),
                 f'native source must not contain {name}')


def _scan_native_source(root, *, model_id, revision):
    _check_native_exclusions(root)
    inspection,audit,config=scan_source_metadata(root,model_id=model_id,revision=revision,native=True)
    audit=SourceAudit(**asdict(audit))
    _require(audit.declared_bytes==audit.observed_bytes,'native index total differs')
    validate_native_profile(config)
    return inspection,audit,config


def load_locked_native_source(source: Path, *, source_lock: NativeSourceLock) -> VerifiedNativeSource:
    _require(type(source_lock) is NativeSourceLock,'native verifier requires NativeSourceLock')
    _source(source_lock.to_dict(),NATIVE_1017_PROFILE)
    root=Path(source).expanduser().resolve()
    before=_observe(root,[f.path for f in source_lock.files])
    verify_source_files(root,source_lock)
    inspection,audit,config=_scan_native_source(root,model_id=source_lock.model_id,revision=source_lock.revision)
    _require(audit==source_lock.audit,'native audit differs from selected lock')
    _require(digest(config)==source_lock.config_sha256,'native config differs from selected lock')
    contract=_admit_native_family(config,inspection)
    _check_files(root,before)
    receipt=source_receipt(source_lock)
    files={row['path']:dict(row) for row in receipt['files']}
    provenance=dict(schema_version=1,kind='deepseek-v41-native-source-verification',
        model_id=source_lock.model_id,revision=source_lock.revision,
        source_lock_sha256=source_lock.source_sha256,source_authority='adopted-local-bytes',
        acquisition_sha256=hashlib.sha256(source_receipt_bytes(source_lock)).hexdigest(),
        audit=audit.to_dict(),normalized_source_layout_sha256=inspection.layout_sha256,
        files=files,observed_file_identities={k:asdict(v) for k,v in before.items()},model_executed=False)
    verified=object.__new__(VerifiedNativeSource)
    for name,value in dict(source_lock=source_lock,root=root,inspection=inspection,contract=contract,
            audit=audit,files=files,identities=before,receipt=receipt,provenance=provenance).items():
        object.__setattr__(verified,name,value)
    _check_native_exclusions(root)
    return verified


def load_composition_source(source: Path, *, composition: CompositionLock) -> VerifiedV41Source:
    _require(type(composition) is CompositionLock,'composition verifier requires CompositionLock')
    composition=parse_composition_lock(composition.to_dict())
    if type(composition.source) is NativeSourceLock:
        return load_locked_native_source(source,source_lock=composition.source)
    from .deepseek_v41_nvfp4_source import load_locked_nvfp4_source
    _require(type(composition.source) is Nvfp4SourceLock,'unsupported source lock type')
    return load_locked_nvfp4_source(source,source_lock=composition.source)
