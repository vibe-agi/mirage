"""Portable, deliberately adopted full-byte model compositions (not publisher authentication)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
from types import MappingProxyType
from typing import Mapping

from .errors import MirageError
from .adapters.deepseek_v41_composition_profile import (
    NATIVE_1017_PROFILE, NATIVE_MODEL_ID, NATIVE_REVISION,
    resolve_v41_composition_profile,
)

ARCHITECTURE_PROFILE = 'deepseek-v41-flash-nvfp4-sm121a-v1'
TOKENIZER_SHA256 = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
TRANSFORM = 'tp2-rowwise-column-halves-v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _require(test, message):
    if not test:
        raise MirageError(message)


def _fields(value, names, label):
    _require(type(value) is dict and set(value) == set(names.split()), f'invalid {label} fields')


def _hex(value, length=64):
    _require(type(value) is str and re.fullmatch('[0-9a-f]{%d}' % length, value), 'invalid immutable digest/revision')
    return value


def _name(value, *, file=False):
    _require(type(value) is str and 0 < len(value) <= 256 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]*', value)
             and all(p not in ('', '.', '..') for p in value.split('/')) and (not file or '/' not in value), 'unsafe model name or filename')
    return value


def _read(path):
    from .adapters.deepseek_v41_nvfp4 import _json, _read
    return _json(_read(Path(path)), 'composition')


@dataclass(frozen=True)
class BaseIdentity:
    model_id: str
    revision: str


@dataclass(frozen=True)
class OverlayRecipe:
    kind: str
    model_id: str
    revision: str
    filename: str
    sha256: str


@dataclass(frozen=True)
class CompositionRecipe:
    architecture_profile: str
    served_model: str
    base: BaseIdentity
    overlay: OverlayRecipe | None

    def to_dict(self):
        return dict(schema_version=1, kind='mirage.model-composition', **asdict(self))


def _recipe(value):
    _fields(value, 'schema_version kind architecture_profile served_model base overlay', 'recipe')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1 and value['kind'] == 'mirage.model-composition', 'unsupported recipe schema')
    profile = resolve_v41_composition_profile(value['architecture_profile'])
    base = value['base']; _fields(base, 'model_id revision', 'base')
    identity = BaseIdentity(_name(base['model_id']), _hex(base['revision'], 40))
    if profile.profile_id == NATIVE_1017_PROFILE:
        _require((identity.model_id, identity.revision) == (NATIVE_MODEL_ID, NATIVE_REVISION), 'native 1017 identity differs')
    overlay = value['overlay']
    if overlay is not None:
        _fields(overlay, 'kind model_id revision filename sha256', 'overlay')
        _require(overlay['kind'] == 'tensor-replace', 'unsupported overlay kind')
        overlay = OverlayRecipe('tensor-replace', _name(overlay['model_id']), _hex(overlay['revision'],40), _name(overlay['filename'],file=True), _hex(overlay['sha256']))
    return CompositionRecipe(profile.profile_id, _name(value['served_model']), identity, overlay)


def load_composition_recipe(path: Path) -> CompositionRecipe:
    return _recipe(_read(path))


@dataclass(frozen=True)
class FileLock:
    path: str
    bytes: int
    sha256: str

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SourceAudit:
    model_id: str
    revision: str
    original_index_sha256: str
    normalized_index_sha256: str
    source_layout_sha256: str
    declared_bytes: int
    observed_bytes: int
    shard_headers_sha256: Mapping[str, str]
    inspection_inventory_sha256: str

    def __post_init__(self):
        object.__setattr__(self, 'shard_headers_sha256', MappingProxyType(dict(self.shard_headers_sha256)))

    def to_dict(self):
        return {f.name: dict(getattr(self,f.name)) if f.name == 'shard_headers_sha256' else getattr(self,f.name) for f in fields(self)}


@dataclass(frozen=True)
class Nvfp4SourceLock:
    model_id: str
    revision: str
    audit: SourceAudit
    files: tuple[FileLock, ...]
    config_sha256: str
    quantization_metadata_sha256: str
    tokenizer_sha256: str

    def to_dict(self):
        return dict(model_id=self.model_id, revision=self.revision, audit=self.audit.to_dict(), files=[f.to_dict() for f in self.files], config_sha256=self.config_sha256, quantization_metadata_sha256=self.quantization_metadata_sha256, tokenizer_sha256=self.tokenizer_sha256)

    @property
    def source_sha256(self):
        return digest(self.to_dict())

    @property
    def normalized_layout_sha256(self):
        from .adapters.deepseek_v41_nvfp4 import _normalized_layout
        a = self.audit
        return a.source_layout_sha256 if a.declared_bytes == a.observed_bytes else _normalized_layout(a.source_layout_sha256,a.normalized_index_sha256)


@dataclass(frozen=True)
class NativeSourceLock:
    model_id: str
    revision: str
    audit: SourceAudit
    files: tuple[FileLock, ...]
    config_sha256: str
    tokenizer_sha256: str

    def to_dict(self):
        return dict(model_id=self.model_id,revision=self.revision,audit=self.audit.to_dict(),
                    files=[f.to_dict() for f in self.files],config_sha256=self.config_sha256,
                    tokenizer_sha256=self.tokenizer_sha256)

    @property
    def source_sha256(self):
        return digest(self.to_dict())

    @property
    def normalized_layout_sha256(self):
        return self.audit.source_layout_sha256


@dataclass(frozen=True)
class ReplacementTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    length: int

    def to_dict(self):
        return dict(name=self.name,dtype=self.dtype,shape=list(self.shape),offset=self.offset,length=self.length)


@dataclass(frozen=True)
class ReplacementLock:
    file: FileLock
    header_sha256: str
    tensors: tuple[ReplacementTensor, ...]
    transform: str = TRANSFORM

    def to_dict(self):
        return dict(file=self.file.to_dict(),header_sha256=self.header_sha256,tensors=[t.to_dict() for t in self.tensors],transform=self.transform)


@dataclass(frozen=True)
class CompositionLock:
    recipe: CompositionRecipe
    source: Nvfp4SourceLock | NativeSourceLock
    replacement: ReplacementLock | None

    def _payload(self):
        return dict(schema_version=2 if type(self.source) is NativeSourceLock else 1,kind='mirage.model-composition-lock',recipe=self.recipe.to_dict(),source=self.source.to_dict(),replacement=None if self.replacement is None else self.replacement.to_dict())

    @property
    def composition_sha256(self):
        return digest(self._payload())

    def to_dict(self):
        return dict(self._payload(), composition_sha256=self.composition_sha256)


def _file(value):
    _fields(value,'path bytes sha256','file')
    _require(type(value['bytes']) is int and value['bytes'] > 0,'invalid file extent')
    return FileLock(_name(value['path'],file=True),value['bytes'],_hex(value['sha256']))


def _source(value, profile_id=ARCHITECTURE_PROFILE):
    native = resolve_v41_composition_profile(profile_id).source_format == 'mxfp4'
    names = 'model_id revision audit files config_sha256 tokenizer_sha256'
    _fields(value,names if native else names+' quantization_metadata_sha256','source lock')
    a = value['audit']; _fields(a,' '.join(f.name for f in fields(SourceAudit)),'source audit')
    _name(a['model_id']); _hex(a['revision'],40)
    for key in ('original_index_sha256','normalized_index_sha256','source_layout_sha256','inspection_inventory_sha256'):_hex(a[key])
    for key in ('declared_bytes','observed_bytes'):_require(type(a[key]) is int and a[key] >= 0,'invalid audit extent')
    _require(type(a['shard_headers_sha256']) is dict and a['shard_headers_sha256'],'invalid header inventory')
    for name, sha in a['shard_headers_sha256'].items():
        _name(name,file=True); _hex(sha); _require(name.endswith('.safetensors'),'invalid shard suffix')
    _require(type(value['files']) is list,'invalid files array')
    files = tuple(_file(f) for f in value['files'])
    names = [f.path for f in files]
    _require(names == sorted(set(names)) and set(names) == set(a['shard_headers_sha256']) | set(resolve_v41_composition_profile(profile_id).metadata_filenames),'source file closure differs')
    _require(value['model_id'] == a['model_id'] and value['revision'] == a['revision'],'source audit identity differs')
    _require(value['tokenizer_sha256'] == TOKENIZER_SHA256,'unsupported tokenizer')
    if native:
        _require((a['model_id'],a['revision']) == (NATIVE_MODEL_ID,NATIVE_REVISION),'native 1017 identity differs')
        _require(a['declared_bytes'] == a['observed_bytes'],'native index total differs')
        from .adapters.deepseek_v41_composition_profile import NATIVE_CONFIG_SHA256
        _require(value['config_sha256'] == NATIVE_CONFIG_SHA256,'native semantic config differs')
        return NativeSourceLock(a['model_id'],a['revision'],SourceAudit(**a),files,_hex(value['config_sha256']),value['tokenizer_sha256'])
    return Nvfp4SourceLock(a['model_id'],a['revision'],SourceAudit(**a),files,_hex(value['config_sha256']),_hex(value['quantization_metadata_sha256']),value['tokenizer_sha256'])


def _validate_replacement(tensors, extent):
    _require(bool(tensors),'replacement must contain tensors')
    for t in tensors:_name(t.name,file=True)
    names = [t.name for t in tensors]
    _require(names == sorted(set(names)),'replacement tensor order/duplicates differ')
    layers = set()
    for t in tensors:
        m = re.fullmatch(r'layers\.(0|[1-9][0-9]*)\.attn\.wo_b\.(weight|scale)',t.name)
        _require(m is not None and int(m[1]) < 40,'unsupported replacement tensor')
        layers.add(int(m[1])); weight = m[2] == 'weight'
        _require(t.dtype == ('F8_E4M3' if weight else 'F8_E8M0') and t.shape == ((5120,8192) if weight else (160,256)) and t.length == (5120*8192 if weight else 160*256),'unsupported replacement dtype/shape')
        _require(type(t.offset) is int and t.offset >= 8 and type(t.length) is int,'invalid replacement extent')
    _require(set(names) == {f'layers.{l}.attn.wo_b.{kind}' for l in layers for kind in ('weight','scale')},'unpaired replacement tensors')
    ordered=sorted(tensors,key=lambda t:t.offset)
    for a,b in zip(ordered,ordered[1:]):_require(a.offset+a.length == b.offset,'replacement gap/overlap')
    _require(ordered[-1].offset+ordered[-1].length == extent,'replacement file extent differs')


def load_composition_lock(path: Path) -> CompositionLock:
    return parse_composition_lock(_read(path))


def parse_composition_lock(value: dict) -> CompositionLock:
    """Admit a portable lock already decoded by a duplicate-rejecting reader."""
    _fields(value,'schema_version kind recipe source replacement composition_sha256','composition lock')
    _require(type(value['schema_version']) is int and value['schema_version'] in (1,2) and value['kind']=='mirage.model-composition-lock','unsupported lock schema')
    recipe=_recipe(value['recipe'])
    native=recipe.architecture_profile == NATIVE_1017_PROFILE
    _require(value['schema_version'] == (2 if native else 1),'lock schema/profile differs')
    # Validate the variant shape before looking into its source payload.
    _fields(value['source'],'model_id revision audit files config_sha256 tokenizer_sha256'+('' if native else ' quantization_metadata_sha256'),'source lock')
    claimed=_hex(value['composition_sha256']); payload={k:v for k,v in value.items() if k!='composition_sha256'}
    _require(digest(payload)==claimed,'composition self-digest differs')
    source=_source(value['source'],recipe.architecture_profile); r=value['replacement']
    _require((source.model_id,source.revision)==(recipe.base.model_id,recipe.base.revision),'recipe/source disagreement')
    if r is not None:
        _fields(r,'file header_sha256 tensors transform','replacement lock')
        _require(r['transform']==TRANSFORM and type(r['tensors']) is list,'unsupported replacement transform')
        tensors=[]
        for t in r['tensors']:
            _fields(t,'name dtype shape offset length','replacement tensor')
            _require(type(t['shape']) is list and all(type(n) is int for n in t['shape']),'invalid replacement shape')
            tensors.append(ReplacementTensor(t['name'],t['dtype'],tuple(t['shape']),t['offset'],t['length']))
        r=ReplacementLock(_file(r['file']),_hex(r['header_sha256']),tuple(tensors))
        _validate_replacement(r.tensors,r.file.bytes)
    _require((r is None)==(recipe.overlay is None),'recipe/replacement disagreement')
    if r is not None:_require((r.file.path,r.file.sha256)==(recipe.overlay.filename,recipe.overlay.sha256),'recipe/patch disagreement')
    lock=CompositionLock(recipe,source,r)
    _require(lock.composition_sha256==claimed,'noncanonical lock structure')
    return lock


def file_identity(path):
    s=Path(path).stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def hash_file(path, *, name=None):
    path=Path(path); before=file_identity(path); sha=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):sha.update(chunk)
    _require(file_identity(path)==before,'file changed while hashing')
    return FileLock(name or path.name,before[2],sha.hexdigest())


def verify_source_files(source: Path, source_lock: Nvfp4SourceLock | NativeSourceLock):
    """Rehash complete payloads against selected lock; local receipts are not authority."""
    _require(type(source_lock) in (Nvfp4SourceLock, NativeSourceLock),'unsupported source lock type')
    _source(source_lock.to_dict(),NATIVE_1017_PROFILE if type(source_lock) is NativeSourceLock else ARCHITECTURE_PROFILE)
    _require(not (source/'headers').exists(),'metadata-only evidence cannot verify payloads')
    from .adapters.deepseek_v41_nvfp4_source import _observe
    before={f.path:file_identity(source/f.path) for f in source_lock.files}
    _observe(source,[f.path for f in source_lock.files])
    for f in source_lock.files:_require(hash_file(source/f.path)==f,f'locked source payload differs: {f.path}')
    _require(before=={name:file_identity(source/name) for name in before},'source changed during verification')
    return before


def source_receipt(source_lock):
    _require(type(source_lock) in (Nvfp4SourceLock, NativeSourceLock),'unsupported source lock type')
    native = type(source_lock) is NativeSourceLock
    if native:_source(source_lock.to_dict(),NATIVE_1017_PROFILE)
    return dict(schema_version=1,kind='deepseek-v41-native-source-acquisition' if native else 'deepseek-v41-nvfp4-source-acquisition',model_id=source_lock.model_id,revision=source_lock.revision,payload_verified=True,source_tree='composition-lock-adopted-local',source_lock_sha256=source_lock.source_sha256,files=[f.to_dict() for f in source_lock.files])


def source_receipt_bytes(source_lock):
    return (json.dumps(source_receipt(source_lock),sort_keys=True,indent=2)+'\n').encode()


def create_composition_lock(recipe: CompositionRecipe, *, source: Path, tokenizer: Path, patch: Path | None = None) -> CompositionLock:
    from .adapters import deepseek_v41_nvfp4 as nv
    from .adapters.deepseek_v41_nvfp4_source import load_locked_nvfp4_source
    recipe=_recipe(recipe.to_dict()); source=Path(source).resolve()
    _require(not (source/'headers').exists(),'metadata-only evidence cannot create a lock')
    _require((recipe.overlay is None)==(patch is None),'recipe requires matching optional patch')
    tokenizer_identity=file_identity(tokenizer)
    _require(hash_file(tokenizer).sha256==TOKENIZER_SHA256,'unsupported tokenizer')
    from .adapters.deepseek_v41_nvfp4_source import _observe, _check_files
    profile=resolve_v41_composition_profile(recipe.architecture_profile)
    # Observe metadata before it can select the shard inventory, then all files
    # before scanning/hashing/admission; recheck both observations at the end.
    metadata_before=_observe(source,profile.metadata_filenames)
    if profile.source_format == 'mxfp4':
        from .adapters.deepseek_v41_native_source import _scan_native_source, load_locked_native_source
        from .adapters.deepseek_v41_composition_profile import validate_native_profile
        index=nv._json(nv._read(source/'model.safetensors.index.json'),'index')
        weight_map=index.get('weight_map')
        _require(type(weight_map) is dict and weight_map,'native index requires weight_map')
        names=sorted({nv._safe_shard(name) for name in weight_map.values()} | set(profile.metadata_filenames))
        source_before=_observe(source,names)
        inspection,audit,config=_scan_native_source(source,model_id=recipe.base.model_id,revision=recipe.base.revision)
        validate_native_profile(config)
        files=tuple(hash_file(source/name) for name in names)
        lock=NativeSourceLock(recipe.base.model_id,recipe.base.revision,audit,files,digest(config),TOKENIZER_SHA256)
        verified=load_locked_native_source(source,source_lock=lock)
    else:
        inspection,audit,config=nv._scan(source,model_id=recipe.base.model_id,revision=recipe.base.revision)
        quant=nv._json(nv._read(source/'hf_quant_config.json'),'quantization')
        nv.validate_nvfp4_profile(config,quant)
        files=tuple(hash_file(source/name) for name in sorted(set(inspection.shard_file_bytes)|{'config.json','hf_quant_config.json','model.safetensors.index.json'}))
        lock=Nvfp4SourceLock(recipe.base.model_id,recipe.base.revision,SourceAudit(**asdict(audit)),files,digest(config),digest(quant),TOKENIZER_SHA256)
        verified=load_locked_nvfp4_source(source,source_lock=lock)
        source_before=verified.identities
    _check_files(source,metadata_before)
    _check_files(source,source_before)
    replacement=None
    if patch is not None:
        patch=Path(patch); before=file_identity(patch)
        f=hash_file(patch,name=recipe.overlay.filename)
        _require(f.sha256==recipe.overlay.sha256,'patch payload differs from recipe')
        with patch.open('rb') as stream:
            prefix=stream.read(8); _require(len(prefix)==8,'truncated replacement header')
            size=struct.unpack('<Q',prefix)[0]; _require(0<size<=nv.MAX_HEADER_BYTES and size+8<=f.bytes,'invalid replacement header extent')
            raw=stream.read(size)
        header=nv._json(raw,'replacement'); tensors=[]
        from .inspection import _tensor_location
        for name,value in sorted(header.items()):
            if name=='__metadata__':continue
            t=_tensor_location(name,patch,8+size,f.bytes,value)
            tensors.append(ReplacementTensor(name,t.dtype,t.shape,t.absolute_offset,t.storage_bytes))
        replacement=ReplacementLock(f,hashlib.sha256(raw).hexdigest(),tuple(tensors))
        _validate_replacement(replacement.tensors,f.bytes)
        _require(min(t.offset for t in tensors)==8+size,'replacement payload has a leading gap')
        base={t.name:t for t in verified.inspection.tensor_records}
        for t in tensors:_require(t.name in base and (base[t.name].dtype,base[t.name].shape,base[t.name].storage_bytes)==(t.dtype,t.shape,t.length),'replacement incompatible with base view')
        _require(before==file_identity(patch),'patch changed during lock creation')
    _check_files(source,metadata_before)
    _check_files(source,source_before)
    _require(tokenizer_identity==file_identity(tokenizer),'tokenizer changed during lock creation')
    if profile.source_format == 'mxfp4':
        from .adapters.deepseek_v41_native_source import _check_native_exclusions
        _check_native_exclusions(source)
    return CompositionLock(recipe,lock,replacement)


def load_composition_source(source: Path, *, composition: CompositionLock):
    """Dispatch complete-byte verification according to the admitted lock variant."""
    from .adapters.deepseek_v41_native_source import load_composition_source as load_source
    return load_source(source,composition=composition)


def write_composition_lock(path: Path, lock: CompositionLock):
    """Publish without replacing any concurrent or differing immutable output."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); raw=canonical(lock.to_dict())+b'\n'
    if path.exists():
        _require(path.read_bytes()==raw,'refusing to overwrite differing composition lock'); return
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        try:os.link(name,path)
        except FileExistsError:_require(path.read_bytes()==raw,'refusing to overwrite differing composition lock')
    finally:Path(name).unlink(missing_ok=True)
