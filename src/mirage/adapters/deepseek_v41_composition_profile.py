"""The two closed V4.1 source profiles and frozen native consumption layout."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path

from ..errors import MirageError
from .deepseek_v41_nvfp4 import _json, _read, _canonical, _sha

NATIVE_1017_PROFILE = 'deepseek-v41-flash-1017-mxfp4-sm121a-v1'
NATIVE_MODEL_ID = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
NATIVE_REVISION = '1bae0e1088993b9b82de08f59de5be5a34e42170'
NATIVE_CONFIG_SHA256 = 'd7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d'
NATIVE_LAYOUT_SHA256 = 'adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad'
_PROFILES = Path(__file__).with_name('profiles')

@dataclass(frozen=True)
class V41CompositionProfile:
    profile_id: str
    source_format: str
    attention_profile: str
    metadata_filenames: tuple[str, ...]


def resolve_v41_composition_profile(profile_id: str) -> V41CompositionProfile:
    if profile_id == 'deepseek-v41-flash-nvfp4-sm121a-v1':
        return V41CompositionProfile(profile_id,'nvfp4','september_v1',('config.json','hf_quant_config.json','model.safetensors.index.json'))
    if profile_id == NATIVE_1017_PROFILE:
        return V41CompositionProfile(profile_id,'mxfp4','flash_1017_v1',('config.json','model.safetensors.index.json'))
    raise MirageError('unsupported architecture profile')


def _registered_native_config():
    value = _json(_read(_PROFILES/'deepseek_v41_flash_1017_native_config.json'),'registered native config')
    if _sha(_canonical(value)) != NATIVE_CONFIG_SHA256:
        raise MirageError('registered native config digest differs')
    return value


def validate_native_profile(config):
    if _canonical(config) != _canonical(_registered_native_config()):
        raise MirageError('native semantic config differs')


@dataclass(frozen=True)
class NativeExpertView:
    role: str
    block_offset: int
    length: int
    dtype: str
    shape: tuple[int, ...]
    element_strides: tuple[int, ...]

    def to_dict(self):
        return dict(role=self.role,block_offset=self.block_offset,length=self.length,dtype=self.dtype,
                    shape=list(self.shape),element_strides=list(self.element_strides))


@dataclass(frozen=True)
class NativeExpertLayout:
    schema_version: int
    kind: str
    kernel_id: str
    quantization_id: str
    target_sm: str
    code_arch: str
    alignment: int
    block_bytes: int
    workspace_bytes_per_token: int
    layer_blocks: int
    views: tuple[NativeExpertView, ...]
    layout_sha256: str

    def to_dict(self):
        value=asdict(self)
        value['views']=[view.to_dict() for view in self.views]
        return value


def load_native_expert_layout(path: Path | None = None) -> NativeExpertLayout:
    registered=_json(_read(_PROFILES/'deepseek_v41_mxfp4_layout.json'),'registered native layout')
    payload={k:v for k,v in registered.items() if k!='layout_sha256'}
    if registered.get('layout_sha256') != NATIVE_LAYOUT_SHA256 or _sha(_canonical(payload)) != NATIVE_LAYOUT_SHA256:
        raise MirageError('registered native layout digest differs')
    value=registered if path is None else _json(_read(Path(path)),'native layout')
    if _canonical(value) != _canonical(registered):
        raise MirageError('native layout differs from registered definition')
    views=tuple(NativeExpertView(v['role'],v['block_offset'],v['length'],v['dtype'],tuple(v['shape']),tuple(v['element_strides'])) for v in value['views'])
    return NativeExpertLayout(**dict(value,views=views))
