"""Native source admission uses real tiny payloads; production geometry stays strict."""
import copy
import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage.errors import MirageError
from mirage import model_composition as mc

ROOT = Path(__file__).resolve().parents[1]
PROFILE = 'deepseek-v41-flash-1017-mxfp4-sm121a-v1'
MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
REVISION = '1bae0e1088993b9b82de08f59de5be5a34e42170'
LAYOUT = 'adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad'


def native_recipe():
    return mc.CompositionRecipe(PROFILE, 'deepseek-v4.1-flash', mc.BaseIdentity(MODEL, REVISION), None)


@pytest.fixture
def native_bytes(tmp_path, monkeypatch):
    from test_deepseek_v41_fp4 import fixture
    from mirage.adapters import deepseek_v41_native_source as native
    from mirage.adapters.deepseek_fp4 import collect_expert_grid
    source = tmp_path/'source'
    fixture(source)
    (source/'config.json').write_bytes((ROOT/'src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json').read_bytes())
    tokenizer = tmp_path/'tokenizer.json'; tokenizer.write_bytes(b'native fixture tokenizer')
    monkeypatch.setattr(mc, 'TOKENIZER_SHA256', hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    monkeypatch.setattr(native, '_admit_native_family', lambda config, inspection: SimpleNamespace(expert=SimpleNamespace(source_tensors=collect_expert_grid(inspection,64,32,1,2))))
    return source, tokenizer, native_recipe()


def test_registered_profile_layout_and_builtin_recipes(tmp_path):
    from mirage.adapters.deepseek_v41_composition_profile import resolve_v41_composition_profile, load_native_expert_layout
    profile = resolve_v41_composition_profile(PROFILE)
    assert (profile.profile_id, profile.source_format, profile.attention_profile, profile.metadata_filenames) == (PROFILE,'mxfp4','flash_1017_v1',('config.json','model.safetensors.index.json'))
    assert resolve_v41_composition_profile(mc.ARCHITECTURE_PROFILE).source_format == 'nvfp4'
    assert resolve_v41_composition_profile(mc.ARCHITECTURE_PROFILE).attention_profile == 'september_v1'
    with pytest.raises(MirageError): resolve_v41_composition_profile('unknown')
    layout = load_native_expert_layout(); doc = layout.to_dict()
    assert layout.layout_sha256 == LAYOUT == mc.digest({k:v for k,v in doc.items() if k!='layout_sha256'})
    assert [v.block_offset for v in layout.views] == [0,5898240,6266880,12165120,12533760,18432000]
    assert [v.role for v in layout.views] == ['w1_weight_fp4','w1_scale_e8m0','w2_weight_fp4','w2_scale_e8m0','w3_weight_fp4','w3_scale_e8m0']
    assert [v.dtype for v in layout.views] == ['NVFP4_PACKED','U8']*3
    for change in (lambda d:d['views'][0].update(length=1),lambda d:d.update(block_bytes=1),lambda d:d.update(extra=1)):
        bad=copy.deepcopy(doc);change(bad);bad['layout_sha256']=mc.digest({k:v for k,v in bad.items() if k!='layout_sha256'})
        path=tmp_path/'layout.json';path.write_text(json.dumps(bad))
        with pytest.raises(MirageError):load_native_expert_layout(path)
    base=mc.load_composition_recipe(ROOT/'configs/models/deepseek-v41-1017-native-base.json')
    patched=mc.load_composition_recipe(ROOT/'configs/models/deepseek-v41-1017-native-drowzeys.json')
    assert base == native_recipe() and patched.base == base.base
    assert patched.overlay == mc.OverlayRecipe('tensor-replace','drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated','1aa2ab915d75d7686ce28274877e764769552662','wo_b_l10_35_1017.safetensors','88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864')


def test_native_lock_shape_and_portable_round_trip(native_bytes,tmp_path):
    import shutil
    from mirage.model_composition import load_composition_source
    from mirage.adapters.deepseek_v41_native_source import VerifiedNativeSource
    source,tokenizer,recipe=native_bytes
    lock=mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer);doc=lock.to_dict()
    assert doc['schema_version']==2
    assert set(doc['source'])=={'model_id','revision','audit','files','config_sha256','tokenizer_sha256'}
    assert {f['path'] for f in doc['source']['files']}=={'config.json','model.safetensors.index.json','model.safetensors'}
    assert mc.parse_composition_lock(doc)==lock
    assert lock.source.normalized_layout_sha256==lock.source.audit.source_layout_sha256
    assert lock.source.config_sha256=='d7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d'
    clone=tmp_path/'clone';shutil.copytree(source,clone)
    assert mc.create_composition_lock(recipe,source=clone,tokenizer=tokenizer)==lock
    output=tmp_path/'lock.json';mc.write_composition_lock(output,lock)
    assert mc.load_composition_lock(output)==lock
    verified=load_composition_source(clone,composition=lock)
    assert isinstance(verified,VerifiedNativeSource) and not verified.inspection.warnings
    assert verified.receipt['kind']=='deepseek-v41-native-source-acquisition'
    assert verified.provenance['kind']=='deepseek-v41-native-source-verification'
    assert verified.provenance['source_authority']=='adopted-local-bytes'
    assert 'scalar_operands_verified' not in verified.provenance
    assert 'scalar' not in json.dumps(verified.provenance).lower()
    with pytest.raises(TypeError):VerifiedNativeSource(**verified.__dict__)
    # A decoded receipt cannot stand in for a validated lock/result.
    with pytest.raises(MirageError):mc.source_receipt(verified.receipt)
    with (clone/'model.safetensors').open('r+b') as stream:stream.seek(-1,2);stream.write(b'x')
    (clone/'acquisition.json').write_text(json.dumps(verified.receipt))
    with pytest.raises(MirageError,match='payload differs'):load_composition_source(clone,composition=lock)


@pytest.mark.parametrize('change',[
    lambda d:d.update(schema_version=1),lambda d:d.update(schema_version=True),
    lambda d:d['source'].update(quantization_metadata_sha256='a'*64),
    lambda d:d['source'].pop('config_sha256'),lambda d:d['source'].update(tokenizer_sha256='0'*64),
    lambda d:d['recipe'].update(architecture_profile=mc.ARCHITECTURE_PROFILE),
    lambda d:d['recipe']['base'].update(revision='a'*40),
    lambda d:d['source']['audit'].update(declared_bytes=1),
])
def test_native_lock_rejects_schema_profile_field_identity_combinations(native_bytes,change):
    source,tokenizer,recipe=native_bytes
    doc=mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer).to_dict();change(doc)
    doc['composition_sha256']=mc.digest({k:v for k,v in doc.items() if k!='composition_sha256'})
    with pytest.raises(MirageError):mc.parse_composition_lock(doc)


@pytest.mark.parametrize('case',['quant','headers','total','config','tokenizer','symlink','missing','duplicate','gap','overlap','header_only'])
def test_native_rejects_incomplete_or_incompatible_bytes(native_bytes,case):
    source,tokenizer,recipe=native_bytes
    shard=source/'model.safetensors'
    if case=='quant':(source/'hf_quant_config.json').write_text('{}')
    elif case=='headers':(source/'headers').mkdir()
    elif case=='total':
        path=source/'model.safetensors.index.json';doc=json.loads(path.read_bytes());doc['metadata']['total_size']=1;path.write_text(json.dumps(doc))
    elif case=='config':
        path=source/'config.json';doc=json.loads(path.read_bytes());doc['quantization_config'].pop('expert_dtype');path.write_text(json.dumps(doc))
    elif case=='tokenizer':tokenizer.write_bytes(b'wrong')
    elif case=='symlink':
        raw=shard.read_bytes();shard.unlink();target=source.parent/'target';target.write_bytes(raw);shard.symlink_to(target)
    elif case=='missing':shard.unlink()
    else:
        raw=shard.read_bytes();size=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+size]);data=raw[8+size:]
        if case=='header_only':data=b''
        elif case in ('gap','overlap'):
            t=list(header.values())[1];t['data_offsets']=[n+(1 if case=='gap' else -1) for n in t['data_offsets']]
        encoded=json.dumps(header).encode()
        if case=='duplicate':
            name=next(iter(header));encoded=encoded[:-1]+b','+json.dumps(name).encode()+b':'+json.dumps(header[name]).encode()+b'}'
        shard.write_bytes(struct.pack('<Q',len(encoded))+encoded+data)
    with pytest.raises(MirageError):mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)


def test_native_detects_change_during_family_admission(native_bytes,monkeypatch):
    from mirage.adapters import deepseek_v41_native_source as native
    source,tokenizer,recipe=native_bytes
    lock=mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)
    original=native._admit_native_family
    def mutate(config,inspection):
        result=original(config,inspection)
        with (source/'model.safetensors').open('r+b') as stream:stream.seek(-1,2);stream.write(b'x')
        return result
    monkeypatch.setattr(native,'_admit_native_family',mutate)
    with pytest.raises(MirageError,match='changed'):native.load_locked_native_source(source,source_lock=lock.source)


def test_native_wrong_base_revision_is_closed():
    with pytest.raises(MirageError,match='identity'):mc._recipe(replace(native_recipe(),base=mc.BaseIdentity(MODEL,'a'*40)).to_dict())


def test_registered_1017_config_admits_real_full_native_family():
    from test_deepseek_v41_fp4 import DeepseekV41OfficialContractTest
    from mirage.adapters.deepseek_v41_native_source import _admit_native_family
    from mirage.adapters.deepseek_v41_composition_profile import _registered_native_config
    DeepseekV41OfficialContractTest.setUpClass()
    inspection=replace(DeepseekV41OfficialContractTest.inspection,model_id=MODEL,revision=REVISION)
    contract=_admit_native_family(_registered_native_config(),inspection)
    assert len(contract.source_tensors)==96085
    assert len(contract.expert.source_tensors)==40*384*6
    with pytest.raises(MirageError):_admit_native_family(_registered_native_config(),replace(inspection,tensor_records=inspection.tensor_records[:-1]))


@pytest.fixture
def native_replacement_bytes(native_bytes,tmp_path):
    source,tokenizer,recipe=native_bytes
    # A real full-size attention pair is appended to this otherwise tiny shard.
    path=source/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]);data=bytearray(raw[8+size:]);patch_header={};patch_data=bytearray()
    for kind,dtype,shape,length in [('scale','F8_E8M0',[160,256],160*256),('weight','F8_E4M3',[5120,8192],5120*8192)]:
        name='layers.0.attn.wo_b.'+kind
        header[name]={'dtype':dtype,'shape':shape,'data_offsets':[len(data),len(data)+length]};data.extend(bytes(length))
        patch_header[name]={'dtype':dtype,'shape':shape,'data_offsets':[len(patch_data),len(patch_data)+length]};patch_data.extend(bytes(length))
    encoded=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(encoded))+encoded+data)
    index_path=source/'model.safetensors.index.json';index=json.loads(index_path.read_bytes())
    index['metadata']['total_size']=len(data);index['weight_map'].update({name:path.name for name in patch_header});index_path.write_text(json.dumps(index))
    patch=tmp_path/'patch.safetensors';encoded=json.dumps(patch_header).encode();patch.write_bytes(struct.pack('<Q',len(encoded))+encoded+patch_data)
    recipe=replace(recipe,overlay=mc.OverlayRecipe('tensor-replace','compatible/patch','a'*40,patch.name,hashlib.sha256(patch.read_bytes()).hexdigest()))
    return source,tokenizer,recipe,patch


def test_native_replacement_uses_shared_pair_and_source_view_checks(native_replacement_bytes):
    source,tokenizer,recipe,patch=native_replacement_bytes
    lock=mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer,patch=patch)
    assert len(lock.replacement.tensors)==2 and mc.parse_composition_lock(lock.to_dict())==lock
    doc=lock.to_dict();doc['replacement']['tensors']=doc['replacement']['tensors'][:1]
    doc['composition_sha256']=mc.digest({k:v for k,v in doc.items() if k!='composition_sha256'})
    with pytest.raises(MirageError,match='unpaired'):mc.parse_composition_lock(doc)
    # The valid patch may not target a differently shaped native source view.
    path=source/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]);data=raw[8+size:]
    header['layers.0.attn.wo_b.weight']['shape']=[8192,5120]
    encoded=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(encoded))+encoded+data)
    with pytest.raises(MirageError,match='incompatible with base view'):mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer,patch=patch)


@pytest.mark.parametrize('name',['config.json','model.safetensors.index.json'])
def test_native_metadata_symlinks_rejected(native_bytes,name):
    source,tokenizer,recipe=native_bytes
    path=source/name;raw=path.read_bytes();path.unlink();target=source.parent/('target-'+name);target.write_bytes(raw);path.symlink_to(target)
    with pytest.raises(MirageError,match='ordinary'):mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)


def test_native_quant_config_has_exact_field_closure(native_bytes):
    source,tokenizer,recipe=native_bytes
    path=source/'config.json';value=json.loads(path.read_bytes());value['quantization_config']['input_scale']=1.0;path.write_text(json.dumps(value))
    with pytest.raises(MirageError,match='semantic config'):mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)


def test_native_lock_cli_and_header_name_closure(native_bytes,tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4.composition import main
    source,tokenizer,recipe=native_bytes
    recipe_path=tmp_path/'recipe.json';recipe_path.write_text(json.dumps(recipe.to_dict()))
    output=tmp_path/'cli-lock.json'
    assert main(['lock','--recipe',str(recipe_path),'--source',str(source),'--tokenizer',str(tokenizer),'--output',str(output)])==0
    assert mc.load_composition_lock(output).to_dict()['schema_version']==2
    path=source/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]);header.pop(next(iter(header)))
    encoded=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(encoded))+encoded+raw[8+size:])
    with pytest.raises(MirageError,match='name closure'):mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)


def _add_native_forbidden_entry(source,name,entry_kind):
    path=source/name
    if entry_kind=='dangling_symlink':
        path.symlink_to(source/'missing-excluded-target')
        assert path.is_symlink() and not path.exists()
    elif name=='headers':
        path.mkdir()
    else:
        path.write_text('{}')


@pytest.mark.parametrize('name',['hf_quant_config.json','headers'])
@pytest.mark.parametrize('entry_kind',['ordinary','dangling_symlink'])
def test_native_rejects_excluded_entry_added_during_family_admission(native_bytes,monkeypatch,name,entry_kind):
    from mirage.adapters import deepseek_v41_native_source as native
    source,tokenizer,recipe=native_bytes
    lock=mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)
    original=native._admit_native_family
    def mutate(config,inspection):
        contract=original(config,inspection)
        _add_native_forbidden_entry(source,name,entry_kind)
        return contract
    monkeypatch.setattr(native,'_admit_native_family',mutate)
    with pytest.raises(MirageError,match='native source must not contain '+name):
        native.load_locked_native_source(source,source_lock=lock.source)


@pytest.mark.parametrize('name',['hf_quant_config.json','headers'])
@pytest.mark.parametrize('entry_kind',['ordinary','dangling_symlink'])
def test_native_rejects_excluded_entry_added_during_replacement_processing(native_replacement_bytes,monkeypatch,name,entry_kind):
    source,tokenizer,recipe,patch=native_replacement_bytes
    original=mc._validate_replacement
    def mutate(tensors,extent):
        original(tensors,extent)
        _add_native_forbidden_entry(source,name,entry_kind)
    monkeypatch.setattr(mc,'_validate_replacement',mutate)
    with pytest.raises(MirageError,match='native source must not contain '+name):
        mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer,patch=patch)


@pytest.mark.parametrize('name',['hf_quant_config.json','headers'])
def test_native_rejects_existing_dangling_excluded_entry(native_bytes,name):
    source,tokenizer,recipe=native_bytes
    _add_native_forbidden_entry(source,name,'dangling_symlink')
    with pytest.raises(MirageError,match='native source must not contain '+name):
        mc.create_composition_lock(recipe,source=source,tokenizer=tokenizer)
