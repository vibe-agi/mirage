import json
from pathlib import Path
import pytest
from mirage.errors import MirageError
from mirage.model_composition import load_composition_recipe, load_composition_lock, create_composition_lock

ROOT = Path(__file__).resolve().parents[1]

def recipe():
    return {'schema_version':1,'kind':'mirage.model-composition','architecture_profile':'deepseek-v41-flash-nvfp4-sm121a-v1','served_model':'custom/model','base':{'model_id':'other/compatible','revision':'a'*40},'overlay':None}

@pytest.mark.parametrize('change', [lambda d:d.update(extra=1),lambda d:d.pop('overlay'),lambda d:d.update(schema_version=True),lambda d:d.update(architecture_profile='unknown'),lambda d:d['base'].update(revision='main'),lambda d:d.update(served_model='../bad')])
def test_recipe_strict(tmp_path, change):
    value=recipe();change(value); path=tmp_path/'recipe.json';path.write_text(json.dumps(value))
    with pytest.raises(MirageError):load_composition_recipe(path)

def test_duplicate_and_builtins(tmp_path):
    path=tmp_path/'recipe.json';path.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(MirageError):load_composition_recipe(path)
    base=load_composition_recipe(ROOT/'configs/models/deepseek-v41-nvfp4-base.json')
    patched=load_composition_recipe(ROOT/'configs/models/deepseek-v41-nvfp4-drowzeys.json')
    assert base.overlay is None and patched.overlay.filename=='wo_b_l10_35.safetensors'
    assert base.base==patched.base

@pytest.fixture
def full_bytes(tmp_path,monkeypatch):
    """Tiny real files: only family geometry/tokenizer fixtures are substituted.

    The production scanner, scalar reader, file hashing, lock generation and
    selected-lock verifier all execute; real family geometry is tested below.
    """
    import hashlib, struct
    from types import SimpleNamespace
    from test_deepseek_v41_nvfp4_source import toy, FIXTURE
    from mirage import model_composition as mc
    from mirage.adapters import deepseek_v41_nvfp4 as nv
    root=tmp_path/'source';root.mkdir();toy(root)
    for name in ('config.json','hf_quant_config.json'):(root/name).write_bytes((FIXTURE/name).read_bytes())
    config=json.loads((root/'config.json').read_bytes());config['_name_or_path']='alternative/compatible';config['transformers_version']='future-provenance'
    (root/'config.json').write_text(json.dumps(config))
    inspection,_,_=nv._scan(root,model_id='other/compatible',revision='a'*40)
    with (root/'model.safetensors').open('r+b') as stream:
        for t in inspection.tensor_records:
            if t.dtype=='F32':stream.seek(t.offset);stream.write(struct.pack('<f',1.0))
    tokenizer=tmp_path/'tokenizer.json';tokenizer.write_bytes(b'fixture tokenizer')
    monkeypatch.setattr(mc,'TOKENIZER_SHA256',hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    def geometry(config, inspection, *, hf_quant_config, source_lock=None):
        nv.validate_nvfp4_profile(config,hf_quant_config)
        expert=SimpleNamespace(source_tensors=nv.collect_nvfp4_expert_grid(inspection,64,32,1,2))
        return SimpleNamespace(expert=expert)
    monkeypatch.setattr(nv,'inspect_deepseek_v41_nvfp4',geometry)
    from runtime.experiments.deepseek_v41.nvfp4 import stage
    original=stage._verify_scalar_operands
    from mirage.adapters import deepseek_v41_nvfp4_source as source_verifier
    monkeypatch.setattr(source_verifier,'_verify_scalar_operands',lambda root,contract:original(root,contract,expected_count=12))
    path=tmp_path/'recipe.json';path.write_text(json.dumps(recipe()))
    return root,tokenizer,load_composition_recipe(path)


def test_full_bytes_deterministic_portable_lock_and_corruption(full_bytes,tmp_path):
    import shutil
    from mirage.model_composition import write_composition_lock
    from runtime.experiments.deepseek_v41.nvfp4.stage import load_verified_nvfp4_source
    from runtime.experiments.deepseek_v41.nvfp4.acquire import acquire
    root,tokenizer,r=full_bytes
    lock=create_composition_lock(r,source=root,tokenizer=tokenizer)
    assert lock.source.audit.declared_bytes==lock.source.audit.observed_bytes
    copy=tmp_path/'copy';shutil.copytree(root,copy)
    assert create_composition_lock(r,source=copy,tokenizer=tokenizer).to_dict()==lock.to_dict()
    output=tmp_path/'lock.json';write_composition_lock(output,lock);write_composition_lock(output,lock)
    assert load_composition_lock(output)==lock
    verified=load_verified_nvfp4_source(copy,source_lock=lock.source)
    assert verified.source_lock==lock.source and verified.inspection.model_id=='other/compatible'
    assert verified.provenance['source_authority']=='adopted-local-bytes'
    receipt=acquire(r.base.revision,copy,source_lock=lock.source)
    assert receipt['source_lock_sha256']==lock.source.source_sha256
    import hashlib
    assert hashlib.sha256((copy/'acquisition.json').read_bytes()).hexdigest()==verified.provenance['acquisition_sha256']
    # A forged local receipt must never replace locked payload identity.
    with (copy/'model.safetensors').open('r+b') as stream:stream.seek(-1,2);stream.write(b'x')
    receipt['files'][0]['sha256']='f'*64
    (copy/'acquisition.json').write_text(json.dumps(receipt))
    with pytest.raises(MirageError,match='payload differs'):load_verified_nvfp4_source(copy,source_lock=lock.source)
    with pytest.raises(MirageError,match='payload differs'):acquire(r.base.revision,copy,source_lock=lock.source)


def test_lock_strict_digest_nested_fields_and_immutability(full_bytes,tmp_path):
    from dataclasses import FrozenInstanceError
    from mirage.model_composition import digest,write_composition_lock
    root,tokenizer,r=full_bytes;lock=create_composition_lock(r,source=root,tokenizer=tokenizer)
    with pytest.raises(FrozenInstanceError):lock.source.files[0].bytes=0
    with pytest.raises(TypeError):lock.source.audit.shard_headers_sha256['x']='a'
    for change in (lambda d:d.update(composition_sha256='0'*64),lambda d:d['source']['files'][0].update(extra=1),lambda d:d['recipe']['base'].update(model_id='other/different'),lambda d:d['source'].update(tokenizer_sha256='0'*64),lambda d:d.pop('replacement')):
        value=lock.to_dict();change(value)
        if value.get('composition_sha256')!='0'*64:value['composition_sha256']=digest({k:v for k,v in value.items() if k!='composition_sha256'})
        path=tmp_path/'bad.json';path.write_text(json.dumps(value))
        with pytest.raises(MirageError):load_composition_lock(path)
    path=tmp_path/'immutable.json';path.write_text('existing')
    with pytest.raises(MirageError,match='overwrite'):write_composition_lock(path,lock)
    assert path.read_text()=='existing'


def test_create_rejects_bad_quant_metadata_headers_and_scalars(full_bytes):
    from mirage.adapters import deepseek_v41_nvfp4 as nv
    root,tokenizer,r=full_bytes
    quant_path=root/'hf_quant_config.json';raw=quant_path.read_bytes();value=json.loads(raw)
    value['quantization']['group_size']=32;quant_path.write_text(json.dumps(value))
    with pytest.raises(MirageError,match='quantization profile'):create_composition_lock(r,source=root,tokenizer=tokenizer)
    quant_path.write_bytes(raw)
    (root/'headers').mkdir()
    with pytest.raises(MirageError,match='metadata-only'):create_composition_lock(r,source=root,tokenizer=tokenizer)
    (root/'headers').rmdir()
    inspection,_,_=nv._scan(root,model_id=r.base.model_id,revision=r.base.revision)
    t=next(t for t in inspection.tensor_records if t.dtype=='F32')
    with (root/t.shard).open('r+b') as stream:stream.seek(t.offset);stream.write(b'\0'*4)
    with pytest.raises(MirageError):create_composition_lock(r,source=root,tokenizer=tokenizer)


def test_real_semantic_profile_rejects_uncovered_graph_fields():
    from test_deepseek_v41_nvfp4_source import FIXTURE
    from mirage.adapters.deepseek_v41_nvfp4 import validate_nvfp4_profile
    config=json.loads((FIXTURE/'config.json').read_bytes());quant=json.loads((FIXTURE/'hf_quant_config.json').read_bytes())
    validate_nvfp4_profile(config,quant)
    config['text_config']['attention_dropout']=0.1
    with pytest.raises(MirageError,match='semantic config'):validate_nvfp4_profile(config,quant)


def test_real_profile_accepts_distinct_identity_and_correct_index(tmp_path,monkeypatch):
    from dataclasses import asdict, replace
    from test_deepseek_v41_nvfp4_source import Nvfp4FullMetadataTest
    from mirage.adapters import deepseek_v41_nvfp4 as nv
    from mirage.model_composition import Nvfp4SourceLock,SourceAudit,TOKENIZER_SHA256,digest
    Nvfp4FullMetadataTest.setUpClass()
    try:
        f=Nvfp4FullMetadataTest
        config=dict(f.config,_name_or_path='other/compatible')
        # Real inventory with an already-correct index needs no historical correction.
        inspection=replace(f.inspection,model_id='other/compatible',revision='a'*40,indexed_storage_bytes=f.audit.observed_bytes)
        audit=replace(f.audit,model_id=inspection.model_id,revision=inspection.revision,declared_bytes=inspection.indexed_storage_bytes,inspection_inventory_sha256=nv._inventory_sha256(inspection))
        lock=Nvfp4SourceLock(inspection.model_id,inspection.revision,SourceAudit(**asdict(audit)),(),digest(config),digest(f.quant),TOKENIZER_SHA256)
        normalized=nv.normalized_nvfp4_inspection(inspection,audit,source_lock=lock)
        contract=nv.inspect_deepseek_v41_nvfp4(config,normalized,hf_quant_config=f.quant,source_lock=lock)
        assert len(contract.expert.source_tensors)==40*384*12
        assert normalized.layout_sha256==inspection.layout_sha256
        from types import SimpleNamespace
        from runtime.experiments.deepseek_v41.nvfp4.stage import _compile_plans
        from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
        from test_deepseek_v41_nvfp4_source import FIXTURE
        physical,plans=_compile_plans(SimpleNamespace(source_lock=lock,inspection=normalized,contract=contract),load_nvfp4_kernel_layout(FIXTURE/'kernel-layout.synthetic.json'))
        assert all(p['identity']['model_id']=='other/compatible' for p in plans.values())
        assert physical.model_id=='other/compatible'
        # Public package producer reaches its native compiler with real-profile
        # operands/plans. Header-only fixture explicitly replaces only payload
        # admission, and compilation stops before writing fictional weights.
        from runtime.experiments.deepseek_v41.nvfp4 import stage,build_package as producer
        from mirage.model_composition import source_receipt
        verified=SimpleNamespace(source_lock=lock,root=f.root,inspection=normalized,contract=contract,receipt=source_receipt(lock))
        monkeypatch.setattr(stage,'load_verified_nvfp4_source',lambda source,**kwargs:verified)
        physical_path=tmp_path/'physical.json';physical_path.write_text(json.dumps(physical.to_dict()))
        captured=[]
        def boundary(manifest,source,output,**kwargs):
            identity=json.loads((output.parent/'package-identity.json').read_bytes())
            assert identity['model_id']==lock.model_id and identity['revision']==lock.revision
            assert identity['config_sha256']==lock.config_sha256
            assert identity['source_lock_sha256']==lock.source_sha256
            assert identity['original_index_sha256']==lock.audit.original_index_sha256
            assert identity['source_authority']=='adopted-local-bytes'
            assert 'controller_provenance_sha256' not in identity
            captured.append(identity['build_identity_sha256'])
            raise MirageError('labelled compiler boundary')
        monkeypatch.setattr(producer,'compile_execution_package',boundary)
        for rank in (0,1):
            plan_path=tmp_path/f'plan{rank}.json';plan_path.write_text(json.dumps(plans[rank]))
            with pytest.raises(MirageError,match='labelled compiler boundary'):
                producer.build_package(f.root,FIXTURE/'kernel-layout.synthetic.json',rank,tmp_path/f'package{rank}',physical_manifest=physical_path,rank_plan=plan_path,source_lock=lock)
        assert len(captured)==2 and captured[0]==captured[1]
        with pytest.raises(MirageError):nv.inspect_deepseek_v41_nvfp4(config,replace(normalized,tensor_records=normalized.tensor_records[:-1]),hf_quant_config=f.quant,source_lock=lock)
    finally:Nvfp4FullMetadataTest.tearDownClass()


def test_explicit_audit_correction_and_public_lock_cli(full_bytes,tmp_path):
    from mirage.model_composition import write_composition_lock
    from runtime.experiments.deepseek_v41.nvfp4.composition import main
    from runtime.experiments.deepseek_v41.nvfp4.source_audit import main as audit_main
    from runtime.experiments.deepseek_v41.nvfp4.build_package import _validate_source
    root,tokenizer,r=full_bytes
    index=root/'model.safetensors.index.json';value=json.loads(index.read_bytes());value['metadata']['total_size']=1;index.write_text(json.dumps(value))
    output=tmp_path/'lock.json'
    assert main(['lock','--recipe',str(tmp_path/'recipe.json'),'--source',str(root),'--tokenizer',str(tokenizer),'--output',str(output)])==0
    lock=load_composition_lock(output)
    assert lock.source.audit.declared_bytes==1 and lock.source.audit.observed_bytes>1
    assert lock.source.normalized_layout_sha256!=lock.source.audit.source_layout_sha256
    assert _validate_source(root,source_lock=lock.source)[0]['source_lock_sha256']==lock.source.source_sha256
    assert audit_main(['--source',str(root),'--composition-lock',str(output),'--output',str(tmp_path/'audit.json')])==0
    assert json.loads((tmp_path/'audit.json').read_bytes())['payload_verified'] is False


def test_replacement_strict_inventory_and_recipe_join(full_bytes,tmp_path):
    import hashlib,struct
    from dataclasses import replace
    from mirage.model_composition import OverlayRecipe,digest
    root,tokenizer,r=full_bytes
    patch=tmp_path/'different.safetensors';raw=json.dumps({'unexpected':{'dtype':'U8','shape':[1],'data_offsets':[0,1]}}).encode();patch.write_bytes(struct.pack('<Q',len(raw))+raw+b'X')
    r=replace(r,overlay=OverlayRecipe('tensor-replace','other/patch','b'*40,patch.name,hashlib.sha256(patch.read_bytes()).hexdigest()))
    with pytest.raises(MirageError,match='unsupported replacement tensor'):create_composition_lock(r,source=root,tokenizer=tokenizer,patch=patch)
    with pytest.raises(MirageError,match='matching optional patch'):create_composition_lock(r,source=root,tokenizer=tokenizer)
    lock=create_composition_lock(replace(r,overlay=None),source=root,tokenizer=tokenizer)
    value=lock.to_dict();value['replacement']={'file':{'path':'different.safetensors','bytes':100,'sha256':'a'*64},'header_sha256':'b'*64,'transform':'other','tensors':[]};value['composition_sha256']=digest({k:v for k,v in value.items() if k!='composition_sha256'})
    output=tmp_path/'bad.json';output.write_text(json.dumps(value))
    with pytest.raises(MirageError,match='transform'):load_composition_lock(output)


def test_lock_creation_import_closure_outside_checkout(tmp_path):
    """The shipped src package must reach validation without experiments imports."""
    import subprocess, sys
    script = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from mirage.errors import MirageError
from mirage.model_composition import CompositionRecipe, BaseIdentity, create_composition_lock, ARCHITECTURE_PROFILE
root = Path.cwd() / 'snapshot'
root.mkdir()
(root / 'headers').mkdir()
recipe = CompositionRecipe(ARCHITECTURE_PROFILE, 'test-model', BaseIdentity('other/model', 'a'*40), None)
try:
    create_composition_lock(recipe, source=root, tokenizer=Path('unused'))
except MirageError as exc:
    assert 'metadata-only' in str(exc), str(exc)
else:
    raise AssertionError('headers-only source unexpectedly admitted')
assert not any(name == 'runtime' or name.startswith('runtime.') for name in sys.modules)
'''
    result=subprocess.run([sys.executable,'-I','-c',script,str(ROOT/'src')],cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_selected_audit_receipts_bind_payload_lock_even_with_same_headers(full_bytes,tmp_path):
    from dataclasses import replace
    from mirage.model_composition import write_composition_lock
    from runtime.experiments.deepseek_v41.nvfp4.source_audit import main
    root,tokenizer,r=full_bytes
    first=create_composition_lock(r,source=root,tokenizer=tokenizer)
    files=tuple(replace(f,sha256='f'*64) if f.path.endswith('.safetensors') else f for f in first.source.files)
    second=replace(first,source=replace(first.source,files=files))
    receipts=[]
    for i,lock in enumerate((first,second)):
        path=tmp_path/f'lock-{i}.json';write_composition_lock(path,lock)
        output=tmp_path/f'audit-{i}.json'
        assert main(['--source',str(root),'--composition-lock',str(path),'--output',str(output)])==0
        receipt=json.loads(output.read_bytes())
        assert receipt['source_lock_sha256']==lock.source.source_sha256
        assert receipt['source_authority']=='adopted-local-bytes'
        assert receipt['payload_verified'] is False and receipt['metadata_only'] is True
        receipts.append(receipt)
    assert receipts[0]['source_lock_sha256']!=receipts[1]['source_lock_sha256']
    assert receipts[0]['shard_headers_sha256']==receipts[1]['shard_headers_sha256']


@pytest.mark.parametrize('layers',[(0,),(1,39)])
def test_lock_loader_accepts_arbitrary_supported_replacement_subsets(full_bytes,tmp_path,layers):
    from dataclasses import replace
    from mirage.model_composition import OverlayRecipe,ReplacementLock,ReplacementTensor,FileLock,write_composition_lock
    root,tokenizer,r=full_bytes
    base=create_composition_lock(r,source=root,tokenizer=tokenizer)
    tensors=[];cursor=1024
    for layer in layers:
        for kind,dtype,shape in [('scale','F8_E8M0',(160,256)),('weight','F8_E4M3',(5120,8192))]:
            length=shape[0]*shape[1]
            tensors.append(ReplacementTensor(f'layers.{layer}.attn.wo_b.{kind}',dtype,shape,cursor,length));cursor+=length
    replacement=ReplacementLock(FileLock('any.safetensors',cursor,'d'*64),'e'*64,tuple(tensors))
    lock=replace(base,recipe=replace(r,overlay=OverlayRecipe('tensor-replace','custom/patch','b'*40,'any.safetensors','d'*64)),replacement=replacement)
    output=tmp_path/'selected.json';write_composition_lock(output,lock)
    assert load_composition_lock(output)==lock


def test_prepare_cli_loads_whole_lock_and_accepts_base_without_patch(full_bytes,tmp_path,monkeypatch,capsys):
    import sys
    from mirage.model_composition import write_composition_lock
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    root,tokenizer,r=full_bytes
    lock=create_composition_lock(r,source=root,tokenizer=tokenizer)
    path=tmp_path/'composition.json';write_composition_lock(path,lock)
    calls=[]
    def publish(stage,patch,**options):
        calls.append((stage,patch,options));return {'checked':True}
    monkeypatch.setattr(prepare,'publish_nvfp4_profiles',publish)
    monkeypatch.setattr(sys,'argv',['prepare','--stage',str(tmp_path/'stage'),'--rank','0',
        '--resident-states','4','--output',str(tmp_path/'output'),'--composition-lock',str(path)])
    prepare.main()
    assert calls[0][1] is None and calls[0][2]['composition']==lock
    assert json.loads(capsys.readouterr().out)=={'checked':True}


def test_public_lock_cli_base_and_two_real_byte_replacements(full_bytes,tmp_path,monkeypatch,capsys):
    """All three recipe forms use the public CLI and full local byte verification."""
    import hashlib,struct
    from mirage import model_composition as mc
    from runtime.experiments.deepseek_v41.nvfp4.composition import main
    root,tokenizer,_=full_bytes
    # Add three tiny local wo_b pairs to the otherwise real-byte expert source.
    # Only replacement tensor geometry is reduced at this private test boundary.
    shard=root/'model.safetensors';raw=shard.read_bytes();size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]);payload=bytearray(raw[8+size:])
    pairs={}
    for layer in (10,12,20):
        for kind,dtype,shape in [('scale','F8_E8M0',[1,4]),('weight','F8_E4M3',[2,6])]:
            name=f'layers.{layer}.attn.wo_b.{kind}';start=len(payload);length=shape[0]*shape[1]
            payload.extend(bytes([layer]) * length)
            header[name]={'dtype':dtype,'shape':shape,'data_offsets':[start,start+length]}
            pairs[name]=(dtype,tuple(shape),length)
    encoded=json.dumps(header,separators=(',',':')).encode()
    shard.write_bytes(struct.pack('<Q',len(encoded))+encoded+payload)
    index=root/'model.safetensors.index.json';index_doc=json.loads(index.read_bytes())
    index_doc['weight_map'].update({name:shard.name for name in pairs})
    index_doc['metadata']['total_size']=len(payload);index.write_text(json.dumps(index_doc))
    def tiny_replacement(tensors,extent):
        assert len(tensors)>=2 and len(tensors)%2==0 and extent>8
        assert all((t.dtype,t.shape,t.length)==pairs[t.name] for t in tensors)
        prefixes={t.name.rsplit('.',1)[0] for t in tensors}
        assert {t.name for t in tensors}=={f'{prefix}.{kind}' for prefix in prefixes for kind in ('weight','scale')}
    monkeypatch.setattr(mc,'_validate_replacement',tiny_replacement)
    locks=[]
    for name,layers in [('base',()),('first.safetensors',(10,)),('second.safetensors',(12,20))]:
        value=recipe();value['served_model']='custom-'+name.replace('.safetensors','')
        patch=None
        if layers:
            patch=tmp_path/name
            header={};position=0
            for layer in layers:
                for kind,dtype,shape in [('scale','F8_E8M0',[1,4]),('weight','F8_E4M3',[2,6])]:
                    length=shape[0]*shape[1]
                    header[f'layers.{layer}.attn.wo_b.{kind}']={'dtype':dtype,'shape':shape,
                        'data_offsets':[position,position+length]}
                    position+=length
            encoded=json.dumps(header,sort_keys=True,separators=(',',':')).encode()
            with patch.open('wb') as stream:
                stream.write(struct.pack('<Q',len(encoded)));stream.write(encoded)
                chunk=b'\x05'*(1<<20)
                for _ in range(position//len(chunk)):stream.write(chunk)
                stream.write(chunk[:position%len(chunk)])
            value['overlay']={'kind':'tensor-replace','model_id':'other/patch',
                'revision':'b'*40,'filename':name,'sha256':hashlib.sha256(patch.read_bytes()).hexdigest()}
        recipe_path=tmp_path/f'{name}.json';recipe_path.write_text(json.dumps(value))
        lock_path=tmp_path/f'{name}.lock.json'
        args=['lock','--recipe',str(recipe_path),'--source',str(root),'--tokenizer',str(tokenizer),
              '--output',str(lock_path)]
        if patch is not None:args.extend(['--patch',str(patch)])
        assert main(args)==0
        locks.append(load_composition_lock(lock_path))
    capsys.readouterr()
    assert locks[0].replacement is None
    assert [lock.replacement.file.path for lock in locks[1:]]==['first.safetensors','second.safetensors']
    assert len({lock.composition_sha256 for lock in locks})==3
    assert len({lock.source.source_sha256 for lock in locks})==1


def test_legacy_serialization_frozen_before_native_change(full_bytes):
    import hashlib
    from mirage.model_composition import canonical, source_receipt_bytes
    root,tokenizer,r=full_bytes
    lock=create_composition_lock(r,source=root,tokenizer=tokenizer)
    expected=json.loads((ROOT/'tests/fixtures/legacy-v41-composition-goldens.json').read_bytes())
    assert {
        'recipe_sha256':hashlib.sha256(canonical(r.to_dict())).hexdigest(),
        'lock_sha256':hashlib.sha256(canonical(lock.to_dict())).hexdigest(),
        'receipt_sha256':hashlib.sha256(source_receipt_bytes(lock.source)).hexdigest(),
    } == expected


def test_composition_source_dispatch_preserves_nvfp4_verifier(full_bytes):
    from mirage.model_composition import load_composition_source
    from mirage.adapters.deepseek_v41_nvfp4_source import VerifiedNvfp4Source
    root,tokenizer,r=full_bytes
    lock=create_composition_lock(r,source=root,tokenizer=tokenizer)
    result=load_composition_source(root,composition=lock)
    assert isinstance(result,VerifiedNvfp4Source) and result.source_lock==lock.source
