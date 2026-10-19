"""Full local package bytes at the release/deploy composition boundary.

The imported fixture substitutes tiny resident geometry and memory policy only;
compiler, package hashing, binding, publication and receipt checks run normally.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from test_deepseek_v41_nvfp4_overlay import (inputs, selected_publication, private_profile_flow,
    selected_composition, synthetic_patch, _write_json, overlay)
from test_deepseek_v41_nvfp4_deploy import _desc, _target_base
from runtime.experiments.deepseek_v41.nvfp4 import build, deploy
from mirage.model_composition import source_receipt_bytes, FileLock


@pytest.fixture
def published(selected_publication,tmp_path,monkeypatch,request):
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    from mirage import model_composition as mc
    stages,prepare = selected_publication
    patch = None
    if getattr(request,'param',False):
        patch=tmp_path/'selected.safetensors'; synthetic_patch(patch,layers=(10,))
    from mirage.model_binding import bind_model_package
    for rank,stage in stages.items():
        # Release owner labels are rank0/rank1. Retain the tiny fixture's physical paths.
        def owner(value):
            if isinstance(value,dict): return {k:owner(v) for k,v in value.items()}
            if isinstance(value,list): return [owner(v) for v in value]
            return f'rank{rank}' if value=='node-a' else value
        root=owner(overlay._json(stage/'model/model.index.json'))
        plan=owner(overlay._json(stage/'model/plan.json'))
        root['plan']['index_sha256']=_write_json(stage/'model/plan.json',plan)
        resident=owner(overlay._json(stage/'model/resident/index.json'))
        resident['plan_sha256']=root['plan']['index_sha256']
        root['resident']['index_sha256']=_write_json(stage/'model/resident/index.json',resident)
        for child in root['experts']:
            path=stage/'model'/child['relative_path']
            child['index_sha256']=_write_json(path,owner(overlay._json(path)))
        root_sha=_write_json(stage/'model/model.index.json',root)
        for name in ('activation.json','memory-budget.json','mounts.json'):
            doc=owner(overlay._json(stage/name));doc['model_index_sha256']=root_sha
            if name=='memory-budget.json':doc['plan_sha256']=root['plan']['index_sha256']
            _write_json(stage/name,doc)
        (stage/'binding.json').unlink()
        bind_model_package(stage/'model',stage/'binding.json',expected_model_index_sha256=root_sha)
        layout=load_nvfp4_kernel_layout(stage/'kernel-layout.json')
        producer=overlay._json(stage/'package-identity.json')
        producer['build_identity_sha256']=hashlib.sha256(build._canonical({
            'compiler_id':'mirage.deepseek_v41.nvfp4.v1','package_schema_version':1,'target_sm':'sm_121',
            'kernel_id':producer['kernel_id'],'quantization_id':producer['quantization_id'],
            'kernel_layout_sha256':layout.layout_sha256,'scratch_bytes':layout.scratch_bytes,'alignment':layout.alignment})).hexdigest()
        _write_json(stage/'package-identity.json',producer)
    lock=selected_composition(stages,patch)
    # Give the metadata-only fixture a closed source inventory for strict lock loading.
    source=replace(lock.source,audit=replace(lock.source.audit,shard_headers_sha256={'fixture.safetensors':'a'*64}),
                   files=tuple(sorted((*lock.source.files,FileLock('fixture.safetensors',1,'b'*64)),key=lambda f:f.path)))
    lock=replace(lock,source=source)
    monkeypatch.setattr(mc,'TOKENIZER_SHA256',source.tokenizer_sha256)
    if patch:
        def tiny_inventory(tensors,extent):
            assert all(t.shape in ((2,6),(1,4)) for t in tensors)
            expanded=tuple(replace(t,shape=(5120,8192) if t.name.endswith('weight') else (160,256),
                length=5120*8192 if t.name.endswith('weight') else 160*256) for t in tensors)
            # Existing fixture/public overlay checks own actual tiny extents. Real
            # lock-loader geometry has independent Task1 production metadata coverage.
            assert len(expanded)==2 and extent==patch.stat().st_size
        monkeypatch.setattr(mc,'_validate_replacement',tiny_inventory)
    for stage in stages.values():
        _write_json(stage/'source-lock.json',source.to_dict())
        producer=overlay._json(stage/'package-identity.json')
        producer.update(source_lock_sha256=source.source_sha256,authority_sha256=source.source_sha256,
                        source_receipt_sha256=hashlib.sha256(source_receipt_bytes(source)).hexdigest())
        _write_json(stage/'package-identity.json',producer)
    output=tmp_path/'published'
    prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
        output=output,mem_total_bytes=128*1024**3,composition=lock)
    source_path=tmp_path/'source.json';source_path.write_bytes(source_receipt_bytes(source))
    common={'source':{k:v for k,v in _desc(source_path).items() if k!='path'},
            'composition':{k:v for k,v in _desc(output/'composition-lock.json').items() if k!='path'},
            'layout':{k:v for k,v in _desc(output/'rank0/kernel-layout.json').items() if k!='path'},
            'tokenizer':{'bytes':1,'sha256':source.tokenizer_sha256},
            'overlay':None if patch is None else {k:v for k,v in _desc(patch).items() if k!='path'}}
    items=[]
    for rank in (0,1):
        root=output/f'rank{rank}'/'model'
        rows=[{'path':p.relative_to(root).as_posix(),**{k:v for k,v in _desc(p).items() if k!='path'}}
              for p in sorted(root.rglob('*')) if p.is_file()]
        inventory=tmp_path/f'inventory{rank}.json';_write_json(inventory,{'schema_version':1,'files':rows})
        producer=overlay._json(root.parent/'package-identity.json')
        items.append({'rank':rank,'root':str(root),'inventory':_desc(inventory),
                      'build_id':producer['build_identity_sha256'],'package_sha256':build._sha(root/'model.index.json')})
    return output,lock,items,common,source_path


@pytest.mark.parametrize('published',[False,True],indirect=True)
def test_composition_release_joins_actual_package_and_deploy_documents(published,tmp_path,monkeypatch):
    output,lock,items,common,source_path=published
    rows=[build._package_mapping(item,rank,common,source_path,composition=lock) for rank,item in enumerate(items)]
    assert rows[0][0]['build_id']==rows[1][0]['build_id']
    stage=output/'rank0'
    assert deploy._composition(stage,common)==lock
    observed,facts=deploy._fast_package(stage,0,items[0],common,source_path,rows[0][0])
    assert observed==rows[0][0] and facts=={k:v for k,v in rows[0][1].items() if k!='verification'}
    assert ('overlay-manifest.json' in deploy._documents(lock)) == (lock.replacement is not None)
    assert 'composition-receipt.json' in deploy._documents(lock)
    bad=list(row[1].copy() for row in rows);bad[1]['composition_sha256']='f'*64
    with pytest.raises(build.BuildError):build._complementary_packages(bad)
    before=(stage/'composition-receipt.json').read_bytes()
    receipt=json.loads(before);receipt['tp_rank']=1;_write_json(stage/'composition-receipt.json',receipt)
    with pytest.raises(build.BuildError,match='composition package'):build._package_mapping(items[0],0,common,source_path,composition=lock)
    (stage/'composition-receipt.json').write_bytes(before)
    with pytest.raises(build.BuildError):build._package_mapping(items[0],0,common,source_path,composition=replace(lock,recipe=replace(lock.recipe,served_model='stale')))
    payload=stage/'model/resident/resident.pack'
    with payload.open('r+b') as f:f.write(b'corrupt')
    with pytest.raises(build.BuildError):build._package_mapping(items[0],0,common,source_path,composition=lock)


@pytest.mark.parametrize('published',[False,True],indirect=True)
def test_composition_destination_copy_rebinds_receipt(published,tmp_path,monkeypatch):
    from mirage import rule_h
    output,lock,items,common,source_path=published
    before,_=build._package_mapping(items[0],0,common,source_path,composition=lock)
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:128*1024**3)
    config={'source_stage':str(output/'rank0'),'stage':str(tmp_path/'destination'),'rank':0,
            'mem_total_bytes':128*1024**3,'resident_states':4,'active_limit':4,
            'common':common,'source_verification':_desc(source_path),'expected_package':before,'package':items[0]}
    receipt=deploy.finalize_rank(config)
    assert receipt['package']==before
    assert receipt['documents']['composition-receipt.json']['sha256'] != build._sha(output/'rank0/composition-receipt.json')
    assert deploy.observe_rank(Path(config['stage']),config,receipt)==receipt
    assert overlay.verify_nvfp4_composition_receipt(output/'rank0',rank=0,composition=lock)


@pytest.mark.parametrize('published',[False,True],indirect=True)
def test_composition_pair_v2_closed_inputs_and_release_identity(published,tmp_path,monkeypatch):
    """Pair assembly seam; host binaries and complementary geometry have separate tests.

    Actual paired publication and rank bytes are admitted here. The tiny fixture
    has a replicated expert pool, so only its domain ownership facts are supplied
    as complementary halves at the pair orchestration boundary.
    """
    import copy
    output,lock,items,common,source_path=published
    real_mapping=build._package_mapping
    def package(item,rank,observed,source,*,composition):
        assert composition==lock
        record,facts=real_mapping(item,rank,common,source,composition=composition)
        facts=copy.deepcopy({k:v for k,v in facts.items() if k!='verification'})
        for domain in facts['plan']['routed_domains']:
            domain.update(owned_expert_count=domain['expert_count']//2,owned_expert_start=rank*(domain['expert_count']//2))
        return record,facts
    monkeypatch.setattr(build,'_package_mapping',package)
    monkeypatch.setattr(build,'_pair_host',lambda row: (row,({'identity':{'inputs':{
        'source':'same-binary-source','authority_index_sha256':'a'*64,'dependencies':{}}}}, {'sha256':'b'*64})))
    token=tmp_path/'tokenizer';token.write_bytes(b'fixture-tokenizer')
    comparison=tmp_path/'comparison';comparison.write_bytes(b'pending')
    config={'schema_version':2,'mode':'pair','hosts':[{'host_id':'h0','rank':0},{'host_id':'h1','rank':1}],
        'packages':items,'common':{'source':_desc(source_path),'layout':_desc(output/'rank0/kernel-layout.json'),
            'composition':_desc(output/'composition-lock.json'),'tokenizer':_desc(token),
            'overlay':None if lock.replacement is None else _desc(tmp_path/'selected.safetensors')},
        'comparison':{'status':'pending','evidence':_desc(comparison)},'target_inputs':None}
    release=build.build_nvfp4_release(config,tmp_path/'release')
    assert release['identity']['composition']==lock.to_dict()
    assert release['identity']['common']['composition']==common['composition']
    for field in ('overlay','composition'):
        bad=copy.deepcopy(config);bad['common'].pop(field)
        with pytest.raises(build.BuildError,match='common'):build.build_nvfp4_release(bad,tmp_path/('missing-'+field))
    bad=copy.deepcopy(config);bad['schema_version']=1
    with pytest.raises(build.BuildError,match='common'):build.build_nvfp4_release(bad,tmp_path/'legacy')
    bad=copy.deepcopy(config);bad['common']['extra']=None
    with pytest.raises(build.BuildError,match='common'):build.build_nvfp4_release(bad,tmp_path/'extra')
    receipt=output/'rank1/composition-receipt.json';value=json.loads(receipt.read_text());value['composition_sha256']='f'*64;_write_json(receipt,value)
    with pytest.raises(build.BuildError,match='composition publication'):build.build_nvfp4_release(config,tmp_path/'stale-rank')


def test_composition_release_rejects_reserialized_source_receipt(published):
    output,lock,items,common,source_path=published
    build._package_mapping(items[0],0,common,source_path,composition=lock)
    original=source_path.read_bytes()
    source_path.write_text(json.dumps(json.loads(original),separators=(',',':')))
    assert source_path.read_bytes()!=original
    assert json.loads(source_path.read_bytes())==json.loads(original)
    common['source']={k:v for k,v in _desc(source_path).items() if k!='path'}
    producer=overlay._json(output/'rank0/package-identity.json')
    assert common['source']['sha256']!=producer['source_receipt_sha256']
    with pytest.raises(build.BuildError,match='composition package/common'):
        build._package_mapping(items[0],0,common,source_path,composition=lock)


def test_composition_release_rejects_resealed_false_source_receipt(published):
    output,lock,items,common,source_path=published
    stage=output/'rank0'
    producer=overlay._json(stage/'package-identity.json');producer['source_receipt_sha256']='f'*64
    _write_json(stage/'package-identity.json',producer)
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    profile=prepare.prepare_nvfp4_profile(stage,rank=0,resident_states=4,mem_total_bytes=128*1024**3,
        layout=load_nvfp4_kernel_layout(stage/'kernel-layout.json'),composition=lock)
    _write_json(stage/'activation.json',profile['activation'])
    _write_json(stage/'memory-budget.json',profile['memory_budget'])
    _write_json(stage/'nvfp4-profile.json',profile)
    (stage/'composition-receipt.json').unlink()
    overlay.write_nvfp4_composition_receipt(stage,rank=0,composition=lock)
    with pytest.raises(build.BuildError,match='composition package/common'):
        build._package_mapping(items[0],0,common,source_path,composition=lock)


def test_complementary_packages_require_equal_selected_architecture_and_attention():
    """The shared pair seam must not join facts from two model profiles."""
    import copy
    first={'model_identity':{'model_id':'selected','revision':'revision'},
        'plan':{'routed_domains':[{'expert_id_start':0,'expert_count':4,
            'owned_expert_start':0,'owned_expert_count':2}]},
        'overlay_id':None,'source_revision':'revision','layout_sha256':'a'*64,
        'composition_sha256':'b'*64,'source_lock_sha256':'c'*64,
        'architecture_profile':'deepseek-v41-flash-1017-mxfp4-sm121a-v1','attention_profile':'flash_1017_v1'}
    second=copy.deepcopy(first)
    second['plan']['routed_domains'][0]['owned_expert_start']=2
    build._complementary_packages([first,second])
    for key in ('architecture_profile','attention_profile','source_lock_sha256'):
        changed=copy.deepcopy(second);changed[key]='different'
        with pytest.raises(build.BuildError):build._complementary_packages([first,changed])
    # The legacy column-split shortcut must not admit a native selected profile.
    for row in (first,second):
        row['plan']['routed_domains'][0].update(expert_kernel_id=build.COLSPLIT_TARGET['kernel_id'],
            owned_expert_start=0,owned_expert_count=4)
    with pytest.raises(build.BuildError,match='complementary EP2'):
        build._complementary_packages([first,second])
