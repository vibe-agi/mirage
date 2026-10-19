"""Native release selection and portable destination admission, CPU only."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from runtime.experiments.deepseek_v41.nvfp4 import build, deploy, prepare, stage
from runtime.experiments.deepseek_v41.native_package import native_build_identity
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE, load_native_expert_layout
from mirage.adapters.deepseek_v41_native_promotion import native_composition_files, native_scheduling
from test_deepseek_v41_native_promotion import (native_retained_metadata, native_plans, literal_files,
    native_metadata, september_metadata, native_composition_pair, MEMORY, RESERVE)
from test_deepseek_v41_native_stage import native_inputs_context
from test_deepseek_v41_nvfp4_deploy import _desc, _target_base

EXTRA = ('mirage_deepseek_v41_fp4_gemv_test', 'mirage_deepseek_v41_prefill_ffn_test',
    'mirage_deepseek_v41_decode_twins_test', 'mirage_deepseek_v41_prefill_attention_test')


def test_native_cpu_commands_preserve_defaults_and_only_run_cpu_tests():
    old = build._native_commands()
    native = build._native_commands(profile_id=NATIVE_1017_PROFILE)
    assert native[0] == old[0]
    assert native[1][1] == old[1][1] + list(EXTRA)
    assert native[2:] == old[2:]
    assert next(c[1] for c in native if c[0] == 'cpu-ctest')[-1] == build.CPU_CTEST
    assert all(not argv[0].startswith('/workspace/output/native/') for _, argv, _ in native)
    with pytest.raises(build.BuildError): build._native_commands(profile_id='unknown')


def native_target(lock):
    layout = load_native_expert_layout()
    base = _target_base()
    base.update(model_id=lock.source.model_id, source_revision=lock.source.revision,
        overlay_sha256=None if lock.replacement is None else lock.replacement.file.sha256,
        layout_sha256=layout.layout_sha256, kernel_id=layout.kernel_id,
        quantization_id=layout.quantization_id, block_bytes=layout.block_bytes,
        workspace_bytes_per_token=layout.workspace_bytes_per_token,
        build_id=hashlib.sha256(build._canonical(native_build_identity(layout))).hexdigest())
    return base


def test_native_target_uses_real_layout_and_producer(native_retained_metadata):
    _, lock, _ = native_retained_metadata
    base = native_target(lock)
    assert build._build_identity(load_native_expert_layout()) == native_build_identity(load_native_expert_layout())
    target = build.derive_target(base, 'e'*64, composition=lock)
    assert target == dict(base, schema_version=3, release_build_id='e'*64,
        architecture_profile=NATIVE_1017_PROFILE, composition_sha256=lock.composition_sha256,
        source_layout_sha256=lock.source.normalized_layout_sha256)
    for field in ('source_revision', 'overlay_sha256', 'layout_sha256', 'model_id', 'kernel_id',
            'target_sm', 'code_arch', 'quantization_id', 'served_model', 'block_bytes',
            'workspace_bytes_per_token', 'build_id'):
        changed = dict(base, **{field: 'f'*64 if isinstance(base[field], str) else 1})
        with pytest.raises(build.BuildError): build.derive_target(changed, 'e'*64, composition=lock)
    for field in ('block_bytes','workspace_bytes_per_token'):
        for value in (True, float(base[field])):
            with pytest.raises(build.BuildError): build.derive_target(dict(base, **{field:value}), 'e'*64, composition=lock)
    with pytest.raises(build.BuildError): build.derive_target(base, 'e'*64)


def test_native_schema_selection_is_closed(tmp_path):
    for mode, schema in (('local', 1), ('pair', 2)):
        with pytest.raises(build.BuildError):
            build.build_composition_release({'mode':mode,'schema_version':schema,
                'architecture_profile':NATIVE_1017_PROFILE}, tmp_path/mode)
    with pytest.raises(build.BuildError):
        build.build_nvfp4_release({'mode':'local','schema_version':2,
            'architecture_profile':NATIVE_1017_PROFILE},tmp_path/'legacy')


def test_native_bundle_domain_is_distinct(tmp_path):
    path=tmp_path/'binary'; path.write_bytes(b'cpu artifact')
    rows=[{'path':path.name,'bytes':path.stat().st_size,'sha256':build._sha(path)}]
    assert build._bundle(tmp_path,rows,profile_id=NATIVE_1017_PROFILE)['bundle_id'] == build.canonical_digest(rows,'mirage.v41.native.artifact-bundle.v1')
    assert build._bundle(tmp_path,rows)['bundle_id'] == build.canonical_digest(rows,'mirage.v41.nvfp4.artifact-bundle.v1')

@pytest.fixture
def native_published(native_composition_pair, tmp_path, monkeypatch, request):
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    from mirage.model_binding import bind_model_package
    from mirage.model_composition import source_receipt_bytes
    from test_model_package import _write_json
    c=native_composition_pair
    original_derive=prepare.derive_native_profile
    def private_derive(**kwargs):
        result=original_derive(**kwargs)
        result['active_limit']=4
        result.pop('profile_sha256')
        result['profile_sha256']=prepare._digest(result)
        return result
    monkeypatch.setattr(prepare,'derive_native_profile',private_derive)
    lock=c.patched if getattr(request,'param',False) else c.base
    if lock.replacement is not None:
        from mirage import model_composition as mc
        from dataclasses import replace
        original_validate=mc._validate_replacement
        def tiny_inventory(tensors,extent):
            assert all(t.shape in ((2,6),(1,4)) for t in tensors)
            expanded=[];offset=min(t.offset for t in tensors)
            for t in sorted(tensors,key=lambda t:t.offset):
                length=5120*8192 if t.name.endswith('weight') else 160*256
                expanded.append(replace(t,offset=offset,shape=(5120,8192) if t.name.endswith('weight') else (160,256),length=length))
                offset+=length
            original_validate(tuple(expanded),offset)
            assert extent==c.patch.stat().st_size
        monkeypatch.setattr(mc,'_validate_replacement',tiny_inventory)
    layout=load_native_expert_layout()
    producer_digest=hashlib.sha256(build._canonical(native_build_identity(layout))).hexdigest()
    for rank in (0,1):
        root=c.pair/f'rank{rank}'
        def owner(value):
            if isinstance(value,dict): return {k:owner(v) for k,v in value.items()}
            if isinstance(value,list): return [owner(v) for v in value]
            return f'rank{rank}' if value=='node-a' else value
        index=owner(overlay._json(root/'model/model.index.json'))
        plan=owner(overlay._json(root/'model/plan.json'))
        index['plan']['index_sha256']=_write_json(root/'model/plan.json',plan)
        resident=owner(overlay._json(root/'model/resident/index.json'))
        resident['plan_sha256']=index['plan']['index_sha256']
        index['resident']['index_sha256']=_write_json(root/'model/resident/index.json',resident)
        for child in index['experts']:
            child['index_sha256']=_write_json(root/'model'/child['relative_path'],owner(overlay._json(root/'model'/child['relative_path'])))
        index_sha=_write_json(root/'model/model.index.json',index)
        _write_json(root/'kernel-layout.json',layout.to_dict())
        _write_json(root/'package-identity.json',dict(tp_rank=rank,revision=lock.source.revision,
            kernel_layout_sha256=layout.layout_sha256,build_identity_sha256=producer_digest,
            source_receipt_sha256=hashlib.sha256(source_receipt_bytes(lock.source)).hexdigest()))
        for name in ('activation.json','memory-budget.json','mounts.json'):
            doc=owner(overlay._json(root/name));doc['model_index_sha256']=index_sha
            if name=='memory-budget.json':doc['plan_sha256']=index['plan']['index_sha256']
            _write_json(root/name,doc)
        (root/'binding.json').unlink()
        bind_model_package(root/'model',root/'binding.json',expected_model_index_sha256=index_sha)
        provenance=overlay._json(root/'stage-provenance.json')
        provenance.update(model_index_sha256=index_sha,
            expert_producer_identity_sha256=build._sha(root/'package-identity.json'))
        provenance['stage_files']={name:build._sha(root/name) for name in provenance['stage_files']}
        _write_json(root/'stage-provenance.json',provenance)
        profile=prepare.prepare_composition_profile(root,composition=c.base,rank=rank,resident_states=4,
            mem_total_bytes=MEMORY[rank],additional_host_reserve_bytes=RESERVE,scheduling=native_scheduling(prefill_overlap=True))
        for name,doc in (('activation.json',profile['activation']),('memory-budget.json',profile['memory_budget']),('runtime-profile.json',profile)):
            _write_json(root/name,doc)
        completion=overlay._json(root/'publication.json')
        completion.update(model_index_sha256=index_sha,stage_provenance_sha256=build._sha(root/'stage-provenance.json'),
            binding_sha256=build._sha(root/'binding.json'),**{k:profile[k] for k in ('profile_sha256','activation_sha256','memory_budget_sha256')})
        _write_json(root/'publication.json',completion)
    output=tmp_path/'release-native-package'
    prepare.publish_composition_profiles(c.pair,c.patch if lock.replacement else None,composition=lock,
        output=output,resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),
        additional_host_reserve_bytes=RESERVE,scheduling=native_scheduling(prefill_overlap=True))
    source_path=tmp_path/'source-receipt.json';source_path.write_bytes(source_receipt_bytes(lock.source))
    pin=lambda path:{k:v for k,v in _desc(path).items() if k!='path'}
    common={'source':pin(source_path),'layout':pin(output/'rank0/kernel-layout.json'),
        'composition':pin(output/'composition-lock.json'),'tokenizer':{'bytes':1,'sha256':lock.source.tokenizer_sha256},
        'overlay':pin(c.patch) if lock.replacement else None}
    items=[]
    for rank in (0,1):
        root=output/f'rank{rank}'/'model'
        rows=[dict(path=p.relative_to(root).as_posix(),**pin(p)) for p in sorted(root.rglob('*')) if p.is_file()]
        inventory=tmp_path/f'native-inventory{rank}.json';_write_json(inventory,{'schema_version':1,'files':rows})
        items.append(dict(rank=rank,root=str(root),inventory=_desc(inventory),build_id=producer_digest,
            package_sha256=build._sha(root/'model.index.json')))
    return output,lock,items,common,source_path


@pytest.mark.parametrize('native_published',[False,True],indirect=True)
def test_native_package_mapping_admits_exact_closure(native_published):
    output,lock,items,common,source=native_published
    row,facts=build._package_mapping(items[0],0,common,source,composition=lock)
    assert facts['architecture_profile']==NATIVE_1017_PROFILE
    assert facts['attention_profile']=='flash_1017_v1'
    assert 'hf_quant_config.json' not in row['metadata']
    names=deploy._documents(lock,output/'rank0')
    assert set(native_composition_files(patched=lock.replacement is not None)) <= set(names)
    assert 'nvfp4-profile.json' not in names
    bad=dict(items[0],build_id='f'*64)
    with pytest.raises(build.BuildError):build._package_mapping(bad,0,common,source,composition=lock)


def destination_config(native_published,tmp_path,rank=0):
    output,lock,items,common,source=native_published
    before,_=build._package_mapping(items[rank],rank,common,source,composition=lock)
    return dict(source_stage=str(output/f'rank{rank}'),stage=str(tmp_path/f'destination{rank}'),rank=rank,
        mem_total_bytes=MEMORY[rank],resident_states=4,active_limit=4,common=common,
        source_verification=_desc(source),expected_package=before,package=items[rank],
        additional_host_reserve_bytes=RESERVE,scheduling=native_scheduling(prefill_overlap=True))


@pytest.mark.parametrize('native_published',[False,True],indirect=True)
def test_native_destination_copies_rebinds_and_preserves_evidence(native_published,tmp_path,monkeypatch):
    from mirage import rule_h
    from mirage.adapters.deepseek_v41_native_overlay import verify_composition_receipt
    for rank in (0,1):
        config=destination_config(native_published,tmp_path,rank)
        monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[rank])
        config['mem_total_bytes']+=4096
        monkeypatch.setattr(rule_h,'read_mem_total',lambda:config['mem_total_bytes'])
        source=Path(config['source_stage']);destination=Path(config['stage'])
        receipt=deploy.finalize_rank(config)
        assert receipt['kind']=='mirage.v41.native.destination-acceptance'
        assert receipt['mem_total_bytes']==MEMORY[rank]+4096
        assert receipt['documents']['activation.json']['sha256']!=build._sha(source/'activation.json')
        assert receipt['documents']['runtime-profile.json']['sha256']!=build._sha(source/'runtime-profile.json')
        assert receipt['documents']['binding.json']['sha256']!=build._sha(source/'binding.json')
        assert receipt['documents']['composition-receipt.json']['sha256']!=build._sha(source/'composition-receipt.json')
        assert deploy.observe_rank(destination,config,receipt)==receipt
        verify_composition_receipt(destination,rank=rank,composition=native_published[1])
        for name in ('source-verification.json','literal-provenance.json','byte-audit.json','stage-provenance.json',
                'literal-inputs/rope-generation-receipt.json','literal-inputs/engram-hash-receipt.json'):
            assert (destination/name).read_bytes()==(source/name).read_bytes()
        for p in (source/'model').rglob('*'):
            if p.is_file():assert (destination/p.relative_to(source)).read_bytes()==p.read_bytes()
        # Pinned acceptance bytes must fail before altered binding can re-authorize payloads.
        (destination/'binding.json').write_bytes((source/'binding.json').read_bytes())
        with pytest.raises(deploy.DeployError):deploy.observe_rank(destination,config,receipt)


@pytest.mark.parametrize('name',('hf_quant_config.json','headers','nvfp4-profile.json','colsplit-provenance.json'))
def test_native_destination_rechecks_exclusions_after_copy(native_published,tmp_path,monkeypatch,name):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    real=deploy.shutil.copyfile
    def insert(source,dest,*a,**kw):
        result=real(source,dest,*a,**kw)
        forbidden=Path(config['source_stage'])/name
        if not forbidden.is_symlink():forbidden.symlink_to('missing-forbidden-target')
        return result
    monkeypatch.setattr(deploy.shutil,'copyfile',insert)
    with pytest.raises((ValueError,OSError)):
        deploy.finalize_rank(config)
    assert not Path(config['stage'],'destination-completion.json').exists()


def native_local_fixture(tmp_path, rank):
    """Real receipt/AOT/library byte validation, with nonexecuted tiny ELF fixtures."""
    from test_deepseek_v41_nvfp4_deploy import _local_fixture, _file, _json_file, _library_output
    host=_local_fixture(tmp_path,rank)
    root=Path(host['artifact_bundle']['root'])
    receipt_path=Path(host['local_receipt']['path'])
    receipt=build._json(receipt_path)
    for name in EXTRA:_file(root/'native/bin'/name,name.encode())
    artifacts,aot=build._output_artifacts(root,receipt['identity']['inputs'],profile_id=NATIVE_1017_PROFILE)
    libraries=_library_output(root,artifacts)
    receipt['identity'].update(architecture_profile=NATIVE_1017_PROFILE,artifacts=artifacts,aot=aot,runtime_libraries=libraries)
    receipt.update(kind='mirage.v41.native.local-build',
        local_build_id=build.canonical_digest(receipt['identity'],'mirage.v41.native.local-build.v1'))
    for group,commands in (('native',build._native_commands(profile_id=NATIVE_1017_PROFILE)),
            ('elf',[['elf-inventory',['python3','-c',build._elf_inventory(NATIVE_1017_PROFILE)],120]])):
        receipt['execution'][group]['phases']=[dict(argv=argv,exit_code=0,timeout=False) for _,argv,_ in commands]
    _json_file(receipt_path,receipt);host['local_receipt']=_desc(receipt_path)
    records=artifacts+aot['cubins']+[aot['receipt'],libraries['receipt']]+libraries['files']+[build._artifact(root/'native-consumed-files.json',root)]
    records=[{k:r[k] for k in ('path','bytes','sha256')} for r in records]
    inventory=Path(host['artifact_bundle']['inventory']['path'])
    _json_file(inventory,dict(schema_version=1,files=sorted(records,key=lambda r:r['path'])))
    host['artifact_bundle']['inventory']=_desc(inventory)
    return host


def test_native_local_receipt_cannot_substitute_nvfp4_or_changed_artifacts(tmp_path):
    from test_deepseek_v41_nvfp4_deploy import _local_fixture, _json_file
    native=native_local_fixture(tmp_path/'native',0)
    observed,(receipt,_)=build._pair_host(native,profile_id=NATIVE_1017_PROFILE)
    assert receipt['gpu_evidence']=='not_run'
    assert observed['identity_receipt_id']==build.canonical_digest(receipt['identity'],'mirage.v41.native.local-identity-receipt.v1')
    assert {a['name'] for a in observed['artifacts']}==set(build.NATIVE_TARGETS+EXTRA+('mirage-model-server',))
    with pytest.raises(build.BuildError):build._pair_host(native)
    nv=_local_fixture(tmp_path/'nv',0)
    with pytest.raises(build.BuildError):build._pair_host(nv,profile_id=NATIVE_1017_PROFILE)
    # Relabeling an old identity and digest still lacks native command/artifact evidence.
    path=Path(nv['local_receipt']['path']);body=build._json(path)
    body['identity']['architecture_profile']=NATIVE_1017_PROFILE
    body.update(kind='mirage.v41.native.local-build',local_build_id=build.canonical_digest(body['identity'],'mirage.v41.native.local-build.v1'))
    _json_file(path,body);nv['local_receipt']=_desc(path)
    with pytest.raises(build.BuildError):build._pair_host(nv,profile_id=NATIVE_1017_PROFILE)
    body['execution']=copy.deepcopy(receipt['execution'])
    _json_file(path,body);nv['local_receipt']=_desc(path)
    with pytest.raises(build.BuildError,match='required output mirage_deepseek_v41_fp4_gemv_test count 0'):
        build._pair_host(nv,profile_id=NATIVE_1017_PROFILE)
    binary=Path(native['artifact_bundle']['root'])/'native/bin'/EXTRA[0]
    binary.write_bytes(b'changed actual executable')
    with pytest.raises(build.BuildError):build._pair_host(native,profile_id=NATIVE_1017_PROFILE)


def test_native_local_fake_execution_keeps_real_artifact_selection(tmp_path,monkeypatch):
    from test_deepseek_v41_nvfp4_deploy import _aot_output,_library_output,_json_file
    host=native_local_fixture(tmp_path/'input',0)
    receipt=build._json(Path(host['local_receipt']['path']))
    inputs=receipt['identity']['inputs']
    source=tmp_path/'source';source.mkdir()
    paths={name:tmp_path/name for name in ('cutlass','json','wheel','provenance','rust','vendor')}
    for path in paths.values():path.mkdir()
    monkeypatch.setattr(build,'_preflight_local',lambda config:({
        'source':source,'paths':paths,'image':'sha256:'+'a'*64,
        'bounds':{'native_outer_seconds':1800,'rust_outer_seconds':1800},'observations':{},'deb_roots':{}},inputs))
    phases_seen=[]
    def execute(image,name,mounts,output,phases,env,timeout,memory):
        phases_seen.extend(phases)
        if name.endswith('-elf'):
            _aot_output(output)
            for binary in EXTRA:(output/'native/bin'/binary).write_bytes(binary.encode())
            artifacts,_=build._output_artifacts(output,inputs,profile_id=NATIVE_1017_PROFILE)
            _library_output(output,artifacts)
            (output/'native-consumed-files.json').write_bytes(Path(host['artifact_bundle']['root'],'native-consumed-files.json').read_bytes())
        for phase,_,_ in phases:
            if phase=='cpu-ctest':(output/(phase+'.stdout')).write_text('100% tests passed, 0 tests failed out of 3')
            if phase in ('cargo-schema-test','cargo-health-test'):(output/(phase+'.stdout')).write_text('test result: ok. 1 passed; 0 failed; 0 ignored')
        return dict(outer_exit_code=0,phases=[dict(argv=argv,exit_code=0,timeout=False) for _,argv,_ in phases])
    monkeypatch.setattr(build,'_docker_run',execute)
    monkeypatch.setattr(build,'_archive_file_origins',lambda roots,path:receipt['identity']['native_file_origins'])
    monkeypatch.setattr(build,'_publish_pending',lambda pending,output:pending.rename(output))
    result=build.build_composition_release(dict(schema_version=2,architecture_profile=NATIVE_1017_PROFILE,
        mode='local',host_id='host0',rank=0),tmp_path/'result')
    assert result['kind']=='mirage.v41.native.local-build' and result['gpu_evidence']=='not_run'
    assert result['local_build_id']==build.canonical_digest(result['identity'],'mirage.v41.native.local-build.v1')
    assert result['identity']['architecture_profile']==NATIVE_1017_PROFILE
    assert all(not argv[0].startswith('/workspace/output/native/') for _,argv,_ in phases_seen)
    build._completed_cpu_execution(result['execution'],profile_id=NATIVE_1017_PROFILE)


@pytest.mark.parametrize('native_published',[False,True],indirect=True)
def test_native_pair_release_uses_native_domain_and_final_activation_file_hashes(native_published,tmp_path,monkeypatch):
    from mirage import rule_h
    from test_model_package import _write_json
    output,lock,items,common,source=native_published
    real_mapping=build._package_mapping
    def package(item,rank,observed,source,*,composition):
        # The fixture retains the real tokenizer pin but supplies no tokenizer payload.
        # Package admission still joins the lock's tokenizer; pair orchestration
        # independently verifies the supplied tiny tokenizer descriptor.
        row,facts=real_mapping(item,rank,dict(observed,tokenizer=common['tokenizer']),source,composition=composition)
        facts=copy.deepcopy({k:v for k,v in facts.items() if k!='verification'})
        for domain in facts['plan']['routed_domains']:
            domain.update(owned_expert_count=domain['expert_count']//2,owned_expert_start=rank*(domain['expert_count']//2))
        return row,facts
    monkeypatch.setattr(build,'_package_mapping',package)
    hosts=[native_local_fixture(tmp_path/f'host{rank}',rank) for rank in (0,1)]
    monkeypatch.setattr(build,'_publish_pending',lambda pending,output:pending.rename(output))
    token=tmp_path/'tokenizer';token.write_bytes(b'fixture-tokenizer')
    comparison=tmp_path/'comparison';comparison.write_bytes(b'pending')
    config=dict(schema_version=3,architecture_profile=NATIVE_1017_PROFILE,mode='pair',hosts=hosts,packages=items,
        common=dict(source=_desc(source),layout=_desc(output/'rank0/kernel-layout.json'),composition=_desc(output/'composition-lock.json'),
            tokenizer=_desc(token),overlay=None if lock.replacement is None else _desc(tmp_path/'tiny-native.safetensors')),
        comparison=dict(status='pending',evidence=_desc(comparison)),target_inputs=None)
    release=build.build_composition_release(config,tmp_path/'release')
    assert release['kind']=='mirage.v41.native.pair-release' and release['state']=='candidate'
    assert release['build_id']==build.canonical_digest(release['identity'],'mirage.v41.native.ordered-pair-release.v1')
    assert release['build_id']!=build.canonical_digest(release['identity'],'mirage.v41.nvfp4.ordered-pair-release.v1')
    # Final target inputs come from the independently finalized destination files.
    destinations=[]
    for rank in (0,1):
        final=destination_config(native_published,tmp_path,rank)
        monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[rank])
        deploy.finalize_rank(final);destinations.append(Path(final['stage']))
    base=native_target(lock)
    base.update(package_sha256=[build._sha(p/'model/model.index.json') for p in destinations],
        activation_sha256=[build._sha(p/'activation.json') for p in destinations])
    target=tmp_path/'target-base.json';_write_json(target,base)
    config['target_inputs']=dict(target=_desc(target),model_indices=[_desc(p/'model/model.index.json') for p in destinations],
        activations=[_desc(p/'activation.json') for p in destinations])
    with_target=build.build_composition_release(config,tmp_path/'release-target')
    assert with_target['build_id']==release['build_id']
    assert build._json(tmp_path/'release-target/target.json')['activation_sha256']==base['activation_sha256']
    base['activation_sha256']=[build._json(p/'runtime-profile.json')['activation_sha256'] for p in destinations]
    _write_json(target,base);config['target_inputs']['target']=_desc(target)
    with pytest.raises(build.BuildError,match='activation file byte'):
        build.build_composition_release(config,tmp_path/'wrong-canonical-target')
    config['target_inputs']=None
    real_write=build._write_json
    original_receipt=(output/'rank0/composition-receipt.json').read_bytes()
    inventory_bytes={rank:Path(items[rank]['inventory']['path']).read_bytes() for rank in (0,1)}
    for mutation in ('namespace','runtime-artifact','receipt','inventory0','inventory1'):
        def insert_after_admission(path,value):
            real_write(path,value)
            if path.name=='target-contract.json':
                if mutation=='namespace':(output/'rank0/headers').symlink_to('forbidden-after-admission')
                elif mutation=='runtime-artifact':(Path(hosts[0]['artifact_bundle']['root'])/'native/bin'/EXTRA[0]).touch()
                elif mutation=='receipt':(output/'rank0/composition-receipt.json').write_bytes(original_receipt+b'\n')
                else:
                    rank=int(mutation[-1])
                    Path(items[rank]['inventory']['path']).write_bytes(inventory_bytes[rank]+b'\n')
        monkeypatch.setattr(build,'_write_json',insert_after_admission)
        result_path=tmp_path/('changed-after-admission-'+mutation)
        with pytest.raises(ValueError):build.build_composition_release(config,result_path)
        assert not result_path.exists()
        if mutation=='namespace':(output/'rank0/headers').unlink()
        (output/'rank0/composition-receipt.json').write_bytes(original_receipt)
        for rank in (0,1):Path(items[rank]['inventory']['path']).write_bytes(inventory_bytes[rank])
    monkeypatch.setattr(build,'_write_json',real_write)
    real_verify=build.verify_file
    def change_common_source_during_verification(path,identity):
        result=real_verify(path,identity)
        if path==source:source.touch()
        return result
    monkeypatch.setattr(build,'verify_file',change_common_source_during_verification)
    with pytest.raises(ValueError):
        build.build_composition_release(config,tmp_path/'changed-common-source-during-verification')


def test_native_destination_works_after_original_source_paths_disappear(native_published,tmp_path,monkeypatch):
    import shutil
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    # Producer mount paths may refer to the worker; portable admission owns local bytes.
    shutil.rmtree(tmp_path/'native-pair')
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    acceptance=deploy.finalize_rank(config)
    assert deploy.observe_rank(Path(config['stage']),config,acceptance)==acceptance


def test_native_destination_insufficient_memory_does_not_publish(native_published,tmp_path,monkeypatch):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path,1)
    config['mem_total_bytes']=RESERVE
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:RESERVE)
    with pytest.raises(ValueError):deploy.finalize_rank(config)
    assert not Path(config['stage']).exists()


@pytest.mark.parametrize('mutation',('namespace','payload','receipt'))
def test_native_acceptance_rechecks_after_collecting_final_documents(native_published,tmp_path,monkeypatch,mutation):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    root=Path(config['source_stage'])
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    real=deploy.descriptor
    def changed(path):
        result=real(path)
        if Path(path)==root/'composition-receipt.json':
            if mutation=='namespace':(root/'headers').symlink_to('absent-forbidden')
            elif mutation=='payload':(root/'model/resident/resident.pack').touch()
            else:(root/'composition-receipt.json').write_bytes((root/'composition-receipt.json').read_bytes()+b'\n')
        return result
    monkeypatch.setattr(deploy,'descriptor',changed)
    with pytest.raises(ValueError):deploy._rank_acceptance(root,config,config['expected_package'])


@pytest.mark.parametrize('field',('active_limit','resident_states','mem_total_bytes','additional_host_reserve_bytes','scheduling'))
def test_native_reuse_rejects_equal_value_json_type_substitution(native_published,tmp_path,monkeypatch,field):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    if field=='scheduling':config[field]=dict(config[field],joint_decode=False)
    else:config[field]=float(config[field])
    with pytest.raises(ValueError):
        deploy._rank_acceptance(Path(config['source_stage']),config,config['expected_package'])


def test_native_same_path_requires_the_original_pinned_package_inventory(native_published,tmp_path,monkeypatch):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    acceptance=deploy.finalize_rank(config)
    config.update(source_stage=config['stage'],reuse_same_path=True,
                  approved_acceptance=deploy.descriptor(Path(config['stage'])/'destination-completion.json'))
    reused=deploy.finalize_rank(config)
    assert reused.pop('reuse_same_path') is True
    assert reused==acceptance
    assert deploy.observe_rank(Path(config['stage']),config,acceptance)==acceptance
    payload=Path(config['stage'],'model/resident/resident.pack')
    raw=payload.read_bytes();payload.write_bytes(bytes([raw[0]^1])+raw[1:])
    # The immutable release inventory cannot be replaced with a newly computed
    # inventory or binding to authorize changed model bytes at the same path.
    with pytest.raises(ValueError):deploy.finalize_rank(config)
    with pytest.raises(ValueError):deploy.observe_rank(Path(config['stage']),config,acceptance)


@pytest.mark.parametrize('external',('source','inventory'))
def test_native_package_mapping_retains_external_files_through_final_boundary(native_published,monkeypatch,external):
    output,lock,items,common,source=native_published
    changed=source if external=='source' else Path(items[0]['inventory']['path'])
    real=build._artifact
    def change_after_admission(path,root):
        result=real(path,root)
        if path==output/'rank0/literal-inputs/engram-hash-receipt.json':
            changed.write_bytes(changed.read_bytes()+b'\n')
        return result
    monkeypatch.setattr(build,'_artifact',change_after_admission)
    with pytest.raises(ValueError):build._package_mapping(items[0],0,common,source,composition=lock)


@pytest.mark.parametrize('external',('source','inventory'))
def test_native_observe_rank_retains_external_files_after_descriptor_verification(native_published,tmp_path,monkeypatch,external):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    root=Path(config['source_stage'])
    changed=Path(config['source_verification']['path'] if external=='source' else config['package']['inventory']['path'])
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:config['mem_total_bytes'])
    acceptance=deploy._rank_acceptance(root,config,config['expected_package'])
    real=deploy.descriptor
    encounters=[]
    def change_after_external_verification(path):
        result=real(path)
        if Path(path)==root/'composition-receipt.json':
            encounters.append(path)
            if len(encounters)==2:
                changed.write_bytes(changed.read_bytes()+b'\n')
        return result
    monkeypatch.setattr(deploy,'descriptor',change_after_external_verification)
    with pytest.raises(ValueError):deploy.observe_rank(root,config,acceptance)


@pytest.mark.parametrize('external',('source','inventory'))
def test_native_package_mapping_pins_external_files_before_consumption(native_published,monkeypatch,external):
    _,lock,items,common,source=native_published
    changed=source if external=='source' else Path(items[0]['inventory']['path'])
    if external=='inventory':
        real=build.verify_file
        def change_after_verification(path,identity):
            result=real(path,identity)
            if path==changed:changed.touch()
            return result
        monkeypatch.setattr(build,'verify_file',change_after_verification)
    else:
        real=build._json
        def change_after_read(path):
            result=real(path)
            if path==changed:changed.touch()
            return result
        monkeypatch.setattr(build,'_json',change_after_read)
    with pytest.raises(ValueError):build._package_mapping(items[0],0,common,source,composition=lock)


@pytest.mark.parametrize('external',('source','inventory'))
def test_native_rank_acceptance_pins_external_files_before_verification(native_published,tmp_path,monkeypatch,external):
    from mirage import rule_h
    config=destination_config(native_published,tmp_path)
    changed=config['source_verification'] if external=='source' else config['package']['inventory']
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:config['mem_total_bytes'])
    real=deploy.verify
    def change_after_verification(desc):
        result=real(desc)
        if desc==changed:Path(desc['path']).touch()
        return result
    monkeypatch.setattr(deploy,'verify',change_after_verification)
    with pytest.raises(ValueError):
        deploy._rank_acceptance(Path(config['source_stage']),config,config['expected_package'])


@pytest.mark.parametrize('external',('receipt','inventory'))
def test_native_host_admission_pins_descriptors_before_first_verification(tmp_path,monkeypatch,external):
    host=native_local_fixture(tmp_path,0)
    changed=Path(host['local_receipt']['path'] if external=='receipt' else host['artifact_bundle']['inventory']['path'])
    real=build.verify_file
    encounters=[]
    def change_only_first_verification(path,identity):
        result=real(path,identity)
        if path==changed:
            encounters.append(path)
            if len(encounters)==1:changed.touch()
        return result
    monkeypatch.setattr(build,'verify_file',change_only_first_verification)
    with pytest.raises(ValueError):build._pair_host(host,profile_id=NATIVE_1017_PROFILE)

@pytest.mark.parametrize('fault',['resealed','inode','missing','completion-bytes','boolean'])
def test_native_recovery_requires_original_approval(native_published,tmp_path,monkeypatch,fault):
    from mirage import rule_h
    from runtime.experiments.deepseek_v41.nvfp4 import guard
    from mirage.adapters.deepseek_v41_native_overlay import write_composition_receipt
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    config=destination_config(native_published,tmp_path)
    original=deploy.finalize_rank(config)
    root=Path(config['stage'])
    retained=tmp_path/'approved.json';retained.write_bytes((root/'destination-completion.json').read_bytes())
    config.update(source_stage=str(root),reuse_same_path=True,approved_acceptance=deploy.descriptor(retained))
    if fault=='missing':config.pop('approved_acceptance')
    if fault=='completion-bytes':(root/'destination-completion.json').write_bytes(b'\n'+retained.read_bytes())
    if fault=='boolean':
        original['rank']=False
        retained.write_text(json.dumps(original));config['approved_acceptance']=deploy.descriptor(retained)
        (root/'destination-completion.json').write_bytes(retained.read_bytes())
    if fault in ('resealed','inode'):
        if fault=='inode':
            payload=root/'model/resident/resident.pack'
            replacement=payload.with_suffix('.new');replacement.write_bytes(payload.read_bytes());replacement.replace(payload)
            from mirage.model_binding import bind_model_package
            (root/'binding.json').unlink()
            bind_model_package(root/'model',root/'binding.json',expected_model_index_sha256=original['package']['package_sha256'])
        else:
            binding=root/'binding.json';binding.write_bytes(b'\n'+binding.read_bytes())
        profile=prepare.prepare_composition_profile(root,composition=native_published[1],rank=0,
            resident_states=4,mem_total_bytes=MEMORY[0],additional_host_reserve_bytes=config['additional_host_reserve_bytes'],scheduling=config['scheduling'])
        guard.put(root/'runtime-profile.json',profile)
        (root/'composition-receipt.json').unlink()
        write_composition_receipt(root,rank=0,composition=native_published[1])
    with pytest.raises(ValueError):deploy.finalize_rank(config)


def test_native_initial_copy_rejects_recovery_descriptor(native_published,tmp_path,monkeypatch):
    from mirage import rule_h
    monkeypatch.setattr(rule_h,'read_mem_total',lambda:MEMORY[0])
    config=destination_config(native_published,tmp_path)
    config['approved_acceptance']={'path':str(tmp_path/'unused'),'bytes':0,'sha256':'0'*64}
    with pytest.raises(ValueError):deploy.finalize_rank(config)
