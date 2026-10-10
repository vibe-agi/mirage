"""CPU bridge tests; synthetic private fixtures never admit production payloads."""
from pathlib import Path
import pytest
from mirage.errors import MirageError
from runtime.experiments.deepseek_v41.nvfp4 import stage


def test_incomplete_source_is_rejected(tmp_path):
    with pytest.raises(MirageError):
        stage.load_verified_nvfp4_source(tmp_path)


def test_header_evidence_cannot_be_a_build_source(tmp_path):
    (tmp_path / 'headers').mkdir()
    with pytest.raises(MirageError, match='metadata-only'):
        stage.load_verified_nvfp4_source(tmp_path)


def test_incomplete_stage_cannot_complete(tmp_path):
    with pytest.raises(MirageError):
        stage.bind_nvfp4_stage(tmp_path, rank=0, resident_states=4,
                               mem_total_bytes=128 * 1024**3)
    assert not (tmp_path / 'publication.json').exists()


@pytest.mark.parametrize('operation,protected',[
    ('plan','source'),('assemble','source'),('assemble','inputs'),('assemble','producer')])
@pytest.mark.parametrize('spelling',('nested','same','ancestor','output_alias','input_alias','dotdot'))
def test_output_overlap_rejected_before_protected_tree_mutation(tmp_path,monkeypatch,operation,protected,spelling):
    # Labelled private path fixtures. No payload/source admission is bypassed:
    # these checks must run before either admission or the publisher is reached.
    roots={name:tmp_path/name for name in ('source','inputs','producer')}
    for root in roots.values():
        root.mkdir(); (root/'immutable.bin').write_bytes(b'private immutable path fixture')
    selected=roots[protected]
    if spelling=='same': output=selected
    elif spelling=='ancestor': output=tmp_path
    elif spelling=='output_alias':
        alias=tmp_path/'output-alias'; alias.symlink_to(selected,target_is_directory=True)
        output=alias/'uncreated-parent/new-output'
    elif spelling=='input_alias':
        alias=tmp_path/'input-alias'; alias.symlink_to(selected,target_is_directory=True)
        roots[protected]=alias; output=selected/'uncreated-parent/new-output'
    elif spelling=='dotdot':
        detour=tmp_path/'detour'; detour.mkdir()
        output=detour/'..'/selected.name/'uncreated-parent/new-output'
    else: output=selected/'uncreated-parent/new-output'
    def snapshot():
        return {name:{str(path.relative_to(root)):(stage.LocalFileIdentity.from_stat(path.stat()),
                     stage._sha(path) if path.is_file() else None)
                     for path in (root,*root.rglob('*'))} for name,root in roots.items()}
    before=snapshot()
    def forbidden(*args,**kwargs):
        pytest.fail('overlapping output reached source admission or publication')
    monkeypatch.setattr(stage,'load_verified_nvfp4_source',forbidden)
    monkeypatch.setattr(stage,'_publish',forbidden)
    with pytest.raises(MirageError,match='output.*overlap'):
        if operation=='plan':
            stage.plan_nvfp4_stage_inputs(roots['source'],layout=tmp_path/'layout',
                tokenizer=tmp_path/'tokenizer',output=output)
        else:
            stage.assemble_nvfp4_stage(roots['source'],inputs=roots['inputs'],rank=0,
                expert_package=roots['producer'],literal_evidence=tmp_path/'literals',
                rope_literal=tmp_path/'rope',output=output)
    assert snapshot()==before
    assert not (selected/'uncreated-parent').exists()

# Everything below uses an explicit private closure. It exercises real file
# reads/compiler/package/binding/profile APIs; none of these tiny fixtures can
# pass load_verified_nvfp4_source or production closure admission.
import copy
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import shutil
import struct
from types import SimpleNamespace

from mirage.adapters import deepseek_v41_native_overlay as overlay
from mirage.adapters import deepseek_v41_nvfp4 as nv
from mirage.adapters.deepseek_fp4 import DeepseekFp4ExpertSource
from mirage.adapters.deepseek_v41 import DeepseekV41SourceTensor
from mirage.adapters.deepseek_v41_resident import compile_deepseek_v41_rank_resident_recipes
from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout, KERNEL_ID, QUANTIZATION_ID
from mirage.execution_build import CompiledExpertPayload, ExecutionBuildContract, compile_execution_package
from mirage.inspection import ModelInspection, TensorRecord
from mirage.model import ExpertKey
from mirage.model_binding import bind_model_package
from mirage.model_package import verify_model_package
from mirage.package import ExecutionTensorView
from mirage.physical import build_physical_manifest
from mirage.ownership import plan_expert_ownership
from mirage.resident_build import compile_resident_package, ResidentBuildContract, ResidentBuildRecipe
from test_model_package import _plan
from test_deepseek_v41_native_overlay import synthetic_patch
from runtime.experiments.deepseek_v41.nvfp4 import prepare

PUBLIC = Path(__file__).parent/'fixtures/model_metadata/deepseek-v41-nvfp4-source'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_shard(root, name, entries):
    header, data = {}, bytearray()
    for tensor,dtype,shape,payload,category,key in entries:
        begin = len(data); data.extend(payload)
        header[tensor] = {'dtype':dtype,'shape':list(shape),'data_offsets':[begin,len(data)]}
    raw = json.dumps(header,separators=(',',':')).encode()
    payload = struct.pack('<Q',len(raw))+raw+data
    (root/name).write_bytes(payload)
    return [TensorRecord(tensor,name,8+len(raw)+header[tensor]['data_offsets'][0],len(value),dtype,
                         tuple(shape),category,key)
            for tensor,dtype,shape,value,category,key in entries]


def private_fixture(root):
    root.mkdir()
    source = root/'source'; source.mkdir()
    layout = load_nvfp4_kernel_layout(PUBLIC/'kernel-layout.synthetic.json')
    entries = [('embed.weight','BF16',(4,),b'EMB0EMB1','other',None),
               ('router','BF16',(2,),b'ROUT','other',None)]
    values = {'embed.weight':b'EMB0EMB1','router':b'ROUT'}
    for layer in range(10,36):
        for kind,dtype,shape in (('weight','F8_E4M3',(2,6)),('scale','F8_E8M0',(1,4))):
            name = f'layers.{layer}.attn.wo_b.{kind}'
            payload = bytes((n+layer)%256 for n in range(shape[0]*shape[1]))
            entries.append((name,dtype,shape,payload,'other',None)); values[name] = payload
    records = write_shard(source,'resident.safetensors',entries)
    expert_records = []
    for rank in (0,1):
        entries = []
        for e in range(rank*2,(rank+1)*2):
            # Two actual synthetic blocks retain the native slot geometry.
            # Their tiny pool cannot satisfy production Rule H capacity.
            value = bytes([e+1])*layout.slot_bytes
            dtype,shape = ('U8',(len(value),)) if len(value)>4 else ('F32',())
            name = f'layers.1.ffn.experts.{e}.fixture.weight'
            entries.append((name,dtype,shape,value,'routed_expert',ExpertKey(1,e)))
        expert_records.extend(write_shard(source,f'experts{rank}.safetensors',entries))
    records.extend(expert_records)
    engram = []
    for layer in (1,14):
        entries = [(f'layers.{layer}.engram.embed.weight','F8_E4M3',(2,3),bytes([layer])*6,'other',None),
                   (f'layers.{layer}.engram.embed.scale','F8_E8M0',(2,1),bytes([layer+1])*2,'other',None)]
        engram.extend(write_shard(source,f'engram{layer}.safetensors',entries))
    records.extend(engram)
    sizes = {p.name:p.stat().st_size for p in source.iterdir()}
    total = sum(r.storage_bytes for r in records)
    source_layout = nv._normalized_layout(nv.SOURCE_LAYOUT_SHA256,nv.NORMALIZED_INDEX_SHA256)
    inspection = ModelInspection(1,str(source),nv.MODEL_ID,nv.REVISION,(),'synthetic-private-nv-stage',
        'none','none',40,4,1,len(records),total,total,source_layout,'0'*64,(),
        {r.expert:r.storage_bytes for r in expert_records},sizes,tuple(sorted(records,key=lambda r:r.name)),())
    operands = []
    for r in records:
        if r.category == 'routed_expert' or '.engram.embed.' in r.name: continue
        operands.append(DeepseekV41SourceTensor('text','fixture',None,None,r))
    for r in expert_records:
        operands.append(DeepseekV41SourceTensor('text','expert.fixture',1,r.expert.expert_id,r))
    for r in engram:
        role = 'engram.embed.'+r.name.rsplit('.',1)[1]
        operands.append(DeepseekV41SourceTensor('text',role,int(r.name.split('.')[1]),None,r))
    contract = SimpleNamespace(source_tensors=tuple(operands),source_layout_sha256=source_layout,
        config_canonical_sha256=nv.CONFIG_CANONICAL_SHA256,compress_ratios=(1,)*40,
        expert=SimpleNamespace(source_tensors=tuple(DeepseekFp4ExpertSource('fixture.weight',r.expert,r) for r in expert_records)))
    verified = SimpleNamespace(root=source,inspection=inspection,contract=contract,
        audit=SimpleNamespace(inspection_inventory_sha256=sha(b'labelled synthetic fixture inventory')),
        files={name:{'path':name,'bytes':size,'sha256':stage._sha(source/name)} for name,size in sizes.items()})
    physical = build_physical_manifest(inspection,plan_expert_ownership(inspection,('rank0','rank1')))
    plans,experts,stages = {},{},{}
    for rank in (0,1):
        plan = _plan()
        plan['identity'].update(model_id=nv.MODEL_ID,revision=nv.REVISION,source_layout_sha256=source_layout,
            graph_variant=f'deepseek-v41-flash-text-decode-tp2-rank{rank}',graph_sha256=str(rank+1)*64)
        plan['limits']['max_positions'] = stage.POSITIONS
        # One actual synthetic compressed-KV buffer supports real bank derivation.
        for buffer in plan['buffers']:
            if buffer['buffer_id'] == 'kv': buffer['buffer_id'] = 'state.layer.0.compressed_kv'
        for node in plan['nodes']:
            for field in ('inputs','outputs','mutable_state'):
                node[field] = ['state.layer.0.compressed_kv' if n == 'kv' else n for n in node[field]]
            node['resident_views'] = []
            if node['node_kind']=='routed-expert':
                node['kernel_id']=KERNEL_ID; node['workspace_bytes']=layout.scratch_bytes
        for domain in plan['routed_domains']:
            domain.update(expert_count=4,owned_expert_start=rank*2,owned_expert_count=2,
                          expert_kernel_id=KERNEL_ID,quantization_id=QUANTIZATION_ID)
        plan['resident_operands'] = []
        for source_operand in operands:
            record = source_operand.tensor
            if record.category=='routed_expert' or '.engram.embed.' in record.name: continue
            shape = list(record.shape)
            if record.name=='embed.weight': shape[0]//=2
            elif '.attn.wo_b.' in record.name: shape[1]//=2
            suffix = f'.rank{rank}' if record.name != 'router' else ''
            dtype,width = {'BF16':('bf16',2),'F8_E4M3':('fp8_e4m3',1),'F8_E8M0':('uint8',1)}[record.dtype]
            strides = [1] if len(shape)==1 else [shape[1],1]
            plan['resident_operands'].append({'view_id':'resident.'+record.name+suffix,'dtype':dtype,
                'element_bytes':width,'shape':shape,'element_strides':strides,
                'bytes':width*__import__('math').prod(shape)})
        plan['nodes'][0]['resident_views']=[o['view_id'] for o in plan['resident_operands']]
        producer = root/f'producer{rank}'; producer.mkdir()
        def compiler(block,reader):
            src=reader.read(block.tensors[0]); raw=src.payload
            dtype,shape=('uint8',(len(raw),)) if len(raw)>4 else ('fp32',(1,))
            return CompiledExpertPayload(raw,(ExecutionTensorView('fixture',0,len(raw),dtype,shape,(1,),sha(raw),(src.identity,)),))
        build = ExecutionBuildContract('synthetic-private-fixture','mirage-expert-execution-package',
            'routed-experts',nv.CONFIG_CANONICAL_SHA256,'sm_121',KERNEL_ID,1,QUANTIZATION_ID,{},
            {'bytes_per_token':layout.scratch_bytes,'max_tokens':1})
        requested = tuple(b.expert for b in physical.experts if b.owner==f'rank{rank}')
        compile_execution_package(physical,source,producer/'experts',owner=f'rank{rank}',experts=requested,
                                  contract=build,compile_block=compiler)
        expert = stage._json(producer/'experts/index.json','synthetic expert index')
        target = root/f'rank{rank}'; target.mkdir()
        recipes = compile_deepseek_v41_rank_resident_recipes(contract,plan,rank)
        root_sha,result = stage._assemble_model(verified,target,rank,plan,producer,expert,recipes,{},
            {'synthetic':True},resident_views=54,resident_pack_bytes=54*4096,
            byte_audit=lambda result:stage._audit_nvfp4_resident(verified,result,rank))
        for name in ('config.json','hf_quant_config.json'):
            shutil.copyfile(PUBLIC/name,target/name)
        (target/'model.safetensors.index.json').write_bytes(gzip.decompress((PUBLIC/'model.safetensors.index.json.gz').read_bytes()))
        shutil.copyfile(PUBLIC/'kernel-layout.synthetic.json',target/'kernel-layout.json')
        identity = {'schema_version':1,'kind':'deepseek-v41-nvfp4-rank-package',
            'model_id':nv.MODEL_ID,'revision':nv.REVISION,'tp_rank':rank,'target_sm':'sm_121','code_arch':'sm_121a',
            'kernel_id':KERNEL_ID,'quantization_id':QUANTIZATION_ID,'config_sha256':nv.CONFIG_CANONICAL_SHA256,
            'quantization_metadata_sha256':nv.QUANTIZATION_METADATA_SHA256,'original_index_sha256':nv.ORIGINAL_INDEX_SHA256,
            'normalized_index_sha256':nv.NORMALIZED_INDEX_SHA256,'source_inventory_sha256':nv.SOURCE_INVENTORY_SHA256,
            'source_layout_sha256':source_layout,'kernel_layout_sha256':layout.layout_sha256,
            'tokenizer_sha256':plan['identity']['tokenizer_sha256'],'synthetic':True}
        stage._put(target/'package-identity.json',identity)
        stage._put(target/'source-verification.json',{'synthetic_private_source_files':verified.files})
        stage._put(target/'literal-provenance.json',{'synthetic':True,'literal_views':[]})
        provenance = {'source_verification_sha256':stage._sha(target/'source-verification.json'),
            'literal_provenance_sha256':stage._sha(target/'literal-provenance.json'),
            'transform_contract':{'source_layout_sha256':source_layout,'kernel_layout_sha256':layout.layout_sha256,
                                  'tokenizer_sha256':plan['identity']['tokenizer_sha256']},
            'kind':'deepseek-v41-nvfp4-native-stage','tp_rank':rank,'state':'incomplete-unbound',
            'model_executed':False,'model_index_sha256':root_sha,'synthetic':True,
            'stage_files':{str(p.relative_to(target)):stage._sha(p) for p in target.rglob('*')
                if p.is_file() and p.stat().st_size and p.name!='resident.pack'}}
        stage._put(target/'stage-provenance.json',provenance)
        plans[rank],experts[rank],stages[rank] = plan,producer,target
    closure=overlay._Closure(weight_shape=(2,6),scale_shape=(1,4),prefix_bytes=None,patch_bytes=None,
        patch_sha256=None,views=54,pack_bytes=54*4096,changed_bytes=26*8)
    return verified,plans,experts,stages,closure,values


@pytest.fixture(scope='module')
def fixture_template(tmp_path_factory):
    return private_fixture(tmp_path_factory.mktemp('private-cpu-bridge')/'tree')


@pytest.fixture
def synthetic_pair(fixture_template,tmp_path,monkeypatch):
    verified,plans,experts,originals,closure,values=fixture_template
    stages={r:tmp_path/f'rank{r}' for r in (0,1)}
    for r in stages: shutil.copytree(originals[r],stages[r])
    # This is the sole consumer boundary override: production remains 1219
    # views / 6,473,715,712 bytes, with no public closure flags or bypasses.
    monkeypatch.setattr(prepare,'_PRODUCTION',closure)
    return verified,plans,experts,stages,closure,values


def materialize(stage_dir):
    for row in stage._json(stage_dir/'mounts.json','mounts')['mounts']:
        shutil.copyfile(row['source'],stage_dir/row['target'])


def test_real_compiler_emits_tp_halves_and_unaffected_bytes(synthetic_pair):
    verified,plans,experts,stages,closure,values=synthetic_pair
    for rank,target in stages.items():
        index=stage._json(target/'model/resident/index.json','resident')
        pack=(target/'model/resident/resident.pack').read_bytes()
        for view in index['views']:
            name=view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
            value=values[name]
            if name=='embed.weight': expected=value[rank*4:(rank+1)*4]
            elif '.attn.wo_b.' in name:
                columns=6 if name.endswith('weight') else 4
                expected=b''.join(value[start+rank*columns//2:start+(rank+1)*columns//2]
                    for start in range(0,len(value),columns))
            else: expected=value
            assert pack[view['offset']:view['offset']+view['length']]==expected
        audit=stage._json(target/'byte-audit.json','audit')
        assert audit['byte_exact'] is True
        assert audit['package_resident_bytes']==index['data_bytes']
        assert audit['excluded_bytes']['routed_experts']==sum(r.storage_bytes for r in verified.inspection.tensor_records if r.category=='routed_expert')
        assert audit['nvfp4_partition']['routed_records']==4
        assert not (target/'binding.json').exists()
        assert not (target/'publication.json').exists()
        assert len(stage._json(target/'model/model.index.json','root').get('artifacts',[]))==(4 if rank==0 else 0)


def test_private_flow_placeholders_fail_exact_pair_binds(synthetic_pair,private_profile_flow):
    _,_,_,stages,_,_=synthetic_pair
    for rank,target in stages.items():
        with pytest.raises(MirageError):
            stage.bind_nvfp4_stage(target,rank=rank,resident_states=4,mem_total_bytes=128*1024**3)
        assert not (target/'publication.json').exists()
        assert not (target/'binding.json').exists()
        materialize(target)
        verify_model_package(target/'model')
        receipt=stage.bind_nvfp4_stage(target,rank=rank,resident_states=4,mem_total_bytes=128*1024**3)
        assert receipt['model_executed'] is False
        assert receipt['positions']==[1048576]*4
        profile=stage._json(target/'nvfp4-profile.json','profile')
        assert private_profile_flow(target,profile,layout=load_nvfp4_kernel_layout(target/'kernel-layout.json'))==profile
        with pytest.raises(MirageError,match='sealed'):
            stage.bind_nvfp4_stage(target,rank=rank,resident_states=4,mem_total_bytes=128*1024**3)


@pytest.fixture(scope='module')
def production_geometry_plans():
    from test_deepseek_v41_rank_package import DeepseekV41RankPackageTest
    from mirage.adapters.deepseek_v41_plan import compile_deepseek_v41_rank_plan
    from mirage.adapters.deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract
    DeepseekV41RankPackageTest.setUpClass()
    old=DeepseekV41RankPackageTest.contract
    expert=DeepseekV41Nvfp4ExpertContract(5120,2304,40,384,6,10.,(),old.config_canonical_sha256,
                                        old.source_layout_sha256,'f'*64)
    contract=replace(old,expert=expert)
    plans=tuple(compile_deepseek_v41_rank_plan(contract,tp_rank=rank,model_id=nv.MODEL_ID,
        revision=nv.REVISION,tokenizer_sha256='c'*64,max_positions=1048576) for rank in (0,1))
    yield plans
    DeepseekV41RankPackageTest.tearDownClass()


@pytest.mark.parametrize('rank',(0,1))
@pytest.mark.parametrize('states',range(1,9))
def test_independent_production_geometry_profiles(production_geometry_plans,rank,states):
    # Declared production geometry, independent of the tiny file fixture.
    # No actual full-stage binding or execution receipt is produced here.
    plan=production_geometry_plans[rank]
    layout=load_nvfp4_kernel_layout(PUBLIC/'kernel-layout.synthetic.json')
    activation={'target':plan['identity'],'model_index_sha256':'a'*64,
        'expert_pools':[{'kernel_id':KERNEL_ID,'quantization_id':QUANTIZATION_ID,'slots':1}],
        'limits':{},'io':{}}
    profile=prepare._derive_profile(plan=plan,rank=rank,model_index_sha256='a'*64,plan_sha256='b'*64,
        resident_pack_bytes=6473715712,expert_block_count=7680,activation=activation,
        deployment={'synthetic_declared_geometry':True},resident_states=states,
        mem_total_bytes=(HEAD_MEM_TOTAL,WORKER_MEM_TOTAL)[rank],layout=layout)
    assert prepare.validate_nvfp4_profile_document(profile,layout=layout)==profile
    assert profile['positions']==[1048576]*states
    assert profile['slot_bytes']==19910656
    assert profile['headroom_bytes']>=8*1024**3
    assert profile['scratch']['prefill']['workspace_bytes']==4001775872
    assert profile['memory_budget']['maximum_slots']==7680
    assert profile['mem_total_bytes']==(HEAD_MEM_TOTAL,WORKER_MEM_TOTAL)[rank]


@pytest.fixture
def private_profile_flow(monkeypatch):
    """Private orchestration-only boundary; it cannot admit native geometry."""
    from mirage.adapters.deepseek_v41_budget import deepseek_v41_memory_budget, deepseek_v41_nvfp4_prefill_workspace_bytes
    from mirage.rule_h import derive_rule_h
    from mirage.model_binding import validate_model_binding,load_model_binding_receipt
    def derive(**facts):
        layout=facts['layout']
        from mirage.rule_h import MEMORY_BUDGET_KIND_V1,OS_FLOOR_BYTES,budget_term
        from mirage.model_package import validate_model_plan
        validation=validate_model_plan(facts['plan'])
        # A separately named tiny-pool policy with actual files/counts. The
        # unchanged production policy is tested to reject these same files.
        budget={'schema_version':1,'kind':MEMORY_BUDGET_KIND_V1,
            'model_index_sha256':facts['model_index_sha256'],'plan_sha256':facts['plan_sha256'],
            'tp_rank':facts['rank'],'slot_bytes':layout.slot_bytes,'minimum_slots':1,
            'maximum_slots':facts['expert_block_count'],'stream_slots':0,
            'external_baseline_bytes':3000000000,'os_floor_bytes':OS_FLOOR_BYTES,
            'terms':[budget_term('resident',facts['resident_pack_bytes'],source='package',loader_ledger=True),
                budget_term('runtime_state_bank',validation.session_state_bytes*facts['resident_states'],source='plan',loader_ledger=True),
                budget_term('workspace',validation.maximum_workspace_bytes,source='plan',loader_ledger=True),
                budget_term('prefill_workspace',deepseek_v41_nvfp4_prefill_workspace_bytes(layout)['workspace_bytes'],source='declared',loader_ledger=False)]}
        rule=derive_rule_h(budget,mem_total_bytes=facts['mem_total_bytes'])
        act=copy.deepcopy(facts['activation'])
        act['expert_pools'][0].update(slots=rule['expert_slots'],stream_slots=0)
        act['io']['queue_depth']=rule['expert_slots']
        act['limits'].update(positions=1048576,sessions=1,cuda_uma_ceiling_bytes=rule['cuda_uma_ceiling_bytes'])
        profile={'kind':'synthetic-private-small-pool-flow','synthetic':True,
            'positions':[1048576]*facts['resident_states'],'resident_states':facts['resident_states'],
            'rank':facts['rank'],'mem_total_bytes':facts['mem_total_bytes'],
            'memory_budget':budget,'activation':act,'memory_budget_sha256':stage._sha_value(budget),
            'activation_sha256':stage._sha_value(act)}
        profile['deployment_sha256']=stage._sha_value({'synthetic':True,'activation':act,
            'memory_budget':budget,'mem_total_bytes':facts['mem_total_bytes']})
        profile['profile_sha256']=stage._sha_value(profile)
        return profile
    def prepare_private(target,*,rank,resident_states,mem_total_bytes,layout):
        # Preserve real package validation, actual pool count and generic binding.
        identity=stage._json(target/'model/model.index.json','root')['identity']
        contract=(overlay._NVFP4_SOURCE if identity['model_id']==nv.MODEL_ID else
                  overlay._SourceContract(identity['model_id'],identity['revision'],True))
        documents=overlay._base_metadata(target,rank,prepare._PRODUCTION,source_contract=contract)
        root=documents['model/model.index.json']; model=target/'model'
        validate_model_binding(model,load_model_binding_receipt(target/'binding.json'),
                               expected_model_index_sha256=stage._sha(model/'model.index.json'))
        expert=documents['model/'+root['experts'][0]['relative_path']]
        return derive(plan=documents['model/plan.json'],rank=rank,model_index_sha256=stage._sha(model/'model.index.json'),
            plan_sha256=stage._sha(model/'plan.json'),resident_pack_bytes=root['totals']['resident_pack_bytes'],
            expert_block_count=len(expert['blocks']),activation=stage._json(target/'activation.json','activation'),
            resident_states=resident_states,mem_total_bytes=mem_total_bytes,layout=layout)
    def validate_private(target,profile,*,layout):
        assert profile['synthetic'] is True
        assert stage._json(target/'activation.json','activation')==profile['activation']
        assert stage._json(target/'memory-budget.json','budget')==profile['memory_budget']
        return profile
    monkeypatch.setattr(stage,'_derive_profile',derive)
    monkeypatch.setattr(stage,'prepare_nvfp4_profile',prepare_private)
    monkeypatch.setattr(stage,'validate_nvfp4_profile',validate_private)
    return validate_private


def test_actual_tiny_pool_fails_unmodified_rule_h(synthetic_pair):
    _,_,_,stages,_,_=synthetic_pair
    target=stages[0]; materialize(target)
    with pytest.raises(MirageError,match='(slot|floor)'):
        stage.bind_nvfp4_stage(target,rank=0,resident_states=4,mem_total_bytes=128*1024**3)
    assert not (target/'publication.json').exists()
    assert not (target/'binding.json').exists()


def test_private_flow_tiny_pair_handoff_to_overlay(synthetic_pair,tmp_path,private_profile_flow):
    _,_,_,stages,closure,_=synthetic_pair
    for rank,target in stages.items():
        materialize(target)
        stage.bind_nvfp4_stage(target,rank=rank,resident_states=4,mem_total_bytes=128*1024**3)
    assert stage.validate_nvfp4_stage_pair(tmp_path)['owners']==['rank0','rank1']
    # Native profile validator intentionally rejects this labelled private policy.
    for target in stages.values(): (target/'nvfp4-profile.json').unlink()
    patch=tmp_path/overlay.PATCH_NAME
    synthetic_patch(patch,layers=tuple(range(10,36)))
    closure=replace(closure,patch_sha256=stage._sha(patch))
    manifest=overlay._make_overlay_manifest(stages,patch,closure,source_contract=overlay._NVFP4_SOURCE)
    for rank,target in stages.items():
        definition=overlay._inspect_nvfp4_native_overlay(target,patch,manifest,rank,closure)
        receipt=overlay.convert_native_overlay(definition,tmp_path/f'overlay{rank}')
        assert receipt['changed_views']==52
        assert receipt['model_executed'] is False


def test_corrupt_materialized_payload_and_metadata_leave_no_completion(synthetic_pair):
    _,_,_,stages,_,_=synthetic_pair
    target=stages[0]; materialize(target)
    path=target/'model/experts/rank0/experts.pack'
    with path.open('r+b') as stream: stream.write(b'!')
    with pytest.raises(MirageError):
        stage.bind_nvfp4_stage(target,rank=0,resident_states=4,mem_total_bytes=128*1024**3)
    assert not (target/'publication.json').exists()
    assert not (target/'binding.json').exists()


def test_memory_failure_does_not_reduce_context(synthetic_pair,private_profile_flow):
    _,_,_,stages,_,_=synthetic_pair
    target=stages[0]; materialize(target)
    with pytest.raises(MirageError,match='floor'):
        stage.bind_nvfp4_stage(target,rank=0,resident_states=8,mem_total_bytes=8*1024**3)
    assert stage._json(target/'model/plan.json','plan')['limits']['max_positions']==1048576
    assert not (target/'publication.json').exists()


def test_failure_after_real_binding_rolls_back_generated_documents(synthetic_pair,monkeypatch,private_profile_flow):
    _,_,_,stages,_,_=synthetic_pair
    target=stages[0]; materialize(target)
    def fail(*args,**kwargs): raise MirageError('synthetic injected profile failure')
    monkeypatch.setattr(stage,'prepare_nvfp4_profile',fail)
    with pytest.raises(MirageError,match='injected'):
        stage.bind_nvfp4_stage(target,rank=0,resident_states=4,mem_total_bytes=128*1024**3)
    for name in ('publication.json','binding.json','activation.json','memory-budget.json','nvfp4-profile.json'):
        assert not (target/name).exists()


@pytest.fixture(scope='module')
def scalar_fixture(tmp_path_factory):
    root=tmp_path_factory.mktemp('all-private-scalars')
    count=40*384*3*2
    records=[]
    for i in range(count):
        role='w1.input_scale' if i%2 else 'w1.weight_scale_2'
        record=TensorRecord(f'synthetic.scalar.{i}', 'scalars.bin',i*4,4,'F32',(),'routed_expert',ExpertKey(0,i))
        records.append(DeepseekFp4ExpertSource(role,record.expert,record))
    (root/'scalars.bin').write_bytes(struct.pack('<f',1.)*count)
    return root,SimpleNamespace(expert=SimpleNamespace(source_tensors=tuple(records)))


def test_every_source_scalar_is_read_before_warning_resolution(scalar_fixture):
    root,contract=scalar_fixture
    assert stage._verify_scalar_operands(root,contract)==92160


@pytest.mark.parametrize('value',(float('nan'),float('inf'),0.,-1.))
def test_bad_source_scalar_is_rejected_even_when_file_is_present(scalar_fixture,tmp_path,value):
    root,contract=scalar_fixture
    shutil.copyfile(root/'scalars.bin',tmp_path/'scalars.bin')
    with (tmp_path/'scalars.bin').open('r+b') as stream:
        stream.seek((92160-1)*4); stream.write(struct.pack('<f',value))
    with pytest.raises(MirageError,match='finite and positive'):
        stage._verify_scalar_operands(tmp_path,contract)


def test_missing_or_duplicate_scalar_closure_is_rejected(scalar_fixture):
    root,contract=scalar_fixture
    records=contract.expert.source_tensors
    for changed in (records[:-1],records[:-1]+records[:1]):
        with pytest.raises(MirageError,match='incomplete'):
            stage._verify_scalar_operands(root,SimpleNamespace(expert=SimpleNamespace(source_tensors=changed)))


def test_metadata_only_cannot_enter_generic_resident_compilation(synthetic_pair,tmp_path):
    verified,plans,_,_,_,_=synthetic_pair
    plan=plans[0]; stage._put(tmp_path/'plan.json',plan)
    recipes=compile_deepseek_v41_rank_resident_recipes(verified.contract,plan,0)
    from mirage.adapters.deepseek_v41_resident import DeepseekV41ResidentCompiler
    with pytest.raises(MirageError,match='warning-free'):
        compile_resident_package(tmp_path/'plan.json',replace(verified.inspection,warnings=(stage.METADATA_WARNING,)),
            verified.root,tmp_path/'resident',contract=ResidentBuildContract('synthetic-private',nv.CONFIG_CANONICAL_SHA256,{}),
            recipes=recipes,compile_recipe=DeepseekV41ResidentCompiler({r.recipe_id:r for r in recipes}))


@pytest.mark.parametrize('fault',('extent','offset','overlap','shard','dtype'))
def test_engram_descriptor_admission_rejects_wrong_source_coordinates(synthetic_pair,fault):
    verified,_,_,_,_,_=synthetic_pair
    sources=list(verified.contract.source_tensors)
    index=next(i for i,s in enumerate(sources) if s.role=='engram.embed.weight' and s.layer_id==1)
    record=sources[index].tensor
    changed={'extent':dict(storage_bytes=999),'offset':dict(offset=999999),
        'overlap':dict(offset=next(s.tensor.offset for s in sources if s.role=='engram.embed.scale' and s.layer_id==1)),
        'shard':dict(shard='wrong.safetensors'),'dtype':dict(dtype='BF16')}[fault]
    sources[index]=replace(sources[index],tensor=replace(record,**changed))
    modified=copy.copy(verified); modified.contract=copy.copy(verified.contract)
    modified.contract.source_tensors=tuple(sources)
    with pytest.raises(MirageError,match='Engram'):
        stage._engram_descriptors(modified)


def test_source_replacement_is_detected_before_publication(tmp_path):
    path=tmp_path/'actual.bin'; path.write_bytes(b'abcd')
    identities=stage._observe(tmp_path,['actual.bin'])
    other=tmp_path/'replacement.bin'; other.write_bytes(b'abcd'); other.replace(path)
    with pytest.raises(MirageError,match='changed'):
        stage._check_files(tmp_path,identities)


def test_stage_and_model_metadata_changes_cannot_complete(synthetic_pair):
    _,_,_,stages,_,_=synthetic_pair
    target=stages[0]
    path=target/'model/artifacts/engram-layer1.json'
    descriptor=stage._json(path,'descriptor'); descriptor['table']['weight']['offset']+=1
    stage._put(path,descriptor)
    with pytest.raises(MirageError,match='metadata changed'):
        stage.bind_nvfp4_stage(target,rank=0,resident_states=4,mem_total_bytes=128*1024**3)
    assert not (target/'publication.json').exists()


def test_inodes_and_payloads_of_source_and_producer_stay_unchanged(synthetic_pair,private_profile_flow):
    verified,_,experts,stages,_,_=synthetic_pair
    observed=stage._observe(verified.root,verified.files)
    producer_identity=stage._identity(experts[0]/'experts/experts.pack')
    producer_sha=stage._sha(experts[0]/'experts/experts.pack')
    target=stages[0]; materialize(target)
    stage.bind_nvfp4_stage(target,rank=0,resident_states=4,mem_total_bytes=128*1024**3)
    stage._check_files(verified.root,observed)
    assert stage._identity(experts[0]/'experts/experts.pack')==producer_identity
    assert stage._sha(experts[0]/'experts/experts.pack')==producer_sha
    assert stage._identity(target/'model/experts/rank0/experts.pack').inode!=producer_identity.inode


def test_bad_tokenizer_and_missing_literals_fail_closed(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'load_verified_nvfp4_source',lambda source, **kwargs:SimpleNamespace(root=source))
    source=tmp_path/'source'; source.mkdir()
    layout=PUBLIC/'kernel-layout.synthetic.json'
    tokenizer=tmp_path/'tokenizer.json'; tokenizer.write_bytes(b'synthetic wrong tokenizer')
    with pytest.raises(MirageError,match='tokenizer'):
        stage.plan_nvfp4_stage_inputs(source,layout=layout,tokenizer=tokenizer,output=tmp_path/'inputs')
    with pytest.raises(MirageError): stage._load_literals(tmp_path,tmp_path/'rope.bin')
    assert not (tmp_path/'inputs').exists()


def test_short_or_stale_rope_geometry_and_missing_toolchain_are_rejected(tmp_path,monkeypatch):
    # Private literal boundary avoids impersonating pinned oracle material.
    # Geometry checks remain actual production checks after that boundary.
    monkeypatch.setattr(stage,'_hash_literals',lambda evidence:{'synthetic':b'x'})
    receipt={'row_bytes':256,'device':'synthetic CUDA fixture','torch':'synthetic','cuda':'synthetic'}
    literal=tmp_path/'rope.bin'
    stage._put(tmp_path/'rope.bin.json',receipt)
    monkeypatch.setattr(stage,'_rope_prefix',lambda evidence,literal,positions:(b'short','a'*64))
    with pytest.raises(MirageError,match='geometry/toolchain'):
        stage._load_literals(tmp_path,literal)


def test_partial_and_unknown_nv_audit_partitions_fail(synthetic_pair):
    verified,_,_,stages,_,_=synthetic_pair
    result=stage._json(stages[0]/'model/resident/index.json','resident')
    modified=copy.copy(verified); modified.contract=copy.copy(verified.contract)
    modified.contract.source_tensors=modified.contract.source_tensors[:-1]
    with pytest.raises(MirageError,match='partition'):
        stage._audit_nvfp4_resident(modified,result,0)


@pytest.fixture(scope='module')
def full_metadata_planning_fixture():
    from test_deepseek_v41_nvfp4_source import Nvfp4FullMetadataTest
    Nvfp4FullMetadataTest.setUpClass()
    original=Nvfp4FullMetadataTest.inspection
    normalized=nv.normalized_nvfp4_inspection(original,Nvfp4FullMetadataTest.audit)
    # Private metadata-only planning fixture. It is NEVER a verified payload source.
    contract=nv.inspect_deepseek_v41_nvfp4(Nvfp4FullMetadataTest.config,normalized,
                                         hf_quant_config=Nvfp4FullMetadataTest.quant)
    fixture=SimpleNamespace(source_lock=None,root=Nvfp4FullMetadataTest.root,inspection=normalized,contract=contract,
        provenance={'synthetic_private_metadata_planning':True})
    layout=load_nvfp4_kernel_layout(PUBLIC/'kernel-layout.synthetic.json')
    physical,plans=stage._compile_plans(fixture,layout)
    yield fixture,layout,physical,plans
    Nvfp4FullMetadataTest.tearDownClass()


def test_real_nv_family_planner_has_exact_disjoint_owner_contracts(full_metadata_planning_fixture):
    verified,layout,physical,plans=full_metadata_planning_fixture
    assert len(physical.experts)==15360
    for rank,plan in plans.items():
        stage._validate_rank_plan(plan,rank,physical.layout_sha256,layout.layout_sha256,physical)
        assert {b.expert.expert_id//192 for b in physical.experts if b.owner==f'rank{rank}'}=={rank}
        assert plan['limits']['max_positions']==1048576
        with pytest.raises(MirageError,match='requested package'):
            stage._validate_rank_plan(plans[1-rank],rank,physical.layout_sha256,layout.layout_sha256,physical)
    assert not (verified.root/'rank-plan.json').exists()


def test_explicit_expert_inputs_bind_selected_paths_without_source_rewrite(full_metadata_planning_fixture,tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    verified,layout,physical,plans=full_metadata_planning_fixture
    physical_path=tmp_path/'selected-physical.json'; stage._put(physical_path,physical.to_dict())
    selected_plans={r:tmp_path/f'selected-rank{r}.json' for r in (0,1)}
    for r,path in selected_plans.items(): stage._put(path,plans[r])
    # Only full payload admission is replaced at this explicitly synthetic
    # planning boundary. Real rank/owner/graph validators and identity hashes run.
    monkeypatch.setattr(producer,'_validate_source',lambda root:({'files':[]},{}))
    acquisition=verified.root/'acquisition.json'; gate=verified.root/'task2-gate.json'
    acquisition.write_bytes(b'{"synthetic_private_metadata_fixture":true}')
    gate.write_bytes(b'{"synthetic_private_metadata_fixture":true}')
    observed=stage._observe(verified.root,[acquisition.name,gate.name,'config.json'])
    captured={}
    def compiler_boundary(manifest,source,output,**kwargs):
        identity=stage._json(output.parent/'package-identity.json','identity')
        rank=identity['tp_rank']; captured[rank]=set(kwargs['experts'])
        assert identity['physical_manifest_sha256']==stage._sha(physical_path)
        assert identity['plan_sha256']==stage._sha(selected_plans[rank])
        assert (output.parent/'plan.json').read_bytes()==selected_plans[rank].read_bytes()
        assert (output.parent/'inputs/physical-manifest.json').read_bytes()==physical_path.read_bytes()
        raise MirageError('labelled synthetic expert compiler boundary reached')
    monkeypatch.setattr(producer,'compile_execution_package',compiler_boundary)
    for rank in (0,1):
        with pytest.raises(MirageError,match='synthetic expert compiler boundary'):
            producer.build_package(verified.root,PUBLIC/'kernel-layout.synthetic.json',rank,tmp_path/f'package{rank}',
                physical_manifest=physical_path,rank_plan=selected_plans[rank])
        assert not (tmp_path/f'package{rank}').exists()
    assert len(captured[0])==len(captured[1])==7680
    assert captured[0].isdisjoint(captured[1])
    stage._check_files(verified.root,observed)
    assert not (verified.root/'rank-plan.json').exists()
    with pytest.raises(MirageError,match='requested package'):
        producer.build_package(verified.root,PUBLIC/'kernel-layout.synthetic.json',0,tmp_path/'swapped',
            physical_manifest=physical_path,rank_plan=selected_plans[1])


@pytest.mark.parametrize('name',('rank0/plan.json','physical-manifest.json','source-verification.json'))
def test_rehashed_untrusted_frozen_inputs_still_must_match_recompiled_source(synthetic_pair,tmp_path,monkeypatch,name):
    verified,plans,_,_,_,_=synthetic_pair
    physical=build_physical_manifest(verified.inspection,plan_expert_ownership(verified.inspection,('rank0','rank1')))
    verified.provenance={'synthetic':True,'actual_source_sha256':stage._sha(verified.root/'resident.safetensors')}
    inputs=tmp_path/'inputs'; inputs.mkdir()
    stage._put(inputs/'physical-manifest.json',physical.to_dict())
    stage._put(inputs/'source-verification.json',verified.provenance)
    for rank,plan in plans.items(): stage._put(inputs/f'rank{rank}/plan.json',plan)
    shutil.copyfile(PUBLIC/'kernel-layout.synthetic.json',inputs/'kernel-layout.json')
    (inputs/'tokenizer.json').write_bytes(b'labelled private tokenizer fixture')
    monkeypatch.setattr(stage,'TOKENIZER_SHA256',stage._sha(inputs/'tokenizer.json'))
    monkeypatch.setattr(stage,'_compile_plans',lambda source,layout:(physical,plans))
    files={str(p.relative_to(inputs)):stage._sha(p) for p in inputs.rglob('*') if p.is_file()}
    manifest={'schema_version':1,'kind':'deepseek-v41-nvfp4-stage-inputs','source':str(verified.root),
              'positions':1048576,'owners':['rank0','rank1'],'files':files}
    stage._put(inputs/'build-inputs.json',manifest)
    stage._load_inputs(verified,inputs)
    path=inputs/name; value=stage._json(path,'fixture input'); value['synthetic_tampering']=True
    stage._put(path,value)
    manifest['files'][name]=stage._sha(path); stage._put(inputs/'build-inputs.json',manifest)
    with pytest.raises(MirageError,match='recompiled plan'):
        stage._load_inputs(verified,inputs)


@pytest.fixture
def private_authenticated_files(tmp_path,monkeypatch):
    """Local test authority with exact real file hashes; never production authority."""
    from runtime.experiments.deepseek_v41.nvfp4 import acquire,build_package as producer
    source=tmp_path/'source'; source.mkdir()
    for name in ('config.json','hf_quant_config.json'): shutil.copyfile(PUBLIC/name,source/name)
    (source/'model.safetensors.index.json').write_bytes(gzip.decompress((PUBLIC/'model.safetensors.index.json.gz').read_bytes()))
    headers={}
    for i in range(1,49):
        name=f'model-{i:05d}-of-00048.safetensors'
        records=write_shard(source,name,[('synthetic.scalar','F32',(),struct.pack('<f',1.),'routed_expert',ExpertKey(0,0))])
        raw=(source/name).read_bytes()
        headers[name]=sha(raw[8:records[0].offset])
    entries=[]; authority={}
    for p in source.iterdir():
        item={'path':p.name,'bytes':p.stat().st_size,'sha256':stage._sha(p),'lfs_oid':None}
        if p.suffix=='.safetensors': item['lfs_oid']=item['sha256']
        entries.append(item); authority[p.name]=dict(item)
    monkeypatch.setattr(producer,'_authoritative_files',lambda:authority)
    monkeypatch.setattr(acquire,'SHARD_HEADERS_SHA256',headers)
    authority_fields={k:getattr(acquire,k.upper()) for k in (
        'controller_provenance_sha256','controller_source_receipt_sha256','source_tree_sha256','source_metadata_sha256')}
    gate={'qualified':True,'task2_commit':'8310200','hardware_runtime_sm':'sm_121',
          'shard_headers_sha256':headers,**authority_fields}
    stage._put(source/'task2-gate.json',gate)
    receipt={'model_id':nv.MODEL_ID,'revision':nv.REVISION,'payload_verified':True,'source_tree':'task1-pinned',
             **authority_fields,'gate_sha256':stage._sha(source/'task2-gate.json'),'files':entries,
             'synthetic_private_authority':True}
    stage._put(source/'acquisition.json',receipt)
    return source,authority,receipt


def test_source_validation_hashes_payload_once_per_call(private_authenticated_files,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import acquire,build_package as producer
    root,authority,receipt=private_authenticated_files
    raw={name:(root/name).read_bytes() for name in authority}
    metadata={'config.json','hf_quant_config.json'}
    streamed=set(authority)-metadata
    verified_hashes=[]; consumer_hashes=[]; metadata_reads=[]
    original_verify_sha=acquire._sha
    original_consumer_sha=producer._sha
    original_read=Path.read_bytes
    def verify_sha(path):
        result=original_verify_sha(path)
        assert result==sha(raw[path.name])
        verified_hashes.append(path.name)
        return result
    def consumer_sha(path):
        # Fail if the consumer re-reads any payload, but retain real gate hashing.
        assert path.name not in authority
        consumer_hashes.append(path.name)
        return original_consumer_sha(path)
    def read(path):
        if path.parent==root and path.name in metadata: metadata_reads.append(path.name)
        return original_read(path)
    monkeypatch.setattr(acquire,'_sha',verify_sha)
    monkeypatch.setattr(producer,'_sha',consumer_sha)
    monkeypatch.setattr(Path,'read_bytes',read)
    for _ in range(2):
        verified_hashes.clear(); consumer_hashes.clear(); metadata_reads.clear()
        actual,gate=producer._validate_source(root)
        assert actual==receipt and gate['qualified'] is True
        assert len(verified_hashes)==len(streamed) and set(verified_hashes)==streamed
        assert sorted(metadata_reads)==sorted(metadata)
        assert consumer_hashes==['task2-gate.json']
        assert all(item['sha256']==sha(raw[item['path']]) for item in actual['files'])
        # The removed consumer pass read this exact many additional bytes.
        assert sum(len(raw[name]) for name in authority)==sum(item['bytes'] for item in actual['files'])


def test_source_validation_rehashes_corrupt_payload_despite_forged_receipt(private_authenticated_files,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import acquire,build_package as producer
    root,_,receipt=private_authenticated_files
    producer._validate_source(root)
    shard=root/'model-00001-of-00048.safetensors'
    bad=shard.read_bytes()[:-1]+b'!'; shard.write_bytes(bad)
    next(item for item in receipt['files'] if item['path']==shard.name)['sha256']=sha(bad)
    stage._put(root/'acquisition.json',receipt)
    hashes=[]; original=acquire._sha
    def rehash(path):
        result=original(path)
        hashes.append((path.name,result))
        return result
    monkeypatch.setattr(acquire,'_sha',rehash)
    with pytest.raises(MirageError,match='LFS object differs'):
        producer._validate_source(root)
    assert (shard.name,sha(bad)) in hashes


@pytest.mark.parametrize('fault',('authority','payload','missing','receipt','gate'))
def test_real_source_validator_rejects_bad_hashes_and_self_authored_receipts(private_authenticated_files,fault):
    from runtime.experiments.deepseek_v41.nvfp4 import build_package as producer
    root,authority,receipt=private_authenticated_files
    producer._validate_source(root)  # Actual full file hashes + pinned metadata + gate checks.
    shard=root/'model-00001-of-00048.safetensors'
    if fault=='authority': authority[shard.name]['lfs_oid']='e'*64
    elif fault=='payload':
        with shard.open('r+b') as stream: stream.seek(-1,2); stream.write(b'!')
    elif fault=='missing': shard.unlink()
    elif fault=='receipt':
        receipt['files'][0]['sha256']='e'*64; stage._put(root/'acquisition.json',receipt)
    else:
        gate=stage._json(root/'task2-gate.json','gate'); gate['source_tree_sha256']='e'*64
        stage._put(root/'task2-gate.json',gate)
        receipt['gate_sha256']=stage._sha(root/'task2-gate.json'); stage._put(root/'acquisition.json',receipt)
    with pytest.raises(MirageError): producer._validate_source(root)


def test_unknown_warning_cannot_be_erased_after_file_authentication(private_authenticated_files,monkeypatch,full_metadata_planning_fixture):
    root,_,_=private_authenticated_files
    from test_deepseek_v41_nvfp4_source import Nvfp4FullMetadataTest
    monkeypatch.setattr(nv,'_metadata_inspection',lambda *args,**kwargs:replace(Nvfp4FullMetadataTest.inspection,
        warnings=(stage.METADATA_WARNING,'synthetic unexplained warning')))
    monkeypatch.setattr(nv,'audit_nvfp4_index',lambda *args,**kwargs:Nvfp4FullMetadataTest.audit)
    with pytest.raises(MirageError,match='unexplained NVFP4 metadata warning'):
        stage.load_verified_nvfp4_source(root)


def test_altered_correction_cannot_reach_warning_free_compiler(private_authenticated_files,monkeypatch,full_metadata_planning_fixture):
    root,_,_=private_authenticated_files
    from test_deepseek_v41_nvfp4_source import Nvfp4FullMetadataTest
    monkeypatch.setattr(nv,'_metadata_inspection',lambda *args,**kwargs:Nvfp4FullMetadataTest.inspection)
    monkeypatch.setattr(nv,'audit_nvfp4_index',lambda *args,**kwargs:replace(Nvfp4FullMetadataTest.audit,normalized_index_sha256='e'*64))
    with pytest.raises(MirageError,match='unexplained'):
        stage.load_verified_nvfp4_source(root)


def test_concurrent_output_is_never_replaced(tmp_path):
    output=tmp_path/'output'
    def build(candidate):
        output.mkdir(); (output/'old.txt').write_text('retain existing output')
        stage._put(candidate/'new.json',{'synthetic':True})
    with pytest.raises(MirageError,match='appeared'):
        stage._publish(output,build)
    assert (output/'old.txt').read_text()=='retain existing output'


def test_replacement_during_full_source_hashing_is_detected(private_authenticated_files,monkeypatch):
    root,_,_=private_authenticated_files
    original=stage._validate_source
    def replace_after_verification(source):
        result=original(source)
        path=source/'config.json'
        replacement=source/'replacement.json'; replacement.write_bytes(path.read_bytes()); replacement.replace(path)
        return result
    monkeypatch.setattr(stage,'_validate_source',replace_after_verification)
    with pytest.raises(MirageError,match='changed'):
        stage.load_verified_nvfp4_source(root)


def test_concurrent_bind_is_rejected_before_any_documents(synthetic_pair):
    _,_,_,stages,_,_=synthetic_pair
    target=stages[0]; (target/'.bind.lock').write_text('synthetic concurrent binder')
    with pytest.raises(MirageError,match='bind.*progress'):
        stage.bind_nvfp4_stage(target,rank=0,resident_states=4,mem_total_bytes=128*1024**3)
    assert not (target/'publication.json').exists()


def test_pair_joins_source_literals_kernel_tokenizer_and_owner_ranges(synthetic_pair):
    _,_,_,stages,_,_=synthetic_pair
    # Private pair content facts; no complete-production receipt is asserted.
    assert stage._check_pair_facts(stages[0],stages[1])['owners']==['rank0','rank1']
    provenance=stage._json(stages[1]/'stage-provenance.json','provenance')
    provenance['literal_provenance_sha256']='f'*64
    stage._put(stages[1]/'stage-provenance.json',provenance)
    with pytest.raises(MirageError,match='literal'):
        stage._check_pair_facts(stages[0],stages[1])


def test_full_nv_header_byte_audit_accepts_u8_only_in_proven_expert_partition(full_metadata_planning_fixture):
    verified,_,_,plans=full_metadata_planning_fixture
    from test_deepseek_v41_nvfp4_source import Nvfp4FullMetadataTest
    verified.audit=Nvfp4FullMetadataTest.audit
    for rank,plan in plans.items():
        result={'views':plan['resident_operands'],'data_bytes':sum(o['bytes'] for o in plan['resident_operands'])}
        audit=stage._audit_nvfp4_resident(verified,result,rank)
        assert audit['byte_exact'] is True
        assert audit['nvfp4_partition']['routed_records']==184320
        assert audit['excluded_bytes']['routed_experts']==sum(t.storage_bytes for t in verified.inspection.tensor_records if t.category=='routed_expert')


def test_tampered_hash_literal_receipt_uses_domain_error(tmp_path):
    stage._put(tmp_path/'native-engram-hash/oracle/receipt.json',{'synthetic':'wrong pinned receipt'})
    with pytest.raises(MirageError,match='receipt differs'):
        stage._load_literals(tmp_path,tmp_path/'rope.bin')


def test_malformed_frozen_manifest_uses_domain_error(synthetic_pair,tmp_path):
    verified,_,_,_,_,_=synthetic_pair
    stage._put(tmp_path/'build-inputs.json',{'schema_version':1,'kind':'deepseek-v41-nvfp4-stage-inputs',
        'source':str(verified.root),'positions':1048576,'owners':['rank0','rank1'],'files':1})
    with pytest.raises(MirageError): stage._load_inputs(verified,tmp_path)


HEAD_MEM_TOTAL=127600752*1024
WORKER_MEM_TOTAL=127600748*1024


def test_rank_memtotal_selection_preserves_real_4kib_difference(monkeypatch):
    assert prepare._rank_mem_totals(None,{0:HEAD_MEM_TOTAL,1:WORKER_MEM_TOTAL})=={0:HEAD_MEM_TOTAL,1:WORKER_MEM_TOTAL}
    assert prepare._rank_mem_totals(HEAD_MEM_TOTAL,None)=={0:HEAD_MEM_TOTAL,1:HEAD_MEM_TOTAL}
    monkeypatch.setattr(prepare,'read_mem_total',lambda:HEAD_MEM_TOTAL)
    assert prepare._rank_mem_totals(None,None)=={0:HEAD_MEM_TOTAL,1:HEAD_MEM_TOTAL}


@pytest.mark.parametrize('single,by_rank',[(HEAD_MEM_TOTAL,{0:HEAD_MEM_TOTAL,1:WORKER_MEM_TOTAL}),
    (None,{0:HEAD_MEM_TOTAL}),(None,{0:HEAD_MEM_TOTAL,1:0}),(None,{0:HEAD_MEM_TOTAL,True:WORKER_MEM_TOTAL})])
def test_ambiguous_incomplete_or_invalid_rank_totals_fail(single,by_rank):
    with pytest.raises(MirageError): prepare._rank_mem_totals(single,by_rank)


def private_paired_consumer_inputs(synthetic_pair,tmp_path,monkeypatch,private_profile_flow):
    _,_,_,stages,closure,_=synthetic_pair
    base=tmp_path/'base-pair'; base.mkdir()
    for rank,target in list(stages.items()):
        target.rename(base/f'rank{rank}'); target=base/f'rank{rank}'; stages[rank]=target
        materialize(target)
        stage.bind_nvfp4_stage(target,rank=rank,resident_states=4,
            mem_total_bytes=(HEAD_MEM_TOTAL,WORKER_MEM_TOTAL)[rank])
    patch=tmp_path/overlay.PATCH_NAME; synthetic_patch(patch,layers=tuple(range(10,36)))
    closure=replace(closure,patch_sha256=stage._sha(patch))
    monkeypatch.setattr(prepare,'make_nvfp4_overlay_manifest',lambda ranks,patch:
        overlay._make_overlay_manifest(ranks,patch,closure,source_contract=overlay._NVFP4_SOURCE))
    monkeypatch.setattr(prepare,'inspect_nvfp4_native_overlay',lambda target,patch,manifest,rank:
        overlay._inspect_nvfp4_native_overlay(target,patch,manifest,rank,closure))
    monkeypatch.setattr(prepare,'prepare_nvfp4_profile',stage.prepare_nvfp4_profile)
    monkeypatch.setattr(prepare,'validate_nvfp4_profile',stage.validate_nvfp4_profile)
    actual_validator=prepare.validate_nvfp4_profile_document
    def private_document(profile,*,layout):
        if profile.get('kind')=='synthetic-private-small-pool-flow':
            assert profile['synthetic'] is True
            return profile
        return actual_validator(profile,layout=layout)
    monkeypatch.setattr(prepare,'validate_nvfp4_profile_document',private_document)
    return stages,patch


def test_private_paired_publication_preserves_distinct_observed_totals(synthetic_pair,tmp_path,monkeypatch,private_profile_flow):
    stages,patch=private_paired_consumer_inputs(synthetic_pair,tmp_path,monkeypatch,private_profile_flow)
    assert stage.validate_nvfp4_stage_pair(stages[0].parent)['owners']==['rank0','rank1']
    output=tmp_path/'paired-overlay'
    receipt=prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,output=output,
        rank_mem_total_bytes={0:HEAD_MEM_TOTAL,1:WORKER_MEM_TOTAL})
    assert receipt['rank_mem_total_bytes']=={'0':HEAD_MEM_TOTAL,'1':WORKER_MEM_TOTAL}
    for rank,total in enumerate((HEAD_MEM_TOTAL,WORKER_MEM_TOTAL)):
        assert receipt['ranks'][str(rank)]['mem_total_bytes']==total
        assert stage._json(output/f'rank{rank}/nvfp4-profile.json','profile')['mem_total_bytes']==total


def test_only_one_rank_insufficient_memory_leaves_no_paired_publication(synthetic_pair,tmp_path,monkeypatch,private_profile_flow):
    stages,patch=private_paired_consumer_inputs(synthetic_pair,tmp_path,monkeypatch,private_profile_flow)
    output=tmp_path/'insufficient-pair'
    with pytest.raises(MirageError,match='floor'):
        prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,output=output,
            rank_mem_total_bytes={0:HEAD_MEM_TOTAL,1:8*1024**3})
    assert not output.exists()
    assert not list(tmp_path.glob('.insufficient-pair.*'))


@pytest.mark.parametrize('flags,message',[
    (['--rank0-mem-total-bytes',str(HEAD_MEM_TOTAL)],'both ranks'),
    (['--mem-total-bytes',str(HEAD_MEM_TOTAL),'--rank0-mem-total-bytes',str(HEAD_MEM_TOTAL),
      '--rank1-mem-total-bytes',str(WORKER_MEM_TOTAL)],'ambiguous')])
def test_prepare_cli_rejects_incomplete_or_ambiguous_totals_before_publication(tmp_path,monkeypatch,capsys,flags,message):
    import sys
    output=tmp_path/'must-not-publish'
    monkeypatch.setattr(sys,'argv',['prepare','--stage',str(tmp_path/'missing'),
        '--patch',str(tmp_path/'patch'),'--rank','0','--resident-states','4','--output',str(output),*flags])
    with pytest.raises(SystemExit) as error: prepare.main()
    assert error.value.code==1
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_invalid_source_metadata_uses_domain_error(private_authenticated_files):
    root,_,_=private_authenticated_files
    config=root/'config.json'; size=config.stat().st_size
    config.write_bytes(b'not JSON'+bytes(size-8))
    with pytest.raises(MirageError): stage.load_verified_nvfp4_source(root)


@pytest.fixture(scope='module')
def native_view_fixture(tmp_path_factory):
    # One real native block, labelled synthetic; no production source admission.
    from test_deepseek_v41_nvfp4_package import _native_block_fixture,_layout_file
    from mirage.adapters.deepseek_v41_nvfp4_pack import DeepseekV41Nvfp4ExpertBlockCompiler
    root=tmp_path_factory.mktemp('private-native-view-join')
    physical,contract,block=_native_block_fixture(root)
    layout=load_nvfp4_kernel_layout(_layout_file(str(root)))
    build=ExecutionBuildContract('mirage.deepseek_v41.nvfp4.v1','mirage-expert-execution-package',
        'routed-experts',contract.config_canonical_sha256,'sm_121',KERNEL_ID,1,QUANTIZATION_ID,
        {'group_size':16,'layout_sha256':layout.layout_sha256,'source_layout_sha256':physical.layout_sha256},
        {'bytes_per_token':layout.scratch_bytes,'max_tokens':1},alignment=layout.alignment)
    compile_execution_package(physical,root,root/'experts',owner='rank0',experts=(block.expert,),contract=build,
                              compile_block=DeepseekV41Nvfp4ExpertBlockCompiler(contract,layout))
    return root,physical,layout,stage._json(root/'experts/index.json','native synthetic index')


def test_native_expert_view_and_real_scalar_source_joins(native_view_fixture):
    root,physical,layout,index=native_view_fixture
    stage._verify_native_expert_views(root,index,physical,layout,root/'experts/experts.pack')


@pytest.mark.parametrize('fault',('dtype','shape','stride','offset','source','closure','geometry',
                                  'scalar','positive_scalar'))
def test_native_view_rehashed_metadata_or_scalar_cannot_change_contract(native_view_fixture,tmp_path,fault):
    root,physical,layout,original=native_view_fixture
    index=copy.deepcopy(original)
    pack=tmp_path/'experts.pack'; shutil.copyfile(root/'experts/experts.pack',pack)
    view=index['blocks'][0]['tensors'][0]
    if fault=='dtype': view['dtype']='U8'
    elif fault=='shape': view['shape']=[1,view['length']]
    elif fault=='stride': view['element_strides']=[1,1]
    elif fault=='offset': view['block_offset']+=4
    elif fault=='source': view['sources'][0]['offset']+=4
    elif fault=='closure': index['blocks'][0]['tensors'].append(copy.deepcopy(view))
    elif fault=='geometry': index['blocks'][0]['padding_bytes']+=4
    else:
        view=next(v for v in index['blocks'][0]['tensors'] if v['role']=='w1_input_scale')
        value=struct.pack('<f',float('nan') if fault=='scalar' else 123.0)
        with pack.open('r+b') as stream:
            stream.seek(view['block_offset']); stream.write(value)
        view['sha256']=sha(value)
        view['sources'][0]['sha256']=view['sha256']
        index['pack_sha256']=stage._sha(pack)
    with pytest.raises(MirageError,match='(native|scalar|operand)'):
        stage._verify_native_expert_views(root,index,physical,layout,pack)


def test_bind_and_pair_thread_whole_composition(synthetic_pair,monkeypatch,private_profile_flow,tmp_path):
    from test_deepseek_v41_nvfp4_overlay import selected_composition
    _,_,_,stages,closure,_=synthetic_pair
    monkeypatch.setattr(overlay,'_PRODUCTION',closure)
    composition=selected_composition(stages)
    # Seal the fixture's changed selected-source metadata before production binding.
    for target in stages.values():
        provenance=stage._json(target/'stage-provenance.json','fixture')
        provenance['stage_files']['package-identity.json']=stage._sha(target/'package-identity.json')
        provenance['stage_files']['source-lock.json']=stage._sha(target/'source-lock.json')
        stage._put(target/'stage-provenance.json',provenance)
    for rank,target in stages.items():
        materialize(target)
        original=stage.prepare_nvfp4_profile
        def selected_prepare(target,*,composition,**facts):
            assert composition == selected_lock
            return original(target,**facts)
        selected_lock=composition
        with monkeypatch.context() as m:
            m.setattr(stage,'prepare_nvfp4_profile',selected_prepare)
            old_validate=stage.validate_nvfp4_profile
            m.setattr(stage,'validate_nvfp4_profile',lambda target,profile,*,composition,**facts:old_validate(target,profile,**facts))
            stage.bind_nvfp4_stage(target,rank=rank,resident_states=4,mem_total_bytes=128*1024**3,composition=composition)
        assert stage._json(target/'composition-lock.json','composition')==composition.to_dict()
    # Pair admission must reject a different alias even when all weight bytes match.
    value=composition.to_dict(); value['recipe']['served_model']='other/alias'
    stage._put(stages[1]/'composition-lock.json',value)
    with pytest.raises(MirageError,match='composition'):
        stage.validate_nvfp4_stage_pair(stages[0].parent,composition=composition)
