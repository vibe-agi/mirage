"""Synthetic native packages exercise all 52 names without claiming model evidence."""
import copy
import gzip
import hashlib
import json
import shutil
import struct
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_native_overlay as overlay
from mirage.adapters import deepseek_v41_nvfp4 as source
from mirage.adapters.deepseek_v41_nvfp4_pack import KERNEL_ID, QUANTIZATION_ID
from mirage.errors import MirageError
from mirage.model_binding import bind_model_package
from mirage.resident_build import _canonical_sha256
from test_deepseek_v41_native_overlay import stage_fixture, synthetic_patch, sha
from test_model_package import _write_json

PUBLIC = Path('tests/fixtures/model_metadata/deepseek-v41-nvfp4-source')

def nv_stage(stage, rank):
    stage_fixture(stage, rank)
    model = stage / 'model'
    root = json.loads((model / 'model.index.json').read_bytes())
    plan = json.loads((model / 'plan.json').read_bytes())
    resident = json.loads((model / 'resident/index.json').read_bytes())
    expert = json.loads((model / 'experts/node-a/index.json').read_bytes())
    source_layout = source._normalized_layout(source.SOURCE_LAYOUT_SHA256, source.NORMALIZED_INDEX_SHA256)
    identity = dict(root['identity'], model_id=source.MODEL_ID, revision=source.REVISION, source_layout_sha256=source_layout)
    for doc in (root, plan, resident): doc['identity'] = identity
    expert.update(model_id=source.MODEL_ID, revision=source.REVISION, source_layout_sha256=source_layout,
                  kernel_id=KERNEL_ID, quantization_id=QUANTIZATION_ID,
                  config_sha256=source.CONFIG_CANONICAL_SHA256,
                  arena_slot_bytes=19_910_656,
                  workspace={'bytes_per_token':11_149_568, 'max_tokens':1})
    old_experts = (model / 'experts/node-a/experts.pack').read_bytes()
    slot = 19_910_656
    expanded = bytearray()
    for i, block in enumerate(expert['blocks']):
        useful = struct.pack('<f',float(i+1))
        tensor = block['tensors'][0]
        tensor.update(role='w1.input_scale',dtype='fp32',shape=[1],element_strides=[1],sha256=sha(useful))
        tensor['sources'][0].update(name=f'fixture.experts.{i}.w1.input_scale',sha256=sha(useful))
        stored = useful + bytes(slot-4)
        block.update(pack_offset=i*slot, stored_bytes=slot, padding_bytes=slot-4, sha256=sha(stored))
        expanded.extend(stored)
    (model / 'experts/node-a/experts.pack').write_bytes(expanded)
    expert.update(pack_bytes=len(expanded), padding_bytes=len(expanded)-8, pack_sha256=sha(expanded))
    root['totals']['expert_pack_bytes'] = len(expanded)
    # Retain two unaffected views and expand the small operands to all 26 layers.
    old = resident['views']; views = [copy.deepcopy(old[0])]
    values = [b'EMBD']
    old_pack = (model / 'resident/resident.pack').read_bytes()
    for layer in range(10, 36):
        for template in (old[1], old[3]):
            view = copy.deepcopy(template)
            view['view_id'] = view['view_id'].replace('layers.10.', f'layers.{layer}.')
            views.append(view); values.append(old_pack[template['offset']:template['offset'] + template['length']])
    views.append(copy.deepcopy(old[2])); values.append(b'ROUT')
    payload = bytearray()
    for view, value in zip(views, values):
        view['offset'] = len(payload)
        payload.extend(value); payload.extend(bytes((-len(payload)) % 4096))
    templates = {item['view_id']: item for item in plan['resident_operands']}
    plan['resident_operands'] = []
    for view in views:
        name = view['view_id']
        old_name = name if 'layers.' not in name else name.replace(name.split('.')[2], '10', 1)
        operand = copy.deepcopy(templates[old_name]); operand['view_id'] = name
        plan['resident_operands'].append(operand)
    for doc in (root, plan, resident): doc['identity'] = identity
    for node in plan['nodes']:
        if node['node_kind'] == 'routed-expert':
            node['kernel_id'] = KERNEL_ID
            node['workspace_bytes'] = 11_149_568
    plan['nodes'][0]['resident_views'] = [v['view_id'] for v in views]
    plan['limits']['max_positions'] = 1_048_576
    for buf in plan['buffers']:
        if buf['buffer_id'] == 'kv': buf['buffer_id'] = 'state.layer.0.compressed_kv'
    for node in plan['nodes']:
        for field in ('inputs', 'outputs', 'mutable_state'):
            node[field] = ['state.layer.0.compressed_kv' if n == 'kv' else n for n in node[field]]
    for domain in plan['routed_domains']:
        domain.update(expert_kernel_id=KERNEL_ID, quantization_id=QUANTIZATION_ID)
    resident.update(views=views, pack_bytes=len(payload), pack_sha256=sha(payload),
                    data_bytes=sum(map(len, values)), padding_bytes=len(payload)-sum(map(len, values)))
    (model / 'resident/resident.pack').write_bytes(payload)
    resident['plan_sha256'] = _write_json(model / 'plan.json', plan)
    root['plan']['index_sha256'] = resident['plan_sha256']
    root['resident']['index_sha256'] = _write_json(model / 'resident/index.json', resident)
    root['experts'][0]['index_sha256'] = _write_json(model / 'experts/node-a/index.json', expert)
    root['totals']['resident_pack_bytes'] = len(payload)
    for artifact in root.get('artifacts', []):
        if artifact['role'] == 'random-access-index':
            path = model / artifact['relative_path']
            value = json.loads(path.read_bytes()); value.update(model_id=source.MODEL_ID, revision=source.REVISION)
            artifact['sha256'] = _write_json(path, value); artifact['bytes'] = path.stat().st_size
    root_sha = _write_json(model / 'model.index.json', root)
    act = json.loads((stage / 'activation.json').read_bytes())
    act.update(target=identity, model_index_sha256=root_sha)
    act['expert_pools'][0].update(kernel_id=KERNEL_ID, quantization_id=QUANTIZATION_ID)
    act['limits']['positions'] = 1_048_576
    _write_json(stage / 'activation.json', act)
    budget = json.loads((stage / 'memory-budget.json').read_bytes())
    budget.update(model_index_sha256=root_sha, plan_sha256=resident['plan_sha256'], slot_bytes=19_910_656)
    budget['terms'].append({'name':'prefill_workspace','bytes':4_001_775_872,'source':'declared',
        'loader_ledger':False,'steady_state':True,'note':'synthetic NV workspace ledger'})
    _write_json(stage / 'memory-budget.json', budget)
    mounts = json.loads((stage / 'mounts.json').read_bytes()); mounts['model_index_sha256'] = root_sha
    mounts['mounts'][0].update(bytes=expert['pack_bytes'],sha256=expert['pack_sha256'])
    _write_json(stage / 'mounts.json', mounts)
    profile = json.loads((stage / 'profile.json').read_bytes()); profile.update(model_id=source.MODEL_ID, revision=source.REVISION)
    _write_json(stage / 'profile.json', profile)
    (stage / 'binding.json').unlink(); bind_model_package(model, stage / 'binding.json', expected_model_index_sha256=root_sha)
    for name in ('config.json', 'hf_quant_config.json'):
        shutil.copyfile(PUBLIC / name, stage / name)
    (stage / 'model.safetensors.index.json').write_bytes(gzip.decompress((PUBLIC / 'model.safetensors.index.json.gz').read_bytes()))
    shutil.copyfile(PUBLIC / 'kernel-layout.synthetic.json', stage / 'kernel-layout.json')
    _write_json(stage / 'package-identity.json', {
        'schema_version':1, 'kind':'deepseek-v41-nvfp4-rank-package',
        'model_id':source.MODEL_ID, 'revision':source.REVISION, 'tp_rank':rank,
        'kernel_id':KERNEL_ID, 'quantization_id':QUANTIZATION_ID,
        'config_sha256':source.CONFIG_CANONICAL_SHA256,
        'quantization_metadata_sha256':source.QUANTIZATION_METADATA_SHA256,
        'original_index_sha256':source.ORIGINAL_INDEX_SHA256,
        'normalized_index_sha256':source.NORMALIZED_INDEX_SHA256,
        'source_inventory_sha256':source.SOURCE_INVENTORY_SHA256,
        'source_layout_sha256':source_layout,
        'kernel_layout_sha256':json.loads((stage / 'kernel-layout.json').read_bytes())['layout_sha256'],
        'target_sm':'sm_121', 'code_arch':'sm_121a', 'tokenizer_sha256':identity['tokenizer_sha256']})
    return plan

@pytest.fixture
def inputs(tmp_path):
    stages = {rank:tmp_path / f'base{rank}' for rank in (0, 1)}
    for rank in stages: nv_stage(stages[rank], rank)
    patch = tmp_path / overlay.PATCH_NAME
    _, values = synthetic_patch(patch, layers=tuple(range(10,36)))
    closure = overlay._Closure(weight_shape=(2,6), scale_shape=(1,4), prefix_bytes=None,
        patch_bytes=None, patch_sha256=sha(patch.read_bytes()), views=54,
        pack_bytes=54*4096, changed_bytes=26*8)
    return stages, patch, closure, values

def inspect_inputs(inputs, rank):
    stages, patch, closure, _ = inputs
    manifest = overlay._make_overlay_manifest(stages, patch, closure, source_contract=overlay._NVFP4_SOURCE)
    definition = overlay._inspect_nvfp4_native_overlay(stages[rank], patch, manifest, rank, closure)
    return definition

def test_nvfp4_overlay_preserves_unmodified_payloads_and_tp2_slices(inputs, tmp_path):
    assert hasattr(overlay, 'inspect_nvfp4_native_overlay')
    stages, patch, closure, values = inputs
    outputs = []
    for rank in (0,1):
        definition = inspect_inputs(inputs, rank)
        output = tmp_path / f'output{rank}'
        receipt = overlay.convert_native_overlay(definition, output)
        assert receipt['changed_views'] == 52
        before = definition.base_metadata['model/resident/index.json']['views']
        after = overlay._json(output / 'model/resident/index.json')['views']
        unaffected = lambda views: {v['view_id']:v['sha256'] for v in views if '.attn.wo_b.' not in v['view_id']}
        assert unaffected(before) == unaffected(after)
        pack = (output / 'model/resident/resident.pack').read_bytes()
        for view in after:
            name = view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
            if name not in values: continue
            columns = 6 if name.endswith('weight') else 4
            expected = b''.join(values[name][start+rank*columns//2:start+(rank+1)*columns//2] for start in range(0,len(values[name]),columns))
            assert pack[view['offset']:view['offset']+view['length']] == expected
        for name in ('config.json','hf_quant_config.json','model.safetensors.index.json','kernel-layout.json','package-identity.json'):
            assert (output/name).read_bytes() == (stages[rank]/name).read_bytes()
        outputs.append(output)
    assert len(values) == 52

@pytest.mark.parametrize('field,value', [('model_id',overlay.BASE_MODEL), ('revision','wrong')])
def test_nvfp4_base_identity_does_not_waive_source_pin(inputs, field, value):
    assert hasattr(overlay, 'inspect_nvfp4_native_overlay')
    stages, _, _, _ = inputs
    path = stages[0] / 'model/model.index.json'; doc = overlay._json(path)
    doc['identity'][field] = value; _write_json(path,doc)
    with pytest.raises(MirageError, match='pinned'):
        inspect_inputs(inputs,0)

def test_modified_expert_payload_is_rejected_before_overlay(inputs):
    assert hasattr(overlay, 'inspect_nvfp4_native_overlay')
    stages, _, _, _ = inputs
    path = stages[0] / 'model/experts/node-a/experts.pack'
    value = bytearray(path.read_bytes()); value[0] ^= 1; path.write_bytes(value)
    with pytest.raises(MirageError, match='SHA|hash|payload'):
        inspect_inputs(inputs,0)

def test_patch_hash_and_metadata_are_pinned(inputs):
    assert hasattr(overlay, 'inspect_nvfp4_native_overlay')
    stages, patch, _, _ = inputs
    data = bytearray(patch.read_bytes()); data[-1] ^= 1; patch.write_bytes(data)
    with pytest.raises(MirageError, match='SHA'):
        inspect_inputs(inputs,0)

@pytest.mark.parametrize('name', ('config.json','hf_quant_config.json','model.safetensors.index.json'))
def test_raw_source_provenance_cannot_be_replaced(inputs, name):
    assert hasattr(overlay, 'inspect_nvfp4_native_overlay')
    stages, _, _, _ = inputs
    (stages[0] / name).write_text('{}')
    with pytest.raises(MirageError, match='provenance|metadata|index'):
        inspect_inputs(inputs,0)


def test_production_patch_header_requires_all_52_operands_and_native_shapes():
    closure = overlay._PRODUCTION
    header, cursor = {}, 0
    for layer in range(10,36):
        for kind,dtype,shape,length in (
            ('weight','F8_E4M3',[5120,8192],41943040),
            ('scale','F8_E8M0',[160,256],40960)):
            header[f'layers.{layer}.attn.wo_b.{kind}'] = dict(dtype=dtype,shape=shape,data_offsets=[cursor,cursor+length])
            cursor += length
    overlay._validate_header(header,5280,1091589280,closure)
    assert len(header) == 52
    malformed = copy.deepcopy(header); malformed['layers.10.attn.wo_b.weight']['dtype'] = 'U8'
    with pytest.raises(MirageError,match='dtype/shape'):
        overlay._validate_header(malformed,5280,1091589280,closure)
    malformed = copy.deepcopy(header); malformed['layers.35.attn.wo_b.scale']['shape'] = [160,512]
    with pytest.raises(MirageError,match='dtype/shape'):
        overlay._validate_header(malformed,5280,1091589280,closure)


def test_package_source_layout_cannot_be_self_authored(inputs):
    stages,_,_,_ = inputs
    path = stages[0]/'package-identity.json'; doc = overlay._json(path)
    doc['source_layout_sha256'] = 'e'*64; _write_json(path,doc)
    with pytest.raises(MirageError,match='source|provenance'):
        inspect_inputs(inputs,0)

@pytest.mark.parametrize('fault', ('slot','scratch'))
def test_nvfp4_overlay_rejects_stale_base_budget_geometry(inputs, fault):
    stages,_,_,_ = inputs
    path = stages[0]/'memory-budget.json'; doc = overlay._json(path)
    if fault == 'slot': doc['slot_bytes'] = 18_800_640
    else:
        next(row for row in doc['terms'] if row['name']=='prefill_workspace')['bytes'] = 3_318_120_448
    _write_json(path,doc)
    with pytest.raises(MirageError,match='NVFP4.*(slot|scratch|workspace)'):
        inspect_inputs(inputs,0)


def test_relative_mount_is_normalized_to_owning_stage_before_publication(inputs, tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    stages,_,_,_ = inputs
    path = stages[0]/'mounts.json'; value = overlay._json(path)
    value['mounts'][0]['source'] = 'model/experts/node-a/experts.pack'
    _write_json(path,value)
    definition = inspect_inputs(inputs,0)
    normalized = definition.local_metadata['mounts']['mounts'][0]['source']
    source = stages[0]/'model/experts/node-a/experts.pack'
    assert normalized == str(source.resolve())
    # Disk accounting and materialization consume that same admitted path.
    assert Path(normalized).stat().st_size == value['mounts'][0]['bytes']
    output = tmp_path/'relative-output'
    overlay.convert_native_overlay(definition,output)
    prepare._materialize_mounts(output)
    assert sha((output/'model/experts/node-a/experts.pack').read_bytes()) == value['mounts'][0]['sha256']


def selected_composition(stages, patch=None):
    """Portable fixture lock; source metadata remains real, resident geometry is tiny."""
    from mirage.model_composition import (BaseIdentity, CompositionRecipe, CompositionLock,
        Nvfp4SourceLock, SourceAudit, FileLock, OverlayRecipe, ReplacementLock, ReplacementTensor)
    root = stages[0]
    identity=overlay._json(root/'model/model.index.json')['identity']
    audit = SourceAudit(identity['model_id'], identity['revision'], source.ORIGINAL_INDEX_SHA256,
        source.NORMALIZED_INDEX_SHA256, source.SOURCE_LAYOUT_SHA256, 1, 2, {}, source.SOURCE_INVENTORY_SHA256)
    files = tuple(FileLock(n, (root/n).stat().st_size, sha((root/n).read_bytes())) for n in sorted(
        ('config.json','hf_quant_config.json','model.safetensors.index.json')))
    tokenizer = overlay._json(root/'model/model.index.json')['identity']['tokenizer_sha256']
    lock = Nvfp4SourceLock(identity['model_id'], identity['revision'], audit, files,
        source.CONFIG_CANONICAL_SHA256, source.QUANTIZATION_METADATA_SHA256, tokenizer)
    replacement = recipe_overlay = None
    if patch is not None:
        payload = patch.read_bytes(); size = struct.unpack('<Q', payload[:8])[0]
        header = json.loads(payload[8:8+size])
        replacement = ReplacementLock(FileLock(patch.name,len(payload),sha(payload)),sha(payload[8:8+size]),
            tuple(ReplacementTensor(n,v['dtype'],tuple(v['shape']),8+size+v['data_offsets'][0],
                  v['data_offsets'][1]-v['data_offsets'][0]) for n,v in sorted(header.items())))
        recipe_overlay = OverlayRecipe('tensor-replace','custom/replacement','b'*40,patch.name,sha(payload))
    composition = CompositionLock(CompositionRecipe('deepseek-v41-flash-nvfp4-sm121a-v1',
        'custom/served',BaseIdentity(lock.model_id,lock.revision),recipe_overlay),lock,replacement)
    for target in stages.values():
        _write_json(target/'source-lock.json',lock.to_dict())
        p=overlay._json(target/'package-identity.json')
        p.update(source_lock_sha256=lock.source_sha256, source_authority='adopted-local-bytes',
                 authority_sha256=lock.source_sha256,gate_sha256=None)
        _write_json(target/'package-identity.json',p)
    return composition


@pytest.mark.parametrize('filename,layers', [('first.safetensors',(10,)),('second.safetensors',(12,20,35)),('base-resident.pack',(10,))])
def test_selected_public_overlay_inventory_and_unchanged_bytes(inputs,tmp_path,monkeypatch,filename,layers):
    stages,_,closure,_=inputs
    monkeypatch.setattr(overlay,'_PRODUCTION',closure)
    patch=tmp_path/filename; _,values=synthetic_patch(patch,layers=layers)
    composition=selected_composition(stages,patch)
    manifest=overlay.make_nvfp4_overlay_manifest(stages,patch,composition=composition)
    assert manifest['patch']['filename']==filename
    assert manifest['patch']['repository']=='custom/replacement'
    for rank in (0,1):
        definition=overlay.inspect_nvfp4_native_overlay(stages[rank],patch,manifest,rank,composition=composition)
        target=tmp_path/f'selected{rank}'
        receipt=overlay.convert_native_overlay(definition,target)
        assert receipt['changed_views']==len(layers)*2
        before=(stages[rank]/'model/resident/resident.pack').read_bytes()
        after=(target/'model/resident/resident.pack').read_bytes()
        for view in overlay._json(target/'model/resident/index.json')['views']:
            name=view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
            start,end=view['offset'],view['offset']+view['length']
            if name not in values: assert before[start:end]==after[start:end]
            else:
                columns=6 if name.endswith('weight') else 4
                expected=b''.join(values[name][i+rank*columns//2:i+(rank+1)*columns//2] for i in range(0,len(values[name]),columns))
                assert after[start:end]==expected
                assert view['sources'][0]['shard']==filename
        assert (target/'source-lock.json').read_bytes()==(stages[rank]/'source-lock.json').read_bytes()


@pytest.mark.parametrize('fault', ['pair','dtype','shape','recipe','rank'])
def test_selected_public_overlay_rejects_disagreement(inputs,tmp_path,monkeypatch,fault):
    from dataclasses import replace
    stages,_,closure,_=inputs; monkeypatch.setattr(overlay,'_PRODUCTION',closure)
    def mutate(header):
        if fault=='pair': header.pop('layers.10.attn.wo_b.scale')
        if fault=='dtype': header['layers.10.attn.wo_b.weight']['dtype']='U8'
        if fault=='shape': header['layers.10.attn.wo_b.weight']['shape']=[3,4]
    patch=tmp_path/'selected.safetensors'; synthetic_patch(patch,layers=(10,),mutate=mutate)
    composition=selected_composition(stages,patch)
    if fault=='recipe': composition=replace(composition,recipe=replace(composition.recipe,overlay=replace(composition.recipe.overlay,sha256='f'*64)))
    if fault=='rank': _write_json(stages[1]/'source-lock.json',{})
    with pytest.raises(MirageError): overlay.make_nvfp4_overlay_manifest(stages,patch,composition=composition)

from test_deepseek_v41_nvfp4_stage import private_profile_flow


@pytest.fixture
def selected_publication(inputs,tmp_path,monkeypatch,private_profile_flow):
    from runtime.experiments.deepseek_v41.nvfp4 import prepare,stage
    stages,_,closure,_=inputs
    pair=tmp_path/'pair'; pair.mkdir()
    # Copy rather than rename: source mounts and retained bindings stay valid.
    for rank,target in list(stages.items()):
        shutil.copytree(target,pair/f'rank{rank}')
        stages[rank]=pair/f'rank{rank}'
        (stages[rank]/'binding.json').unlink()
        bind_model_package(stages[rank]/'model',stages[rank]/'binding.json',expected_model_index_sha256=overlay._pin(stages[rank]/'model/model.index.json').sha256)
    monkeypatch.setattr(overlay,'_PRODUCTION',closure)
    monkeypatch.setattr(prepare,'_PRODUCTION',closure)
    derive=stage._derive_profile
    def small_policy(**facts):
        profile=derive(**facts)
        profile.update(active_limit=facts['resident_states'],deployment=facts['deployment'])
        profile.pop('profile_sha256')
        profile['profile_sha256']=overlay._canonical_sha256(profile)
        return profile
    monkeypatch.setattr(prepare,'_derive_profile',small_policy)
    monkeypatch.setattr(prepare,'validate_nvfp4_profile_document',lambda profile,**kw:profile if profile['synthetic'] else None)
    return stages,prepare


def test_three_selected_public_compositions_keep_binary_identity(selected_publication,tmp_path,monkeypatch,capsys):
    """Base-only and two real-byte patches pass paired publication via one fixture binary identity."""
    stages,prepare=selected_publication
    from mirage.model_binding import bind_model_package
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    from mirage.model_composition import FileLock,source_receipt_bytes,write_composition_lock
    from dataclasses import replace
    from mirage import model_composition as mc
    from runtime.experiments.deepseek_v41.nvfp4 import build
    import hashlib,sys
    identities=[]
    for name,layers in [('base',None),('first.safetensors',(10,)),('second.safetensors',(12,20))]:
        pair=tmp_path/f'{name}-pair';pair.mkdir()
        for rank,stage in stages.items():
            target=pair/f'rank{rank}';shutil.copytree(stage,target)
            (target/'binding.json').unlink()
            bind_model_package(target/'model',target/'binding.json',expected_model_index_sha256=overlay._pin(target/'model/model.index.json').sha256)
        patch=None
        if layers is not None:
            patch=tmp_path/name;synthetic_patch(patch,layers=layers)
        composition=selected_composition({rank:pair/f'rank{rank}' for rank in (0,1)},patch)
        source_lock=replace(composition.source,
            audit=replace(composition.source.audit,shard_headers_sha256={'fixture.safetensors':'a'*64}),
            files=tuple(sorted((*composition.source.files,FileLock('fixture.safetensors',1,'b'*64)),key=lambda f:f.path)))
        composition=replace(composition,source=source_lock)
        monkeypatch.setattr(mc,'TOKENIZER_SHA256',source_lock.tokenizer_sha256)
        if patch is not None:
            def tiny_inventory(tensors,extent):
                assert all(t.shape in ((2,6),(1,4)) for t in tensors)
                assert len(tensors)==len(layers)*2 and extent==patch.stat().st_size
            monkeypatch.setattr(mc,'_validate_replacement',tiny_inventory)
        for rank in (0,1):
            stage=pair/f'rank{rank}'
            _write_json(stage/'source-lock.json',source_lock.to_dict())
            producer=overlay._json(stage/'package-identity.json')
            producer.update(source_lock_sha256=source_lock.source_sha256,
                authority_sha256=source_lock.source_sha256,
                source_receipt_sha256=hashlib.sha256(source_receipt_bytes(source_lock)).hexdigest())
            _write_json(stage/'package-identity.json',producer)
        lock_path=tmp_path/f'{name}-composition-lock.json'
        write_composition_lock(lock_path,composition)
        output=tmp_path/f'{name}-published'
        argv=['prepare','--stage',str(pair),'--rank','0','--resident-states','4',
            '--rank0-mem-total-bytes',str(128*1024**3),'--rank1-mem-total-bytes',str(128*1024**3),
            '--composition-lock',str(lock_path),'--output',str(output)]
        if patch is not None:argv.extend(['--patch',str(patch)])
        monkeypatch.setattr(sys,'argv',argv)
        prepare.main();capsys.readouterr()
        assert prepare.verify_nvfp4_composition_publication(output,composition=composition)
        producers=[overlay._json(output/f'rank{rank}/package-identity.json') for rank in (0,1)]
        layout=load_nvfp4_kernel_layout(output/'rank0/kernel-layout.json')
        binary_ids=[]
        for producer in producers:
            binary_ids.append(hashlib.sha256(build._canonical({
                'compiler_id':'mirage.deepseek_v41.nvfp4.v1','package_schema_version':1,
                'target_sm':producer['target_sm'],'kernel_id':producer['kernel_id'],
                'quantization_id':producer['quantization_id'],
                'kernel_layout_sha256':layout.layout_sha256,
                'scratch_bytes':layout.scratch_bytes,'alignment':layout.alignment})).hexdigest())
        assert binary_ids[0]==binary_ids[1]
        indices=tuple(sha((output/f'rank{rank}/model/model.index.json').read_bytes()) for rank in (0,1))
        identities.append((composition.composition_sha256,binary_ids[0],indices))
        assert (output/'rank0/overlay-manifest.json').exists() == (patch is not None)
    assert len({row[0] for row in identities})==3
    assert len({row[2] for row in identities})==3
    assert len({row[1] for row in identities})==1


@pytest.mark.parametrize('layers',[None,(10,),(12,35)])
def test_selected_publication_base_and_patch(selected_publication,tmp_path,layers):
    stages,prepare=selected_publication
    patch=None
    if layers:
        patch=tmp_path/('selected-'+str(layers[0])+'.safetensors'); synthetic_patch(patch,layers=layers)
    composition=selected_composition(stages,patch)
    output=tmp_path/'published'
    receipt=prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
        output=output,mem_total_bytes=128*1024**3,composition=composition)
    assert receipt['composition_sha256']==composition.composition_sha256
    checked=prepare.verify_nvfp4_composition_publication(output,composition=composition)
    assert checked==receipt
    for rank in (0,1):
        target=output/f'rank{rank}'
        assert overlay._json(target/'composition-lock.json')==composition.to_dict()
        assert (target/'model/experts/node-a/experts.pack').read_bytes()==(stages[rank]/'model/experts/node-a/experts.pack').read_bytes()
        if not layers:
            assert not list(target.glob('overlay-*.json'))
            assert (target/'model/resident/resident.pack').read_bytes()==(stages[rank]/'model/resident/resident.pack').read_bytes()
            assert overlay._json(target/'model/model.index.json')['identity']==overlay._json(stages[rank]/'model/model.index.json')['identity']
        assert overlay.verify_nvfp4_composition_receipt(target,rank=rank,composition=composition)['composition_sha256']==composition.composition_sha256
    with pytest.raises(MirageError,match='overwrite'):
        prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
            output=output,mem_total_bytes=128*1024**3,composition=composition)
    changed=overlay._json(output/'rank1/composition-lock.json'); changed['recipe']['served_model']='different'
    _write_json(output/'rank1/composition-lock.json',changed)
    with pytest.raises(MirageError,match='composition'):
        prepare.verify_nvfp4_composition_publication(output,composition=composition)


def test_selected_publication_different_compatible_base(selected_publication,tmp_path):
    stages,prepare=selected_publication
    for target in stages.values():
        model=target/'model'; root=overlay._json(model/'model.index.json')
        identity=dict(root['identity'],model_id='alternative/base',revision='c'*40)
        root['identity']=identity
        plan=overlay._json(model/'plan.json'); plan['identity']=identity
        root['plan']['index_sha256']=_write_json(model/'plan.json',plan)
        resident=overlay._json(model/'resident/index.json'); resident['identity']=identity
        resident['plan_sha256']=root['plan']['index_sha256']
        root['resident']['index_sha256']=_write_json(model/'resident/index.json',resident)
        for child in root['experts']:
            path=model/child['relative_path']; expert=overlay._json(path)
            expert.update(model_id=identity['model_id'],revision=identity['revision'])
            child['index_sha256']=_write_json(path,expert)
        for row in root.get('artifacts',[]):
            if row['role']=='random-access-index':
                path=model/row['relative_path']; doc=overlay._json(path)
                doc.update(model_id=identity['model_id'],revision=identity['revision'])
                row['sha256']=_write_json(path,doc); row['bytes']=path.stat().st_size
        root_sha=_write_json(model/'model.index.json',root)
        for name in ('activation.json','memory-budget.json','mounts.json'):
            doc=overlay._json(target/name);doc['model_index_sha256']=root_sha
            if name=='activation.json':doc['target']=identity
            if name=='memory-budget.json':doc['plan_sha256']=root['plan']['index_sha256']
            _write_json(target/name,doc)
        for name in ('profile.json','package-identity.json'):
            doc=overlay._json(target/name);doc.update(model_id=identity['model_id'],revision=identity['revision']);_write_json(target/name,doc)
        (target/'binding.json').unlink()
        bind_model_package(model,target/'binding.json',expected_model_index_sha256=root_sha)
    composition=selected_composition(stages)
    output=tmp_path/'custom-base'
    prepare.publish_nvfp4_profiles(stages[0].parent,None,rank=0,resident_states=4,
        output=output,mem_total_bytes=128*1024**3,composition=composition)
    assert overlay._json(output/'rank0/model/model.index.json')['identity']['model_id']=='alternative/base'
    assert prepare.verify_nvfp4_composition_publication(output,composition=composition)['composition_sha256']==composition.composition_sha256


@pytest.mark.parametrize('fault',['payload','receipt','transform','patch-sha','extra-receipt','source-lock','binding'])
def test_composition_receipt_rechecks_actual_content(selected_publication,tmp_path,fault):
    stages,prepare=selected_publication
    patch=tmp_path/'selected.safetensors';synthetic_patch(patch,layers=(10,))
    composition=selected_composition(stages,patch)
    output=tmp_path/'published'
    prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
        output=output,mem_total_bytes=128*1024**3,composition=composition)
    target=output/'rank0'
    if fault=='payload':
        path=target/'model/resident/resident.pack'
        with path.open('r+b') as stream:stream.seek(4096);stream.write(b'bad')
    elif fault=='binding':
        path=target/'model/resident/resident.pack'; data=path.read_bytes();path.unlink();path.write_bytes(data)
    else:
        name={'receipt':'composition-receipt.json','extra-receipt':'composition-receipt.json',
              'transform':'overlay-manifest.json','patch-sha':'overlay-manifest.json','source-lock':'source-lock.json'}[fault]
        path=target/name;value=overlay._json(path)
        if fault=='receipt':value['model_index_sha256']='f'*64
        if fault=='extra-receipt':value['unrecognized']=True
        if fault=='transform':value['transform']['id']='wrong'
        if fault=='patch-sha':value['patch']['sha256']='f'*64
        if fault=='source-lock':value['revision']='f'*40
        _write_json(path,value)
    with pytest.raises(MirageError):overlay.verify_nvfp4_composition_receipt(target,rank=0,composition=composition)


@pytest.mark.parametrize('patched,provided',[(False,True),(True,False)])
def test_selected_publication_optional_patch_is_exact(selected_publication,tmp_path,patched,provided):
    stages,prepare=selected_publication
    patch=tmp_path/'selected.safetensors';synthetic_patch(patch,layers=(10,))
    composition=selected_composition(stages,patch if patched else None)
    with pytest.raises(MirageError,match='patch'):
        prepare.publish_nvfp4_profiles(stages[0].parent,patch if provided else None,rank=0,resident_states=4,
            output=tmp_path/'absent',mem_total_bytes=128*1024**3,composition=composition)
    assert not (tmp_path/'absent').exists()


def test_selected_patch_can_use_base_repository_identity(selected_publication,tmp_path):
    from dataclasses import replace
    stages,prepare=selected_publication
    patch=tmp_path/'same-repo.safetensors';synthetic_patch(patch,layers=(10,))
    composition=selected_composition(stages,patch)
    composition=replace(composition,recipe=replace(composition.recipe,overlay=replace(composition.recipe.overlay,
        model_id=composition.source.model_id,revision=composition.source.revision)))
    prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
        output=tmp_path/'same-repo',mem_total_bytes=128*1024**3,composition=composition)


def test_base_only_rejects_unrelated_mounts(selected_publication,tmp_path):
    stages,prepare=selected_publication
    composition=selected_composition(stages)
    path=stages[0]/'mounts.json';mounts=overlay._json(path)
    mounts['mounts'].append(dict(mounts['mounts'][0],target='unrelated.bin'))
    _write_json(path,mounts)
    with pytest.raises(MirageError,match='mount'):
        prepare.publish_nvfp4_profiles(stages[0].parent,None,rank=0,resident_states=4,
            output=tmp_path/'bad-mount',mem_total_bytes=128*1024**3,composition=composition)
    assert not (tmp_path/'bad-mount').exists()


def _rewrite_unaffected_descriptor(stage, *, fault):
    """Refresh every ordinary hash/join/binding; only semantic geometry is wrong."""
    model=stage/'model';root=overlay._json(model/'model.index.json')
    plan=overlay._json(model/'plan.json');resident=overlay._json(model/'resident/index.json')
    view_id='resident.layers.11.attn.wo_b.weight.rank0'
    for rows in (plan['resident_operands'],resident['views']):
        row=next(row for row in rows if row['view_id']==view_id)
        if fault=='shape':row.update(shape=[3,2],element_strides=[2,1])
        else:row['dtype']='uint8'
    root['plan']['index_sha256']=_write_json(model/'plan.json',plan)
    resident['plan_sha256']=root['plan']['index_sha256']
    root['resident']['index_sha256']=_write_json(model/'resident/index.json',resident)
    root_sha=_write_json(model/'model.index.json',root)
    for name in ('activation.json','memory-budget.json','mounts.json'):
        value=overlay._json(stage/name);value['model_index_sha256']=root_sha
        if name=='memory-budget.json':value['plan_sha256']=root['plan']['index_sha256']
        _write_json(stage/name,value)
    (stage/'binding.json').unlink()
    bind_model_package(model,stage/'binding.json',expected_model_index_sha256=root_sha)


@pytest.mark.parametrize('patched',[False,True])
@pytest.mark.parametrize('fault',['shape','dtype'])
def test_public_composition_rejects_unaffected_native_geometry(selected_publication,tmp_path,patched,fault):
    stages,prepare=selected_publication
    patch=None
    if patched:
        patch=tmp_path/'layer10.safetensors';synthetic_patch(patch,layers=(10,))
    composition=selected_composition(stages,patch)
    _rewrite_unaffected_descriptor(stages[0],fault=fault)
    if patched:
        with pytest.raises(MirageError,match='native descriptor differs'):
            overlay.make_nvfp4_overlay_manifest(stages,patch,composition=composition)
    with pytest.raises(MirageError,match='native descriptor differs'):
        prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
            output=tmp_path/'bad-geometry',mem_total_bytes=128*1024**3,composition=composition)
    assert not (tmp_path/'bad-geometry').exists()


@pytest.mark.parametrize('patched',[False,True])
def test_public_composition_receipt_rechecks_unaffected_geometry(selected_publication,tmp_path,patched):
    stages,prepare=selected_publication
    patch=None
    if patched:
        patch=tmp_path/'layer10.safetensors';synthetic_patch(patch,layers=(10,))
    composition=selected_composition(stages,patch)
    output=tmp_path/'published'
    prepare.publish_nvfp4_profiles(stages[0].parent,patch,rank=0,resident_states=4,
        output=output,mem_total_bytes=128*1024**3,composition=composition)
    _rewrite_unaffected_descriptor(output/'rank0',fault='shape')
    # Require semantic geometry failure, not merely a stale receipt hash.
    with pytest.raises(MirageError,match='native descriptor differs'):
        overlay.verify_nvfp4_composition_receipt(output/'rank0',rank=0,composition=composition)
    with pytest.raises(MirageError,match='native descriptor differs'):
        prepare.verify_nvfp4_composition_publication(output,composition=composition)
