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
