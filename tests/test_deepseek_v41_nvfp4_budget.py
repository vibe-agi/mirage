"""CPU contracts: full context, native scratch, strict profile startup admission."""
import copy
import json
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_budget as budget
from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
from mirage.errors import MirageError
from mirage.rule_h import OS_FLOOR_BYTES, derive_rule_h
import test_deepseek_v41_rank_package as rank_tests

LAYOUT = Path('tests/fixtures/model_metadata/deepseek-v41-nvfp4-source/kernel-layout.synthetic.json')

@pytest.fixture
def layout():
    return load_nvfp4_kernel_layout(LAYOUT)

@pytest.fixture(scope='module')
def plans():
    rank_tests.DeepseekV41RankPackageTest.setUpClass()
    return rank_tests._plans(rank_tests.DeepseekV41RankPackageTest.contract, 1_048_576)

def nv_budget(plan, layout, rank=0, states=4):
    return budget.deepseek_v41_memory_budget(
        plan, tp_rank=rank, model_index_sha256='a' * 64, plan_sha256='b' * 64,
        resident_pack_bytes=6_473_715_712, expert_block_count=7680,
        slot_bytes=layout.slot_bytes, resident_states=states, side_slots=0,
        prefill_workspace=budget.deepseek_v41_nvfp4_prefill_workspace_bytes(layout),
    )

def test_native_workspace_accounts_for_three_projection_staging_and_bf16_input(layout):
    assert hasattr(budget, 'deepseek_v41_nvfp4_prefill_workspace_bytes')
    scratch = budget.deepseek_v41_nvfp4_prefill_workspace_bytes(layout)
    assert scratch['nvfp4_bf16_input'] == 335_544_320
    assert scratch['nvfp4_gate_staging'] == 75_497_472
    assert scratch['nvfp4_up_staging'] == 75_497_472
    assert scratch['nvfp4_hidden_staging'] == 75_497_472
    assert scratch['nvfp4_projection_scratch'] == 11_149_568
    assert scratch['ffn_scratch'] == 1_312_702_720
    assert scratch['ffn_y_and_scratch'] == 1_983_791_360
    assert scratch['per_row_arrays'] == 2_017_984_512
    assert scratch['workspace_bytes'] == 4_001_775_872

@pytest.mark.parametrize('states', range(1, 9))
@pytest.mark.parametrize('rank', (0, 1))
def test_full_context_bank_budget_keeps_protected_floor(plans, layout, states, rank):
    assert hasattr(budget, 'deepseek_v41_nvfp4_prefill_workspace_bytes')
    result = derive_rule_h(nv_budget(plans[rank], layout, rank, states), mem_total_bytes=127_600_752 * 1024)
    assert plans[rank]['limits']['max_positions'] == 1_048_576
    assert result['expert_slots'] >= 192
    assert OS_FLOOR_BYTES + result['headroom_bytes'] >= 8 * 1024**3
    assert result['stream_slots'] == 192
    assert next(t['bytes'] for t in result['terms'] if t['name'] == 'prefill_workspace') == 4_001_775_872

def test_native_budget_boundary_refuses_one_byte_short_without_clamping(plans, layout):
    assert hasattr(budget, 'deepseek_v41_nvfp4_prefill_workspace_bytes')
    doc = nv_budget(plans[0], layout, states=8)
    minimum = (OS_FLOOR_BYTES + doc['external_baseline_bytes']
               + sum(t['bytes'] for t in doc['terms'] if t['steady_state'])
               + 384 * layout.slot_bytes)
    assert derive_rule_h(doc, mem_total_bytes=minimum)['expert_slots'] == 192
    with pytest.raises(MirageError, match='declared floor'):
        derive_rule_h(doc, mem_total_bytes=minimum - 1)
    assert plans[0]['limits']['max_positions'] == 1_048_576

def test_equal_memory_can_give_nvfp4_fewer_slots(plans, layout):
    assert hasattr(budget, 'deepseek_v41_nvfp4_prefill_workspace_bytes')
    native = nv_budget(plans[0], layout)
    legacy = budget.deepseek_v41_memory_budget(plans[0], tp_rank=0,
        model_index_sha256='a' * 64, plan_sha256='b' * 64,
        resident_pack_bytes=6_473_715_712, expert_block_count=7680,
        slot_bytes=18_800_640, resident_states=4, side_slots=0)
    assert derive_rule_h(native, mem_total_bytes=127_600_752 * 1024)['expert_slots'] < derive_rule_h(legacy, mem_total_bytes=127_600_752 * 1024)['expert_slots']

def test_mutated_layout_is_revalidated(layout):
    assert hasattr(budget, 'deepseek_v41_nvfp4_prefill_workspace_bytes')
    layout.raw['scratch_bytes'] = 52_480
    with pytest.raises(MirageError, match='scratch|layout'):
        budget.deepseek_v41_nvfp4_prefill_workspace_bytes(layout)

def test_prepare_refuses_expert_only_stage_instead_of_manufacturing_resident_payloads(tmp_path, layout):
    import importlib.util
    assert importlib.util.find_spec('runtime.experiments.deepseek_v41.nvfp4.prepare') is not None
    from runtime.experiments.deepseek_v41.nvfp4.prepare import prepare_nvfp4_profile
    (tmp_path / 'package-identity.json').write_text('{}')
    with pytest.raises(MirageError, match='complete native stage'):
        prepare_nvfp4_profile(tmp_path, rank=0, resident_states=4,
            mem_total_bytes=127_600_752 * 1024, layout=layout)

@pytest.fixture
def profile_facts(plans, layout):
    from mirage.adapters.deepseek_v41_nvfp4 import MODEL_ID, REVISION
    from mirage.adapters.deepseek_v41_nvfp4_pack import KERNEL_ID, QUANTIZATION_ID
    plan = copy.deepcopy(plans[0])
    plan['identity'].update(model_id=MODEL_ID, revision=REVISION)
    for node in plan['nodes']:
        if node['node_kind'] == 'routed-expert':
            node['kernel_id'] = KERNEL_ID; node['workspace_bytes'] = 11_149_568
    for domain in plan['routed_domains']:
        domain.update(expert_kernel_id=KERNEL_ID, quantization_id=QUANTIZATION_ID)
    return dict(plan=plan, rank=0, model_index_sha256='a'*64, plan_sha256='b'*64,
        resident_pack_bytes=6_473_715_712, expert_block_count=7680,
        activation={'schema_version':1, 'runtime_abi':'mirage-model-runtime-v1',
            'target':plan['identity'], 'model_index_sha256':'a'*64,
            'limits':{'sessions':1, 'positions':1_048_576, 'cuda_uma_ceiling_bytes':1},
            'expert_pools':[{'kernel_id':KERNEL_ID,'quantization_id':QUANTIZATION_ID,'slots':4141}],
            'io':{'queue_depth':4333}}, deployment={'package_identity_sha256':'c'*64})

@pytest.mark.parametrize('states', range(1,9))
def test_public_profile_exposes_full_context_and_complete_scratch(profile_facts, layout, states):
    import importlib.util
    assert importlib.util.find_spec('runtime.experiments.deepseek_v41.nvfp4.prepare') is not None
    from runtime.experiments.deepseek_v41.nvfp4.prepare import _derive_profile, validate_nvfp4_profile_document
    profile = _derive_profile(**profile_facts, resident_states=states,
        mem_total_bytes=127_600_752*1024, layout=layout)
    assert profile['positions'] == [1_048_576]*states
    assert profile['headroom_bytes'] >= 8*1024**3
    assert profile['headroom_bytes'] == profile['rule_h']['headroom_bytes'] + 8*1024**3
    assert profile['slot_bytes'] == 19_910_656
    assert profile['slot_count'] != 4141
    assert profile['scratch']['prefill']['workspace_bytes'] == 4_001_775_872
    assert profile['scratch']['projections']['w1']['packed_activation_bytes'] == 1_310_720
    assert profile['scratch']['projections']['w1']['dynamic_scale_bytes'] == 163_840
    assert profile['scratch']['projections']['w2']['accumulator_bytes'] == 10_485_760
    assert profile['scratch']['projections']['w2']['workspace_bytes'] == 11_149_568
    assert profile['scratch']['history_bank_bytes'] > states*3_208*1_048_576
    assert validate_nvfp4_profile_document(profile, layout=layout) == profile

@pytest.mark.parametrize('mutation', ('slot_count','slot_bytes','scratch','positions','activation','budget','identity','floor','scheduling','deployment','bank'))
def test_startup_rejects_stale_nvfp4_profile(profile_facts, layout, mutation):
    import importlib.util
    assert importlib.util.find_spec('runtime.experiments.deepseek_v41.nvfp4.prepare') is not None
    from runtime.experiments.deepseek_v41.nvfp4.prepare import _derive_profile, validate_nvfp4_profile_document
    profile = _derive_profile(**profile_facts, resident_states=4,
        mem_total_bytes=127_600_752*1024, layout=layout)
    if mutation == 'slot_count': profile['slot_count'] = 4141
    elif mutation == 'slot_bytes': profile['slot_bytes'] = 18_800_640
    elif mutation == 'scratch': profile['scratch']['prefill']['nvfp4_projection_scratch'] = 52_480
    elif mutation == 'positions': profile['positions'][-1] = 524_288
    elif mutation == 'activation': profile['activation']['expert_pools'][0]['slots'] = 4141
    elif mutation == 'budget': profile['memory_budget']['terms'][0]['bytes'] += 1
    elif mutation == 'identity': profile['kernel_layout_sha256'] = 'e'*64
    elif mutation == 'floor': profile['protected_floor_bytes'] = 0
    elif mutation == 'scheduling': profile['scheduling']['joint_decode'] = 1
    elif mutation == 'deployment': profile['deployment_sha256'] = 'e'*64
    elif mutation == 'bank': profile['scratch']['history_bank_bytes'] -= 1
    # Re-sign the outer document so structural checks, rather than only the
    # checksum, must catch stale native facts. SHA256 is integrity, not authority.
    import hashlib
    unsigned = dict(profile); unsigned.pop('profile_sha256')
    profile['profile_sha256'] = hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with pytest.raises(MirageError, match='NVFP4'):
        validate_nvfp4_profile_document(profile, layout=layout)

def test_profile_refuses_insufficient_memory_instead_of_reducing_window(profile_facts, layout):
    import importlib.util
    assert importlib.util.find_spec('runtime.experiments.deepseek_v41.nvfp4.prepare') is not None
    from runtime.experiments.deepseek_v41.nvfp4.prepare import _derive_profile
    with pytest.raises(MirageError, match='Rule H'):
        _derive_profile(**profile_facts,resident_states=8,mem_total_bytes=12*1024**3,layout=layout)
    assert profile_facts['plan']['limits']['max_positions'] == 1_048_576

def test_cli_rejects_existing_output_without_modifying_it(tmp_path):
    import subprocess, sys
    output = tmp_path / 'published'; output.mkdir(); (output/'keep').write_text('immutable')
    result = subprocess.run([sys.executable,'-m','runtime.experiments.deepseek_v41.nvfp4.prepare',
        '--stage',str(tmp_path/'stage'),'--patch',str(tmp_path/'patch'),'--rank','0',
        '--resident-states','4','--output',str(output)],capture_output=True,text=True)
    assert result.returncode != 0
    assert 'existing' in result.stderr
    assert (output/'keep').read_text() == 'immutable'


def test_immutable_publication_publishes_verified_candidate_atomically(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    assert hasattr(prepare, '_publish_immutable')
    output = tmp_path/'output'
    def build(candidate):
        (candidate/'manifest.json').write_text('{"verified":true}')
        assert not output.exists()
        return {'verified':True}
    assert prepare._publish_immutable(output,build) == {'verified':True}
    assert json.loads((output/'manifest.json').read_text()) == {'verified':True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['output']

def test_immutable_publication_removes_failed_candidate(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    assert hasattr(prepare, '_publish_immutable')
    def build(candidate):
        (candidate/'unfinished').write_bytes(b'incomplete')
        raise MirageError('validation failed')
    with pytest.raises(MirageError,match='validation failed'):
        prepare._publish_immutable(tmp_path/'output',build)
    assert list(tmp_path.iterdir()) == []

def test_immutable_publication_cannot_replace_output_created_during_build(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    output = tmp_path/'output'
    def build(candidate):
        (candidate/'candidate').write_text('complete')
        output.mkdir(); (output/'existing').write_text('preserved')
        return {}
    with pytest.raises(MirageError,match='existing|appeared'):
        prepare._publish_immutable(output,build)
    assert (output/'existing').read_text() == 'preserved'
    assert not (output/'candidate').exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ['output']

def test_materialization_preserves_original_binding_identity_and_independent_payload(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import prepare
    from mirage.io_reader import LocalFileIdentity
    import hashlib
    source = tmp_path/'original.pack'; source.write_bytes(b'original immutable payload')
    original = LocalFileIdentity.from_stat(source.stat())
    stage = tmp_path/'candidate'; (stage/'model').mkdir(parents=True)
    (stage/'mounts.json').write_text(json.dumps({'mounts':[{
        'source':str(source),'target':'model/experts.pack','bytes':source.stat().st_size,
        'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}]}))
    (stage/'model/experts.pack').write_bytes(b'')
    prepare._materialize_mounts(stage)
    assert LocalFileIdentity.from_stat(source.stat()) == original
    (stage/'model/experts.pack').write_bytes(b'independent candidate')
    assert source.read_bytes() == b'original immutable payload'
