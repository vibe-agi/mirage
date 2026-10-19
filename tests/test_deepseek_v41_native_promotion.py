"""Native candidate policy and full-production memory arithmetic, CPU only."""
import copy
import hashlib
import json

import pytest

from mirage.adapters import deepseek_v41_budget as budget
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout
from mirage.adapters.deepseek_v41_plan import compile_deepseek_v41_rank_plan
from mirage.errors import MirageError
from mirage.rule_h import OS_FLOOR_BYTES, derive_rule_h
from test_deepseek_v41_native_stage import september_metadata, native_metadata, _plan_kwargs

MEMORY = (130661142528, 130661138432)
RESERVE = 8 * 1024**3


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_native_policy_is_explicit_and_closed():
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling, validate_native_scheduling
    policy = native_scheduling(prefill_overlap=False)
    assert policy == {'joint_decode': 0, 'speculation': False, 'lookahead': False,
        'prefill_overlap': False, 'prefill_mode': 'fixed', 'quantum': 16384,
        'duty_percent': 75, 'paired_gathered_quant': False}
    for overlap in (False, True):
        assert validate_native_scheduling(native_scheduling(prefill_overlap=overlap))['prefill_overlap'] is overlap
    for field, value in [('quantum', 4096), ('duty_percent', 50), ('joint_decode', 2),
            ('speculation', True), ('paired_gathered_quant', True), ('joint_decode', False),
            ('prefill_overlap', 0), ('extra', False)]:
        with pytest.raises(MirageError):
            validate_native_scheduling(dict(policy, **{field: value}))
    with pytest.raises(MirageError):
        validate_native_scheduling({k: v for k, v in policy.items() if k != 'prefill_overlap'})
    for value in (0, None, 'false'):
        with pytest.raises(MirageError):
            native_scheduling(prefill_overlap=value)


@pytest.fixture(scope='module')
def native_plans(native_metadata):
    return tuple(compile_deepseek_v41_rank_plan(native_metadata.contract,
        attention_profile='flash_1017_v1', **_plan_kwargs(rank)) for rank in (0, 1))


def facts(plan, rank):
    layout = load_native_expert_layout()
    root_sha, plan_sha = digest({'real_plan': plan}), digest(plan)
    return dict(plan=plan, rank=rank, model_index_sha256=root_sha, plan_sha256=plan_sha,
        resident_pack_bytes=6473715712, expert_block_count=7680,
        activation={'schema_version': 1, 'runtime_abi': 'mirage-model-runtime-v1',
            'target': plan['identity'], 'model_index_sha256': root_sha,
            'model_package_dir': 'model', 'binding_receipt': 'binding.json',
            'integrity': {'activation': 'verified-model-binding', 'fault': 'retained-fd'},
            'limits': {'sessions': 1, 'positions': 1048576, 'cuda_uma_ceiling_bytes': 1},
            'expert_pools': [{'kernel_id': layout.kernel_id, 'quantization_id': layout.quantization_id,
                'pool_id': 'text-routed', 'demand_slots': 1, 'prewarm_blocks': 0,
                'slots': 1, 'stream_slots': 0}], 'io': {'queue_depth': 1,
                    'mode': 'io-uring-direct', 'register_files': True, 'register_buffers': 'disabled'}},
        deployment={'package_identity_sha256': 'c'*64}, resident_states=4,
        mem_total_bytes=MEMORY[rank], source_lock_sha256='d'*64,
        scheduling={'joint_decode': 0, 'speculation': False, 'lookahead': False,
            'prefill_overlap': True, 'prefill_mode': 'fixed', 'quantum': 16384,
            'duty_percent': 75, 'paired_gathered_quant': False},
        additional_host_reserve_bytes=RESERVE)


@pytest.mark.parametrize('rank', (0, 1))
def test_native_ledger_matches_independent_full_plan_budget(native_plans, rank):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile, validate_native_profile_document
    inputs = facts(native_plans[rank], rank)
    profile = derive_native_profile(**inputs)
    layout = load_native_expert_layout()
    expected = budget.deepseek_v41_memory_budget(inputs['plan'], tp_rank=rank,
        model_index_sha256=inputs['model_index_sha256'], plan_sha256=inputs['plan_sha256'],
        resident_pack_bytes=inputs['resident_pack_bytes'], expert_block_count=7680,
        slot_bytes=18800640, resident_states=4, side_slots=0,
        prefill_workspace=budget.deepseek_v41_prefill_workspace_bytes(), layer_blocks=192)
    expected['external_baseline_bytes'] += RESERVE
    rule = derive_rule_h(expected, mem_total_bytes=MEMORY[rank])
    assert profile['memory_budget'] == expected
    assert profile['rule_h'] == rule
    assert profile['positions'] == [1048576]*4
    assert profile['mem_total_bytes'] == MEMORY[rank]
    assert profile['slot_bytes'] == layout.block_bytes
    assert profile['slot_count'] == rule['expert_slots']
    assert profile['stream_slots'] == expected['minimum_slots'] == 192
    assert profile['activation']['io']['queue_depth'] == rule['expert_slots'] + 192
    assert profile['additional_host_reserve_bytes'] == RESERVE
    assert profile['scratch']['prefill'] == budget.deepseek_v41_prefill_workspace_bytes()
    assert profile['scratch']['projection_workspace_bytes'] == 52480
    assert 'projections' not in profile['scratch']
    assert 'gate_sha256' not in profile
    assert validate_native_profile_document(profile) == profile
    assert not any('runtime.' in line for line in __import__('inspect').getsource(
        __import__('mirage.adapters.deepseek_v41_native_promotion', fromlist=[''])).splitlines() if line.startswith('from '))


def test_native_memory_boundary_does_not_clamp_plan(native_plans):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile
    inputs = facts(native_plans[0], 0)
    original = copy.deepcopy(inputs['plan'])
    profile = derive_native_profile(**inputs)
    doc = profile['memory_budget']
    minimum = OS_FLOOR_BYTES + doc['external_baseline_bytes'] + sum(
        t['bytes'] for t in doc['terms'] if t['steady_state']) + 384 * 18800640
    inputs['mem_total_bytes'] = minimum
    assert derive_native_profile(**inputs)['slot_count'] == 192
    inputs['mem_total_bytes'] -= 1
    with pytest.raises(MirageError, match='declared floor'):
        derive_native_profile(**inputs)
    assert inputs['plan'] == original


@pytest.mark.parametrize('field,value', [('additional_host_reserve_bytes', 0), ('resident_states', 3),
    ('slot_bytes', 19910656), ('slot_count', 4141), ('extra', True)])
def test_native_profile_rejects_resigned_changes(native_plans, field, value):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile, validate_native_profile_document
    profile = derive_native_profile(**facts(native_plans[0], 0))
    profile[field] = value
    profile.pop('profile_sha256')
    profile['profile_sha256'] = digest(profile)
    with pytest.raises(MirageError):
        validate_native_profile_document(profile)

# Deliberately private tiny files test the binding transaction, never capacity.
from pathlib import Path
import shutil
from test_deepseek_v41_native_stage import (native_inputs_context, literal_files,
    native_private_stage, _assemble_private_native)
from runtime.experiments.deepseek_v41.nvfp4 import prepare, stage


def _derive_private_native_profile(**f):
    from mirage.rule_h import budget_term
    from mirage.model_package import validate_model_plan
    layout = load_native_expert_layout()
    validation = validate_model_plan(f['plan'])
    doc = {'schema_version': 1, 'kind': 'mirage-memory-budget-rule-h-v1',
        'model_index_sha256': f['model_index_sha256'], 'plan_sha256': f['plan_sha256'],
        'tp_rank': f['rank'], 'slot_bytes': 4, 'minimum_slots': 1,
        'maximum_slots': f['expert_block_count'], 'stream_slots': 0,
        'external_baseline_bytes': RESERVE, 'os_floor_bytes': OS_FLOOR_BYTES,
        'terms': [budget_term('resident', f['resident_pack_bytes'], source='package', loader_ledger=True),
            budget_term('runtime_state_bank', validation.session_state_bytes*4, source='plan', loader_ledger=True),
            budget_term('workspace', validation.maximum_workspace_bytes, source='plan', loader_ledger=True)]}
    rule = derive_rule_h(doc, mem_total_bytes=f['mem_total_bytes'])
    act = copy.deepcopy(f['activation'])
    act['expert_pools'][0].update(slots=rule['expert_slots'], stream_slots=0)
    act['io']['queue_depth'] = rule['expert_slots']
    act['limits']['cuda_uma_ceiling_bytes'] = rule['cuda_uma_ceiling_bytes']
    result = {'kind': 'private-native-bind-transaction', 'rank': f['rank'],
        'resident_states': 4, 'positions': [1048576]*4, 'mem_total_bytes': f['mem_total_bytes'],
        'slot_count': rule['expert_slots'], 'stream_slots': 0, 'slot_bytes': 4,
        'additional_host_reserve_bytes': RESERVE, 'scheduling': f['scheduling'],
        'source_lock_sha256': f['source_lock_sha256'], 'deployment': f['deployment'],
        'activation': act, 'memory_budget': doc, 'rule_h': rule,
        'activation_sha256': digest(act), 'memory_budget_sha256': digest(doc),
        'derivation_inputs': {k: f[k] for k in ('plan', 'resident_pack_bytes', 'expert_block_count')}}
    result['deployment_sha256'] = digest(result['deployment'])
    result['profile_sha256'] = digest(result)
    return result


@pytest.fixture
def bindable_native(native_private_stage, tmp_path, monkeypatch):
    c = native_private_stage
    target = tmp_path/'bind-stage'
    def publish(path, build):
        path.mkdir()
        return build(path)
    monkeypatch.setattr(stage, '_publish', publish)
    for name in ('config.json', 'model.safetensors.index.json'):
        (c.verified.root/name).write_bytes(b'{}')
    c.verified.identities = stage._observe(c.verified.root, [p.name for p in c.verified.root.iterdir() if p.is_file()])
    _assemble_private_native(c, 0, target)
    # Source/package metadata substitutes are explicitly private. All physical
    # package, provenance hashes, binding, namespace and rollback checks remain.
    monkeypatch.setattr(prepare, '_native_package_provenance', lambda *a, **kw: None, raising=False)
    # A tiny two-block pool cannot use production Rule H. Keep the alternative
    # test-only arithmetic distinctly labelled; production ledger tests above
    # exercise the full native implementation without this substitute.
    monkeypatch.setattr(prepare, 'derive_native_profile', _derive_private_native_profile, raising=False)
    monkeypatch.setattr(stage, 'derive_native_profile', _derive_private_native_profile, raising=False)
    monkeypatch.setattr(prepare, 'validate_native_profile_document', lambda p: p, raising=False)
    for row in stage._json(target/'mounts.json', 'mounts')['mounts']:
        shutil.copyfile(row['source'], target/row['target'])
    return target, c


def bind_native(target, c):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    return stage.bind_composition_stage(target, composition=c.composition, rank=0,
        resident_states=4, mem_total_bytes=MEMORY[0], additional_host_reserve_bytes=RESERVE,
        scheduling=native_scheduling(prefill_overlap=True))


def test_bind_native_base_completion_has_no_composition(bindable_native):
    target, c = bindable_native
    source = {p: stage._identity(p) for p in c.verified.root.rglob('*') if p.is_file()}
    result = bind_native(target, c)
    assert result['kind'] == 'deepseek-v41-native-stage-completion'
    assert result['source_lock_sha256'] == c.composition.source.source_sha256
    assert result['mem_total_bytes'] == MEMORY[0]
    assert result['model_executed'] is False
    assert result['slot_count'] == 2
    for name in ('composition-lock.json', 'composition-receipt.json', 'overlay-manifest.json',
                 'overlay-provenance.json', 'overlay-verification.json', 'nvfp4-profile.json'):
        assert not (target/name).exists()
    assert not (target/'.bind.lock').exists()
    profile = stage._json(target/'runtime-profile.json', 'profile')
    assert prepare.validate_composition_profile(target, profile, composition=c.composition) == profile
    assert all(stage._identity(p) == identity for p, identity in source.items())
    with pytest.raises(MirageError, match='sealed'):
        bind_native(target, c)


@pytest.mark.parametrize('fault', ('placeholder', 'resident', 'expert', 'engram', 'provenance', 'lock', 'partial'))
def test_bind_native_rejects_incomplete_or_corrupt_bytes(bindable_native, fault):
    target, c = bindable_native
    mounts = stage._json(target/'mounts.json', 'mounts')['mounts']
    if fault == 'placeholder': (target/mounts[0]['target']).write_bytes(b'')
    elif fault in ('expert', 'engram'):
        path = target/mounts[0 if fault == 'expert' else 1]['target']
        raw = path.read_bytes(); path.write_bytes(bytes([raw[0]^1])+raw[1:])
    elif fault == 'resident':
        path = target/'model/resident/resident.pack'
        raw = path.read_bytes(); path.write_bytes(bytes([raw[0]^1])+raw[1:])
    elif fault == 'provenance': (target/'source-verification.json').write_bytes(b'{}')
    elif fault == 'lock': (target/'.bind.lock').touch()
    else: (target/'binding.json').write_bytes(b'original partial file')
    with pytest.raises(MirageError): bind_native(target, c)
    assert not (target/'publication.json').exists()
    if fault == 'partial': assert (target/'binding.json').read_bytes() == b'original partial file'


@pytest.mark.parametrize('name', ('hf_quant_config.json', 'headers', 'nvfp4-profile.json', 'colsplit-provenance.json'))
@pytest.mark.parametrize('entry_kind', ('file', 'dangling'))
def test_bind_native_rechecks_namespace_and_rolls_back(bindable_native, monkeypatch, name, entry_kind):
    target, c = bindable_native
    original = stage.bind_model_package
    def bind(*a, **kw):
        result = original(*a, **kw)
        path = target/name
        if entry_kind == 'file': path.touch()
        else: path.symlink_to('absent-forbidden-target')
        return result
    monkeypatch.setattr(stage, 'bind_model_package', bind)
    with pytest.raises(MirageError): bind_native(target, c)
    for generated in ('binding.json', 'activation.json', 'memory-budget.json', 'runtime-profile.json',
                      'publication.json', '.publication.json.tmp', '.bind.lock'):
        assert not (target/generated).exists()


def test_bind_native_failure_after_binding_cleans_new_files(bindable_native, monkeypatch):
    target, c = bindable_native
    def fail(*args, **kwargs): raise MirageError('injected after binding')
    monkeypatch.setattr(stage, 'validate_model_binding', fail)
    with pytest.raises(MirageError, match='injected'): bind_native(target, c)
    for generated in ('binding.json', 'activation.json', 'memory-budget.json', 'runtime-profile.json', 'publication.json'):
        assert not (target/generated).exists()


def test_native_derivation_has_no_artifact_io(native_plans, monkeypatch):
    from mirage.adapters import deepseek_v41_native_promotion as promotion
    inputs = facts(native_plans[0], 0)
    def forbidden(*a, **kw): pytest.fail('pure derivation opened an artifact')
    monkeypatch.setattr(Path, 'read_bytes', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    promotion.validate_native_profile_document(promotion.derive_native_profile(**inputs))


@pytest.mark.parametrize('field,value', [('integrity', {'activation': 'verified-model-binding', 'fault': 'none'}),
    ('model_package_dir', '/other/package'), ('binding_receipt', 'other-binding.json')])
def test_native_profile_rejects_resigned_activation_policy(native_plans, field, value):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile, validate_native_profile_document
    profile = derive_native_profile(**facts(native_plans[0], 0))
    profile['activation'][field] = value
    profile['activation_sha256'] = digest(profile['activation'])
    profile.pop('profile_sha256'); profile['profile_sha256'] = digest(profile)
    with pytest.raises(MirageError): validate_native_profile_document(profile)


@pytest.fixture
def native_retained_metadata(native_metadata, native_plans, literal_files, tmp_path, monkeypatch):
    """Full native descriptors and original receipts; no model bytes or capacity claim."""
    from dataclasses import replace
    from types import SimpleNamespace
    from mirage import model_composition as mc
    from mirage.adapters.deepseek_v41_composition_profile import _registered_native_config, NATIVE_1017_PROFILE
    from runtime.experiments.deepseek_v41 import native_package as native
    from test_deepseek_v41_native_stage import MODEL, REVISION, TOKENIZER
    monkeypatch.setattr(mc, 'TOKENIZER_SHA256', TOKENIZER)
    monkeypatch.setattr(stage, 'TOKENIZER_SHA256', TOKENIZER)
    target = tmp_path/'retained'; target.mkdir()
    stage._put(target/'config.json', _registered_native_config())
    stage._put(target/'model.safetensors.index.json', {'metadata': {'total_size': 15}, 'weight_map': {}})
    audit = mc.SourceAudit(MODEL, REVISION, stage._sha(target/'model.safetensors.index.json'),
        '1'*64, native_metadata.inspection.layout_sha256, 15, 15, {'model.safetensors': '2'*64}, '3'*64)
    lock = mc.NativeSourceLock(MODEL, REVISION, audit,
        tuple(sorted(tuple(mc.FileLock(n, (target/n).stat().st_size, stage._sha(target/n))
            for n in ('config.json', 'model.safetensors.index.json')) +
            (mc.FileLock('model.safetensors', 15, '4'*64),), key=lambda f: f.path)),
        native_metadata.contract.config_canonical_sha256, TOKENIZER)
    composition = mc.CompositionLock(mc.CompositionRecipe(NATIVE_1017_PROFILE, 'deepseek-v4.1-flash',
        mc.BaseIdentity(MODEL, REVISION), None), lock, None)
    stage._put(target/'source-lock.json', lock.to_dict())
    layout = load_native_expert_layout(); stage._put(target/'kernel-layout.json', layout.to_dict())
    plan = copy.deepcopy(native_plans[0]); stage._put(target/'model/plan.json', plan)
    literals, literal, receipts = native.verify_native_literal_inputs(literal_files.verified, lock,
        evidence=literal_files.evidence, rope_literal=literal_files.rope,
        receipt_sha256=literal_files.receipt_sha)
    for name, raw in receipts.items():
        (target/name).parent.mkdir(exist_ok=True); (target/name).write_bytes(raw)
    views = [dict(view_id=name, sha256=sha, length=len(literals[name]))
        for name, sha in literal['literal_sha256'].items()]
    views += [dict(view_id=f'private-unused-{n}') for n in range(1219-len(views))]
    resident = dict(compiler_id='mirage.deepseek_v41.rank_resident.v1', views=views, pack_bytes=6473715712)
    source = dict(schema_version=1, kind='deepseek-v41-native-source-verification',
        model_id=MODEL, revision=REVISION, source_lock_sha256=lock.source_sha256,
        source_authority='adopted-local-bytes',
        acquisition_sha256=hashlib.sha256(mc.source_receipt_bytes(lock)).hexdigest(),
        audit=audit.to_dict(), normalized_source_layout_sha256=lock.normalized_layout_sha256,
        files={r['path']: r for r in mc.source_receipt(lock)['files']}, model_executed=False)
    verified = SimpleNamespace(inspection=native_metadata.inspection, contract=native_metadata.contract, source_lock=lock, audit=audit)
    # Construct the producer using its existing authority-independent builder.
    inputs = target/'inputs'; stage._put(inputs/'rank0/plan.json', plan)
    (inputs/'physical-manifest.json').write_bytes(b'private metadata fixture')
    producer = native.native_producer_identity(verified, inputs, 0, SimpleNamespace(experts=()),
        plan, layout, composition=composition)
    expert = dict(target_sm=layout.target_sm, kernel_plugin_abi=1, alignment=layout.alignment,
        pack_gap_bytes=0, pack_bytes=7680*layout.block_bytes, data_bytes=7680*layout.block_bytes,
        padding_bytes=0, compiler_id=native.COMPILER_ID, kernel_id=layout.kernel_id,
        quantization_id=layout.quantization_id, config_sha256=lock.config_sha256,
        model_id=MODEL, revision=REVISION, source_layout_sha256=lock.normalized_layout_sha256,
        arena_slot_bytes=layout.block_bytes, workspace={'bytes_per_token': 52480, 'max_tokens': 1},
        quantization=native.native_execution_contract(verified, layout).quantization, owner='rank0',
        blocks=[dict(layer_id=l, expert_id=e, useful_bytes=layout.block_bytes,
            stored_bytes=layout.block_bytes, padding_bytes=0, tensors=[v.to_dict() for v in layout.views])
            for l in range(40) for e in range(192)])
    transform = dict(literal, plan_sha256=producer['plan_sha256'],
        source_layout_sha256=lock.normalized_layout_sha256, kernel_layout_sha256=layout.layout_sha256,
        source_audit=audit.to_dict(), tokenizer_sha256=TOKENIZER, tp_rank=0)
    documents = {'config.json': _registered_native_config(), 'model/plan.json': plan,
        'model/model.index.json': dict(identity=plan['identity'], compiler_id='mirage.deepseek_v41.rank_local_text.v1',
            experts=[{'relative_path': 'experts/rank0/index.json'}]),
        'model/resident/index.json': resident, 'model/experts/rank0/index.json': expert,
        'package-identity.json': producer, 'source-verification.json': source,
        'literal-provenance.json': literal, 'stage-provenance.json': {'transform_contract': transform},
        **{name: json.loads(raw) for name, raw in receipts.items()}}
    return target, composition, documents


@pytest.mark.parametrize('fault', ('none', 'producer', 'workspace', 'view', 'source', 'literal', 'receipt', 'graph'))
def test_native_retained_metadata_joins(native_retained_metadata, fault):
    target, composition, documents = native_retained_metadata
    if fault == 'producer': documents['package-identity.json']['gate_sha256'] = None
    elif fault == 'workspace': documents['model/experts/rank0/index.json']['workspace']['bytes_per_token'] = 1
    elif fault == 'view': documents['model/experts/rank0/index.json']['blocks'][0]['tensors'][0]['length'] -= 1
    elif fault == 'source': documents['source-verification.json']['source_lock_sha256'] = 'f'*64
    elif fault == 'literal': documents['literal-provenance.json']['source_code_sha256'] = {}
    elif fault == 'receipt': (target/'literal-inputs/rope-generation-receipt.json').write_bytes(b'{}')
    elif fault == 'graph': documents['model/plan.json']['identity']['graph_sha256'] = 'f'*64
    if fault == 'none':
        prepare._native_package_provenance(target, 0, documents, composition=composition)
    else:
        with pytest.raises(MirageError):
            prepare._native_package_provenance(target, 0, documents, composition=composition)


@pytest.mark.parametrize('name', ('hf_quant_config.json', 'headers'))
def test_bind_native_rechecks_retained_raw_source_namespace(bindable_native, monkeypatch, name):
    target, c = bindable_native
    original = stage.bind_model_package
    def bind(*a, **kw):
        result = original(*a, **kw)
        (c.verified.root/name).symlink_to('absent-source-target')
        return result
    monkeypatch.setattr(stage, 'bind_model_package', bind)
    with pytest.raises(MirageError, match='native source must not contain'):
        bind_native(target, c)
    assert not (target/'publication.json').exists()
    assert not (target/'binding.json').exists()


@pytest.mark.parametrize('field', ('plan', 'resident_pack_bytes', 'expert_block_count'))
def test_native_stage_validation_joins_embedded_facts_to_actual_files(bindable_native, field):
    target, c = bindable_native
    bind_native(target, c)
    profile = stage._json(target/'runtime-profile.json', 'profile')
    if field == 'plan': profile['derivation_inputs']['plan']['limits']['max_positions'] = 4096
    else: profile['derivation_inputs'][field] += 1
    profile.pop('profile_sha256'); profile['profile_sha256'] = digest(profile)
    stage._put(target/'runtime-profile.json', profile)
    with pytest.raises(MirageError, match='actual admitted stage facts'):
        prepare.validate_composition_profile(target, profile, composition=c.composition)


def test_bind_native_does_not_overwrite_completion_created_during_bind(bindable_native, monkeypatch):
    target, c = bindable_native
    original = stage.bind_model_package
    def bind(*a, **kw):
        result = original(*a, **kw)
        (target/'publication.json').write_bytes(b'other publisher completion')
        return result
    monkeypatch.setattr(stage, 'bind_model_package', bind)
    with pytest.raises(FileExistsError): bind_native(target, c)
    assert (target/'publication.json').read_bytes() == b'other publisher completion'
    assert not (target/'binding.json').exists()


def test_bind_native_final_boundary_checks_generated_files(bindable_native, monkeypatch):
    target, c = bindable_native
    original = stage._fsync_directory
    def fsync(path):
        original(path)
        if path == target and (target/'runtime-profile.json').exists():
            (target/'runtime-profile.json').write_bytes(b'{}')
    monkeypatch.setattr(stage, '_fsync_directory', fsync)
    with pytest.raises(MirageError, match='changed'):
        bind_native(target, c)
    assert not (target/'publication.json').exists()
    assert not (target/'binding.json').exists()


def test_native_composition_document_closure_is_exact():
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    names = native_composition_files(patched=False)
    assert names == ('activation.json', 'binding.json', 'config.json', 'kernel-layout.json',
        'memory-budget.json', 'model.safetensors.index.json', 'model/model.index.json',
        'mounts.json', 'runtime-profile.json', 'package-identity.json', 'source-lock.json',
        'source-verification.json', 'literal-provenance.json',
        'literal-inputs/rope-generation-receipt.json', 'literal-inputs/engram-hash-receipt.json',
        'byte-audit.json', 'stage-provenance.json')
    assert native_composition_files(patched=True) == names + (
        'overlay-manifest.json', 'overlay-provenance.json', 'overlay-verification.json')
    with pytest.raises(MirageError): native_composition_files(patched=1)


def test_native_profile_cannot_substitute_boolean_schema_without_resigning(native_plans):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile, validate_native_profile_document
    profile = derive_native_profile(**facts(native_plans[0], 0))
    profile['schema_version'] = True
    with pytest.raises(MirageError): validate_native_profile_document(profile)


def test_bind_native_materialized_payloads_do_not_require_original_mount_paths(bindable_native):
    target, c = bindable_native
    mounts = stage._json(target/'mounts.json', 'mounts')
    for row in mounts['mounts']:
        row['source'] = str(target/'absent-external-source'/Path(row['source']).name)
    stage._put(target/'mounts.json', mounts)
    provenance = stage._json(target/'stage-provenance.json', 'provenance')
    provenance['stage_files']['mounts.json'] = stage._sha(target/'mounts.json')
    stage._put(target/'stage-provenance.json', provenance)
    assert bind_native(target, c)['model_executed'] is False


@pytest.mark.parametrize('name', ('resident.rope.compressed', *stage.HASH_LITERALS))
@pytest.mark.parametrize('fault', ('sha256', 'length'))
def test_retained_literals_join_original_receipts_even_if_maps_change(native_retained_metadata, name, fault):
    target, composition, documents = native_retained_metadata
    view = next(v for v in documents['model/resident/index.json']['views'] if v['view_id'] == name)
    if fault == 'sha256':
        view['sha256'] = 'f'*64
        documents['literal-provenance.json']['literal_sha256'][name] = 'f'*64
    else:
        view['length'] += 1
    with pytest.raises(MirageError, match='literal'):
        prepare._native_package_provenance(target, 0, documents, composition=composition)


def test_native_resigned_activation_target_cannot_change_integer_to_bool(native_plans):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile, validate_native_profile_document
    inputs = facts(native_plans[0], 0)
    inputs['activation'] = copy.deepcopy(inputs['activation'])
    assert inputs['activation']['target']['kernel_plugin_abi'] == 1
    inputs['activation']['target']['kernel_plugin_abi'] = True
    with pytest.raises(MirageError, match='target'):
        validate_native_profile_document(derive_native_profile(**inputs))


@pytest.mark.parametrize('name', ('binding.json', 'activation.json', 'memory-budget.json',
    'runtime-profile.json', '.publication.json.tmp'))
@pytest.mark.parametrize('fail_in_callback', (False, True))
def test_bind_preserves_foreign_generated_file_introduced_mid_bind(bindable_native, monkeypatch, name, fail_in_callback):
    target, c = bindable_native
    original = stage.bind_model_package
    observed = {}
    def bind(*args, **kwargs):
        result = original(*args, **kwargs)
        (target/name).write_bytes(b'foreign generated file')
        observed['identity'] = stage._identity(target/name)
        if fail_in_callback: raise MirageError('injected after foreign creation')
        return result
    monkeypatch.setattr(stage, 'bind_model_package', bind)
    with pytest.raises((MirageError, FileExistsError)):
        bind_native(target, c)
    assert (target/name).read_bytes() == b'foreign generated file'
    assert stage._identity(target/name) == observed['identity']
    assert not (target/'publication.json').exists()


@pytest.mark.parametrize('payload', ('resident', 'expert', 'engram'))
def test_bind_rechecks_actual_payloads_after_final_fsync(bindable_native, monkeypatch, payload):
    target, c = bindable_native
    mounts = stage._json(target/'mounts.json', 'mounts')['mounts']
    path = (target/'model/resident/resident.pack' if payload == 'resident' else
        target/mounts[0 if payload == 'expert' else 1]['target'])
    original = stage._fsync_directory
    def fsync(directory):
        original(directory)
        if directory == target and (target/'publication.json').exists():
            data = path.read_bytes(); path.write_bytes(bytes([data[0]^1])+data[1:])
    monkeypatch.setattr(stage, '_fsync_directory', fsync)
    with pytest.raises(MirageError, match='stale local file identity'):
        bind_native(target, c)
    assert not (target/'publication.json').exists()
    assert not (target/'binding.json').exists()


@pytest.mark.parametrize('fault', ('inplace', 'replacement', 'same_bytes_replacement'))
def test_bind_checks_completion_identity_and_preserves_foreign_marker(bindable_native, monkeypatch, fault):
    target, c = bindable_native
    original = stage._fsync_directory
    marker = target/'publication.json'
    foreign = {}
    def fsync(directory):
        original(directory)
        if directory == target and marker.exists():
            raw = marker.read_bytes()
            if fault != 'inplace': marker.unlink()
            marker.write_bytes(raw if fault == 'same_bytes_replacement' else b'foreign completion')
            foreign['identity'] = stage._identity(marker)
            foreign['bytes'] = marker.read_bytes()
    monkeypatch.setattr(stage, '_fsync_directory', fsync)
    with pytest.raises(MirageError, match='changed'):
        bind_native(target, c)
    if fault == 'inplace':
        assert not marker.exists()
    else:
        assert stage._identity(marker) == foreign['identity']
        assert marker.read_bytes() == foreign['bytes']
    assert not (target/'binding.json').exists()


@pytest.mark.parametrize('name', ('binding.json', 'runtime-profile.json'))
def test_bind_rollback_preserves_replaced_generated_inode(bindable_native, monkeypatch, name):
    target, c = bindable_native
    original = stage._fsync_directory
    path = target/name
    foreign = {}
    def fsync(directory):
        original(directory)
        if directory == target and path.exists():
            path.unlink(); path.write_bytes(b'foreign replacement')
            foreign['identity'] = stage._identity(path)
    monkeypatch.setattr(stage, '_fsync_directory', fsync)
    with pytest.raises(MirageError, match='changed'):
        bind_native(target, c)
    assert path.read_bytes() == b'foreign replacement'
    assert stage._identity(path) == foreign['identity']
    assert not (target/'publication.json').exists()


def test_bind_rolls_back_when_completion_descriptor_duplication_fails(bindable_native, monkeypatch):
    import errno
    target, c = bindable_native
    original = stage.os.dup
    injected = []
    def duplicate(descriptor):
        marker = target/'.publication.json.tmp'
        if marker.exists():
            actual, candidate = stage.os.fstat(descriptor), marker.stat()
            if candidate.st_size and (actual.st_dev, actual.st_ino) == (candidate.st_dev, candidate.st_ino):
                injected.append(True)
                raise OSError(errno.EMFILE, 'injected completion descriptor exhaustion')
        return original(descriptor)
    monkeypatch.setattr(stage.os, 'dup', duplicate)
    with pytest.raises(OSError, match='completion descriptor exhaustion') as exc:
        bind_native(target, c)
    assert exc.value.errno == errno.EMFILE
    assert injected == [True]
    for name in ('binding.json', 'activation.json', 'memory-budget.json', 'runtime-profile.json',
                 '.publication.json.tmp', 'publication.json', '.bind.lock'):
        assert not (target/name).exists()


def test_completion_link_collision_preserves_foreign_link_to_temporary_inode(bindable_native, monkeypatch):
    target, c = bindable_native
    original = stage.os.link
    foreign = {}
    def link(source, destination):
        original(source, destination)  # Another writer wins the same final name.
        foreign['bytes'] = Path(destination).read_bytes()
        foreign['inode'] = stage._identity(Path(destination)).inode
        return original(source, destination)  # The transaction gets real EEXIST.
    monkeypatch.setattr(stage.os, 'link', link)
    with pytest.raises(FileExistsError):
        bind_native(target, c)
    assert (target/'publication.json').read_bytes() == foreign['bytes']
    assert stage._identity(target/'publication.json').inode == foreign['inode']
    for name in ('binding.json', 'activation.json', 'memory-budget.json', 'runtime-profile.json',
                 '.publication.json.tmp', '.bind.lock'):
        assert not (target/name).exists()


@pytest.mark.parametrize('patched', (False, True))
def test_native_composition_file_closure_is_exact(patched):
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    files = set(native_composition_files(patched=patched))
    assert files == {'activation.json', 'binding.json', 'config.json', 'kernel-layout.json',
        'memory-budget.json', 'model.safetensors.index.json', 'model/model.index.json',
        'mounts.json', 'runtime-profile.json', 'package-identity.json', 'source-lock.json',
        'source-verification.json', 'literal-provenance.json', 'byte-audit.json', 'stage-provenance.json',
        'literal-inputs/rope-generation-receipt.json', 'literal-inputs/engram-hash-receipt.json'} | (
        {'overlay-manifest.json', 'overlay-provenance.json', 'overlay-verification.json'} if patched else set())


def test_native_composition_interfaces_exist():
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    for name in ('make_composition_overlay_manifest', 'inspect_composition_overlay',
                 'write_composition_receipt', 'verify_composition_receipt'):
        assert callable(getattr(overlay, name))
    for name in ('publish_composition_profiles', 'verify_composition_publication'):
        assert callable(getattr(prepare, name))


@pytest.fixture
def native_overlay_context(native_retained_metadata):
    from dataclasses import replace
    from mirage.model_composition import FileLock, OverlayRecipe, ReplacementLock, ReplacementTensor
    target, composition, documents = native_retained_metadata
    tensors = (ReplacementTensor('layers.10.attn.wo_b.scale', 'F8_E8M0', (160,256), 1024, 40960),
        ReplacementTensor('layers.10.attn.wo_b.weight', 'F8_E4M3', (5120,8192), 41984, 41943040))
    patch = FileLock('selected.safetensors', 41985024, '5'*64)
    selected = OverlayRecipe('tensor-replace', 'custom/native-patch', '6'*40, patch.path, patch.sha256)
    composition = replace(composition, recipe=replace(composition.recipe, overlay=selected),
        replacement=ReplacementLock(patch, '7'*64, tensors))
    base = {k:v for k,v in documents['model/plan.json']['identity'].items()
        if k not in ('graph_sha256', 'graph_variant')}
    manifest = {'schema_version':1, 'kind':'deepseek-v41-native-overlay-content', 'base_identity':base,
        'ranks':[{'tp_rank':rank, 'content':{'model/plan.json':{'bytes':1,'sha256':'8'*64}},
            'resident_pack_sha256':'9'*64} for rank in (0,1)],
        'patch':dict(repository=selected.model_id, revision=selected.revision, filename=patch.path,
            bytes=patch.bytes, sha256=patch.sha256, prefix_bytes=1024, header_sha256='7'*64,
            tensors=[dict(t.to_dict(), sha256='a'*64, rank_sha256=['b'*64,'c'*64]) for t in tensors]),
        'transform':{'id':'tp2-rowwise-column-halves-v1', 'world_size':2,
            'affected_tensors':[t.name for t in tensors]}}
    return {'composition_lock':composition.to_dict(), 'overlay_manifest':manifest}


def test_native_overlay_profile_requires_authenticated_context(native_plans, native_overlay_context):
    from mirage.adapters.deepseek_v41_native_promotion import derive_native_profile, validate_native_profile_document
    context = native_overlay_context
    manifest = context['overlay_manifest']
    inputs = facts(copy.deepcopy(native_plans[0]), 0)
    from mirage.model_composition import parse_composition_lock
    inputs['source_lock_sha256'] = parse_composition_lock(context['composition_lock']).source.source_sha256
    inputs['plan']['identity'].update(model_id=manifest['patch']['repository'],
        revision=manifest['patch']['revision']+'+native.'+digest(manifest),
        source_layout_sha256=digest({'base_layout':manifest['base_identity']['source_layout_sha256'],
            'patch':manifest['patch'], 'transform':manifest['transform']}))
    inputs['activation']['target'] = inputs['plan']['identity']
    with pytest.raises(MirageError): derive_native_profile(**inputs)
    profile = derive_native_profile(**inputs, composition_context=context)
    assert profile['composition_context'] == context
    assert validate_native_profile_document(profile) == profile
    for mutation in ('identity', 'inventory', 'extra', 'source'):
        bad = copy.deepcopy(inputs); changed = copy.deepcopy(context)
        if mutation == 'identity': bad['plan']['identity']['revision'] = 'f'*40
        elif mutation == 'inventory': changed['overlay_manifest']['patch']['tensors'][0]['length'] -= 1
        elif mutation == 'extra': changed['unexpected'] = True
        else: bad['source_lock_sha256'] = 'f'*64
        with pytest.raises(MirageError): derive_native_profile(**bad, composition_context=changed)


@pytest.fixture
def native_composition_pair(native_retained_metadata, tmp_path, monkeypatch):
    """Real tiny package/copy/receipt paths; synthetic geometry is never public admission."""
    from dataclasses import replace
    from types import SimpleNamespace
    from test_deepseek_v41_native_overlay import stage_fixture, synthetic_patch, sha
    from test_model_package import _write_json
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    from mirage.adapters import deepseek_v41_native_promotion as promotion
    from mirage.model_composition import OverlayRecipe, ReplacementLock, ReplacementTensor, FileLock
    from mirage.model_binding import bind_model_package
    import struct
    _, base_composition, _ = native_retained_metadata
    pair = tmp_path/'native-pair'; pair.mkdir()
    lock = base_composition.source
    originals = {}
    for rank in (0,1):
        root = pair/f'rank{rank}'
        stage_fixture(root, rank)
        index = overlay._json(root/'model/model.index.json')
        identity = dict(index['identity'], model_id=lock.model_id, revision=lock.revision,
            source_layout_sha256=lock.normalized_layout_sha256, tokenizer_sha256=lock.tokenizer_sha256)
        index['identity'] = identity
        for name in ('plan.json','resident/index.json'):
            doc = overlay._json(root/'model'/name); doc['identity'] = identity
            if name == 'resident/index.json': doc['plan_sha256'] = index['plan']['index_sha256']
            digest_ = _write_json(root/'model'/name, doc)
            index['plan' if name == 'plan.json' else 'resident']['index_sha256'] = digest_
        expert_path = root/'model'/index['experts'][0]['relative_path']
        expert = overlay._json(expert_path)
        expert.update({k:identity[k] for k in ('model_id','revision','source_layout_sha256')})
        index['experts'][0]['index_sha256'] = _write_json(expert_path, expert)
        root_sha = _write_json(root/'model/model.index.json', index)
        for name in ('activation.json','memory-budget.json','mounts.json'):
            doc = overlay._json(root/name); doc['model_index_sha256'] = root_sha
            if name == 'activation.json': doc['target'] = identity
            if name == 'memory-budget.json': doc['plan_sha256'] = index['plan']['index_sha256']
            _write_json(root/name, doc)
        profile = overlay._json(root/'profile.json'); profile.update(model_id=lock.model_id, revision=lock.revision)
        _write_json(root/'profile.json', profile)
        (root/'binding.json').unlink()
        bind_model_package(root/'model', root/'binding.json', expected_model_index_sha256=root_sha)
        _write_json(root/'source-lock.json', lock.to_dict())
        for name in ('config.json','kernel-layout.json','model.safetensors.index.json','package-identity.json',
                     'source-verification.json','literal-provenance.json','byte-audit.json'):
            _write_json(root/name, {'private_native_metadata_fixture':name})
        # Deliberate whitespace and key order pin ORIGINAL receipt bytes.
        for name, raw in (('rope-generation-receipt.json', b'{ "rope" : 1 }\n'),
                          ('engram-hash-receipt.json', b'{"hash":2}\n\n')):
            path = root/'literal-inputs'/name; path.parent.mkdir(exist_ok=True); path.write_bytes(raw)
        _write_json(root/'literal-provenance.json', {'original_receipt_sha256': {
            name:overlay._pin(root/'literal-inputs'/name).sha256 for name in
            ('rope-generation-receipt.json','engram-hash-receipt.json')}})
        provenance = dict(schema_version=1, kind='deepseek-v41-native-stage', tp_rank=rank,
            state='incomplete-unbound', model_executed=False, architecture_profile=base_composition.recipe.architecture_profile,
            attention_profile='flash_1017_v1', source_lock_sha256=lock.source_sha256,
            model_index_sha256=root_sha, resident_pack_sha256=overlay._json(root/'model/resident/index.json')['pack_sha256'],
            expert_pack_sha256=expert['pack_sha256'], transform_contract={'source_lock_sha256':lock.source_sha256},
            expert_producer_identity_sha256=overlay._pin(root/'package-identity.json').sha256,
            source_verification_sha256=overlay._pin(root/'source-verification.json').sha256,
            literal_provenance_sha256=overlay._pin(root/'literal-provenance.json').sha256)
        evidence_names = ('source-lock.json','config.json','kernel-layout.json','model.safetensors.index.json',
            'package-identity.json','source-verification.json','literal-provenance.json','byte-audit.json','mounts.json',
            'literal-inputs/rope-generation-receipt.json','literal-inputs/engram-hash-receipt.json',
            'model/model.index.json','model/plan.json','model/resident/index.json',
            'model/'+index['experts'][0]['relative_path'])
        provenance['stage_files'] = {name:overlay._pin(root/name).sha256 for name in evidence_names}
        _write_json(root/'stage-provenance.json', provenance)
        originals[rank] = {name:(root/name).read_bytes() for name in (*evidence_names,'stage-provenance.json') if not name.startswith('model/')}
    monkeypatch.setattr(prepare, '_native_package_provenance', lambda *a, **kw: None)
    monkeypatch.setattr(prepare, 'derive_native_profile', _derive_private_native_profile)
    monkeypatch.setattr(prepare, 'validate_native_profile_document', lambda p:p)
    monkeypatch.setattr(promotion, 'validate_native_profile_document', lambda p:p)
    # Only tiny lock geometry substitutes; public pure-context tests above use the real native lock parser.
    monkeypatch.setattr(prepare, 'native_composition_context_identity', lambda context:(None,None))
    closure = overlay._Closure(layers=(10,), weight_shape=(2,6), scale_shape=(1,4),
        prefix_bytes=None, patch_bytes=None, patch_sha256=None, views=4, pack_bytes=4*4096, changed_bytes=8)
    monkeypatch.setattr(overlay, '_PRODUCTION', closure)
    for rank in (0,1):
        root = pair/f'rank{rank}'
        profile = prepare.prepare_composition_profile(root, composition=base_composition, rank=rank,
            resident_states=4, mem_total_bytes=MEMORY[rank], additional_host_reserve_bytes=RESERVE,
            scheduling=promotion.native_scheduling(prefill_overlap=True))
        _write_json(root/'activation.json',profile['activation']); _write_json(root/'memory-budget.json',profile['memory_budget'])
        _write_json(root/'runtime-profile.json',profile)
        completion = dict(schema_version=1, kind='deepseek-v41-native-stage-completion', tp_rank=rank,
            architecture_profile=base_composition.recipe.architecture_profile, attention_profile='flash_1017_v1',
            source_lock_sha256=lock.source_sha256, model_index_sha256=overlay._pin(root/'model/model.index.json').sha256,
            stage_provenance_sha256=overlay._pin(root/'stage-provenance.json').sha256,
            binding_sha256=overlay._pin(root/'binding.json').sha256, model_executed=False,
            **{k:profile[k] for k in ('profile_sha256','activation_sha256','memory_budget_sha256',
                'resident_states','positions','mem_total_bytes','slot_count','stream_slots','slot_bytes')})
        _write_json(root/'publication.json',completion)
    patch = tmp_path/'tiny-native.safetensors'; header,values = synthetic_patch(patch)
    raw = patch.read_bytes(); size = struct.unpack('<Q',raw[:8])[0]
    replacement = ReplacementLock(FileLock(patch.name,len(raw),sha(raw)),sha(raw[8:8+size]),
        tuple(ReplacementTensor(name,v['dtype'],tuple(v['shape']),8+size+v['data_offsets'][0],
            v['data_offsets'][1]-v['data_offsets'][0]) for name,v in sorted(header.items())))
    patched = replace(base_composition, recipe=replace(base_composition.recipe,
        overlay=OverlayRecipe('tensor-replace','private/native-patch','c'*40,patch.name,sha(raw))), replacement=replacement)
    # Test only the candidate builder on macOS; Linux no-replace publication remains unmodified.
    def private_publish(output, build, *, final_check=None):
        output.mkdir()
        try:
            result = build(output)
            if final_check is not None: final_check(output)
            return result
        except BaseException:
            shutil.rmtree(output); raise
    monkeypatch.setattr(prepare, '_publish_immutable', private_publish)
    return SimpleNamespace(pair=pair, base=base_composition, patched=patched, patch=patch,
        originals=originals, values=values, closure=closure)


@pytest.mark.parametrize('patched',(False,True))
def test_native_composition_publication_preserves_original_receipts_and_payloads(native_composition_pair,tmp_path,patched):
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files, native_scheduling
    c = native_composition_pair
    composition = c.patched if patched else c.base
    output = tmp_path/'published-native'
    original_payloads = {p: (p.stat().st_ino,p.read_bytes()) for p in c.pair.rglob('*.pack')}
    receipt = prepare.publish_composition_profiles(c.pair,c.patch if patched else None,composition=composition,
        output=output,resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),
        additional_host_reserve_bytes=RESERVE,scheduling=native_scheduling(prefill_overlap=True))
    assert receipt['kind']=='deepseek-v41-native-paired-publication'
    assert prepare.verify_composition_publication(output,composition=composition)==receipt
    assert {p:(p.stat().st_ino,p.read_bytes()) for p in original_payloads} == original_payloads
    halves = {}
    for rank in (0,1):
        root = output/f'rank{rank}'
        assert not (root/'publication.json').exists()
        rank_receipt = overlay.verify_composition_receipt(root,rank=rank,composition=composition)
        assert rank_receipt['kind']=='mirage.v41-composition-receipt'
        assert set(rank_receipt['files'])==set(native_composition_files(patched=patched))
        for name, raw in c.originals[rank].items():
            if name != 'mounts.json': assert (root/name).read_bytes()==raw
        for path in root.rglob('*.pack'):
            assert path.stat().st_ino != (c.pair/f'rank{rank}'/path.relative_to(root)).stat().st_ino
        if patched:
            pack = (root/'model/resident/resident.pack').read_bytes()
            views = overlay._json(root/'model/resident/index.json')['views']
            old_pack = (c.pair/f'rank{rank}/model/resident/resident.pack').read_bytes()
            for view in views:
                name=view['view_id'].removeprefix('resident.').removesuffix(f'.rank{rank}')
                payload=pack[view['offset']:view['offset']+view['length']]
                if name in c.values: halves[rank,name]=payload
                else: assert payload==old_pack[view['offset']:view['offset']+view['length']]
            assert overlay._json(root/'overlay-verification.json')['changed_views']==2
    if patched:
        for name, value in c.values.items():
            columns=6 if name.endswith('weight') else 4; width=columns//2
            assert b''.join(halves[0,name][start:start+width]+halves[1,name][start:start+width]
                for start in range(0,len(halves[0,name]),width))==value


@pytest.mark.parametrize('patched,provided', ((False,True),(True,False)))
def test_native_publication_requires_exact_optional_patch(native_composition_pair,tmp_path,patched,provided):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair
    with pytest.raises(MirageError, match='patch'):
        prepare.publish_composition_profiles(c.pair,c.patch if provided else None,
            composition=c.patched if patched else c.base,output=tmp_path/'bad-native',
            resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),
            additional_host_reserve_bytes=RESERVE,scheduling=native_scheduling(prefill_overlap=True))
    assert not (tmp_path/'bad-native').exists()


@pytest.mark.parametrize('totals', (None,{}, {0:MEMORY[0]}, {0:MEMORY[0],1:True}))
def test_native_publication_requires_two_explicit_memory_observations(native_composition_pair,tmp_path,totals):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair
    with pytest.raises(MirageError, match='MemTotal'):
        prepare.publish_composition_profiles(c.pair,None,composition=c.base,output=tmp_path/'bad-native',
            resident_states=4,rank_mem_total_bytes=totals,additional_host_reserve_bytes=RESERVE,
            scheduling=native_scheduling(prefill_overlap=True))


@pytest.mark.parametrize('name', ('hf_quant_config.json','headers','nvfp4-profile.json','colsplit-provenance.json'))
@pytest.mark.parametrize('entry',('ordinary','dangling'))
def test_native_publication_rechecks_namespace_after_pair_verification(native_composition_pair,tmp_path,monkeypatch,name,entry):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair
    original=prepare.verify_composition_publication
    def insert(stage,**kwargs):
        result=original(stage,**kwargs)
        path=stage/'rank0'/name
        if entry=='ordinary': path.touch()
        else: path.symlink_to('absent-forbidden')
        return result
    monkeypatch.setattr(prepare,'verify_composition_publication',insert)
    with pytest.raises(MirageError,match='must not contain'):
        prepare.publish_composition_profiles(c.pair,c.patch,composition=c.patched,output=tmp_path/'bad-native',
            resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
            scheduling=native_scheduling(prefill_overlap=True))
    assert not (tmp_path/'bad-native').exists()


@pytest.mark.parametrize('fault',('none','producer','literal','context','plan'))
def test_native_transformed_retained_metadata_keeps_original_base_joins(native_retained_metadata,native_overlay_context,fault):
    from mirage.model_composition import parse_composition_lock
    target,_,documents=native_retained_metadata
    context=copy.deepcopy(native_overlay_context)
    composition=parse_composition_lock(context['composition_lock'])
    manifest=context['overlay_manifest']
    manifest['ranks'][0]['content']['model/plan.json']['sha256']=prepare._pin(target/'model/plan.json').sha256
    plan=documents['model/plan.json']
    identity=dict(plan['identity'],model_id=manifest['patch']['repository'],
        revision=manifest['patch']['revision']+'+native.'+digest(manifest),
        source_layout_sha256=digest(dict(base_layout=manifest['base_identity']['source_layout_sha256'],
            patch=manifest['patch'],transform=manifest['transform'])))
    for name in ('model/plan.json','model/model.index.json'):
        documents[name]['identity']=identity
    documents['model/model.index.json']['compiler_id']='mirage.deepseek_v41.native_overlay.v1'
    documents['model/resident/index.json']['compiler_id']='mirage.deepseek_v41.native_overlay.v1'
    expert=documents['model/experts/rank0/index.json']
    expert.update({k:identity[k] for k in ('model_id','revision','source_layout_sha256')})
    stage._put(target/'model/plan.json',plan); stage._put(target/'overlay-manifest.json',manifest)
    if fault=='producer': documents['package-identity.json']['plan_sha256']='f'*64
    elif fault=='literal': documents['literal-provenance.json']['original_receipt_sha256']['rope-generation-receipt.json']='f'*64
    elif fault=='context': context['composition_lock']['composition_sha256']='f'*64
    elif fault=='plan': documents['model/plan.json']['identity']['revision']='f'*40
    if fault=='none': prepare._native_package_provenance(target,0,documents,composition=composition,composition_context=context)
    else:
        with pytest.raises(MirageError):
            prepare._native_package_provenance(target,0,documents,composition=composition,composition_context=context)


@pytest.mark.parametrize('mutation',('base_extra','base_type','rank_boolean','transform_boolean','tensor_boolean'))
def test_native_overlay_context_schema_is_closed(native_overlay_context,mutation):
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_context_identity
    context=copy.deepcopy(native_overlay_context); manifest=context['overlay_manifest']
    if mutation=='base_extra': manifest['base_identity']['unrecognized']=1
    elif mutation=='base_type': manifest['base_identity']['compute_dtype']=False
    elif mutation=='rank_boolean': manifest['ranks'][0]['tp_rank']=False
    elif mutation=='transform_boolean': manifest['transform']['world_size']=True
    else: manifest['patch']['tensors'][0]['offset']=True
    with pytest.raises(MirageError): native_composition_context_identity(context)


@pytest.mark.parametrize('fault',('namespace','receipt'))
def test_native_publication_checks_final_pre_rename_boundary(native_composition_pair,tmp_path,monkeypatch,fault):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair
    def publish(path,build,**kwargs):
        path.mkdir()
        result=build(path)
        if fault=='namespace': (path/'rank0/headers').symlink_to('missing-forbidden')
        else: (path/'rank0/composition-receipt.json').write_bytes(b'{}')
        kwargs['final_check'](path)
        return result
    monkeypatch.setattr(prepare,'_publish_immutable',publish)
    with pytest.raises(MirageError):
        prepare.publish_composition_profiles(c.pair,None,composition=c.base,output=tmp_path/'bad-final',
            resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
            scheduling=native_scheduling(prefill_overlap=True))


def test_native_rank_receipt_rederives_profile_from_actual_stage(native_composition_pair,tmp_path):
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    from test_model_package import _write_json
    c=native_composition_pair; output=tmp_path/'profile-receipt'
    prepare.publish_composition_profiles(c.pair,None,composition=c.base,output=output,
        resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
        scheduling=native_scheduling(prefill_overlap=True))
    root=output/'rank0'; profile=overlay._json(root/'runtime-profile.json')
    profile['derivation_inputs']['plan']['limits']['max_positions']=42
    profile.pop('profile_sha256'); profile['profile_sha256']=digest(profile)
    _write_json(root/'runtime-profile.json',profile)
    receipt=overlay._json(root/'composition-receipt.json')
    receipt['files']['runtime-profile.json']=overlay._pin(root/'runtime-profile.json').sha256
    _write_json(root/'composition-receipt.json',receipt)
    with pytest.raises(MirageError): overlay.verify_composition_receipt(root,rank=0,composition=c.base)


def test_native_publication_checks_namespace_after_each_mount_copy(native_composition_pair,tmp_path,monkeypatch):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair; output=tmp_path/'between-copies'; original=shutil.copyfile
    def copy(source,destination,*args,**kwargs):
        result=original(source,destination,*args,**kwargs)
        destination=Path(destination)
        if destination.is_relative_to(output/'rank0'):
            forbidden=output/'rank0/hf_quant_config.json'
            if destination.name=='experts.pack': forbidden.touch()
            elif destination.suffix=='.bin': forbidden.unlink(missing_ok=True)
        return result
    monkeypatch.setattr(shutil,'copyfile',copy)
    with pytest.raises(MirageError,match='must not contain'):
        prepare.publish_composition_profiles(c.pair,c.patch,composition=c.patched,output=output,
            resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
            scheduling=native_scheduling(prefill_overlap=True))


def test_native_pair_verification_retains_first_rank_identities(native_composition_pair,tmp_path,monkeypatch):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair; output=tmp_path/'cross-rank-mutation'
    prepare.publish_composition_profiles(c.pair,None,composition=c.base,output=output,
        resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
        scheduling=native_scheduling(prefill_overlap=True))
    original=prepare.validate_composition_profile
    def mutate(root,profile,**kwargs):
        result=original(root,profile,**kwargs)
        if root.name=='rank1': (output/'rank0/composition-receipt.json').write_bytes(b'{}')
        return result
    monkeypatch.setattr(prepare,'validate_composition_profile',mutate)
    with pytest.raises(MirageError): prepare.verify_composition_publication(output,composition=c.base)


@pytest.mark.parametrize('operation',('write','verify'))
@pytest.mark.parametrize('relative_path',('model/plan.json','model/resident/index.json','model/resident/resident.pack'))
def test_native_rank_receipt_retains_consumed_package_inputs(native_composition_pair,tmp_path,monkeypatch,operation,relative_path):
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair; output=tmp_path/'rank-receipt-mutation'
    prepare.publish_composition_profiles(c.pair,None,composition=c.base,output=output,
        resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
        scheduling=native_scheduling(prefill_overlap=True))
    root=output/'rank0'
    if operation=='write': (root/'composition-receipt.json').unlink()
    original=prepare.validate_composition_profile
    def mutate(stage,profile,**kwargs):
        result=original(stage,profile,**kwargs)
        (root/relative_path).write_bytes(b'{}\n')
        return result
    monkeypatch.setattr(prepare,'validate_composition_profile',mutate)
    action=overlay.write_composition_receipt if operation=='write' else overlay.verify_composition_receipt
    with pytest.raises(MirageError,match='input identity changed'):
        action(root,rank=0,composition=c.base)


@pytest.mark.parametrize('operation',('write','verify'))
def test_native_rank_receipt_retains_inputs_through_public_final_boundary(native_composition_pair,tmp_path,monkeypatch,operation):
    from mirage.adapters import deepseek_v41_native_overlay as overlay
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    c=native_composition_pair; output=tmp_path/'rank-receipt-final-mutation'
    prepare.publish_composition_profiles(c.pair,None,composition=c.base,output=output,
        resident_states=4,rank_mem_total_bytes=dict(enumerate(MEMORY)),additional_host_reserve_bytes=RESERVE,
        scheduling=native_scheduling(prefill_overlap=True))
    root=output/'rank0'; receipt=root/'composition-receipt.json'
    if operation=='write':
        receipt.unlink()
        original=overlay._put
        def mutate(path,value):
            result=original(path,value)
            if path==receipt: (root/'model/plan.json').write_bytes(b'{}\n')
            return result
        monkeypatch.setattr(overlay,'_put',mutate)
    else:
        original=overlay._json
        def mutate(path):
            result=original(path)
            if path==receipt: (root/'model/plan.json').write_bytes(b'{}\n')
            return result
        monkeypatch.setattr(overlay,'_json',mutate)
    action=overlay.write_composition_receipt if operation=='write' else overlay.verify_composition_receipt
    with pytest.raises(MirageError,match='input identity changed'):
        action(root,rank=0,composition=c.base)
