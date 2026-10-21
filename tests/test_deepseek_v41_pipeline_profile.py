"""Pure metadata arithmetic: these fixtures confer no payload acceptance."""
import copy
from dataclasses import asdict
import hashlib
import json

import pytest

from test_deepseek_v41_native_promotion import native_plans, native_metadata, september_metadata, facts
from mirage.adapters.deepseek_v41_pipeline import derive_stage_plan, stage_spec
from mirage.errors import MirageError


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def inputs(parent, stage, rank):
    spec = stage_spec(stage, rank)
    plan = derive_stage_plan(parent, spec=spec)
    extents, cursor = [], 0
    for view in plan['resident_operands']:
        extents.append(dict(kind='resident', view_id=view['view_id'], parent_path='model/resident/resident.pack',
            parent_offset=cursor, destination_path='model/resident/resident.pack', destination_offset=cursor,
            length=view['bytes'], sha256='a'*64))
        cursor = (cursor + view['bytes'] + 4095) // 4096 * 4096
    for i in range(3840):
        extents.append(dict(kind='expert', layer_id=stage*20+i//192, expert_id=rank*192+i%192,
            parent_path=f'model/experts/rank{rank}/experts.pack', parent_offset=i*18800640,
            destination_path=f'model/experts/rank{rank}/experts.pack', destination_offset=i*18800640,
            length=18800640, sha256='b'*64))
    receipt = dict(schema_version=1, kind='mirage.v41.pipeline-subset-receipt',
        execution_profile='deepseek-v41-flash-1017-tp2pp2-v1', stage_spec=asdict(spec),
        kernel_layout_sha256='adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad',
        historical_parent=dict(acceptance=dict(bytes=1, sha256='c'*64), documents={}, historical_document_pins={},
            composition_sha256='d'*64, source_lock_sha256='e'*64, overlay_manifest_sha256='f'*64,
            runtime_binding='historical-only-not-admitted'), extents=extents,
        destination=dict(documents={'model/model.index.json': dict(bytes=1, sha256='1'*64),
            'model/plan.json': dict(bytes=1, sha256='2'*64)}, payloads={
                'model/resident/resident.pack': dict(bytes=cursor, sha256='3'*64),
                f'model/experts/rank{rank}/experts.pack': dict(bytes=72194457600, sha256='4'*64)}),
        payload_validation='inherited-hash-copy-and-new-destination-pass')
    base = facts(parent, rank)
    act = copy.deepcopy(base['activation'])
    act.update(target=plan['identity'], model_index_sha256='1'*64)
    return dict(plan=plan, spec=spec, subset_receipt=receipt, resident_pack_bytes=cursor,
        activation=act, deployment={'transport_links': {
            name: dict(local_address='127.0.0.1', peer_address='127.0.0.2', port=1234,
                transport='tcp') for name in ('tp', 'pipeline')},
            'transport_allocations': dict(boundary_staging_bytes=10490368, registered_bytes=0)},
        mem_total_bytes=130661142528-rank*4096, transport_bytes=10490368,
        scheduling=base['scheduling'])


@pytest.mark.parametrize('stage,rank', [(0,0),(0,1),(1,0),(1,1)])
def test_stage_ledger_keeps_context_reserves_and_selected_extents(native_plans, stage, rank):
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile, validate_pipeline_stage_profile
    args = inputs(native_plans[rank], stage, rank)
    profile = derive_pipeline_stage_profile(**args)
    assert validate_pipeline_stage_profile(profile) == profile
    assert profile['positions'] == [1048576]*4
    assert profile['active_compute_lanes'] == 1
    assert profile['memory_budget']['os_floor_bytes'] == 8589934592
    assert profile['additional_host_reserve_bytes'] == 8589934592
    assert profile['expert_block_count'] == 3840
    assert profile['stream_slots'] == 192
    assert profile['memory_budget']['maximum_slots'] == 4032
    terms = {t['name']: t['bytes'] for t in profile['memory_budget']['terms']}
    assert terms['resident_mapped_source'] == args['resident_pack_bytes']
    assert terms['engram_row_cache'] == (1071378432 if stage == rank == 0 else 0)
    assert terms['pipeline_boundary_staging'] == 10490368
    assert terms['pipeline_registered_transport'] == 0
    assert terms['prefill_workspace'] == 3970306048
    assert profile['slot_count'] <= 3840
    assert profile['full_expert_residency'] == (profile['slot_count'] == 3840)


def test_stage_memory_boundary_and_full_residency_include_stream_ring(native_plans):
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile
    args = inputs(native_plans[0], 1, 0)
    original = copy.deepcopy(args)
    p = derive_pipeline_stage_profile(**args)
    b = p['memory_budget']
    fixed = sum(t['bytes'] for t in b['terms'] if t['steady_state'])
    minimum = 8589934592+b['external_baseline_bytes']+fixed+384*18800640
    args['mem_total_bytes'] = minimum
    assert derive_pipeline_stage_profile(**args)['slot_count'] == 192
    args['mem_total_bytes'] -= 1
    with pytest.raises(MirageError, match='declared floor'):
        derive_pipeline_stage_profile(**args)
    args['mem_total_bytes'] = minimum+(3840-192)*18800640
    assert derive_pipeline_stage_profile(**args)['full_expert_residency'] is True
    args['mem_total_bytes'] -= 1
    assert derive_pipeline_stage_profile(**args)['full_expert_residency'] is False
    assert args['plan'] == original['plan']


def test_adaptive_prewarm_preloads_only_full_residency(native_plans):
    from mirage.adapters.deepseek_v41_pipeline_profile import (
        EXPERT_PREWARM_ADAPTIVE_FULL, derive_pipeline_stage_profile, validate_pipeline_stage_profile)
    args = inputs(native_plans[1], 1, 1)
    legacy = derive_pipeline_stage_profile(**args)
    assert 'expert_prewarm' not in legacy and legacy['activation']['expert_pools'][0]['prewarm_blocks'] == 0
    b = legacy['memory_budget']
    full = (8589934592+b['external_baseline_bytes']+sum(t['bytes'] for t in b['terms'] if t['steady_state'])+
            (3840+192)*18800640)
    for mem, blocks in ((full, 3840), (full-1, 0)):
        args['mem_total_bytes'] = mem
        p = derive_pipeline_stage_profile(**args, expert_prewarm=EXPERT_PREWARM_ADAPTIVE_FULL)
        assert p['expert_prewarm'] == EXPERT_PREWARM_ADAPTIVE_FULL
        assert p['full_expert_residency'] is (blocks == 3840)
        assert p['activation']['expert_pools'][0]['prewarm_blocks'] == blocks
        assert validate_pipeline_stage_profile(p) == p
        same_memory = derive_pipeline_stage_profile(**args)
        assert p['rule_h'] == same_memory['rule_h'] and p['slot_count'] == same_memory['slot_count']
    with pytest.raises(MirageError, match='prewarm policy'):
        derive_pipeline_stage_profile(**args, expert_prewarm='always')
    forged = copy.deepcopy(p); forged.pop('expert_prewarm')
    with pytest.raises(MirageError):
        validate_pipeline_stage_profile(forged)
    args['mem_total_bytes'] = full
    forged = derive_pipeline_stage_profile(**args)
    forged['activation']['expert_pools'][0]['prewarm_blocks'] = 3840
    with pytest.raises(MirageError):
        validate_pipeline_stage_profile(forged)


@pytest.mark.parametrize('fault', ['stage','rank','resident','bank','transport','expert','composition','patch'])
def test_resigned_inconsistent_metadata_rejected(native_plans, fault):
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile, validate_pipeline_stage_profile
    profile = derive_pipeline_stage_profile(**inputs(native_plans[0], 0, 0))
    if fault == 'stage': profile['stage_spec']['stage'] = 1
    elif fault == 'rank': profile['stage_spec']['tp_rank'] = 1
    elif fault == 'resident': profile['derivation_inputs']['resident_pack_bytes'] += 4096
    elif fault == 'bank': profile['positions'][0] -= 1
    elif fault == 'transport': profile['derivation_inputs']['transport_bytes'] += 1
    elif fault == 'expert': profile['derivation_inputs']['subset_receipt']['extents'][-1]['expert_id'] -= 1
    elif fault == 'composition': profile['composition_sha256'] = '0'*64
    else:
        extents = profile['derivation_inputs']['subset_receipt']['extents']
        extents.remove(next(e for e in extents if e.get('view_id') == 'resident.layers.10.attn.wo_b.weight.rank0'))
    profile.pop('profile_sha256')
    profile['profile_sha256'] = digest(profile)
    with pytest.raises(MirageError): validate_pipeline_stage_profile(profile)


if __name__ == '__main__':
    # Metadata arithmetic fixtures only. No payload or acceptance is written.
    import sys
    from pathlib import Path
    from test_deepseek_v41_native_stage import _plan_kwargs
    from mirage.adapters.deepseek_v41_plan import compile_deepseek_v41_rank_plan
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile
    assert sys.argv[1] == '--write-cpp-profiles'
    directory = Path(sys.argv[2])
    metadata = native_metadata.__wrapped__(september_metadata.__wrapped__())
    for stage in (0, 1):
        for rank in (0, 1):
            parent = compile_deepseek_v41_rank_plan(metadata.contract, attention_profile='flash_1017_v1', **_plan_kwargs(rank))
            args = inputs(parent, stage, rank)
            p = derive_pipeline_stage_profile(**args)
            (directory / f'profile-{2*stage+rank}.json').write_text(json.dumps(p))
            if stage == 1 and rank == 0:
                b = p['memory_budget']
                args['mem_total_bytes'] = 8589934592+b['external_baseline_bytes']+sum(
                    t['bytes'] for t in b['terms'] if t['steady_state'])+384*18800640
                (directory / 'minimum.json').write_text(json.dumps(derive_pipeline_stage_profile(**args)))
                args['mem_total_bytes'] += (3840-192)*18800640
                (directory / 'full.json').write_text(json.dumps(derive_pipeline_stage_profile(**args)))
                adaptive = 'adaptive-full-v1'
                (directory / 'adaptive-full.json').write_text(json.dumps(
                    derive_pipeline_stage_profile(**args, expert_prewarm=adaptive)))
                args['mem_total_bytes'] -= 1
                (directory / 'adaptive-partial.json').write_text(json.dumps(
                    derive_pipeline_stage_profile(**args, expert_prewarm=adaptive)))

@pytest.mark.parametrize('field,value', [('compute_dtype','fp32'), ('checkpoint_storage_dtype','fp32'),
    ('accumulation_dtype','bf16'), ('router_scoring_dtype','bf16'), ('target_sm','sm_120'),
    ('kernel_plugin_abi',2)])
def test_pipeline_rejects_changed_native_arithmetic_identity(native_plans, field, value):
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile
    args = inputs(native_plans[0], 0, 0)
    args['plan']['identity'][field] = value
    args['activation']['target'][field] = value
    with pytest.raises(MirageError): derive_pipeline_stage_profile(**args)


def test_registered_transport_is_separate_from_bounded_staging(native_plans):
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile
    args = inputs(native_plans[0], 0, 0)
    for i, link in enumerate(args['deployment']['transport_links'].values()):
        link.update(transport='rdma', hca=f'fixture-device-{i}', gid_index=i)
    args['deployment']['transport_allocations']['registered_bytes'] = 8192
    args['transport_bytes'] += 8192
    profile = derive_pipeline_stage_profile(**args)
    terms = {t['name']: t['bytes'] for t in profile['memory_budget']['terms']}
    assert terms['pipeline_boundary_staging'] == 10490368
    assert terms['pipeline_registered_transport'] == 8192
    args['deployment']['transport_allocations']['registered_bytes'] = 0
    args['transport_bytes'] -= 8192
    with pytest.raises(MirageError, match='registered transport buffers'):
        derive_pipeline_stage_profile(**args)


@pytest.mark.parametrize('quantum,duty', [(16384, 75), (32768, 100)])
def test_pipeline_fixed_prefill_candidates_keep_budget(native_plans, quantum, duty):
    from mirage.adapters.deepseek_v41_pipeline_profile import derive_pipeline_stage_profile, validate_pipeline_stage_profile
    from mirage.adapters.deepseek_v41_native_promotion import validate_native_scheduling
    args = inputs(native_plans[0], 0, 0)
    old = derive_pipeline_stage_profile(**args)
    args['scheduling'].update(quantum=quantum, duty_percent=duty)
    candidate = derive_pipeline_stage_profile(**args)
    assert validate_pipeline_stage_profile(candidate) == candidate
    assert candidate['scheduling'] == args['scheduling']
    assert candidate['memory_budget'] == old['memory_budget']
    assert candidate['activation'] == old['activation']
    assert candidate['positions'] == old['positions'] == [1048576] * 4
    assert (candidate['profile_sha256'] != old['profile_sha256']) == (quantum == 32768)
    if quantum == 32768:
        with pytest.raises(MirageError, match='candidate policy'):
            validate_native_scheduling(candidate['scheduling'])
    else:
        assert validate_native_scheduling(candidate['scheduling']) == candidate['scheduling']


@pytest.mark.parametrize('quantum,duty,mode', [
    (32768, 75, 'fixed'), (16384, 100, 'fixed'), (65536, 100, 'fixed'),
    (256, 75, 'fixed'), (32768, 0, 'fixed'), (32768, 101, 'fixed'),
    (32768, 100, 'adaptive'), (32768.0, 100, 'fixed'), (32768, True, 'fixed'),
])
def test_pipeline_fixed_prefill_candidates_reject_other_policies(quantum, duty, mode):
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling
    from mirage.adapters.deepseek_v41_pipeline_profile import validate_pipeline_scheduling
    value = native_scheduling(prefill_overlap=True)
    value.update(quantum=quantum, duty_percent=duty, prefill_mode=mode)
    with pytest.raises(MirageError):
        validate_pipeline_scheduling(value)
