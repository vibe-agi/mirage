"""colsplit2 release, target and profile contracts (CPU)."""
import copy
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage.adapters import deepseek_v41_nvfp4_colsplit as cs
from mirage.adapters import deepseek_v41_nvfp4_pack as pack
from mirage.errors import MirageError
from runtime.experiments.deepseek_v41.nvfp4 import build, deploy
from runtime.experiments.deepseek_v41.nvfp4.build import BuildError, derive_target
from test_deepseek_v41_nvfp4_deploy import _desc, _file, _json_file, _target_base

SYNTHETIC = Path('tests/fixtures/model_metadata/deepseek-v41-nvfp4-source/kernel-layout.synthetic.json')


def _colsplit_layout(tmp_path, full=None):
    full = full or pack.load_nvfp4_kernel_layout(SYNTHETIC)
    path = tmp_path / 'colsplit-kernel-layout.json'
    path.write_bytes(pack.colsplit_kernel_layout_bytes(full))
    return full, pack.load_nvfp4_kernel_layout(path), path


# ---- target -----------------------------------------------------------------

def test_colsplit_target_pins_the_layout_derived_from_the_public_declaration(tmp_path):
    source = Path('runtime/experiments/deepseek_v41/nvfp4/probe.cu').read_text()
    (declaration,) = re.findall(r'R"JSON\((.*?)\)JSON"', source, re.S)
    path = tmp_path / 'declared-layout.json'
    path.write_text(json.dumps(json.loads(declaration)))
    full = pack.load_nvfp4_kernel_layout(path)
    assert full.layout_sha256 == _target_base()['layout_sha256']
    derived = pack.derive_colsplit_kernel_layout(full)
    assert derived['layout_sha256'] == build.COLSPLIT_TARGET['layout_sha256']
    assert (derived['slot_bytes'], cs.KERNEL_ID) == \
        (build.COLSPLIT_TARGET['block_bytes'], build.COLSPLIT_TARGET['kernel_id'])


def test_target_allow_list_follows_the_kernel_variant():
    base = dict(_target_base(), **build.COLSPLIT_TARGET)
    assert derive_target(base, 'f' * 64)['block_bytes'] == cs.SLOT_BYTES
    assert derive_target(_target_base(), 'f' * 64)['block_bytes'] == cs.FULL_SLOT_BYTES
    for bad in ({**base, 'block_bytes': cs.FULL_SLOT_BYTES},
                {**base, 'layout_sha256': _target_base()['layout_sha256']},
                {**_target_base(), 'block_bytes': cs.SLOT_BYTES},
                {**_target_base(), 'layout_sha256': build.COLSPLIT_TARGET['layout_sha256']}):
        with pytest.raises(BuildError, match='allow-list'):
            derive_target(bad, 'f' * 64)


# ---- package mapping ----------------------------------------------------------

def _colsplit_release_stage(tmp_path, monkeypatch):
    """A portable colsplit2 rank-0 stage with consistent native documents.

    Mirrors the EP2 join test in test_deepseek_v41_nvfp4_deploy: the native
    package validators are stubs, the joins under test are real."""
    from mirage.adapters import deepseek_v41_native_overlay as overlay_module
    from mirage import model_package
    from mirage.resident_build import _canonical_sha256
    full, layout, layout_path = _colsplit_layout(tmp_path)
    patch = tmp_path / 'overlay.safetensors'
    patch_pin = _file(patch, b'bounded-test-patch')
    monkeypatch.setattr(overlay_module, 'PATCH_SHA256', patch_pin['sha256'])
    monkeypatch.setattr(pack, 'load_nvfp4_kernel_layout', lambda _: layout)
    monkeypatch.setattr(model_package, 'verify_model_package',
                        lambda root, *, payload_hashes: SimpleNamespace(package_sha256=build._sha(root / 'model.index.json')))
    monkeypatch.setattr(model_package, 'describe_model_package_files', lambda root: tuple(
        SimpleNamespace(relative_path=row['path'], bytes=row['bytes'], sha256=row['sha256'])
        for row in build._json(tmp_path / 'model-inventory.json')['files']))
    stage = tmp_path / 'stage0'
    model = stage / 'model'
    source_layout = 'b' * 64
    source_doc = {'schema_version': 1, 'model_id': 'nvidia/DeepSeek-V4.1-Flash-NVFP4',
                  'revision': _target_base()['source_revision'],
                  'normalized_source_layout_sha256': source_layout,
                  'acquisition_sha256': 'c' * 64, 'gate_sha256': 'd' * 64}
    source_path = tmp_path / 'source-verification.json'
    _json_file(source_path, source_doc)
    (stage).mkdir(parents=True)
    (stage / 'kernel-layout.json').write_bytes(layout_path.read_bytes())
    token_pin = _json_file(tmp_path / 'tokenizer.json', {'tokenizer': 'native-content'})
    manifest = {'schema_version': 1, 'kind': 'deepseek-v41-native-overlay-content',
                'base_identity': {'revision': source_doc['revision'], 'source_layout_sha256': source_layout},
                'patch': {'sha256': patch_pin['sha256']},
                'transform': {'id': 'tp2-rowwise-column-halves-v1', 'world_size': 2, 'affected_tensors': ['t']}}
    _json_file(stage / 'overlay-manifest.json', manifest)
    manifest_sha = _canonical_sha256(manifest)
    _json_file(stage / 'overlay-provenance.json', {'manifest_sha256': manifest_sha, 'tp_rank': 0})
    identity = {'model_id': overlay_module.OVERLAY_MODEL,
                'revision': f'{overlay_module.OVERLAY_REVISION}+native.{manifest_sha}',
                'source_layout_sha256': _canonical_sha256({'base_layout': source_layout,
                                                           'patch': manifest['patch'],
                                                           'transform': manifest['transform']}),
                'tokenizer_sha256': token_pin['sha256'],
                'graph_variant': 'deepseek-v41-flash-text-decode-colsplit2-tp2-rank0'}
    plan = {'identity': identity, 'routed_domains': [{
        'expert_id_start': 0, 'expert_count': 4, 'owned_expert_start': 0, 'owned_expert_count': 4,
        'expert_kernel_id': cs.KERNEL_ID}]}
    plan_pin = _json_file(model / 'plan.json', plan)
    resident_pin = _json_file(model / 'resident/index.json', {'pack_sha256': 'e' * 64})
    expert_pin = _json_file(model / 'experts/rank0/index.json', {'kernel_id': cs.KERNEL_ID})
    index_pin = _json_file(model / 'model.index.json', {
        'schema_version': 1, 'package_kind': 'mirage-model-execution-package', 'identity': identity,
        'plan': {'relative_path': 'plan.json', 'index_sha256': plan_pin['sha256']},
        'resident': {'relative_path': 'resident/index.json', 'index_sha256': resident_pin['sha256']},
        'experts': [{'owner': 'rank0', 'relative_path': 'experts/rank0/index.json',
                     'index_sha256': expert_pin['sha256']}]})
    build_id = hashlib.sha256(build._canonical(pack.nvfp4_build_identity(layout))).hexdigest()
    _json_file(stage / 'package-identity.json', {
        'schema_version': 1, 'tp_rank': 0, 'build_identity_sha256': build_id,
        'kernel_layout_sha256': layout.layout_sha256, 'model_id': source_doc['model_id'],
        'revision': source_doc['revision'], 'source_layout_sha256': source_layout,
        'kernel_id': cs.KERNEL_ID, 'quantization_id': pack.QUANTIZATION_ID,
        'source_receipt_sha256': source_doc['acquisition_sha256'], 'gate_sha256': source_doc['gate_sha256'],
        'tokenizer_sha256': token_pin['sha256']})
    base_index = '7' * 64
    _json_file(stage / 'overlay-verification.json', {
        'manifest_sha256': manifest_sha, 'tp_rank': 0, 'model_index_sha256': base_index,
        'pack_sha256': 'e' * 64, 'payload_verified': True, 'model_executed': False,
        'model_quality_verified': False})
    provenance = {'schema_version': 1, 'kind': 'deepseek-v41-nvfp4-colsplit2-stage', 'tp_rank': 0,
                  'transform': 'tp2-colsplit2-v1', 'split_expert': 192,
                  'layout': {'base_layout_sha256': full.layout_sha256, 'layout_sha256': layout.layout_sha256},
                  'base': {'0': {'model_index_sha256': base_index, 'kernel_layout_sha256': full.layout_sha256},
                           '1': {'model_index_sha256': '8' * 64, 'kernel_layout_sha256': full.layout_sha256}},
                  'overlay_manifest_sha256': manifest_sha,
                  'output': {'model_index_sha256': index_pin['sha256'], 'plan_sha256': plan_pin['sha256'],
                             'resident_index_sha256': resident_pin['sha256'],
                             'expert_index_sha256': expert_pin['sha256']},
                  'model_executed': False, 'model_quality_verified': False}
    _json_file(stage / 'colsplit-provenance.json', provenance)
    inventory = tmp_path / 'model-inventory.json'
    _json_file(inventory, {'schema_version': 1, 'files': sorted((
        {'path': p.relative_to(model).as_posix(), 'bytes': p.stat().st_size, 'sha256': build._sha(p)}
        for p in model.rglob('*') if p.is_file()), key=lambda row: row['path'])})
    item = {'rank': 0, 'root': str(model), 'inventory': _desc(inventory), 'build_id': build_id,
            'package_sha256': index_pin['sha256']}
    common = {'source': {k: _desc(source_path)[k] for k in ('bytes', 'sha256')},
              'layout': {k: _desc(stage / 'kernel-layout.json')[k] for k in ('bytes', 'sha256')},
              'overlay': patch_pin, 'tokenizer': token_pin}
    return stage, item, common, source_path, provenance, layout


def test_release_maps_a_colsplit_stage_through_its_derivation_record(tmp_path, monkeypatch):
    stage, item, common, source_path, provenance, layout = _colsplit_release_stage(tmp_path, monkeypatch)
    record, facts = build._package_mapping(item, 0, common, source_path)
    assert record['build_id'] == item['build_id'] != hashlib.sha256(build._canonical(build._build_identity(
        SimpleNamespace(layout_sha256=layout.layout_sha256, scratch_bytes=layout.scratch_bytes,
                        alignment=layout.alignment)))).hexdigest()
    assert record['metadata']['colsplit-provenance.json']['sha256'] == build._sha(stage / 'colsplit-provenance.json')
    assert facts['layout_sha256'] == layout.layout_sha256
    for change in ({'tp_rank': 1}, {'transform': 'other'},
                   {'output': dict(provenance['output'], model_index_sha256='0' * 64)},
                   {'layout': dict(provenance['layout'], base_layout_sha256='0' * 64)},
                   {'overlay_manifest_sha256': '0' * 64}, {'model_executed': True}):
        _json_file(stage / 'colsplit-provenance.json', {**provenance, **change})
        with pytest.raises(BuildError, match='column-split'):
            build._package_mapping(item, 0, common, source_path)
    _json_file(stage / 'colsplit-provenance.json', provenance)
    # The overlay verification must name the EP2 base index, not the derived one.
    verification = json.loads((stage / 'overlay-verification.json').read_bytes())
    _json_file(stage / 'overlay-verification.json', {**verification, 'model_index_sha256': item['package_sha256']})
    with pytest.raises(BuildError, match='verification/provenance'):
        build._package_mapping(item, 0, common, source_path)
    _json_file(stage / 'overlay-verification.json', verification)
    producer = json.loads((stage / 'package-identity.json').read_bytes())
    _json_file(stage / 'package-identity.json', {**producer, 'kernel_id': pack.KERNEL_ID})
    with pytest.raises(BuildError, match='overlay/model/package content'):
        build._package_mapping(item, 0, common, source_path)


def _facts(domains, **identity):
    return {'model_identity': {'model_id': 'm', **identity}, 'plan': {'routed_domains': domains},
            'overlay_id': 'o', 'source_revision': 'r', 'layout_sha256': 'l'}


def test_pair_ownership_is_complementary_halves_or_whole_column_split_ranges():
    ep2 = [dict(expert_id_start=0, expert_count=4, owned_expert_start=2 * r, owned_expert_count=2,
                expert_kernel_id=pack.KERNEL_ID) for r in (0, 1)]
    build._complementary_packages([_facts([ep2[0]]), _facts([ep2[1]])])
    split = dict(expert_id_start=0, expert_count=4, owned_expert_start=0, owned_expert_count=4,
                 expert_kernel_id=cs.KERNEL_ID)
    build._complementary_packages([_facts([split]), _facts([dict(split)])])
    with pytest.raises(BuildError, match='topologies differ'):
        build._complementary_packages([_facts([split]), _facts([ep2[1]])])
    with pytest.raises(BuildError, match='column-split routed experts differ'):
        build._complementary_packages([_facts([split]), _facts([dict(split, owned_expert_count=2)])])


def test_acceptance_pins_the_derivation_record_when_present(tmp_path):
    assert deploy._documents(None, tmp_path) == deploy.DOCUMENTS
    (tmp_path / 'colsplit-provenance.json').write_text('{}')
    assert deploy._documents(None, tmp_path) == (*deploy.DOCUMENTS, 'colsplit-provenance.json')


# ---- profile ----------------------------------------------------------------

@pytest.fixture(scope='module')
def rank_plans():
    import test_deepseek_v41_rank_package as rank_tests
    rank_tests.DeepseekV41RankPackageTest.setUpClass()
    return rank_tests._plans(rank_tests.DeepseekV41RankPackageTest.contract, 1_048_576)


def _colsplit_profile_facts(plan, kernel_id):
    plan = copy.deepcopy(plan)
    for node in plan['nodes']:
        if node['node_kind'] == 'routed-expert':
            node.update(kernel_id=kernel_id, workspace_bytes=11_149_568)
    for domain in plan['routed_domains']:
        domain.update(expert_kernel_id=kernel_id, quantization_id=pack.QUANTIZATION_ID,
                      owned_expert_start=0, owned_expert_count=domain['expert_count'])
    return dict(plan=plan, rank=0, model_index_sha256='a' * 64, plan_sha256='b' * 64,
                resident_pack_bytes=6_473_715_712, expert_block_count=15_360,
                activation={'schema_version': 1, 'runtime_abi': 'mirage-model-runtime-v1',
                            'target': plan['identity'], 'model_index_sha256': 'a' * 64,
                            'limits': {'sessions': 1, 'positions': 1_048_576, 'cuda_uma_ceiling_bytes': 1},
                            'expert_pools': [{'kernel_id': kernel_id, 'quantization_id': pack.QUANTIZATION_ID,
                                              'slots': 1}],
                            'io': {'queue_depth': 1}},
                deployment={'package_identity_sha256': 'c' * 64})


def test_colsplit_profile_keeps_the_ep2_arena_bytes_in_twice_the_slots(tmp_path, rank_plans):
    from runtime.experiments.deepseek_v41.nvfp4.prepare import _derive_profile, validate_nvfp4_profile_document
    full, layout, _ = _colsplit_layout(tmp_path)
    mem = 127_600_752 * 1024
    profile = _derive_profile(**_colsplit_profile_facts(rank_plans[0], cs.KERNEL_ID), resident_states=4,
                              mem_total_bytes=mem, layout=layout)
    ep2_facts = _colsplit_profile_facts(rank_plans[0], pack.KERNEL_ID)
    for domain in ep2_facts['plan']['routed_domains']:
        domain.update(owned_expert_count=domain['expert_count'] // 2)
    ep2 = _derive_profile(**dict(ep2_facts, expert_block_count=7680), resident_states=4,
                          mem_total_bytes=mem, layout=full)
    assert (profile['kernel_id'], profile['slot_bytes'], profile['stream_slots']) == (cs.KERNEL_ID, cs.SLOT_BYTES, 384)
    assert profile['memory_budget']['minimum_slots'] == profile['memory_budget']['stream_slots'] == 384
    # A half slot is 2431 pages, half a full slot is 2430.5: the ring grows by
    # 384 half pages (786 KB) over the EP2 ring.
    assert profile['scratch']['streaming_ring_bytes'] == 384 * cs.SLOT_BYTES == \
        ep2['scratch']['streaming_ring_bytes'] + 384 * 2048
    # The same host memory holds the same Arena bytes: twice the half-size slots.
    assert abs(profile['slot_count'] * cs.SLOT_BYTES - ep2['slot_count'] * cs.FULL_SLOT_BYTES) < 2 * cs.FULL_SLOT_BYTES
    assert profile['activation']['io']['queue_depth'] == profile['slot_count'] + 384
    assert validate_nvfp4_profile_document(profile, layout=layout) == profile
    with pytest.raises(MirageError, match='NVFP4'):
        validate_nvfp4_profile_document(profile, layout=full)
    for mutation in ('stream', 'kernel', 'minimum'):
        changed = copy.deepcopy(profile)
        if mutation == 'stream':
            changed['activation']['expert_pools'][0]['stream_slots'] = 192
        elif mutation == 'kernel':
            changed['activation']['expert_pools'][0]['kernel_id'] = pack.KERNEL_ID
        else:
            changed['memory_budget']['minimum_slots'] = 192
        from runtime.experiments.deepseek_v41.nvfp4 import prepare
        changed['activation_sha256'] = prepare._digest(changed['activation'])
        changed['memory_budget_sha256'] = prepare._digest(changed['memory_budget'])
        changed.pop('profile_sha256')
        changed['profile_sha256'] = prepare._digest(changed)
        with pytest.raises(MirageError, match='NVFP4'):
            validate_nvfp4_profile_document(changed, layout=layout)


# ---- stage pair check ---------------------------------------------------------

def _pair_fact_stages(tmp_path, monkeypatch, domains):
    from runtime.experiments.deepseek_v41.nvfp4 import stage as stage_module
    provenance = {'source_verification_sha256': None, 'literal_provenance_sha256': None,
                  'transform_contract': {'source_layout_sha256': 's' * 64, 'kernel_layout_sha256': 'k' * 64,
                                         'tokenizer_sha256': 't' * 64}}
    paths = []
    for rank in (0, 1):
        root = tmp_path / f'rank{rank}'
        verification = _json_file(root / 'source-verification.json', {'v': 1})
        literal = _json_file(root / 'literal-provenance.json', {'l': 1})
        provenance.update(source_verification_sha256=verification['sha256'],
                          literal_provenance_sha256=literal['sha256'])
        _json_file(root / 'model/plan.json', {
            'identity': {'source_layout_sha256': 's' * 64, 'tokenizer_sha256': 't' * 64,
                         'graph_variant': f'deepseek-v41-flash-text-decode-colsplit2-tp2-rank{rank}',
                         'graph_sha256': str(rank) * 64},
            'routed_domains': domains[rank]})
        paths.append(root)
    monkeypatch.setattr(stage_module, '_validate_stage_provenance', lambda path, rank: (dict(provenance), {}))
    monkeypatch.setattr(stage_module, 'load_nvfp4_kernel_layout', lambda path: SimpleNamespace(layout_sha256='k' * 64))
    return stage_module, paths


def test_stage_pair_check_accepts_column_split_whole_ranges(tmp_path, monkeypatch):
    split = {'layer_id': 0, 'expert_id_start': 0, 'expert_count': 4, 'owned_expert_start': 0,
             'owned_expert_count': 4, 'expert_kernel_id': cs.KERNEL_ID}
    stage_module, paths = _pair_fact_stages(tmp_path / 'split', monkeypatch, [[split], [dict(split)]])
    assert stage_module._check_pair_facts(*paths)['owners'] == ['rank0', 'rank1']
    ep2 = [dict(split, expert_kernel_id=pack.KERNEL_ID, owned_expert_start=2 * r, owned_expert_count=2)
           for r in (0, 1)]
    stage_module, paths = _pair_fact_stages(tmp_path / 'ep2', monkeypatch, [[ep2[0]], [ep2[1]]])
    assert stage_module._check_pair_facts(*paths)['owners'] == ['rank0', 'rank1']
    for index, pair in enumerate(([[split], [ep2[1]]], [[split], [dict(split, owned_expert_count=2)]])):
        stage_module, paths = _pair_fact_stages(tmp_path / f'bad{index}', monkeypatch, pair)
        with pytest.raises(MirageError, match='topologies|column-split'):
            stage_module._check_pair_facts(*paths)
