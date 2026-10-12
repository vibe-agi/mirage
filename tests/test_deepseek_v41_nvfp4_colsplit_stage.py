"""The colsplit2 host recipe end to end on private synthetic EP2 overlay stages (CPU).

The stages have the native NVFP4 metadata closure, real-geometry EP2 Expert
blocks for one layer (2 + 2 Experts) and a tiny resident package; Rule H uses a
declared full Expert-count extent, as the budget tests do.  No production claim.
"""
import json
import shutil
from pathlib import Path

import pytest

from mirage.adapters import deepseek_v41_native_overlay as overlay
from mirage.adapters import deepseek_v41_nvfp4 as source
from mirage.adapters import deepseek_v41_nvfp4_colsplit as cs
from mirage.adapters import deepseek_v41_plan as plans
from mirage.adapters.deepseek_v41_nvfp4_pack import KERNEL_ID, load_nvfp4_kernel_layout
from mirage.errors import MirageError
from mirage.model_binding import ModelLocalBindingReceipt, bind_model_package, validate_model_binding
from mirage.model_package import verify_model_package
from runtime.experiments.deepseek_v41.nvfp4 import build, colsplit, deploy, prepare
from test_deepseek_v41_nvfp4_colsplit_package import ep2_packages
from test_deepseek_v41_nvfp4_overlay import nv_stage
from test_model_package import _write_json

MEM_TOTAL = 127_600_752 * 1024
CLOSURE = overlay._Closure(weight_shape=(2, 6), scale_shape=(1, 4), prefix_bytes=None, patch_bytes=None,
                           patch_sha256=None, views=54, pack_bytes=54 * 4096, changed_bytes=26 * 8)


@pytest.fixture
def synthetic_admission(monkeypatch):
    def stage_documents(path, rank, **_):
        path = Path(path).resolve()
        return path, overlay._base_metadata(path, rank, CLOSURE, source_contract=overlay._NVFP4_SOURCE)
    monkeypatch.setattr(prepare, '_stage_documents', stage_documents)
    original_budget = prepare.deepseek_v41_memory_budget

    def fixture_budget(plan, **kwargs):
        return original_budget(plan, **dict(kwargs, expert_block_count=15_360))
    monkeypatch.setattr(prepare, 'deepseek_v41_memory_budget', fixture_budget)
    import mirage.model_activation
    import mirage.rule_h
    monkeypatch.setattr(mirage.rule_h, 'read_mem_total', lambda: MEM_TOTAL)
    # The generic activation check bounds Arena slots by the package's actual
    # block count (4 here, 15,360 in production); Rule H's colsplit floor is
    # 384.  Record the admitted activation instead.
    activations = []

    def record_activation(manifest):
        assert [pool.kernel_id for pool in manifest.expert_pools] == [cs.KERNEL_ID]
        activations.append(manifest)
    monkeypatch.setattr(mirage.model_activation, 'validate_model_activation', record_activation)
    monkeypatch.setattr(colsplit, 'validate_model_activation', record_activation)
    return activations


def _ep2_stage(stage, rank, packages):
    """nv_stage with its fixture Expert replaced by EP2 rank ``rank``'s real blocks."""
    nv_stage(stage, rank)
    model = stage / 'model'
    shutil.rmtree(model / 'experts/node-a')
    index, pack = packages[rank]
    target = model / f'experts/rank{rank}'
    target.mkdir(parents=True)
    shutil.copyfile(pack, target / 'experts.pack')
    expert_sha = _write_json(target / 'index.json', index)
    plan = json.loads((model / 'plan.json').read_bytes())
    resident = json.loads((model / 'resident/index.json').read_bytes())
    root = json.loads((model / 'model.index.json').read_bytes())
    (domain,) = plan['routed_domains']
    domain.update(expert_count=4, owned_expert_start=2 * rank, owned_expert_count=2)
    identity = dict(plan['identity'], graph_variant=plans.deepseek_v41_rank_graph_variant(rank))
    plan['identity'] = identity
    identity['graph_sha256'] = plans.deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=source.CONFIG_CANONICAL_SHA256,
        provider_contract=plans.deepseek_v41_provider_contract(rank))
    for document in (plan, resident, root):
        document['identity'] = identity
    resident['plan_sha256'] = _write_json(model / 'plan.json', plan)
    root['plan']['index_sha256'] = resident['plan_sha256']
    root['resident']['index_sha256'] = _write_json(model / 'resident/index.json', resident)
    root['experts'] = [{'owner': f'rank{rank}', 'relative_path': f'experts/rank{rank}/index.json',
                        'index_sha256': expert_sha}]
    root['totals'].update(expert_pack_bytes=index['pack_bytes'], expert_blocks=len(index['blocks']))
    root_sha = _write_json(model / 'model.index.json', root)
    activation = json.loads((stage / 'activation.json').read_bytes())
    activation.update(target=identity, model_index_sha256=root_sha)
    _write_json(stage / 'activation.json', activation)
    budget = json.loads((stage / 'memory-budget.json').read_bytes())
    budget.update(model_index_sha256=root_sha, plan_sha256=resident['plan_sha256'])
    _write_json(stage / 'memory-budget.json', budget)
    mounts = json.loads((stage / 'mounts.json').read_bytes())
    mounts['model_index_sha256'] = root_sha
    mounts['mounts'][0] = {'target': f'model/experts/rank{rank}/experts.pack',
                           'source': str(target / 'experts.pack'),
                           'bytes': index['pack_bytes'], 'sha256': index['pack_sha256']}
    _write_json(stage / 'mounts.json', mounts)
    _write_json(stage / 'overlay-manifest.json', {'kind': 'fixture-overlay-manifest', 'patch': 'fixture'})
    _write_json(stage / 'overlay-provenance.json', {'tp_rank': rank})
    _write_json(stage / 'overlay-verification.json', {'tp_rank': rank, 'model_index_sha256': root_sha})
    (stage / 'binding.json').unlink()
    bind_model_package(model, stage / 'binding.json', expected_model_index_sha256=root_sha)
    return root_sha


@pytest.fixture
def ep2_pair(tmp_path, synthetic_admission):
    layout = load_nvfp4_kernel_layout(Path('tests/fixtures/model_metadata/deepseek-v41-nvfp4-source/'
                                           'kernel-layout.synthetic.json'))
    packages = ep2_packages(tmp_path / 'packages', layers=(1,), experts=4, seed=11,
                            identity={'model_id': source.MODEL_ID, 'revision': source.REVISION,
                                      'source_layout_sha256': source._normalized_layout(
                                          source.SOURCE_LAYOUT_SHA256, source.NORMALIZED_INDEX_SHA256)},
                            layout_sha256=layout.layout_sha256, config_sha256=source.CONFIG_CANONICAL_SHA256)
    stages = {rank: tmp_path / f'ep2-stage{rank}' for rank in (0, 1)}
    roots = {rank: _ep2_stage(stages[rank], rank, packages) for rank in (0, 1)}
    verification = tmp_path / 'source-verification.json'
    _write_json(verification, {'schema_version': 1, 'kind': 'fixture-source-verification'})
    return stages, roots, verification


def _derive(ep2_pair, tmp_path, name='colsplit-pair'):
    stages, _, verification = ep2_pair
    output = tmp_path / name
    receipt = colsplit.derive_colsplit_pair(stages[0], stages[1], output, source_verification=verification,
                                            mem_total_bytes={0: MEM_TOTAL, 1: MEM_TOTAL}, workers=2,
                                            direct_io=False, reserve_bytes=0, log=lambda message: None)
    return output, receipt


def test_derived_pair_is_bound_profiled_and_joined_to_its_ep2_inputs(ep2_pair, tmp_path):
    stages, roots, _ = ep2_pair
    output, receipt = _derive(ep2_pair, tmp_path)
    assert sorted(p.name for p in output.iterdir()) == ['publication.json', 'rank0', 'rank1']
    assert not (tmp_path / f'.{output.name}.colsplit-work').exists()
    for rank in (0, 1):
        stage = output / f'rank{rank}'
        layout = load_nvfp4_kernel_layout(stage / 'kernel-layout.json')
        assert layout.column_split and layout.layout_sha256 == receipt['layout']['layout_sha256']
        # Production's 8 GiB external host reserve (the EP2 stages' value).
        profile = json.loads((stage / 'nvfp4-profile.json').read_bytes())
        assert profile['additional_host_reserve_bytes'] == colsplit.HOST_RESERVE_BYTES == 8 * 1024**3
        model = stage / 'model'
        root = json.loads((model / 'model.index.json').read_bytes())
        verify_model_package(model, payload_hashes=True)
        binding = ModelLocalBindingReceipt.from_dict(json.loads((stage / 'binding.json').read_bytes()))
        validate_model_binding(model, binding, expected_model_index_sha256=receipt['ranks'][str(rank)]['model_index_sha256'])
        profile = json.loads((stage / 'nvfp4-profile.json').read_bytes())
        assert prepare.validate_nvfp4_profile(stage, profile, layout=layout) == profile
        assert (profile['kernel_id'], profile['slot_bytes'], profile['stream_slots']) == (cs.KERNEL_ID, cs.SLOT_BYTES, 384)
        pool = profile['activation']['expert_pools'][0]
        assert (pool['kernel_id'], pool['stream_slots']) == (cs.KERNEL_ID, 384)
        assert profile['activation']['io']['queue_depth'] == pool['slots'] + 384
        plan = json.loads((model / 'plan.json').read_bytes())
        assert plan['identity']['graph_variant'].endswith(f'colsplit2-tp2-rank{rank}')
        assert [(d['owned_expert_start'], d['owned_expert_count'], d['expert_kernel_id']) for d in plan['routed_domains']] \
            == [(0, 4, cs.KERNEL_ID)]
        provenance = json.loads((stage / colsplit.PROVENANCE).read_bytes())
        assert provenance['base'][str(rank)]['model_index_sha256'] == roots[rank]
        assert provenance['output']['model_index_sha256'] == receipt['ranks'][str(rank)]['model_index_sha256']
        producer = json.loads((stage / 'package-identity.json').read_bytes())
        assert producer['build_identity_sha256'] == receipt['ranks'][str(rank)]['build_id']
        assert producer['kernel_layout_sha256'] == layout.layout_sha256 and producer['kernel_id'] == cs.KERNEL_ID
        for name in colsplit.VERBATIM:
            assert (stage / name).read_bytes() == (stages[rank] / name).read_bytes()
        mounts = json.loads((stage / 'mounts.json').read_bytes())
        assert all(Path(row['source']).is_relative_to(stage) for row in mounts['mounts'])
        inventory = json.loads((stage / colsplit.INVENTORY).read_bytes())
        assert sorted(row['path'] for row in inventory['files']) == \
            sorted(p.relative_to(model).as_posix() for p in model.rglob('*') if p.is_file())
        build.verify_tree(model, inventory['files'])
        # Every block is an independently verified cut of its EP2 source.
        sources = {r: (json.loads((stages[r] / f'model/experts/rank{r}/index.json').read_bytes()),
                       stages[r] / f'model/experts/rank{r}/experts.pack') for r in (0, 1)}
        assert cs.verify_colsplit_package(model / f'experts/rank{rank}', rank, sources,
                                          layout_sha256=layout.layout_sha256, workers=2, direct_io=False)['verified']
    assert receipt['ranks']['0']['build_id'] == receipt['ranks']['1']['build_id']
    # The EP2 inputs remain intact and bound (independent copies, no hard links).
    for rank in (0, 1):
        binding = ModelLocalBindingReceipt.from_dict(json.loads((stages[rank] / 'binding.json').read_bytes()))
        validate_model_binding(stages[rank] / 'model', binding, expected_model_index_sha256=roots[rank])


def test_interrupted_pair_resumes_from_its_work_directory(ep2_pair, tmp_path, monkeypatch):
    clean, _ = _derive(ep2_pair, tmp_path, 'clean')
    original, calls = cs.derive_blocks, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('simulated crash')
        return original(*args, **kwargs)
    monkeypatch.setattr(cs, 'derive_blocks', failing)
    stages, _, verification = ep2_pair
    output = tmp_path / 'resumed'
    with pytest.raises(RuntimeError, match='simulated'):
        colsplit.derive_colsplit_pair(stages[0], stages[1], output, source_verification=verification,
                                      mem_total_bytes={0: MEM_TOTAL, 1: MEM_TOTAL}, workers=1,
                                      direct_io=False, reserve_bytes=0, log=lambda message: None)
    assert not output.exists() and (tmp_path / '.resumed.colsplit-work').is_dir()
    monkeypatch.setattr(cs, 'derive_blocks', original)
    colsplit.derive_colsplit_pair(stages[0], stages[1], output, source_verification=verification,
                                  mem_total_bytes={0: MEM_TOTAL, 1: MEM_TOTAL}, workers=1,
                                  direct_io=False, reserve_bytes=0, log=lambda message: None)
    for rank in (0, 1):
        for name in (f'model/experts/rank{rank}/index.json', f'model/experts/rank{rank}/experts.pack',
                     'model/plan.json', 'kernel-layout.json', colsplit.INVENTORY):
            assert (output / f'rank{rank}' / name).read_bytes() == (clean / f'rank{rank}' / name).read_bytes()


def test_inputs_must_be_a_matching_ep2_pair(ep2_pair, tmp_path):
    stages, _, verification = ep2_pair
    kwargs = dict(source_verification=verification, mem_total_bytes={0: MEM_TOTAL, 1: MEM_TOTAL},
                  direct_io=False, reserve_bytes=0, log=lambda message: None)
    with pytest.raises(MirageError):
        colsplit.derive_colsplit_pair(stages[1], stages[0], tmp_path / 'swapped', **kwargs)
    (stages[1] / 'overlay-manifest.json').write_text('{"kind": "another"}\n')
    with pytest.raises(MirageError, match='overlay manifests differ'):
        colsplit.derive_colsplit_pair(stages[0], stages[1], tmp_path / 'other-overlay', **kwargs)
    output = tmp_path / 'exists'
    output.mkdir()
    with pytest.raises(MirageError, match='overwrite'):
        colsplit.derive_colsplit_pair(stages[0], stages[1], output, **kwargs)


def test_worker_finalization_and_release_inputs(ep2_pair, tmp_path):
    output, receipt = _derive(ep2_pair, tmp_path)
    portable = output / 'rank1'
    # Release identity of rank 1 as build.py seals it (package mapping is
    # covered by the release tests); finalization consumes only these pins.
    metadata = {name: build._artifact(portable / name, portable) for name in
                ('package-identity.json', 'kernel-layout.json', 'overlay-manifest.json',
                 'overlay-provenance.json', 'overlay-verification.json', colsplit.PROVENANCE)}
    inventory = colsplit._descriptor(portable / colsplit.INVENTORY)
    source_pin = colsplit._descriptor(portable / colsplit.SOURCE_VERIFICATION)
    release = {'schema_version': 1, 'kind': 'mirage.v41.nvfp4.pair-release',
               'identity': {'packages': [None, {
                   'rank': 1, 'build_id': receipt['ranks']['1']['build_id'],
                   'package_sha256': receipt['ranks']['1']['model_index_sha256'],
                   'inventory': {k: inventory[k] for k in ('bytes', 'sha256')}, 'tree_id': 'x',
                   'metadata': metadata}],
                   'common': {'source': {k: source_pin[k] for k in ('bytes', 'sha256')}}}}
    release_path = tmp_path / 'release.json'
    _write_json(release_path, release)
    # The transfer copies the portable stage to the Worker byte for byte.
    transfer = tmp_path / 'worker-transfer/rank1'
    shutil.copytree(portable, transfer)
    worker = tmp_path / 'worker-final/rank1'
    config = colsplit.finalize_config(release_path, output, transfer_stage=transfer, worker_stage=worker,
                                      worker_mem_total_bytes=MEM_TOTAL, resident_states=4, active_limit=4,
                                      output=tmp_path / 'finalize-rank1.json')
    acceptance = deploy.finalize_rank(config)
    assert acceptance['documents'][colsplit.PROVENANCE] == {
        k: metadata[colsplit.PROVENANCE][k] for k in ('bytes', 'sha256')}
    assert json.loads((worker / 'destination-completion.json').read_bytes()) == acceptance
    profile = json.loads((worker / 'nvfp4-profile.json').read_bytes())
    assert (profile['active_limit'], profile['stream_slots'], profile['kernel_id']) == (4, 384, cs.KERNEL_ID)
    assert config['additional_host_reserve_bytes'] == colsplit.HOST_RESERVE_BYTES
    assert profile['additional_host_reserve_bytes'] == colsplit.HOST_RESERVE_BYTES
    # The operator's rank acceptance of the finalized stage reproduces it.
    draft_base = {'hosts': [{'rank': rank, 'stage': 'old', 'finalization': {'reuse_same_path': False}}
                            for rank in (0, 1)],
                  'target': dict(build.COLSPLIT_TARGET, kernel_id=KERNEL_ID)}
    _write_json(tmp_path / 'draft-base.json', draft_base)
    draft = colsplit.generation_draft(tmp_path / 'draft-base.json', output, worker_stage=worker,
                                      worker_mem_total_bytes=MEM_TOTAL, output=tmp_path / 'draft.json')
    host = draft['hosts'][1]
    assert host['stage'] == str(worker) and host['finalization']['reuse_same_path'] is True
    rank_config = dict(host['finalization'], rank=1, stage=host['stage'], resident_states=4, active_limit=4,
                       common=release['identity']['common'])
    assert deploy._rank_acceptance(worker, rank_config, release['identity']['packages'][1]) == acceptance
    assert draft['hosts'][0]['stage'] == str(output / 'rank0')
    layout = load_nvfp4_kernel_layout(output / 'rank0/kernel-layout.json')
    assert draft['target']['kernel_id'] == cs.KERNEL_ID and draft['target']['block_bytes'] == cs.SLOT_BYTES
    assert draft['target']['layout_sha256'] == layout.layout_sha256
    assert draft['target']['package_sha256'] == [receipt['ranks'][str(r)]['model_index_sha256'] for r in (0, 1)]
    # The pair config names the derived packages and layout.
    base_config = {'schema_version': 1, 'mode': 'pair', 'hosts': [], 'packages': [{}, {}],
                   'common': {'layout': None, 'source': 'kept'}, 'comparison': 'kept', 'target_inputs': {'x': 1}}
    _write_json(tmp_path / 'pair-base.json', base_config)
    config = colsplit.pair_config(tmp_path / 'pair-base.json', output, tmp_path / 'pair-config.json')
    assert [p['root'] for p in config['packages']] == [str(output / f'rank{r}/model') for r in (0, 1)]
    assert [p['build_id'] for p in config['packages']] == [receipt['ranks'][str(r)]['build_id'] for r in (0, 1)]
    assert config['common']['layout']['sha256'] == colsplit._sha(output / 'rank0/kernel-layout.json')
    assert config['common']['source'] == 'kept' and config['target_inputs'] is None


def test_cli_verify_and_release_inputs(ep2_pair, tmp_path):
    import subprocess
    import sys
    output, receipt = _derive(ep2_pair, tmp_path)

    def cli(*arguments):
        result = subprocess.run([sys.executable, '-m', 'runtime.experiments.deepseek_v41.nvfp4.colsplit',
                                 *map(str, arguments)], capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    for rank in (0, 1):
        assert cli('verify', '--pair', output, '--rank', rank, '--workers', 2)['verified'] is True
    _write_json(tmp_path / 'pair-base.json', {'schema_version': 1, 'mode': 'pair', 'hosts': [],
                                              'packages': [{}, {}], 'common': {'layout': None},
                                              'comparison': {}, 'target_inputs': None})
    config = cli('pair-config', '--base-config', tmp_path / 'pair-base.json', '--pair', output,
                 '--output', tmp_path / 'inputs/pair-config.json')
    assert config['packages'][1]['package_sha256'] == receipt['ranks']['1']['model_index_sha256']
    _write_json(tmp_path / 'draft-base.json', {'hosts': [{'rank': r, 'finalization': {}} for r in (0, 1)],
                                               'target': {}})
    draft = cli('draft', '--base-draft', tmp_path / 'draft-base.json', '--pair', output,
                '--worker-stage', tmp_path / 'worker/rank1', '--worker-mem-total-bytes', MEM_TOTAL,
                '--output', tmp_path / 'inputs/draft.json')
    assert draft['target']['kernel_id'] == cs.KERNEL_ID
    release = {'kind': 'mirage.v41.nvfp4.pair-release',
               'identity': {'packages': [{}, {'build_id': 'b' * 64, 'package_sha256': 'c' * 64}],
                            'common': {'source': {}}}}
    _write_json(tmp_path / 'release.json', release)
    final = cli('finalize-config', '--release', tmp_path / 'release.json', '--pair', output,
                '--transfer-stage', tmp_path / 'transfer/rank1', '--worker-stage', tmp_path / 'worker/rank1',
                '--worker-mem-total-bytes', MEM_TOTAL, '--output', tmp_path / 'inputs/finalize.json')
    assert final['package']['inventory']['path'] == str(tmp_path / 'transfer/rank1' / colsplit.INVENTORY)
    result = subprocess.run([sys.executable, '-m', 'runtime.experiments.deepseek_v41.nvfp4.colsplit',
                             'pair-config', '--base-config', str(tmp_path / 'pair-base.json'), '--pair',
                             str(output), '--output', str(tmp_path / 'inputs/pair-config.json')],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 1 and 'overwrite' in result.stderr


@pytest.mark.parametrize('direct', (True, False))
@pytest.mark.parametrize('size', (0, 1, 4095, 4096, 4097, (64 << 20) + 12345))
def test_stream_copy_is_byte_exact_for_unaligned_tails(tmp_path, size, direct):
    import random
    source_path = tmp_path / 'source.bin'
    payload = random.Random(size).randbytes(size)
    source_path.write_bytes(payload)
    colsplit._copy_new(source_path, tmp_path / 'copy/out.bin', size=size, direct=direct)
    assert (tmp_path / 'copy/out.bin').read_bytes() == payload
    assert not (tmp_path / 'copy/.out.bin.partial').exists()
    with pytest.raises(MirageError, match='size differs'):
        colsplit._copy_new(source_path, tmp_path / 'other.bin', size=size + 1, direct=direct)
