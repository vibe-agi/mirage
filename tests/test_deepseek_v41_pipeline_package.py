"""Subset provenance is metadata-only; real copier fixtures have no model authority."""
import hashlib

from runtime.experiments.deepseek_v41.pipeline.package import copy_verified_extent


def test_subset_copies_only_selected_parent_bytes(tmp_path):
    payload = bytes(range(64))
    source, target = tmp_path / "parent.bin", tmp_path / "subset.bin"
    source.write_bytes(b"prefix" + payload + b"suffix")
    with source.open("rb") as src, target.open("wb") as dst:
        got = copy_verified_extent(src.fileno(), dst.fileno(), source_offset=6, length=64,
            expected_sha256=hashlib.sha256(payload).hexdigest())
    assert target.read_bytes() == payload
    assert got == hashlib.sha256(payload).hexdigest()

import os
from pathlib import Path
import pytest
from mirage.errors import MirageError
from runtime.experiments.deepseek_v41.pipeline import package


def test_copy_rejects_wrong_expected_hash(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.write_bytes(b'payload')
    with source.open('rb') as src, target.open('wb') as dst:
        with pytest.raises(MirageError, match='inherited extent SHA-256'):
            copy_verified_extent(src.fileno(), dst.fileno(), source_offset=0, length=7,
                                 expected_sha256='0' * 64)


@pytest.mark.parametrize('fault', ['truncate', 'replace', 'modify'])
def test_copy_rejects_source_changed_during_read(tmp_path, monkeypatch, fault):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.write_bytes(b'payload')
    real = os.pread
    def change(fd, count, offset):
        value = real(fd, count, offset)
        if fault == 'truncate':
            source.write_bytes(b'')
        elif fault == 'replace':
            replacement = tmp_path / 'replacement'
            replacement.write_bytes(b'payload')
            replacement.replace(source)
        else:
            source.write_bytes(b'changed')
        return value
    monkeypatch.setattr(os, 'pread', change)
    with source.open('rb') as src, target.open('wb') as dst:
        with pytest.raises(MirageError, match='source identity changed'):
            copy_verified_extent(src.fileno(), dst.fileno(), source_offset=0, length=7,
                                 expected_sha256=hashlib.sha256(b'payload').hexdigest())


def test_copy_rejects_truncated_extent_before_read(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.write_bytes(b'abc')
    monkeypatch.setattr(os, 'pread', lambda *a: pytest.fail('invalid extent was read'))
    with source.open('rb') as src, target.open('wb') as dst:
        with pytest.raises(MirageError, match='truncated or invalid'):
            copy_verified_extent(src.fileno(), dst.fileno(), source_offset=1, length=3,
                                 expected_sha256='0' * 64)


def test_copy_handles_short_writes_and_bounded_reads(tmp_path, monkeypatch):
    payload = b'abcdefghijk'
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.write_bytes(b'!' + payload + b'?')
    real_read, real_write, reads = os.pread, os.write, []
    def read(fd, count, offset):
        reads.append((offset, count))
        return real_read(fd, count, offset)
    monkeypatch.setattr(package, '_COPY_BYTES', 4)
    monkeypatch.setattr(os, 'pread', read)
    monkeypatch.setattr(os, 'write', lambda fd, data: real_write(fd, data[:2]))
    with source.open('rb') as src, target.open('wb') as dst:
        copy_verified_extent(src.fileno(), dst.fileno(), source_offset=1, length=len(payload),
                             expected_sha256=hashlib.sha256(payload).hexdigest())
    assert reads == [(1, 4), (5, 4), (9, 3)]
    assert target.read_bytes() == payload


def test_copy_rejects_zero_write_and_alias(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.write_bytes(b'abc')
    with source.open('r+b') as src:
        with pytest.raises(MirageError, match='alias'):
            copy_verified_extent(src.fileno(), src.fileno(), source_offset=0, length=3,
                                 expected_sha256=hashlib.sha256(b'abc').hexdigest())
    monkeypatch.setattr(os, 'write', lambda *a: 0)
    with source.open('rb') as src, target.open('wb') as dst:
        with pytest.raises(MirageError, match='destination write'):
            copy_verified_extent(src.fileno(), dst.fileno(), source_offset=0, length=3,
                                 expected_sha256=hashlib.sha256(b'abc').hexdigest())


def test_tiny_fixture_cannot_claim_production_acceptance(tmp_path):
    from mirage.adapters.deepseek_v41_pipeline import stage_spec
    authority = tmp_path / 'acceptance.json'
    authority.write_text('{"schema_version":1,"kind":"tiny-test-fixture"}')
    with pytest.raises(MirageError, match='historical native destination acceptance'):
        package.plan_stage_subset(tmp_path, spec=stage_spec(0, 0), acceptance=authority)


def _tiny_layout():
    return {'extents': [{'kind': 'resident', 'view_id': 'tiny-selected',
        'parent_path': 'source.bin', 'parent_offset': 2, 'destination_path': 'selected.pack',
        'destination_offset': 0, 'length': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}],
        'pack_bytes': {'selected.pack': 8}}


def test_tiny_layout_copies_selected_source_once_and_verifies_destination_once(tmp_path, monkeypatch):
    parent, candidate = tmp_path / 'parent', tmp_path / 'candidate'
    parent.mkdir(); candidate.mkdir()
    (parent / 'source.bin').write_bytes(b'--abc--unselected')
    real, reads = os.pread, []
    def record(fd, length, offset):
        reads.append((os.fstat(fd).st_ino, offset, length))
        return real(fd, length, offset)
    monkeypatch.setattr(os, 'pread', record)
    pins = package._copy_layout(parent, candidate, _tiny_layout())
    assert (candidate / 'selected.pack').read_bytes() == b'abc' + bytes(5)
    assert reads == [( (parent / 'source.bin').stat().st_ino, 2, 3),
                     ( (candidate / 'selected.pack').stat().st_ino, 0, 3),
                     ( (candidate / 'selected.pack').stat().st_ino, 3, 5)]
    assert pins == {'selected.pack': {'bytes': 8,
        'sha256': hashlib.sha256(b'abc' + bytes(5)).hexdigest()}}


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'overlap', 'wrong_hash'])
def test_tiny_layout_rejects_missing_duplicate_and_bad_extents(tmp_path, fault):
    parent, candidate = tmp_path / 'parent', tmp_path / 'candidate'
    parent.mkdir(); candidate.mkdir()
    (parent / 'source.bin').write_bytes(b'--abc--')
    layout = _tiny_layout()
    if fault == 'missing':
        layout['extents'] = []
    elif fault == 'duplicate':
        layout['extents'] *= 2
    elif fault == 'overlap':
        layout['extents'].append(dict(layout['extents'][0], destination_offset=1))
    else:
        layout['extents'][0]['sha256'] = '0' * 64
    with pytest.raises(MirageError):
        package._copy_layout(parent, candidate, layout)


def test_tiny_layout_rejects_destination_collision_and_preserves_it(tmp_path):
    parent, candidate = tmp_path / 'parent', tmp_path / 'candidate'
    parent.mkdir(); candidate.mkdir()
    (parent / 'source.bin').write_bytes(b'--abc--')
    target = candidate / 'selected.pack'
    target.write_bytes(b'foreign')
    with pytest.raises(FileExistsError):
        package._copy_layout(parent, candidate, _tiny_layout())
    assert target.read_bytes() == b'foreign'


def test_destination_verification_rejects_changed_bytes_or_padding(tmp_path):
    for data in (b'xyz' + bytes(5), b'abc' + b'wrong'):
        (tmp_path / 'selected.pack').write_bytes(data)
        with pytest.raises(MirageError):
            package._verify_destinations(tmp_path, _tiny_layout())

from test_deepseek_v41_native_promotion import native_plans, native_metadata, september_metadata
from mirage.adapters.deepseek_v41_composition_profile import load_native_expert_layout, NATIVE_LAYOUT_SHA256
from mirage.adapters.deepseek_v41_pipeline import stage_spec


@pytest.fixture
def native_inventory(native_plans):
    """Production-shaped metadata only: no model files or acceptance are created."""
    def make(rank):
        plan, layout = native_plans[rank], load_native_expert_layout()
        views, cursor = [], 0
        for index, operand in enumerate(plan['resident_operands']):
            views.append({k: v for k, v in operand.items() if k != 'bytes'})
            views[-1].update(offset=cursor, length=operand['bytes'], alignment=4096,
                             sha256=f'{index:064x}', sources=[], source_set_sha256='0' * 64)
            cursor = (cursor + operand['bytes'] + 4095) // 4096 * 4096
        blocks = []
        for layer in range(40):
            for expert in range(rank * 192, (rank + 1) * 192):
                blocks.append({'layer_id': layer, 'expert_id': expert,
                    'pack_offset': len(blocks) * layout.block_bytes, 'stored_bytes': layout.block_bytes,
                    'useful_bytes': layout.block_bytes, 'padding_bytes': 0, 'sha256': 'f' * 64,
                    'tensors': [v.to_dict() for v in layout.views]})
        root = {'identity': plan['identity'], 'plan': {'relative_path': 'plan.json'},
            'resident': {'relative_path': 'resident/index.json'},
            'experts': [{'relative_path': f'experts/rank{rank}/index.json'}], 'totals': {},
            'artifacts': [{'artifact_id': 'engram.index', 'relative_path': 'artifacts/engram.json',
                'bytes': 12, 'sha256': 'e' * 64}] if rank == 0 else []}
        return {'model/model.index.json': root, 'model/plan.json': plan,
            'model/resident/index.json': {'views': views, 'alignment': 4096, 'pack_bytes': cursor},
            f'model/experts/rank{rank}/index.json': {'blocks': blocks,
                'pack_bytes': len(blocks) * layout.block_bytes}}
    return make


@pytest.mark.parametrize('stage,rank', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_native_inventory_keeps_3840_whole_global_blocks_and_patch_halves(native_inventory, stage, rank, monkeypatch):
    documents = native_inventory(rank)
    monkeypatch.setattr(os, 'pread', lambda *a: pytest.fail('metadata selection read a payload'))
    layout = package._select_subset(documents, spec=stage_spec(stage, rank))
    experts = [e for e in layout['extents'] if e['kind'] == 'expert']
    assert [(e['layer_id'], e['expert_id']) for e in experts] == [
        (layer, expert) for layer in range(stage * 20, (stage + 1) * 20)
        for expert in range(rank * 192, (rank + 1) * 192)]
    assert len(experts) == 3840
    assert {e['length'] for e in experts} == {18_800_640}
    assert layout['pack_bytes'][f'model/experts/rank{rank}/experts.pack'] == 3840 * 18_800_640
    assert experts[0]['parent_offset'] == stage * 3840 * 18_800_640
    assert experts[0]['destination_offset'] == 0
    assert load_native_expert_layout().layout_sha256 == NATIVE_LAYOUT_SHA256
    plan = layout['documents']['model/plan.json']
    assert {e['view_id'] for e in layout['extents'] if e['kind'] == 'resident'} == {
        v['view_id'] for v in plan['resident_operands']}
    selected_patch = {e['view_id'] for e in layout['extents'] if e['kind'] == 'resident' and
        '.attn.wo_b.' in e['view_id'] and 10 <= int(e['view_id'].split('.')[2]) < 36}
    assert selected_patch == {f'resident.layers.{layer}.attn.wo_b.{suffix}.rank{rank}'
        for layer in (range(10, 20) if stage == 0 else range(20, 36))
        for suffix in ('weight', 'scale')}
    assert bool([e for e in layout['extents'] if e['kind'] == 'artifact']) == (stage == 0 and rank == 0)
    inherited = {v['view_id']: v for v in documents['model/resident/index.json']['views']}
    for view in layout['documents']['model/resident/index.json']['views']:
        assert {k: v for k, v in view.items() if k != 'offset'} == {
            k: v for k, v in inherited[view['view_id']].items() if k != 'offset'}


@pytest.mark.parametrize('fault', ['missing_expert', 'duplicate_expert', 'foreign_expert',
                                  'missing_view', 'duplicate_view', 'missing_hash'])
def test_native_inventory_fails_closed_on_missing_duplicate_or_unauthenticated_extent(native_inventory, fault):
    documents = native_inventory(0)
    expert = documents['model/experts/rank0/index.json']['blocks']
    views = documents['model/resident/index.json']['views']
    if fault == 'missing_expert':
        expert.pop(0)
    elif fault == 'duplicate_expert':
        expert[0] = expert[1]
    elif fault == 'foreign_expert':
        expert[0]['expert_id'] = 383
    elif fault == 'missing_view':
        views.pop(0)
    elif fault == 'duplicate_view':
        views.insert(0, views[0])
    else:
        expert[0].pop('sha256')
    with pytest.raises((MirageError, KeyError)):
        package._select_subset(documents, spec=stage_spec(0, 0))


def test_public_planning_never_reads_payloads(native_inventory, tmp_path, monkeypatch):
    docs = native_inventory(0)
    history = {'composition_sha256': 'a' * 64, 'source_lock_sha256': 'b' * 64,
               'overlay_manifest_sha256': 'c' * 64, 'runtime_binding': 'historical-only-not-admitted'}
    monkeypatch.setattr(package, '_parent_authority', lambda *a: (docs, history))
    monkeypatch.setattr(os, 'pread', lambda *a: pytest.fail('planning opened payload bytes'))
    layout = package.plan_stage_subset(tmp_path, spec=stage_spec(1, 0), acceptance=tmp_path/'absent')
    assert layout['historical_parent'] == history
    assert layout['kernel_layout_sha256'] == NATIVE_LAYOUT_SHA256
    assert len([e for e in layout['extents'] if e['kind'] == 'expert']) == 3840


def test_failed_subset_build_removes_only_owned_temporary_directory(tmp_path):
    output = tmp_path / 'subset'
    unrelated = tmp_path / '.subset.other-owner'
    unrelated.mkdir(); (unrelated / 'keep').write_bytes(b'foreign')
    def fail(candidate):
        package._put(candidate / 'partial', b'partial')
        raise MirageError('injected copy failure')
    with pytest.raises(MirageError, match='injected copy failure'):
        package._publish_subset(output, fail)
    assert not output.exists()
    assert set(tmp_path.iterdir()) == {unrelated}
    assert (unrelated / 'keep').read_bytes() == b'foreign'


def test_subset_publication_collision_preserves_foreign_output(tmp_path):
    output = tmp_path / 'subset'
    output.mkdir(); (output / 'keep').write_bytes(b'foreign')
    with pytest.raises(MirageError, match='existing output'):
        package._publish_subset(output, lambda p: pytest.fail('build entered on collision'))
    assert (output / 'keep').read_bytes() == b'foreign'


def test_replaced_temporary_directory_is_not_removed_on_failure(tmp_path):
    output, saved = tmp_path / 'subset', tmp_path / 'saved-owner'
    foreign_paths = []
    def swap(candidate):
        candidate.rename(saved)
        candidate.mkdir()
        (candidate / 'foreign').write_bytes(b'keep')
        foreign_paths.append(candidate)
        raise MirageError('replacement injected')
    with pytest.raises(MirageError, match='replacement injected'):
        package._publish_subset(output, swap)
    assert saved.is_dir()
    assert (foreign_paths[0] / 'foreign').read_bytes() == b'keep'


def test_linux_atomic_subset_publication_and_racing_collision(tmp_path):
    import sys
    if sys.platform != 'linux':
        pytest.skip('real renameat2 no-replace publication requires Linux verification')
    output = tmp_path / 'subset'
    def build(candidate):
        package._put(candidate / 'owned', b'new')
        return {'tiny': True}
    assert package._publish_subset(output, build) == {'tiny': True}
    assert (output / 'owned').read_bytes() == b'new'
    output2 = tmp_path / 'subset2'
    def race(candidate):
        package._put(candidate / 'owned', b'new')
        output2.mkdir(); (output2 / 'foreign').write_bytes(b'keep')
    with pytest.raises(MirageError, match='appeared'):
        package._publish_subset(output2, race)
    assert (output2 / 'foreign').read_bytes() == b'keep'
    assert not list(tmp_path.glob('.subset2.*'))


def test_historical_receipt_reconstruction_requires_original_byte_pin():
    """Receipt reconstruction inputs are not a production acceptance fixture."""
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    pins = {n: {'bytes': 1, 'sha256': '1' * 64} for n in native_composition_files(patched=True)}
    replacement = {'sha256': '4' * 64, 'transform': 'historical-transform', 'manifest_sha256': '5' * 64}
    expected = {'schema_version': 1, 'kind': 'mirage.v41-composition-receipt',
        'composition_sha256': '2' * 64, 'source_lock_sha256': '3' * 64, 'tp_rank': 0,
        'model_index_sha256': '1' * 64,
        'files': {n: '1' * 64 for n in sorted(native_composition_files(patched=True))},
        'replacement': replacement}
    payload = package._bytes(expected)
    pins['composition-receipt.json'] = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
    anchor = {'rank': 0, 'documents': pins}
    kwargs = {'composition_sha256': '2' * 64, 'source_lock_sha256': '3' * 64, 'replacement': replacement}
    assert package._historical_composition_receipt(anchor, **kwargs) == expected
    pins['binding.json']['sha256'] = '9' * 64
    with pytest.raises(MirageError, match='authenticated historical composition receipt'):
        package._historical_composition_receipt(anchor, **kwargs)


def test_metadata_rejects_duplicate_json_fields(tmp_path):
    p = tmp_path / 'metadata.json'
    p.write_bytes(b'{"schema_version":1,"schema_version":2}')
    with pytest.raises(MirageError, match='duplicate JSON'):
        package._read_metadata(p)


def test_subset_verifier_rejects_non_strict_receipt_before_authority_io(tmp_path):
    p = tmp_path / 'subset-receipt.json'
    p.write_bytes(package._bytes({'schema_version': True, 'kind': package.RECEIPT_KIND}))
    with pytest.raises(MirageError, match='unsupported subset receipt schema'):
        package.verify_stage_subset(tmp_path, acceptance=tmp_path / 'absent-acceptance')


def test_copy_layout_checks_source_path_identity_between_extents(tmp_path, monkeypatch):
    parent, candidate = tmp_path / 'parent', tmp_path / 'candidate'
    parent.mkdir(); candidate.mkdir()
    source = parent / 'source.bin'
    source.write_bytes(b'--abc--')
    layout = _tiny_layout()
    layout['extents'].append(dict(layout['extents'][0], destination_offset=3))
    real = package.copy_verified_extent
    def swap(*a, **kw):
        result = real(*a, **kw)
        old = parent / 'old.bin'
        source.rename(old)
        source.write_bytes(b'--abc--')
        return result
    monkeypatch.setattr(package, 'copy_verified_extent', swap)
    with pytest.raises(MirageError, match='parent path or identity changed'):
        package._copy_layout(parent, candidate, layout)


def test_platform_without_renameat2_fails_and_cleans_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(package.ctypes, 'CDLL', lambda *a, **k: object())
    with pytest.raises(MirageError, match='requires Linux renameat2'):
        package._publish_subset(tmp_path / 'subset', lambda p: package._put(p / 'data', b'tiny'))
    assert not list(tmp_path.iterdir())


def test_new_destination_metadata_pins_join_independent_generic_verifier(tmp_path):
    """Tiny package has generic fixture identity and no production acceptance."""
    import copy
    from test_model_package import _build_package
    from mirage.model_package import verify_model_package
    parent, candidate = tmp_path / 'parent', tmp_path / 'new'
    built = _build_package(parent / 'model')
    candidate.mkdir()
    plan = copy.deepcopy(built['plan'])
    old_ports = plan['outputs']
    plan.update(schema_version=2, outputs=[{'name': name, 'buffer_id': old_ports[key]}
        for name, key in [('hidden', 'final_hidden_buffer'), ('logits', 'logits_buffer'),
                          ('token', 'greedy_token_buffer')]])
    root = copy.deepcopy(built['model'])
    documents = {'model/model.index.json': root, 'model/plan.json': plan,
        'model/resident/index.json': copy.deepcopy(built['resident']),
        'model/experts/node-a/index.json': copy.deepcopy(built['expert'])}
    extents = []
    for view in built['resident']['views']:
        extents.append({'kind': 'resident', 'view_id': view['view_id'],
            'parent_path': 'model/resident/resident.pack', 'parent_offset': view['offset'],
            'destination_path': 'model/resident/resident.pack', 'destination_offset': view['offset'],
            'length': view['length'], 'sha256': view['sha256']})
    for block in built['expert']['blocks']:
        extents.append({'kind': 'expert', 'layer_id': block['layer_id'], 'expert_id': block['expert_id'],
            'parent_path': 'model/experts/node-a/experts.pack', 'parent_offset': block['pack_offset'],
            'destination_path': 'model/experts/node-a/experts.pack', 'destination_offset': block['pack_offset'],
            'length': block['stored_bytes'], 'sha256': block['sha256']})
    layout = {'documents': documents, 'extents': extents,
        'pack_bytes': {'model/resident/resident.pack': 16, 'model/experts/node-a/experts.pack': 16}}
    pins = package._copy_layout(parent, candidate, layout)
    finalized = package._final_documents(layout, pins)
    for name, value in finalized.items():
        package._put(candidate / name, package._bytes(value))
    verify_model_package(candidate / 'model', payload_hashes=False)
    assert finalized['model/model.index.json']['plan']['index_sha256'] != built['model']['plan']['index_sha256']
    assert documents['model/resident/index.json']['plan_sha256'] == built['resident']['plan_sha256']
    assert (candidate / 'model/resident/resident.pack').stat().st_mode & 0o222 == 0


def test_selection_retains_authenticated_parent_physical_coordinates(native_inventory):
    documents = native_inventory(0)
    blocks = documents['model/experts/rank0/index.json']['blocks']
    blocks[0]['pack_offset'], blocks[1]['pack_offset'] = blocks[1]['pack_offset'], blocks[0]['pack_offset']
    selected = package._select_subset(documents, spec=stage_spec(0, 0))
    extents = [e for e in selected['extents'] if e['kind'] == 'expert']
    assert [(e['parent_offset'], e['destination_offset']) for e in extents[:2]] == [
        (18_800_640, 0), (0, 18_800_640)]


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('fault', ['replacement', 'insertion', 'directory_replacement'])
def test_failed_publication_preserves_foreign_descendants(tmp_path, nested, fault):
    output = tmp_path / 'subset'
    foreign = tmp_path / 'foreign-file'
    foreign.write_bytes(b'foreign bytes')
    candidates = []
    def fail(candidate):
        candidates.append(candidate)
        directory = candidate / 'nested' if nested else candidate
        package._put(directory / 'owned.bin', b'owned bytes')
        package._put(directory / 'other-owned.bin', b'partial owned bytes')
        if fault == 'replacement':
            foreign.replace(directory / 'owned.bin')
        elif fault == 'insertion':
            foreign.replace(directory / 'inserted.bin')
        else:
            owned_directory = directory / 'subtree'
            package._put(owned_directory / 'owned.bin', b'owned nested bytes')
            owned_directory.rename(tmp_path / 'moved-owned-subtree')
            owned_directory.mkdir()
            foreign.replace(owned_directory / 'foreign.bin')
        raise MirageError('injected failure after foreign substitution')
    with pytest.raises(MirageError, match='injected failure'):
        package._publish_subset(output, fail)
    candidate = candidates[0]
    directory = candidate / 'nested' if nested else candidate
    surviving = (directory / 'owned.bin' if fault == 'replacement' else
                 directory / 'inserted.bin' if fault == 'insertion' else
                 directory / 'subtree' / 'foreign.bin')
    assert surviving.read_bytes() == b'foreign bytes'
    assert not (directory / 'other-owned.bin').exists()
    assert not output.exists()


def test_failure_during_extent_copy_preserves_foreign_destination_replacement(tmp_path, monkeypatch):
    parent = tmp_path / 'parent'
    parent.mkdir(); (parent / 'source.bin').write_bytes(b'--abc--')
    foreign = tmp_path / 'foreign-file'
    foreign.write_bytes(b'foreign pack')
    candidates = []
    def build(candidate):
        candidates.append(candidate)
        package._put(candidate / 'owned-metadata', b'owned')
        def interrupted_copy(source_fd, destination_fd, **kwargs):
            os.write(destination_fd, b'partial')
            foreign.replace(candidate / 'selected.pack')
            raise MirageError('injected failure during extent copy')
        monkeypatch.setattr(package, 'copy_verified_extent', interrupted_copy)
        package._copy_layout(parent, candidate, _tiny_layout())
    with pytest.raises(MirageError, match='failure during extent copy'):
        package._publish_subset(tmp_path / 'subset', build)
    assert (candidates[0] / 'selected.pack').read_bytes() == b'foreign pack'
    assert not (candidates[0] / 'owned-metadata').exists()


def test_failed_owned_nested_build_removes_its_recorded_descendants(tmp_path):
    def fail(candidate):
        package._put(candidate / 'deep' / 'nested' / 'owned.bin', b'owned bytes')
        raise MirageError('injected nested build failure')
    with pytest.raises(MirageError, match='nested build failure'):
        package._publish_subset(tmp_path / 'subset', fail)
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize('fault', ['none', 'replace', 'modify', 'collision', 'during_binding_write', 'after_binding_link', 'during_receipt_write', 'published_receipt_mutation', 'published_receipt_same_size', 'published_receipt_timestamp'])
def test_same_pass_local_binding_has_no_extra_payload_reads(tmp_path, monkeypatch, fault):
    """Generic tiny package, never a native payload acceptance."""
    from test_model_package import _build_package
    from mirage.model_package import describe_model_package_files
    from mirage.model_binding import load_model_binding_receipt, validate_model_binding
    root = tmp_path / 'stage'
    _build_package(root / 'model')
    contracts = describe_model_package_files(root / 'model')
    layout = {'extents': [], 'pack_bytes': {}}
    for contract in contracts:
        if contract.role not in ('resident-pack', 'expert-pack'): continue
        name = 'model/' + contract.relative_path
        layout['pack_bytes'][name] = contract.bytes
        layout['extents'].append(dict(kind='resident', view_id=contract.file_id,
            parent_path=name, parent_offset=0, destination_path=name, destination_offset=0,
            length=contract.bytes, sha256=contract.sha256))
    identities, retained = {}, {}
    try:
        pins = package._verify_destinations(root, layout, identities=identities, retained_fds=retained)
        selected = root / 'model/resident/resident.pack'
        if fault == 'replace':
            selected.unlink(); selected.write_bytes(bytes(16))
        elif fault == 'modify': selected.write_bytes(bytes(16))
        output = tmp_path / 'binding.json'
        if fault == 'collision': output.write_bytes(b'foreign')
        if fault == 'during_binding_write':
            original_write = package._write
            def change_during_write(fd, payload):
                original_write(fd, payload)
                selected.write_bytes(bytes(16))
            monkeypatch.setattr(package, '_write', change_during_write)
        if fault == 'after_binding_link':
            original_link = os.link
            def change_after_link(src, dst, **kw):
                original_link(src, dst, **kw)
                selected.write_bytes(bytes(16))
            monkeypatch.setattr(os, 'link', change_after_link)
        if fault == 'during_receipt_write':
            original_write = package._write
            def corrupt_receipt_write(fd, payload):
                original_write(fd, payload)
                os.pwrite(fd, b'X' * len(payload), 0)  # Same inode and size.
            monkeypatch.setattr(package, '_write', corrupt_receipt_write)
        if fault == 'published_receipt_mutation':
            original_link = os.link
            def corrupt_published_receipt(src, dst, **kw):
                original_link(src, dst, **kw)
                output.chmod(0o644)
                output.write_bytes(b'corrupted local binding')
            monkeypatch.setattr(os, 'link', corrupt_published_receipt)
        if fault in ('published_receipt_same_size', 'published_receipt_timestamp'):
            original_link = os.link
            def change_published_receipt_metadata(src, dst, **kw):
                original_link(src, dst, **kw)
                before = output.stat()
                if fault == 'published_receipt_same_size':
                    output.chmod(0o644)
                    output.write_bytes(b'X' * before.st_size)
                    output.chmod(0o444)
                    os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
                else:
                    os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
            monkeypatch.setattr(os, 'link', change_published_receipt_metadata)
        original = os.pread
        payload_inodes = {os.fstat(fd).st_ino for fd in retained.values()}
        def no_payload(fd, *args):
            assert os.fstat(fd).st_ino not in payload_inodes, 'binding reread a verified payload'
            return original(fd, *args)
        monkeypatch.setattr(os, 'pread', no_payload)
        if fault == 'none':
            package._bind_verified_subset(root, output, pins, identities, retained)
            binding = load_model_binding_receipt(output)
            assert binding.content_verified is True
            validate_model_binding(root / 'model', binding, expected_model_index_sha256=contracts[0].sha256)
        else:
            with pytest.raises((MirageError, FileExistsError)):
                package._bind_verified_subset(root, output, pins, identities, retained)
            if fault == 'collision': assert output.read_bytes() == b'foreign'
            else: assert not output.exists()
    finally:
        for fd in retained.values(): os.close(fd)

@pytest.mark.parametrize('fault', ['none', 'after_verification', 'binding_publication'])
def test_linux_generic_publication_then_same_pass_binding(tmp_path, monkeypatch, fault):
    """Exercise real publication ordering with generic bytes and no native approval."""
    import ctypes
    if getattr(ctypes.CDLL(None), 'renameat2', None) is None:
        pytest.skip('Linux renameat2 publication gate')
    from test_model_package import _build_package
    from mirage.model_package import describe_model_package_files
    from mirage.model_binding import load_model_binding_receipt, validate_model_binding
    output, binding = tmp_path/'stage', tmp_path/'binding.json'
    retained, identities, pins = {}, {}, {}
    def build(candidate):
        _build_package(candidate/'model')
        contracts = describe_model_package_files(candidate/'model')
        layout = {'pack_bytes': {}, 'extents': []}
        for contract in contracts:
            if contract.role not in ('resident-pack', 'expert-pack'): continue
            name = 'model/'+contract.relative_path
            # Match the real materializer: chmod/fsync precede byte verification.
            os.chmod(candidate/name, 0o444)
            layout['pack_bytes'][name] = contract.bytes
            layout['extents'].append(dict(kind='resident', view_id=contract.file_id,
                parent_path=name, parent_offset=0, destination_path=name, destination_offset=0,
                length=contract.bytes, sha256=contract.sha256))
        pins.update(package._verify_destinations(candidate, layout, identities=identities, retained_fds=retained))
        return contracts[0].sha256
    try:
        root_sha = package._publish_subset(output, build)
        if fault == 'after_verification':
            path = output/'model/resident/resident.pack'
            os.chmod(path, 0o644); path.write_bytes(bytes(16))
        if fault == 'binding_publication':
            original = os.link
            def collision(src, dst, **kw):
                binding.write_bytes(b'foreign')
                return original(src, dst, **kw)
            monkeypatch.setattr(os, 'link', collision)
        if fault == 'none':
            package._bind_verified_subset(output, binding, pins, identities, retained)
            validate_model_binding(output/'model', load_model_binding_receipt(binding), expected_model_index_sha256=root_sha)
        else:
            with pytest.raises((MirageError, FileExistsError)):
                package._bind_verified_subset(output, binding, pins, identities, retained)
            if fault == 'binding_publication': assert binding.read_bytes() == b'foreign'
            else: assert not binding.exists()
        assert output.is_dir()  # Published immutable package survives binding failure.
    finally:
        for fd in retained.values(): os.close(fd)

def test_binding_publication_preserves_replaced_temporary_record(tmp_path, monkeypatch):
    from test_model_package import _build_package
    from mirage.model_package import describe_model_package_files
    root = tmp_path/'stage'; _build_package(root/'model')
    layout = {'pack_bytes': {}, 'extents': []}
    for c in describe_model_package_files(root/'model'):
        if c.role not in ('resident-pack','expert-pack'): continue
        name='model/'+c.relative_path; layout['pack_bytes'][name]=c.bytes
        layout['extents'].append(dict(kind='resident',view_id=c.file_id,parent_path=name,
            parent_offset=0,destination_path=name,destination_offset=0,length=c.bytes,sha256=c.sha256))
    identities, retained = {}, {}
    pins=package._verify_destinations(root,layout,identities=identities,retained_fds=retained)
    original=package.tempfile.mkstemp
    replaced=[]
    def replace_temporary(*args, **kwargs):
        fd,name=original(*args,**kwargs)
        path=Path(name); path.rename(tmp_path/'moved-owned-binding')
        path.write_bytes(b'foreign binding temporary'); replaced.append(path)
        return fd,name
    monkeypatch.setattr(package.tempfile,'mkstemp',replace_temporary)
    try:
        with pytest.raises(MirageError):
            package._bind_verified_subset(root,tmp_path/'binding.json',pins,identities,retained)
        assert replaced[0].read_bytes()==b'foreign binding temporary'
        assert not (tmp_path/'binding.json').exists()
    finally:
        for fd in retained.values(): os.close(fd)
