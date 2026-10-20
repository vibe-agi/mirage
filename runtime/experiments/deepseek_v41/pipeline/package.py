"""New immutable subsets of historically accepted, already patched native bytes.

An explicitly supplied destination acceptance is the historical trust anchor.
Its current runtime binding is never admitted here. The inherited metadata
hashes authorize selected extents; construction compares those hashes while
copying, without scanning unrelated parent payloads.
"""
from __future__ import annotations

import copy
import ctypes
import errno
import hashlib
import json
import os
import re
import stat
import tempfile
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path

from mirage.errors import MirageError
from mirage.io_reader import LocalFileIdentity
from mirage.model_package import describe_model_package_files, verify_model_package
from mirage.model_binding import ModelBindingFile, ModelLocalBindingReceipt, MODEL_BINDING_KIND_V1
from mirage.adapters.deepseek_v41_pipeline import (
    PIPELINE_EXECUTION_PROFILE, StageSpec, derive_stage_plan,
)
from mirage.adapters.deepseek_v41_composition_profile import (
    NATIVE_1017_PROFILE, NATIVE_LAYOUT_SHA256, load_native_expert_layout,
)

RECEIPT_KIND = 'mirage.v41.pipeline-subset-receipt'
_COPY_BYTES = 1024 * 1024
_COMPILER = 'mirage.deepseek_v41.pipeline_subset.v1'
_OWNED_ARTIFACTS = ContextVar('pipeline_subset_owned_artifacts', default=None)


def _require(condition, message):
    if not condition:
        raise MirageError('pipeline subset: ' + message)


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None,
             'authenticated expected SHA-256 absent or invalid')
    return value


def _bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def _path(root, name):
    _require(isinstance(name, str) and name and not Path(name).is_absolute() and
             all(part not in ('..', '.') for part in name.split('/')), 'unsafe relative path')
    path = Path(root) / name
    _require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink path forbidden')
    return path


def _ordinary_absolute(path):
    path = Path(path).absolute()
    _require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink path forbidden')
    return Path(os.path.abspath(path))


def _identity(fd):
    info = os.fstat(fd)
    _require(stat.S_ISREG(info.st_mode), 'extent file is not ordinary')
    return LocalFileIdentity.from_stat(info)


class _OwnedArtifacts:
    """Retain created inodes; unknown/replaced descendants never become owned."""
    def __init__(self, root, root_fd):
        self.root = root
        self.descriptors = {}
        self.record(root, root_fd)

    def record(self, path, fd):
        path = Path(path)
        if path == self.root or self.root in path.parents:
            previous = self.descriptors.get(path)
            self.descriptors[path] = os.dup(fd)
            if previous is not None:
                os.close(previous)

    def _matches(self, path, info):
        fd = self.descriptors.get(path)
        if fd is None:
            return False
        owned = os.fstat(fd)
        return (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)) == (
            owned.st_dev, owned.st_ino, stat.S_IFMT(owned.st_mode))

    def cleanup(self, parent_fd):
        # Remove only explicitly recorded entries, deepest first. Retained FDs
        # prevent inode reuse, and parent FDs avoid following replaced paths.
        for path in sorted(self.descriptors, key=lambda p: len(p.parts), reverse=True):
            ancestors = [p for p in path.parents if p == self.root or self.root in p.parents]
            try:
                if any(not self._matches(p, p.lstat()) for p in ancestors):
                    continue
                directory_fd = parent_fd if path == self.root else self.descriptors.get(path.parent)
                if directory_fd is None:
                    continue
                info = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
                if not self._matches(path, info):
                    continue
                if stat.S_ISDIR(info.st_mode):
                    os.rmdir(path.name, dir_fd=directory_fd)
                else:
                    os.unlink(path.name, dir_fd=directory_fd)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ENOTEMPTY, errno.EEXIST):
                    raise
                # Foreign children keep their containing directories alive.

    def close(self):
        for fd in self.descriptors.values():
            os.close(fd)


def _mkdir_owned(path):
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        return
    _mkdir_owned(path.parent)
    try:
        path.mkdir()
    except FileExistsError:
        _require(path.is_dir() and not path.is_symlink(), 'unsafe destination directory')
        return  # An existing directory is never claimed as ours.
    owner = _OWNED_ARTIFACTS.get()
    if owner is not None:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            owner.record(path, fd)
        finally:
            os.close(fd)


def _open(path, flags=os.O_RDONLY):
    _require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink path forbidden')
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        _identity(fd)
        owner = _OWNED_ARTIFACTS.get()
        if owner is not None and flags & os.O_CREAT and flags & os.O_EXCL:
            owner.record(path, fd)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _write(fd, payload):
    remaining = memoryview(payload)
    while remaining:
        count = os.write(fd, remaining)
        _require(0 < count <= len(remaining), 'short or invalid destination write')
        remaining = remaining[count:]


def copy_verified_extent(source_fd, destination_fd, *, source_offset, length,
                         expected_sha256) -> str:
    """Read exactly one inherited extent in bounded chunks, hashing while copying."""
    _sha(expected_sha256)
    source = _identity(source_fd)
    destination = _identity(destination_fd)
    _require((source.device, source.inode) != (destination.device, destination.inode),
             'source and destination alias')
    _require(type(source_offset) is int and source_offset >= 0 and
             type(length) is int and length > 0 and source_offset + length <= source.size,
             'source extent truncated or invalid')
    digest = hashlib.sha256()
    cursor = 0
    while cursor < length:
        payload = os.pread(source_fd, min(_COPY_BYTES, length - cursor), source_offset + cursor)
        _require(bool(payload), 'source extent truncated')
        digest.update(payload)
        _write(destination_fd, payload)
        cursor += len(payload)
    _require(_identity(source_fd) == source, 'source identity changed during copy')
    after = _identity(destination_fd)
    _require((after.device, after.inode) == (destination.device, destination.inode),
             'destination identity changed during copy')
    observed = digest.hexdigest()
    _require(observed == expected_sha256, 'inherited extent SHA-256 differs')
    return observed


def _read_metadata(path, expected=None):
    fd = _open(path)
    try:
        before = _identity(fd)
        _require(before.size <= 256 * 1024 * 1024, 'metadata exceeds bounded capacity')
        payload = bytearray()
        while len(payload) < before.size:
            part = os.read(fd, min(_COPY_BYTES, before.size - len(payload)))
            _require(bool(part), 'metadata truncated')
            payload.extend(part)
        _require(_identity(fd) == before and LocalFileIdentity.from_stat(path.stat()) == before,
                 'metadata identity changed')
    finally:
        os.close(fd)
    pin = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
    if expected is not None:
        _require(type(expected) is dict and set(expected) == {'bytes', 'sha256'} and
                 type(expected['bytes']) is int and expected['bytes'] > 0, 'invalid metadata pin')
        _sha(expected['sha256'])
        _require(pin == expected, 'historical metadata pin differs: ' + str(path.name))
    try:
        def unique(pairs):
            result = {}
            for key, value in pairs:
                _require(key not in result, 'duplicate JSON metadata field')
                result[key] = value
            return result
        document = json.loads(payload, object_pairs_hook=unique)
    except MirageError:
        raise
    except (ValueError, UnicodeError) as exc:
        raise MirageError('pipeline subset: malformed JSON metadata') from exc
    return document, pin


def _historical_composition_receipt(accepted, *, composition_sha256, source_lock_sha256, replacement):
    """Reconstruct historical bytes only if the original acceptance authenticates them."""
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    pins = accepted['documents']
    receipt = {'schema_version': 1, 'kind': 'mirage.v41-composition-receipt',
        'composition_sha256': composition_sha256, 'source_lock_sha256': source_lock_sha256,
        'tp_rank': accepted['rank'], 'model_index_sha256': pins['model/model.index.json']['sha256'],
        'files': {n: pins[n]['sha256'] for n in sorted(native_composition_files(patched=True))},
        'replacement': replacement}
    payload = _bytes(receipt)
    _require({'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()} ==
             pins['composition-receipt.json'],
             'matching authenticated historical composition receipt bytes required')
    return receipt


def _parent_authority(parent, spec, acceptance):
    """Authenticate metadata through historical receipt/root child pins only."""
    from mirage.model_composition import parse_composition_lock
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    from runtime.experiments.deepseek_v41.nvfp4.prepare import (
        _native_package_provenance, _native_overlay_context,
    )
    accepted, acceptance_pin = _read_metadata(acceptance)
    _require(type(accepted) is dict and type(accepted.get('schema_version')) is int and
             accepted['schema_version'] == 1 and
             accepted.get('kind') == 'mirage.v41.native.destination-acceptance' and
             type(accepted.get('rank')) is int and accepted['rank'] == spec.tp_rank,
             'historical native destination acceptance required')
    historical_names = (*native_composition_files(patched=True), 'model/plan.json',
                        'composition-lock.json', 'composition-receipt.json')
    # These files describe the old runtime adoption. Their authenticated pins
    # are retained, but current drifted files cannot stand in for historical bytes.
    runtime_only = {'activation.json', 'binding.json', 'memory-budget.json',
                    'runtime-profile.json', 'composition-receipt.json'}
    names = [name for name in historical_names if name not in runtime_only]
    documents, pins = {}, {}
    for name in names:
        expected = accepted.get('documents', {}).get(name)
        _require(type(expected) is dict and set(expected) == {'bytes', 'sha256'},
                 'acceptance metadata authority absent: ' + name)
        _sha(expected['sha256'])
        documents[name], pins[name] = _read_metadata(_path(parent, name), expected)
    composition = parse_composition_lock(documents['composition-lock.json'])
    _require(composition.recipe.architecture_profile == NATIVE_1017_PROFILE and
             composition.replacement is not None, 'selected patched native composition required')
    root = documents['model/model.index.json']
    root_sha = pins['model/model.index.json']['sha256']
    _require(accepted.get('package', {}).get('package_sha256') == root_sha,
             'acceptance root differs')
    _require(len(root['experts']) == 1, 'exactly one native expert pool required')
    for child in (root['plan'], root['resident'], *root['experts']):
        name = 'model/' + child['relative_path']
        document, pin = _read_metadata(_path(parent, name))
        _require(pin['sha256'] == _sha(child['index_sha256']), 'root child pin differs')
        if name in pins:
            _require(pin == pins[name], 'acceptance/root child join differs')
        documents[name], pins[name] = document, pin
    context = _native_overlay_context(parent, composition)
    _require(context is not None, 'selected patch manifest absent')
    # This reusable join checks producer, source lock, registered native ABI,
    # source/overlay identities and literal receipts, without runtime binding or
    # whole-pack validation. Do not call _native_stage_documents: its historical
    # stage_files checks may reopen old payloads.
    _native_package_provenance(parent, spec.tp_rank, documents, composition=composition,
                               composition_context=context)
    receipt = _historical_composition_receipt(accepted, composition_sha256=composition.composition_sha256,
        source_lock_sha256=composition.source.source_sha256, replacement={
            'sha256': composition.replacement.file.sha256, 'transform': composition.replacement.transform,
            'manifest_sha256': accepted['plan']['overlay_id']})
    documents['composition-receipt.json'] = receipt
    pins['composition-receipt.json'] = accepted['documents']['composition-receipt.json']
    manifest = documents['overlay-manifest.json']
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    replacement = {'sha256': composition.replacement.file.sha256,
        'transform': composition.replacement.transform, 'manifest_sha256': manifest_sha}
    _require(receipt['replacement'] == replacement, 'historical replacement receipt differs')
    _require(accepted.get('plan', {}).get('plan') == documents['model/plan.json'] and
             accepted['plan'].get('composition_sha256') == composition.composition_sha256 and
             accepted['plan'].get('source_lock_sha256') == composition.source.source_sha256,
             'historical acceptance plan/composition/source differs')
    verification = documents['overlay-verification.json']
    resident = documents['model/resident/index.json']
    _require(verification.get('payload_verified') is True and
             verification.get('model_index_sha256') == root_sha and
             verification.get('pack_sha256') == resident['pack_sha256'] and
             verification.get('tp_rank') == spec.tp_rank and
             verification.get('manifest_sha256') == manifest_sha,
             'historical already-patched byte verification absent')
    views = {v['view_id']: v for v in resident['views']}
    tensors = manifest['patch']['tensors']
    expected_names = {f'layers.{layer}.attn.wo_b.{suffix}' for layer in range(10, 36)
                      for suffix in ('weight', 'scale')}
    _require(len(tensors) == 52 and {t['name'] for t in tensors} == expected_names,
             'full selected patch inventory differs')
    for tensor in tensors:
        view = views.get(f"resident.{tensor['name']}.rank{spec.tp_rank}")
        _require(view is not None and view['sha256'] == tensor['rank_sha256'][spec.tp_rank] and
                 view['sources'] == [{'name': tensor['name'], 'shard': manifest['patch']['filename'],
                    'offset': tensor['offset'], 'length': tensor['length'], 'sha256': tensor['sha256']}],
                 'selected patch tensor source/hash differs')
    verify_model_package(parent / 'model', payload_hashes=False)
    return documents, {'acceptance': acceptance_pin, 'documents': pins,
        'historical_document_pins': {n: accepted['documents'][n] for n in historical_names},
        'composition_sha256': composition.composition_sha256,
        'source_lock_sha256': composition.source.source_sha256,
        'overlay_manifest_sha256': manifest_sha,
        'runtime_binding': 'historical-only-not-admitted'}


def _select_subset(documents, *, spec):
    """Pure inventory selection; never admits the authority of input metadata."""
    root = copy.deepcopy(documents['model/model.index.json'])
    plan = derive_stage_plan(documents['model/plan.json'], spec=spec)
    resident = copy.deepcopy(documents['model/resident/index.json'])
    expert_name = 'model/' + root['experts'][0]['relative_path']
    expert = copy.deepcopy(documents[expert_name])
    layout = load_native_expert_layout()
    _require(layout.layout_sha256 == NATIVE_LAYOUT_SHA256 and layout.block_bytes == 18800640,
             'registered native block layout differs')
    selected_ids = {v['view_id'] for v in plan['resident_operands']}
    views = [v for v in resident['views'] if v['view_id'] in selected_ids]
    _require(len(views) == len(selected_ids) and {v['view_id'] for v in views} == selected_ids,
             'missing or duplicate selected resident view')
    extents, cursor = [], 0
    resident_pack = 'model/resident/resident.pack'
    for view in views:
        _require(type(view['offset']) is int and view['offset'] >= 0 and
                 view['offset'] % resident['alignment'] == 0 and
                 type(view['length']) is int and view['length'] > 0 and
                 view['offset'] + view['length'] <= resident['pack_bytes'],
                 'selected resident source extent outside pack')
        extents.append({'kind': 'resident', 'view_id': view['view_id'],
            'parent_path': resident_pack, 'parent_offset': view['offset'],
            'destination_path': resident_pack, 'destination_offset': cursor,
            'length': view['length'], 'sha256': _sha(view['sha256'])})
        view['offset'] = cursor
        cursor = (cursor + view['length'] + resident['alignment'] - 1) // resident['alignment'] * resident['alignment']
    resident.update(views=views, identity=copy.deepcopy(plan['identity']), compiler_id=_COMPILER,
        pack_bytes=cursor, data_bytes=sum(v['length'] for v in views),
        padding_bytes=cursor - sum(v['length'] for v in views))
    resident.pop('pack_sha256', None)
    blocks = [b for b in expert['blocks'] if spec.layer_begin <= b['layer_id'] < spec.layer_end]
    owned = {(l, e) for l in range(spec.layer_begin, spec.layer_end)
             for e in range(192 * spec.tp_rank, 192 * (spec.tp_rank + 1))}
    _require(len(blocks) == 3840 and {(b['layer_id'], b['expert_id']) for b in blocks} == owned,
             'missing, duplicate or foreign expert coordinate')
    blocks.sort(key=lambda b: (b['layer_id'], b['expert_id']))
    expert_pack = str(Path(expert_name).parent / 'experts.pack')
    for index, block in enumerate(blocks):
        _require(type(block['pack_offset']) is int and block['pack_offset'] >= 0 and
                 block['pack_offset'] % layout.alignment == 0 and
                 block['pack_offset'] + layout.block_bytes <= expert['pack_bytes'],
                 'native parent expert block coordinates differ')
        _require(block['stored_bytes'] == block['useful_bytes'] == layout.block_bytes and
                 block['padding_bytes'] == 0 and len(block['tensors']) == len(layout.views),
                 'native whole expert block ABI differs')
        roles = {v['role']: v for v in block['tensors']}
        _require(len(roles) == len(layout.views) and all(
            v.role in roles and all(roles[v.role].get(k) == value for k, value in v.to_dict().items())
            for v in layout.views), 'native six-view expert layout differs')
        offset = index * layout.block_bytes
        extents.append({'kind': 'expert', 'layer_id': block['layer_id'], 'expert_id': block['expert_id'],
            'parent_path': expert_pack, 'parent_offset': block['pack_offset'],
            'destination_path': expert_pack, 'destination_offset': offset,
            'length': layout.block_bytes, 'sha256': _sha(block.get('sha256'))})
        block['pack_offset'] = offset
    for kind in ('resident', 'expert'):
        ranges = sorted((e['parent_offset'], e['parent_offset'] + e['length'])
                        for e in extents if e['kind'] == kind)
        _require(all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])),
                 'overlapping selected parent extents')
    expert.update(blocks=blocks, pack_bytes=len(blocks) * layout.block_bytes,
        data_bytes=len(blocks) * layout.block_bytes, padding_bytes=0, compiler_id=_COMPILER)
    expert.pop('pack_sha256', None)
    root.update(identity=copy.deepcopy(plan['identity']), compiler_id=_COMPILER)
    artifacts = root.get('artifacts', []) if spec.stage == 0 and spec.tp_rank == 0 else []
    if 'artifacts' in root:
        root['artifacts'] = artifacts
    for artifact in artifacts:
        name = 'model/' + artifact['relative_path']
        extents.append({'kind': 'artifact', 'artifact_id': artifact['artifact_id'],
            'parent_path': name, 'parent_offset': 0, 'destination_path': name,
            'destination_offset': 0, 'length': artifact['bytes'], 'sha256': _sha(artifact['sha256'])})
    root['totals'].update(resident_pack_bytes=resident['pack_bytes'],
        expert_pack_bytes=expert['pack_bytes'], expert_blocks=3840, expert_packages=1)
    return {'documents': {'model/model.index.json': root, 'model/plan.json': plan,
        'model/resident/index.json': resident, expert_name: expert},
        'extents': extents, 'pack_bytes': {resident_pack: resident['pack_bytes'], expert_pack: expert['pack_bytes']}}


def plan_stage_subset(parent: Path, *, spec: StageSpec, acceptance: Path) -> dict:
    """Plan selected extents using authenticated metadata; read no model payload."""
    parent, acceptance = _ordinary_absolute(parent), _ordinary_absolute(acceptance)
    # Also rejects non-StageSpec inputs before authority I/O.
    StageSpec(**asdict(spec))
    documents, historical = _parent_authority(parent, spec, acceptance)
    selected = _select_subset(documents, spec=spec)
    return {'schema_version': 1, 'kind': 'mirage.v41.pipeline-subset-plan',
        'execution_profile': PIPELINE_EXECUTION_PROFILE, 'stage_spec': asdict(spec),
        'kernel_layout_sha256': NATIVE_LAYOUT_SHA256, 'historical_parent': historical, **selected}


def _extent_groups(layout):
    groups = {name: [] for name in layout['pack_bytes']}
    keys = set()
    for extent in layout['extents']:
        name = extent['destination_path']
        _sha(extent['sha256'])
        _require(type(extent['length']) is int and extent['length'] > 0 and
                 type(extent['parent_offset']) is int and extent['parent_offset'] >= 0 and
                 type(extent['destination_offset']) is int and extent['destination_offset'] >= 0,
                 'invalid extent coordinates')
        key = (name, extent['destination_offset'])
        _require(key not in keys, 'duplicate destination extent')
        keys.add(key)
        if extent['kind'] == 'artifact':
            _require(name not in groups and extent['destination_offset'] == 0,
                     'duplicate artifact extent')
            groups[name] = []
        _require(name in groups, 'unregistered destination extent')
        groups[name].append(extent)
    for name, extents in groups.items():
        _require(bool(extents), 'missing destination extent')
        end = 0
        for extent in sorted(extents, key=lambda e: e['destination_offset']):
            _require(extent['destination_offset'] >= end, 'overlapping destination extent')
            end = extent['destination_offset'] + extent['length']
        size = layout['pack_bytes'].get(name, end)
        _require(type(size) is int and size >= end, 'destination extent outside pack')
    return groups


def _verify_destinations(stage, layout, *, identities=None, retained_fds=None):
    """One destination pass computes full new pack and inherited extent hashes."""
    pins = {}
    for name, extents in _extent_groups(layout).items():
        path = _path(stage, name)
        fd = _open(path)
        try:
            before = _identity(fd)
            ordered = sorted(extents, key=lambda e: e['destination_offset'])
            end = ordered[-1]['destination_offset'] + ordered[-1]['length']
            size = layout['pack_bytes'].get(name, end)
            _require(before.size == size, 'destination size differs')
            full = hashlib.sha256()
            cursor = 0
            segments = []
            for extent in ordered:
                if extent['destination_offset'] > cursor:
                    segments.append((cursor, extent['destination_offset'] - cursor, None))
                segments.append((extent['destination_offset'], extent['length'], extent['sha256']))
                cursor = extent['destination_offset'] + extent['length']
            if cursor < size:
                segments.append((cursor, size - cursor, None))
            for offset, length, expected in segments:
                digest = hashlib.sha256()
                cursor = 0
                while cursor < length:
                    value = os.pread(fd, min(_COPY_BYTES, length - cursor), offset + cursor)
                    _require(bool(value), 'destination truncated')
                    if expected is None:
                        _require(not any(value), 'destination padding is nonzero')
                    full.update(value)
                    digest.update(value)
                    cursor += len(value)
                if expected is not None:
                    _require(digest.hexdigest() == expected, 'destination extent SHA-256 differs')
            _require(_identity(fd) == before and LocalFileIdentity.from_stat(path.stat()) == before,
                     'destination identity changed during verification')
            pins[name] = {'bytes': size, 'sha256': full.hexdigest()}
            if identities is not None:
                identities[name] = before
            if retained_fds is not None:
                _require(name not in retained_fds, 'duplicate retained payload')
                retained_fds[name] = os.dup(fd)
        finally:
            os.close(fd)
    return pins


def _copy_layout(parent, candidate, layout, *, identities=None, retained_fds=None):
    groups = _extent_groups(layout)
    source_fds = {}
    try:
        for name, extents in groups.items():
            target = _path(candidate, name)
            _mkdir_owned(target.parent)
            destination_fd = _open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            try:
                end = max(e['destination_offset'] + e['length'] for e in extents)
                os.ftruncate(destination_fd, layout['pack_bytes'].get(name, end))
                for extent in extents:
                    source_name = extent['parent_path']
                    source_path = _path(parent, source_name)
                    if source_name not in source_fds:
                        fd = _open(source_path)
                        source_fds[source_name] = (fd, _identity(fd))
                    fd, before = source_fds[source_name]
                    _require(_identity(fd) == before and
                             LocalFileIdentity.from_stat(source_path.stat()) == before,
                             'parent path or identity changed')
                    os.lseek(destination_fd, extent['destination_offset'], os.SEEK_SET)
                    copy_verified_extent(fd, destination_fd,
                        source_offset=extent['parent_offset'], length=extent['length'],
                        expected_sha256=extent['sha256'])
                os.fchmod(destination_fd, 0o444)
                os.fsync(destination_fd)
            finally:
                os.close(destination_fd)
        for name, (fd, before) in source_fds.items():
            _require(_identity(fd) == before and
                     LocalFileIdentity.from_stat(_path(parent, name).stat()) == before,
                     'parent path or identity changed')
    finally:
        for fd, _ in source_fds.values():
            os.close(fd)
    return _verify_destinations(candidate, layout, identities=identities, retained_fds=retained_fds)


def _put(path, payload):
    _mkdir_owned(path.parent)
    fd = _open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        _write(fd, payload)
        os.fchmod(fd, 0o444)
        os.fsync(fd)
    finally:
        os.close(fd)
    return {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}


def _final_documents(layout, payload_pins):
    documents = copy.deepcopy(layout['documents'])
    root = documents['model/model.index.json']
    plan_sha = hashlib.sha256(_bytes(documents['model/plan.json'])).hexdigest()
    resident = documents['model/resident/index.json']
    resident.update(plan_sha256=plan_sha,
        pack_sha256=payload_pins['model/resident/resident.pack']['sha256'])
    expert_name = 'model/' + root['experts'][0]['relative_path']
    expert_pack = str(Path(expert_name).parent / 'experts.pack')
    documents[expert_name]['pack_sha256'] = payload_pins[expert_pack]['sha256']
    root['plan']['index_sha256'] = plan_sha
    root['resident']['index_sha256'] = hashlib.sha256(_bytes(resident)).hexdigest()
    root['experts'][0]['index_sha256'] = hashlib.sha256(_bytes(documents[expert_name])).hexdigest()
    return documents


def _preserve_evidence(parent, acceptance, candidate, history):
    """Copy authenticated metadata; reconstruct only the exact pinned old receipt."""
    accepted, _ = _read_metadata(acceptance, history['acceptance'])
    pins = {'acceptance.json': history['acceptance'], **history['documents']}
    for name, pin in pins.items():
        target = _path(candidate / 'parent-evidence', name)
        if name == 'composition-receipt.json':
            from mirage.model_composition import parse_composition_lock
            composition_doc, _ = _read_metadata(parent / 'composition-lock.json',
                history['documents']['composition-lock.json'])
            composition = parse_composition_lock(composition_doc)
            value = _historical_composition_receipt(accepted,
                composition_sha256=history['composition_sha256'],
                source_lock_sha256=history['source_lock_sha256'], replacement={
                    'sha256': composition.replacement.file.sha256,
                    'transform': composition.replacement.transform,
                    'manifest_sha256': history['overlay_manifest_sha256']})
            _require(_put(target, _bytes(value)) == pin, 'historical receipt reconstruction differs')
            continue
        source = acceptance if name == 'acceptance.json' else _path(parent, name)
        source_fd = _open(source)
        _mkdir_owned(target.parent)
        target_fd = None
        try:
            target_fd = _open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            before = _identity(source_fd)
            _require(before.size == pin['bytes'], 'parent metadata size changed')
            copy_verified_extent(source_fd, target_fd, source_offset=0, length=pin['bytes'],
                                 expected_sha256=pin['sha256'])
            _require(LocalFileIdentity.from_stat(source.stat()) == before,
                     'parent metadata path changed')
            os.fchmod(target_fd, 0o444)
            os.fsync(target_fd)
        finally:
            os.close(source_fd)
            if target_fd is not None:
                os.close(target_fd)


def _receipt(layout, document_pins, payload_pins):
    return {'schema_version': 1, 'kind': RECEIPT_KIND,
        'execution_profile': layout['execution_profile'], 'stage_spec': layout['stage_spec'],
        'kernel_layout_sha256': layout['kernel_layout_sha256'],
        'historical_parent': layout['historical_parent'], 'extents': layout['extents'],
        'destination': {'documents': document_pins, 'payloads': payload_pins},
        'payload_validation': 'inherited-hash-copy-and-new-destination-pass'}


def _verify_metadata(stage, *, acceptance):
    receipt, _ = _read_metadata(_path(stage, 'subset-receipt.json'))
    _require(type(receipt) is dict and set(receipt) == {'schema_version', 'kind',
        'execution_profile', 'stage_spec', 'kernel_layout_sha256', 'historical_parent',
        'extents', 'destination', 'payload_validation'} and
        type(receipt['schema_version']) is int and receipt['schema_version'] == 1 and
        receipt['kind'] == RECEIPT_KIND, 'unsupported subset receipt schema')
    spec = StageSpec(**receipt['stage_spec'])
    evidence = stage / 'parent-evidence'
    _read_metadata(acceptance, receipt['historical_parent']['acceptance'])
    _read_metadata(evidence / 'acceptance.json', receipt['historical_parent']['acceptance'])
    documents, history = _parent_authority(evidence, spec, acceptance)
    selected = _select_subset(documents, spec=spec)
    layout = {'schema_version': 1, 'kind': 'mirage.v41.pipeline-subset-plan',
        'execution_profile': PIPELINE_EXECUTION_PROFILE, 'stage_spec': asdict(spec),
        'kernel_layout_sha256': NATIVE_LAYOUT_SHA256, 'historical_parent': history, **selected}
    _require(type(receipt['destination']) is dict and
             set(receipt['destination']) == {'documents', 'payloads'}, 'destination receipt fields differ')
    payload_pins = receipt['destination']['payloads']
    expected_documents = _final_documents(layout, payload_pins)
    document_pins = {n: {'bytes': len(_bytes(v)), 'sha256': hashlib.sha256(_bytes(v)).hexdigest()}
                     for n, v in expected_documents.items()}
    _require(_bytes(receipt) == _bytes(_receipt(layout, document_pins, payload_pins)),
             'subset receipt differs from exact inherited inventory')
    for name, pin in document_pins.items():
        actual, _ = _read_metadata(_path(stage, name), pin)
        _require(actual == expected_documents[name], 'destination metadata differs')
    verify_model_package(stage / 'model', payload_hashes=False)
    expected_files = set(document_pins) | set(payload_pins) | {'subset-receipt.json'}
    expected_files |= {'parent-evidence/' + name for name in history['documents']}
    expected_files.add('parent-evidence/acceptance.json')
    actual_files = set()
    for path in stage.rglob('*'):
        _require(not path.is_symlink() and (path.is_file() or path.is_dir()),
                 'unsafe destination member')
        if path.is_file():
            actual_files.add(path.relative_to(stage).as_posix())
    _require(actual_files == expected_files, 'destination file closure differs')
    return receipt, layout


def _publish_subset(output, build):
    """Own a unique candidate and atomically publish it with Linux no-replace."""
    output = Path(output).absolute()
    _require(not any(p.is_symlink() for p in (output, *output.parents)), 'unsafe output path')
    _require(not output.exists(), 'refuses existing output')
    output.parent.mkdir(parents=True, exist_ok=True)
    parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    parent_identity = os.fstat(parent_fd)
    candidate = Path(tempfile.mkdtemp(prefix=f'.{output.name}.', dir=output.parent))
    candidate_fd = os.open(candidate, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    owned = os.fstat(candidate_fd)
    artifacts = _OwnedArtifacts(candidate, candidate_fd)
    ownership_token = _OWNED_ARTIFACTS.set(artifacts)
    def same_inode(path, identity):
        try:
            info = path.lstat()
            return stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == (identity.st_dev, identity.st_ino)
        except FileNotFoundError:
            return False
    def check_owned():
        _require(same_inode(output.parent, parent_identity) and same_inode(candidate, owned),
                 'publication directory identity changed')
    try:
        result = build(candidate)
        check_owned()
        identities = {}
        for path in candidate.rglob('*'):
            _require(not path.is_symlink() and (path.is_file() or path.is_dir()), 'unsafe candidate member')
            if path.is_file():
                fd = _open(path)
                try:
                    identities[path] = _identity(fd)
                    os.fsync(fd)
                finally:
                    os.close(fd)
        for directory in sorted((p for p in candidate.rglob('*') if p.is_dir()),
                                key=lambda p: len(p.parts), reverse=True):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        os.fsync(candidate_fd)
        check_owned()
        for path, identity in identities.items():
            _require(LocalFileIdentity.from_stat(path.stat()) == identity,
                     'candidate file identity changed before publication')
        rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
        _require(rename is not None, 'atomic immutable publication requires Linux renameat2')
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(parent_fd, os.fsencode(candidate.name), parent_fd, os.fsencode(output.name), 1) != 0:
            reason = ctypes.get_errno()
            if reason == errno.EEXIST:
                raise MirageError('pipeline subset: output appeared during publication; preserved')
            raise OSError(reason, os.strerror(reason), str(output))
        os.fsync(parent_fd)
        return result
    except BaseException:
        # A swapped name belongs to somebody else. Do not remove it, even when
        # our moved temporary directory consequently needs operator cleanup.
        if same_inode(output.parent, parent_identity) and same_inode(candidate, owned):
            artifacts.cleanup(parent_fd)
        raise
    finally:
        _OWNED_ARTIFACTS.reset(ownership_token)
        artifacts.close()
        os.close(candidate_fd)
        os.close(parent_fd)


def materialize_stage_subset(parent: Path, *, spec: StageSpec,
                             acceptance: Path, output: Path, binding_output: Path | None = None) -> dict:
    """Construct in an owned directory, verify once, publish without overwrite."""
    parent, acceptance, output = (_ordinary_absolute(parent), _ordinary_absolute(acceptance),
                                  _ordinary_absolute(output))
    _require(not (output == parent or parent in output.parents or output in parent.parents),
             'output overlaps the historical parent')
    layout = plan_stage_subset(parent, spec=spec, acceptance=acceptance)
    retained, payload_identities, payload_pins = {}, {}, {}
    if binding_output is not None:
        bound_path = _binding_output_path(output, binding_output)
        _require(bound_path != parent and parent not in bound_path.parents, 'local binding overlaps historical parent')
    def build(candidate):
        _preserve_evidence(parent, acceptance, candidate, layout['historical_parent'])
        payload_pins.update(_copy_layout(parent, candidate, layout, identities=payload_identities,
            retained_fds=retained if binding_output is not None else None))
        documents = _final_documents(layout, payload_pins)
        document_pins = {name: _put(_path(candidate, name), _bytes(value))
                         for name, value in documents.items()}
        receipt = _receipt(layout, document_pins, payload_pins)
        _put(candidate / 'subset-receipt.json', _bytes(receipt))
        _verify_metadata(candidate, acceptance=acceptance)
        # Recheck only metadata after long copies, never old pack payloads.
        _require(plan_stage_subset(parent, spec=spec, acceptance=acceptance) == layout,
                 'historical parent metadata changed during construction')
        for name, identity in payload_identities.items():
            _require(LocalFileIdentity.from_stat(_path(candidate, name).stat()) == identity,
                     'verified destination changed before publication')
        return receipt
    try:
        receipt = _publish_subset(output, build)
        if binding_output is not None:
            _bind_verified_subset(output, binding_output, payload_pins, payload_identities, retained)
        return receipt
    finally:
        for fd in retained.values():
            os.close(fd)


def verify_stage_subset(stage: Path, *, acceptance: Path, binding_output: Path | None = None) -> dict:
    """Verify a new destination/transfer once against its inherited authority."""
    stage, acceptance = _ordinary_absolute(stage), _ordinary_absolute(acceptance)
    receipt, layout = _verify_metadata(stage, acceptance=acceptance)
    retained, identities = {}, {}
    if binding_output is not None:
        _binding_output_path(stage, binding_output)
    try:
        pins = _verify_destinations(stage, layout, identities=identities,
            retained_fds=retained if binding_output is not None else None)
        _require(pins == receipt['destination']['payloads'], 'destination payload pins differ')
        if binding_output is not None:
            _bind_verified_subset(stage, binding_output, pins, identities, retained)
        return receipt
    finally:
        for fd in retained.values():
            os.close(fd)


def _binding_output_path(stage, output):
    stage, output = _ordinary_absolute(stage), _ordinary_absolute(output)
    _require(output != stage and stage not in output.parents, 'local binding must be outside portable subset')
    _require(not output.exists(), 'refuses existing local binding output')
    _require(output.parent.is_dir(), 'local binding output parent must exist')
    return output


def _bind_verified_subset(stage, output, payload_pins, identities, retained):
    """Private same-pass handoff, never an unchecked payload-verification flag."""
    output = _binding_output_path(stage, output)
    contracts = describe_model_package_files(stage / 'model')
    handles, files, consumed = [], [], set()
    try:
        for contract in contracts:
            name = 'model/' + contract.relative_path
            path = _path(stage, name)
            if name in payload_pins:
                _require(name in retained and name in identities and payload_pins[name] ==
                    {'bytes': contract.bytes, 'sha256': contract.sha256}, 'verified payload contract differs')
                fd, identity = retained[name], identities[name]
                consumed.add(name)
            else:
                _require(contract.role in ('model-index', 'plan', 'resident-index', 'expert-index'),
                         'unverified nonmetadata package file')
                fd = _open(path)
                handles.append(fd)
                identity = _identity(fd)
                digest, cursor = hashlib.sha256(), 0
                while cursor < identity.size:
                    value = os.pread(fd, min(_COPY_BYTES, identity.size - cursor), cursor)
                    _require(bool(value), 'binding metadata truncated')
                    digest.update(value); cursor += len(value)
                _require(identity.size == contract.bytes and digest.hexdigest() == contract.sha256,
                         'binding metadata contract differs')
            _require(_identity(fd) == identity and LocalFileIdentity.from_stat(path.stat()) == identity,
                     'verified destination changed before local binding')
            files.append(ModelBindingFile(contract.file_id, contract.role, contract.relative_path,
                contract.sha256, contract.bytes, identity))
        _require(consumed == set(payload_pins) == set(identities) == set(retained),
                 'verified payload/binding closure differs')
        receipt = ModelLocalBindingReceipt(1, MODEL_BINDING_KIND_V1, contracts[0].sha256, True, tuple(files))
        def unchanged():
            for name, fd in retained.items():
                _require(_identity(fd) == identities[name], 'verified payload descriptor changed before local binding')
            for item in files:
                _require(LocalFileIdentity.from_stat(_path(stage / 'model', item.relative_path).stat()) == item.file,
                         'verified destination changed before local binding publication')
        unchanged()
        payload = _bytes(receipt.to_dict())
        parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        parent_info = os.fstat(parent_fd)
        def current_parent():
            info = output.parent.lstat()
            _require(stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) ==
                (parent_info.st_dev, parent_info.st_ino), 'binding publication parent changed')
        def owned_name(name, identity):
            try:
                info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                return stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == (identity.st_dev, identity.st_ino)
            except FileNotFoundError:
                return False
        fd, temporary = -1, None
        try:
            current_parent()
            fd, temporary = tempfile.mkstemp(prefix='.' + output.name + '.', dir=output.parent)
            temp_name = Path(temporary).name
            info = os.fstat(fd)
            current_parent()
            _require(owned_name(temp_name, info), 'binding temporary record replaced')
            _write(fd, payload); os.fchmod(fd, 0o444); os.fsync(fd)
            written = os.fstat(fd)
            _require(written.st_nlink == 1 and stat.S_IMODE(written.st_mode) == 0o444,
                     'binding receipt initial mode/link count differs')
            def record_unchanged(name, expected, *, link_delta=0):
                before = os.fstat(fd)
                # Only our link/unlink operations may change ctime and nlink.
                _require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_mode) ==
                         (expected.st_dev, expected.st_ino, len(payload), expected.st_mtime_ns, expected.st_mode) and
                         before.st_nlink == expected.st_nlink + link_delta and
                         (link_delta != 0 or before.st_ctime_ns == expected.st_ctime_ns),
                         'binding receipt content identity changed')
                cursor = 0
                while cursor < len(payload):
                    value = os.pread(fd, min(_COPY_BYTES, len(payload) - cursor), cursor)
                    _require(bool(value) and value == payload[cursor:cursor + len(value)],
                             'binding receipt bytes changed')
                    cursor += len(value)
                identity = LocalFileIdentity.from_stat(before)
                after, pathname = os.fstat(fd), os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                _require(all(LocalFileIdentity.from_stat(info) == identity and info.st_mode == before.st_mode and
                             info.st_nlink == before.st_nlink for info in (after, pathname)),
                         'binding receipt changed during read')
                return before
            record_unchanged(temp_name, written)
            unchanged(); current_parent()
            _require(owned_name(temp_name, info), 'binding temporary record replaced')
            # Pin both publication directories to the descriptor retained above.
            os.link(temp_name, output.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
            _require(owned_name(output.name, info), 'binding published record replaced')
            published = record_unchanged(output.name, written, link_delta=1)
            unchanged(); current_parent()
            os.fsync(parent_fd)
            record_unchanged(output.name, published)
            _require(owned_name(temp_name, info), 'binding temporary record replaced')
            os.unlink(temp_name, dir_fd=parent_fd)
            os.fsync(parent_fd)
            unchanged(); current_parent()
            record_unchanged(output.name, published, link_delta=-1)
        except BaseException:
            if fd >= 0 and owned_name(output.name, os.fstat(fd)):
                os.unlink(output.name, dir_fd=parent_fd)
            raise
        finally:
            if fd >= 0:
                info = os.fstat(fd)
                if owned_name(Path(temporary).name, info):
                    os.unlink(Path(temporary).name, dir_fd=parent_fd)
                os.close(fd)
            os.close(parent_fd)
        return receipt
    finally:
        for fd in handles:
            os.close(fd)
