"""TP2 column-split (colsplit2) rank stages derived from a verified EP2 overlay pair.

A colsplit2 stage is the EP2 overlay stage of the same rank with its routed
Experts replaced: rank r holds the column half r of all 384 Experts
(deepseek_v41_nvfp4_colsplit), cut from both EP2 rank packages in one verified
pass.  The resident package, Engram tables and overlay documents are
independent byte copies; the Plan selects the colsplit2 kernel with whole-range
ownership; kernel-layout.json is the colsplit2 layout derived from the EP2
layout; colsplit-provenance.json binds every EP2 input and output identity.
Each stage is bound and profiled locally like any native stage.  Nothing here
starts a model or touches a GPU.

Host recipe (see docs/operations/v41-nvfp4.md, "TP2 column-split stages"):

  derive-pair      Head: both colsplit2 stages from the EP2 overlay pair
  verify           any host: re-read every block against its EP2 source
  pair-config      Head: the build.py pair config of the colsplit2 release
  draft            Head: the operator generation draft for the colsplit2 release
  finalize-config  Head: the Worker destination-finalization input for rank 1
  finalize         Worker: deploy.finalize_rank of the transferred rank-1 stage
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import errno
import hashlib
import json
import mmap
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mirage.adapters import deepseek_v41_nvfp4_colsplit as cs
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    COLSPLIT_COMPILER_ID, COLSPLIT_TRANSFORM, KERNEL_ID, colsplit_kernel_layout_bytes,
    load_nvfp4_kernel_layout, nvfp4_build_identity,
)
from mirage.adapters.deepseek_v41_plan import deepseek_v41_colsplit_rank_plan
from mirage.errors import MirageError
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
from mirage.model_binding import ModelLocalBindingReceipt, bind_model_package, validate_model_binding
from mirage.model_package import describe_model_package_files, verify_model_package

from . import prepare

PROVENANCE = 'colsplit-provenance.json'
INVENTORY = 'model-inventory.json'
SOURCE_VERIFICATION = 'source-verification.json'
STAGE_KIND = 'deepseek-v41-nvfp4-colsplit2-stage'
PAIR_KIND = 'deepseek-v41-nvfp4-colsplit2-paired-publication'
# Copied byte for byte from the EP2 overlay stage of the same rank.
VERBATIM = ('config.json', 'hf_quant_config.json', 'model.safetensors.index.json',
            'overlay-manifest.json', 'overlay-provenance.json', 'overlay-verification.json')
_WORK_SUFFIX = '.colsplit-work'


def _require(condition, message):
    if not condition:
        raise MirageError('colsplit2 stage ' + message)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise MirageError(f'colsplit2 stage cannot read JSON {path}: {exc}') from exc


def _encoded(value) -> bytes:
    return (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + '\n').encode()


def _canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _put(path: Path, value) -> str:
    """Write (or replace) one JSON document durably; returns its file SHA-256."""
    payload = _encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp')
    with temporary.open('wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def _descriptor(path: Path) -> dict:
    path = Path(path).absolute()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': _sha(path)}


def _open(path: Path, flags: int, direct: bool) -> tuple[int, bool]:
    flags |= getattr(os, 'O_CLOEXEC', 0)
    if direct and hasattr(os, 'O_DIRECT'):
        try:
            return os.open(path, flags | os.O_DIRECT, 0o644), True
        except OSError:
            pass
    return os.open(path, flags, 0o644), False


def _stream_copy(source: Path, destination: Path, size: int, *, direct: bool, chunk: int = 64 << 20) -> None:
    """Sequential copy that bypasses the page cache when the file systems
    allow it (O_DIRECT; tails are written aligned and truncated), so hundreds
    of GB of copies leave no dirty cache next to a serving process."""
    fd_in, _ = _open(source, os.O_RDONLY, direct)
    try:
        fd_out, _ = _open(destination, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, direct)
        buffer = mmap.mmap(-1, chunk)
        try:
            offset = 0
            while offset < size:
                want = min(chunk, size - offset)
                aligned = (want + 4095) // 4096 * 4096
                with memoryview(buffer)[:aligned] as view:
                    got = os.preadv(fd_in, [view], offset)
                    _require(got == want, f'short read of {source}')
                    _require(os.pwritev(fd_out, [view], offset) == aligned, f'short write of {destination}')
                offset += want
            os.ftruncate(fd_out, size)
            os.fsync(fd_out)
        finally:
            buffer.close()
            os.close(fd_out)
    finally:
        os.close(fd_in)


def _copy_new(source: Path, destination: Path, *, size: int, direct: bool = True) -> None:
    """Independent regular-file copy (never a hard link: that changes the
    source inode's ctime and invalidates its binding).  An existing complete
    destination of the same size is kept (resume); binding hashes it later."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == size:
        return
    _require(Path(source).stat().st_size == size, f'copy source size differs: {source}')
    temporary = destination.with_name(f'.{destination.name}.partial')
    temporary.unlink(missing_ok=True)
    _stream_copy(Path(source), temporary, size, direct=direct)
    _require(temporary.stat().st_size == size, f'copy size differs: {source}')
    temporary.replace(destination)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    _require(rename is not None, 'publication requires Linux renameat2')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        reason = ctypes.get_errno()
        if reason == errno.EEXIST:
            raise MirageError('colsplit2 stage output appeared during publication; existing output preserved')
        raise OSError(reason, os.strerror(reason), str(destination))


# ---- admission of the EP2 overlay pair ------------------------------------------

def admit_ep2_stage(stage: Path, rank: int) -> dict:
    """One verified EP2 overlay rank stage: overlay/source/kernel documents,
    unchanged bound payloads, and its routed-Expert package."""
    stage, documents = prepare._stage_documents(Path(stage), rank)
    layout = load_nvfp4_kernel_layout(stage / 'kernel-layout.json')
    _require(not layout.column_split, f'rank {rank} input is already column split')
    root = documents['model/model.index.json']
    root_sha = _sha(stage / 'model/model.index.json')
    binding = ModelLocalBindingReceipt.from_dict(_json(stage / 'binding.json'))
    # Content was hashed when this binding was made; the identities prove the
    # same files are still in place (no payload I/O here).
    validate_model_binding(stage / 'model', binding, expected_model_index_sha256=root_sha)
    _require(len(root['experts']) == 1 and root['experts'][0]['owner'] == f'rank{rank}',
             f'rank {rank} must hold exactly its own EP2 Expert package')
    child = root['experts'][0]
    expert = documents['model/' + child['relative_path']]
    _require(expert['kernel_id'] == KERNEL_ID and expert['arena_slot_bytes'] == layout.slot_bytes and
             expert['quantization']['layout_sha256'] == layout.layout_sha256,
             f'rank {rank} Expert package is not the EP2 layout package')
    for name in ('activation.json', *VERBATIM):
        _require((stage / name).is_file(), f'rank {rank} input lacks {name}')
    return {'stage': stage, 'rank': rank, 'documents': documents, 'layout': layout, 'root': root,
            'root_sha': root_sha, 'expert': expert,
            'pack': stage / 'model' / Path(child['relative_path']).parent / 'experts.pack',
            'package_identity': _json(stage / 'package-identity.json'),
            'package_identity_sha': _sha(stage / 'package-identity.json'),
            'binding_sha': _sha(stage / 'binding.json')}


def _admit_pair(rank0: Path, rank1: Path) -> dict[int, dict]:
    base = {0: admit_ep2_stage(rank0, 0), 1: admit_ep2_stage(rank1, 1)}
    _require(base[0]['layout'] == base[1]['layout'] and
             (base[0]['stage'] / 'kernel-layout.json').read_bytes() ==
             (base[1]['stage'] / 'kernel-layout.json').read_bytes(), 'EP2 rank layouts differ')
    _require(_json(base[0]['stage'] / 'overlay-manifest.json') ==
             _json(base[1]['stage'] / 'overlay-manifest.json'), 'EP2 rank overlay manifests differ')
    common = [{k: v for k, v in b['root']['identity'].items() if k not in ('graph_sha256', 'graph_variant')}
              for b in base.values()]
    _require(common[0] == common[1], 'EP2 rank model identities differ')
    _require(base[0]['package_identity']['config_sha256'] == base[1]['package_identity']['config_sha256'],
             'EP2 rank source configs differ')
    return base


def _base_facts(item: dict) -> dict:
    stage = item['stage']
    return {'stage': str(stage), 'model_index_sha256': item['root_sha'],
            'plan_sha256': item['root']['plan']['index_sha256'],
            'expert_index_sha256': item['root']['experts'][0]['index_sha256'],
            'expert_pack_sha256': item['expert']['pack_sha256'],
            'expert_pack_bytes': item['expert']['pack_bytes'],
            'resident_pack_sha256': item['documents']['model/resident/index.json']['pack_sha256'],
            'kernel_layout_sha256': item['layout'].layout_sha256,
            'package_identity_sha256': item['package_identity_sha'],
            'binding_sha256': item['binding_sha']}


def _model_inventory(model: Path) -> dict:
    """The portable model/ inventory from the native declared file set; the
    declared file closure must be exactly the files present."""
    rows = sorted(({'path': f.relative_path, 'bytes': f.bytes, 'sha256': f.sha256}
                   for f in describe_model_package_files(model)), key=lambda row: row['path'])
    present = sorted(p.relative_to(model).as_posix() for p in model.rglob('*') if p.is_file())
    _require([row['path'] for row in rows] == present, 'model file closure differs from its declared files')
    for row in rows:
        _require((model / row['path']).stat().st_size == row['bytes'], f'model file size differs: {row["path"]}')
    return {'schema_version': 1, 'files': rows}


def _assemble_rank(item: dict, work: Path, final: Path, plan: dict, expert: dict, split,
                   source_verification: Path, peer: dict, *, direct: bool = True) -> dict:
    rank = item['rank']
    base = item['stage']
    model = work / 'model'
    for name in VERBATIM:
        shutil.copyfile(base / name, work / name)
    shutil.copyfile(source_verification, work / SOURCE_VERIFICATION)
    plan_sha = _put(model / 'plan.json', plan)
    identity = plan['identity']
    resident = copy.deepcopy(item['documents']['model/resident/index.json'])
    resident.update(identity=identity, plan_sha256=plan_sha)
    _copy_new(base / 'model/resident' / resident['pack_relative_path'],
              model / 'resident' / resident['pack_relative_path'], size=resident['pack_bytes'], direct=direct)
    resident_sha = _put(model / 'resident/index.json', resident)
    root = copy.deepcopy(item['root'])
    mounts = [{'target': f'model/experts/rank{rank}/experts.pack',
               'source': str(final / f'model/experts/rank{rank}/experts.pack'),
               'bytes': expert['pack_bytes'], 'sha256': expert['pack_sha256']}]
    for artifact in root.get('artifacts', []):
        relative = artifact['relative_path']
        _copy_new(base / 'model' / relative, model / relative, size=artifact['bytes'], direct=direct)
        if artifact['role'] == 'random-access-store':
            mounts.append({'target': f'model/{relative}', 'source': str(final / 'model' / relative),
                           'bytes': artifact['bytes'], 'sha256': artifact['sha256']})
    expert_sha = _sha(model / f'experts/rank{rank}/index.json')
    root.update(identity=identity, compiler_id=COLSPLIT_COMPILER_ID)
    root['plan']['index_sha256'] = plan_sha
    root['resident']['index_sha256'] = resident_sha
    root['experts'][0]['index_sha256'] = expert_sha
    root['totals'].update(expert_pack_bytes=expert['pack_bytes'], expert_blocks=len(expert['blocks']))
    root_sha = _put(model / 'model.index.json', root)
    verify_model_package(model, payload_hashes=False)
    work.joinpath('kernel-layout.json').write_bytes(colsplit_kernel_layout_bytes(item['layout']))
    producer = copy.deepcopy(item['package_identity'])
    producer.update(
        kernel_id=cs.KERNEL_ID, layout_sha256=split.layout_sha256, kernel_layout_sha256=split.layout_sha256,
        plan_sha256=plan_sha,
        toolchain_sha256=_canonical_sha({'code_arch': split.code_arch,
                                         'hardware_compute_capability': split.hardware_compute_capability,
                                         'cutlass_revision': split.cutlass_revision,
                                         'kernel_id': cs.KERNEL_ID}),
        build_identity_sha256=_canonical_sha(nvfp4_build_identity(split)),
        column_split={'transform': COLSPLIT_TRANSFORM, 'rank': rank,
                      'base_package_identity_sha256': item['package_identity_sha']})
    _put(work / 'package-identity.json', producer)
    _put(work / 'mounts.json', {'schema_version': 1, 'kind': 'deepseek-v41-rank-package-mounts',
                                'model_index_sha256': root_sha, 'mounts': mounts})
    seed = _json(base / 'activation.json')
    seed.update(target=identity, model_index_sha256=root_sha, model_package_dir='model',
                binding_receipt='binding.json')
    seed['expert_pools'][0]['kernel_id'] = cs.KERNEL_ID
    _put(work / 'activation.json', seed)
    provenance = {
        'schema_version': 1, 'kind': STAGE_KIND, 'tp_rank': rank, 'transform': COLSPLIT_TRANSFORM,
        'split_expert': cs.SPLIT_EXPERT,
        'layout': {'base_layout_sha256': item['layout'].layout_sha256, 'layout_sha256': split.layout_sha256},
        'base': {str(rank): _base_facts(item), str(peer['rank']): _base_facts(peer)},
        'overlay_manifest_sha256': _canonical_sha(_json(base / 'overlay-manifest.json')),
        'source_verification_sha256': _sha(work / SOURCE_VERIFICATION),
        'output': {'model_index_sha256': root_sha, 'plan_sha256': plan_sha,
                   'resident_index_sha256': resident_sha, 'expert_index_sha256': expert_sha,
                   'expert_pack_sha256': expert['pack_sha256'], 'expert_pack_bytes': expert['pack_bytes'],
                   'expert_blocks': len(expert['blocks'])},
        'verification': {'ep2_block_hashes': True, 'ep2_operand_hashes': True,
                         'scale_logical_sources': True, 'half_tile_contiguity': True},
        'model_executed': False, 'model_quality_verified': False}
    _put(work / PROVENANCE, provenance)
    return {'root_sha': root_sha}


# External host use reserved beyond the memory budget's baseline: production's
# EP2 stages are profiled with 8 GiB (nvfp4-profile.json
# additional_host_reserve_bytes); without it Rule H gives the arena ~8.6 GB
# more and the first colsplit2 generation fell below the 8 GiB MemAvailable
# floor (qualification guard: mem_available).
HOST_RESERVE_BYTES = 8 * 1024**3


def _bind_and_profile(work: Path, rank: int, split, *, resident_states: int, mem_total_bytes: int,
                      host_reserve_bytes: int = HOST_RESERVE_BYTES) -> dict:
    for name in ('binding.json', 'memory-budget.json', 'nvfp4-profile.json'):
        (work / name).unlink(missing_ok=True)
    root_sha = _sha(work / 'model/model.index.json')
    bind_model_package(work / 'model', work / 'binding.json', expected_model_index_sha256=root_sha)
    profile = prepare.prepare_nvfp4_profile(work, rank=rank, resident_states=resident_states,
                                            mem_total_bytes=mem_total_bytes, layout=split,
                                            additional_host_reserve_bytes=host_reserve_bytes)
    _put(work / 'activation.json', profile['activation'])
    _put(work / 'memory-budget.json', profile['memory_budget'])
    _put(work / 'nvfp4-profile.json', profile)
    prepare.validate_nvfp4_profile(work, profile, layout=split)
    validate_model_activation(parse_model_activation_manifest(profile['activation'], base=work))
    return profile


def derive_colsplit_pair(rank0: Path, rank1: Path, output: Path, *, source_verification: Path,
                         mem_total_bytes: dict[int, int], resident_states: int = 4, workers: int = 8,
                         direct_io: bool = True, reserve_bytes: int = 16 * 1024**3,
                         host_reserve_bytes: int = HOST_RESERVE_BYTES, log=None) -> dict:
    """Publish ``output``/rank0 and /rank1, both bound and profiled for the
    given per-rank MemTotal, with an atomic no-replace rename of a resumable
    work directory (a rerun after a crash continues the Expert derivation at
    its last checkpoint)."""
    log = log or (lambda message: print(message, file=sys.stderr, flush=True))
    output = Path(output).expanduser().absolute()
    _require(not output.exists() and not output.is_symlink(), 'refusing to overwrite an existing output')
    _require(set(mem_total_bytes) == {0, 1} and all(type(v) is int and v > 0 for v in mem_total_bytes.values()),
             'requires a positive MemTotal for both ranks')
    source_verification = Path(source_verification).absolute()
    started = time.monotonic()
    base = _admit_pair(Path(rank0), Path(rank1))
    log(f'admitted EP2 pair ({time.monotonic() - started:.0f} s)')
    plans = {rank: deepseek_v41_colsplit_rank_plan(
                 base[rank]['documents']['model/plan.json'], tp_rank=rank,
                 config_canonical_sha256=base[rank]['package_identity']['config_sha256'])
             for rank in (0, 1)}
    work = output.parent / f'.{output.name}{_WORK_SUFFIX}'
    intent = {'kind': 'deepseek-v41-nvfp4-colsplit2-work', 'output': str(output),
              'inputs': {str(rank): _base_facts(base[rank]) for rank in (0, 1)},
              'source_verification_sha256': _sha(source_verification)}
    if work.exists():
        _require(_json(work / 'work-intent.json') == intent, f'work directory belongs to other inputs: {work}')
        log(f'resuming {work}')
    else:
        blocks = sum(len(base[rank]['expert']['blocks']) for rank in (0, 1))
        required = 2 * blocks * cs.SLOT_BYTES + sum(
            base[rank]['documents']['model/resident/index.json']['pack_bytes'] +
            sum(a['bytes'] for a in base[rank]['root'].get('artifacts', [])) for rank in (0, 1))
        free = shutil.disk_usage(output.parent).free
        _require(free > required + reserve_bytes,
                 f'needs {required} bytes plus a {reserve_bytes}-byte reserve free; {free} available')
        work.mkdir(parents=True)
        _put(work / 'work-intent.json', intent)
    stages = {rank: work / f'rank{rank}' for rank in (0, 1)}
    finals = {rank: output / f'rank{rank}' for rank in (0, 1)}
    for rank in (0, 1):
        stages[rank].mkdir(exist_ok=True)
    layout_path = work / 'colsplit-kernel-layout.json'
    layout_path.write_bytes(colsplit_kernel_layout_bytes(base[0]['layout']))
    split = load_nvfp4_kernel_layout(layout_path)
    _require(split.raw['column_split']['base_layout_sha256'] == base[0]['layout'].layout_sha256,
             'derived layout is not bound to the EP2 layout')
    roots = {rank: stages[rank] / f'model/experts/rank{rank}' for rank in (0, 1)}
    if all((roots[rank] / 'index.json').exists() for rank in (0, 1)):
        experts = {rank: _json(roots[rank] / 'index.json') for rank in (0, 1)}
        log('Expert packages already derived')
    else:
        last = [0.0]

        def progress(state):
            now = time.monotonic()
            if now - last[0] >= 30 or state['blocks_done'] == state['blocks']:
                last[0] = now
                log(f"Expert blocks {state['blocks_done']}/{state['blocks']} "
                    f"({now - started:.0f} s elapsed)")
        experts = cs.derive_colsplit_packages(
            {rank: (base[rank]['expert'], base[rank]['pack']) for rank in (0, 1)}, roots,
            layout_sha256=split.layout_sha256, workers=workers, direct_io=direct_io, progress=progress)
    def assemble(rank):
        _assemble_rank(base[rank], stages[rank], finals[rank], plans[rank], experts[rank], split,
                       source_verification, base[1 - rank], direct=direct_io)
        log(f'rank {rank} assembled ({time.monotonic() - started:.0f} s)')

    def bind(rank):
        # Binding hashes every payload byte; hashlib releases the GIL, so
        # both ranks hash concurrently.
        profile = _bind_and_profile(stages[rank], rank, split, resident_states=resident_states,
                                    mem_total_bytes=mem_total_bytes[rank],
                                    host_reserve_bytes=host_reserve_bytes)
        _put(stages[rank] / INVENTORY, _model_inventory(stages[rank] / 'model'))
        log(f'rank {rank} bound and profiled ({time.monotonic() - started:.0f} s)')
        return profile
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(assemble, (0, 1)))
        profiles = dict(zip((0, 1), pool.map(bind, (0, 1))))
    receipt = {'schema_version': 1, 'kind': PAIR_KIND, 'transform': COLSPLIT_TRANSFORM,
               'resident_states': resident_states, 'positions': [prepare.POSITIONS] * resident_states,
               'layout': {'base_layout_sha256': base[0]['layout'].layout_sha256,
                          'layout_sha256': split.layout_sha256},
               'base': {str(rank): _base_facts(base[rank]) for rank in (0, 1)},
               'ranks': {str(rank): {
                   'mem_total_bytes': mem_total_bytes[rank],
                   'model_index_sha256': _sha(stages[rank] / 'model/model.index.json'),
                   'build_id': _json(stages[rank] / 'package-identity.json')['build_identity_sha256'],
                   'profile_sha256': profiles[rank]['profile_sha256'],
                   'activation_sha256': profiles[rank]['activation_sha256'],
                   'memory_budget_sha256': profiles[rank]['memory_budget_sha256'],
                   'deployment_sha256': profiles[rank]['deployment_sha256'],
                   'inventory_sha256': _sha(stages[rank] / INVENTORY)} for rank in (0, 1)},
               'model_executed': False}
    _put(work / 'publication.json', receipt)
    _rename_noreplace(work, output)
    # Work-only files go after publication: a crash before the rename still
    # finds its owned work directory.
    for name in ('work-intent.json', layout_path.name):
        (output / name).unlink(missing_ok=True)
    log(f'published {output} ({time.monotonic() - started:.0f} s)')
    return receipt


# ---- release, draft and Worker finalization inputs ------------------------------

def _pair_receipt(pair: Path) -> dict:
    receipt = _json(Path(pair) / 'publication.json')
    _require(receipt.get('kind') == PAIR_KIND, 'pair receipt differs')
    return receipt


def pair_config(base_config: Path, pair: Path, output: Path) -> dict:
    """The build.py pair config of the colsplit2 release: the EP2 config's
    hosts, comparison and common inputs, with the colsplit2 packages and
    layout."""
    pair = Path(pair).absolute()
    receipt = _pair_receipt(pair)
    config = _json(base_config)
    _require(config.get('mode') == 'pair' and len(config.get('packages', [])) == 2, 'base pair config differs')
    config['packages'] = [{'rank': rank, 'root': str(pair / f'rank{rank}/model'),
                           'inventory': _descriptor(pair / f'rank{rank}' / INVENTORY),
                           'build_id': receipt['ranks'][str(rank)]['build_id'],
                           'package_sha256': receipt['ranks'][str(rank)]['model_index_sha256']}
                          for rank in (0, 1)]
    config['common']['layout'] = _descriptor(pair / 'rank0/kernel-layout.json')
    config['target_inputs'] = None
    _require(not Path(output).exists(), 'refusing to overwrite the pair config')
    _put(Path(output), config)
    return config


def generation_draft(base_draft: Path, pair: Path, *, worker_stage: Path, worker_mem_total_bytes: int,
                     output: Path) -> dict:
    """The operator draft: rank 0 reuses the published Head stage in place,
    rank 1 the finalized Worker stage at ``worker_stage``; the target names the
    colsplit2 kernel, layout and slot."""
    pair = Path(pair).absolute()
    receipt = _pair_receipt(pair)
    draft = _json(base_draft)
    _require([host['rank'] for host in draft.get('hosts', [])] == [0, 1], 'base draft hosts differ')
    layout = load_nvfp4_kernel_layout(pair / 'rank0/kernel-layout.json')
    _require(layout.column_split, 'pair layout is not the colsplit2 layout')
    stages = {0: pair / 'rank0', 1: Path(worker_stage).absolute()}
    memory = {0: receipt['ranks']['0']['mem_total_bytes'], 1: worker_mem_total_bytes}
    for rank, host in enumerate(draft['hosts']):
        portable = pair / f'rank{rank}'
        inventory = _descriptor(portable / INVENTORY)
        source = _descriptor(portable / SOURCE_VERIFICATION)
        host['stage'] = str(stages[rank])
        host['finalization'].update(
            source_stage=str(stages[rank]), reuse_same_path=True, mem_total_bytes=memory[rank],
            package={'inventory': dict(inventory, path=str(stages[rank] / INVENTORY)),
                     'build_id': receipt['ranks'][str(rank)]['build_id'],
                     'package_sha256': receipt['ranks'][str(rank)]['model_index_sha256']},
            source_verification=dict(source, path=str(stages[rank] / SOURCE_VERIFICATION)))
    draft['target'].update(kernel_id=layout.kernel_id, layout_sha256=layout.layout_sha256,
                           block_bytes=layout.slot_bytes, build_id=receipt['ranks']['0']['build_id'],
                           package_sha256=[receipt['ranks'][str(rank)]['model_index_sha256'] for rank in (0, 1)],
                           activation_sha256=[None, None])
    _require(not Path(output).exists(), 'refusing to overwrite the draft')
    _put(Path(output), draft)
    return draft


def finalize_config(release: Path, pair: Path, *, transfer_stage: Path, worker_stage: Path,
                    worker_mem_total_bytes: int, resident_states: int, active_limit: int,
                    output: Path, host_reserve_bytes: int = HOST_RESERVE_BYTES) -> dict:
    """deploy.finalize_rank input for rank 1 on the Worker: copy the
    transferred portable stage into ``worker_stage``, bind and profile it
    there (its binding is local to the Worker's inodes)."""
    value = _json(release)
    _require(value.get('kind') == 'mirage.v41.nvfp4.pair-release', 'release differs')
    expected = value['identity']['packages'][1]
    portable = Path(pair).absolute() / 'rank1'
    transfer_stage = Path(transfer_stage).absolute()
    inventory = _descriptor(portable / INVENTORY)
    source = _descriptor(portable / SOURCE_VERIFICATION)
    config = {'source_stage': str(transfer_stage), 'stage': str(Path(worker_stage).absolute()), 'rank': 1,
              'mem_total_bytes': worker_mem_total_bytes, 'common': value['identity']['common'],
              'source_verification': dict(source, path=str(transfer_stage / SOURCE_VERIFICATION)),
              'expected_package': expected, 'reuse_same_path': False,
              'package': {'inventory': dict(inventory, path=str(transfer_stage / INVENTORY)),
                          'build_id': expected['build_id'], 'package_sha256': expected['package_sha256']},
              'resident_states': resident_states, 'active_limit': active_limit,
              'additional_host_reserve_bytes': host_reserve_bytes}
    _require(not Path(output).exists(), 'refusing to overwrite the finalization config')
    _put(Path(output), config)
    return config


def tp4_official_experts(source: Path, manifest_path: Path):
    """The official expert tensor grid, package identity and manifest (headers only)."""
    from mirage.adapters import deepseek_v41_tp4_experts as tx
    from runtime.experiments.deepseek_v41.full_target_build.plan_build import load_tp4_source
    inspection, contract = load_tp4_source(source)
    manifest = _json(manifest_path)
    identity = {'model_id': inspection.model_id, 'revision': inspection.revision,
                'source_layout_sha256': inspection.layout_sha256,
                'source_manifest_sha256': _sha(manifest_path),
                'config_sha256': contract.config_canonical_sha256}
    grid = tx.expert_tensor_grid(contract.expert.source_tensors)
    _require(list(grid) == [(layer, expert) for layer in range(40) for expert in range(384)],
             'official expert grid differs from 40 x 384')
    return grid, identity, manifest


def tp4_expert_workspace() -> int:
    from mirage.adapters.deepseek_v41_plan import deepseek_v41_workspace_bytes
    return deepseek_v41_workspace_bytes(tp_world=4)[cs.TP4_EXPERTS.kernel_id]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    derive = commands.add_parser('derive-pair')
    derive.add_argument('--rank0', type=Path, required=True)
    derive.add_argument('--rank1', type=Path, required=True)
    derive.add_argument('--source-verification', type=Path, required=True)
    derive.add_argument('--rank0-mem-total-bytes', type=int, required=True)
    derive.add_argument('--rank1-mem-total-bytes', type=int, required=True)
    derive.add_argument('--resident-states', type=int, default=4, choices=range(1, 9))
    derive.add_argument('--workers', type=int, default=8)
    derive.add_argument('--buffered-io', action='store_true')
    derive.add_argument('--reserve-gib', type=int, default=16, help='free disk to keep beyond the outputs')
    derive.add_argument('--host-reserve-gib', type=int, default=HOST_RESERVE_BYTES // 1024**3,
                        help='external host memory reserved beyond the budget baseline (production: 8)')
    derive.add_argument('--output', type=Path, required=True)
    check = commands.add_parser('verify')
    check.add_argument('--pair', type=Path, required=True)
    check.add_argument('--rank', type=int, choices=(0, 1), required=True)
    check.add_argument('--stage', type=Path, help='the stage to verify (default: the pair rank)')
    check.add_argument('--workers', type=int, default=8)
    config = commands.add_parser('pair-config')
    config.add_argument('--base-config', type=Path, required=True)
    config.add_argument('--pair', type=Path, required=True)
    config.add_argument('--output', type=Path, required=True)
    draft = commands.add_parser('draft')
    draft.add_argument('--base-draft', type=Path, required=True)
    draft.add_argument('--pair', type=Path, required=True)
    draft.add_argument('--worker-stage', type=Path, required=True)
    draft.add_argument('--worker-mem-total-bytes', type=int, required=True)
    draft.add_argument('--output', type=Path, required=True)
    final = commands.add_parser('finalize-config')
    final.add_argument('--release', type=Path, required=True)
    final.add_argument('--pair', type=Path, required=True)
    final.add_argument('--transfer-stage', type=Path, required=True)
    final.add_argument('--worker-stage', type=Path, required=True)
    final.add_argument('--worker-mem-total-bytes', type=int, required=True)
    final.add_argument('--resident-states', type=int, default=4)
    final.add_argument('--active-limit', type=int, default=4)
    final.add_argument('--host-reserve-gib', type=int, default=HOST_RESERVE_BYTES // 1024**3)
    final.add_argument('--output', type=Path, required=True)
    run = commands.add_parser('finalize')
    run.add_argument('--config', type=Path, required=True)
    # TP4 colsplit4 (docs/plans/deepseek-v41-tp4-dspark.md §3.1), derived only from the
    # hash-verified official checkpoint safetensors (no earlier derived pack is read).
    shards = commands.add_parser('verify-official-shards')
    shards.add_argument('--source', type=Path, required=True, help='the official 1017 checkpoint copy')
    shards.add_argument('--manifest', type=Path, required=True, help='official-1017-manifest.json')
    shards.add_argument('--output', type=Path, required=True, help='shard verification receipt (JSON)')
    shards.add_argument('--workers', type=int, default=4)
    shards.add_argument('--all-shards', action='store_true',
                        help='hash every model shard, not only those holding expert tensors')
    c4 = commands.add_parser('derive-colsplit4')
    c4.add_argument('--source', type=Path, required=True)
    c4.add_argument('--manifest', type=Path, required=True)
    c4.add_argument('--shard-receipt', type=Path, required=True)
    c4.add_argument('--rank', type=int, action='append', choices=(0, 1, 2, 3), required=True)
    c4.add_argument('--output-root', type=Path, required=True, help='writes <root>/rank<r>/')
    c4.add_argument('--workers', type=int, default=8)
    c4.add_argument('--buffered-io', action='store_true')
    c4.add_argument('--reserve-gib', type=int, default=64, help='free disk to keep beyond the outputs')
    v4 = commands.add_parser('verify-colsplit4')
    v4.add_argument('--source', type=Path, required=True)
    v4.add_argument('--manifest', type=Path, required=True)
    v4.add_argument('--shard-receipt', type=Path, required=True)
    v4.add_argument('--rank', type=int, choices=(0, 1, 2, 3), required=True)
    v4.add_argument('--package', type=Path, required=True, help='the derived rank dir')
    v4.add_argument('--workers', type=int, default=8)
    l4 = commands.add_parser('layout-colsplit4')
    l4.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command in ('verify-official-shards', 'derive-colsplit4', 'verify-colsplit4'):
            grid, identity, manifest = tp4_official_experts(args.source, args.manifest)
        if args.command == 'layout-colsplit4':
            result = {'layout_sha256': cs.colsplit4_mxfp4_kernel_layout()['layout_sha256'],
                      'file_sha256': _put(args.output, cs.colsplit4_mxfp4_kernel_layout())}
        elif args.command == 'verify-official-shards':
            from mirage.adapters import deepseek_v41_tp4_experts as tx
            paths = (sorted(p for p in manifest if p.endswith('.safetensors')) if args.all_shards
                     else sorted(tx._shards(grid)))
            started = time.time()
            receipt = tx.verify_official_shards(
                args.source, manifest, paths, model_id=identity['model_id'], revision=identity['revision'],
                workers=args.workers, progress=lambda state: print(json.dumps(state), file=sys.stderr, flush=True))
            receipt['manifest_file_sha256'] = identity['source_manifest_sha256']
            result = {'seconds': round(time.time() - started, 1), 'shards': len(paths),
                      'bytes': sum(row['bytes'] for row in receipt['files'].values()),
                      'receipt_sha256': _put(args.output, receipt)}
        elif args.command == 'derive-colsplit4':
            from mirage.adapters import deepseek_v41_tp4_experts as tx
            receipt = _json(args.shard_receipt)
            _require(receipt.get('manifest_file_sha256') == identity['source_manifest_sha256'],
                     'shard receipt belongs to another manifest')
            ranks = sorted(set(args.rank))
            need = len(ranks) * len(grid) * tx.LAYOUT.slot_bytes + args.reserve_gib * 1024**3
            args.output_root.mkdir(parents=True, exist_ok=True)
            _require(shutil.disk_usage(args.output_root).free >= need,
                     f'needs {need} free bytes at {args.output_root}')
            started = time.time()
            indexes = tx.derive_tp4_expert_packages(
                args.source, grid, {rank: args.output_root / f'rank{rank}' for rank in ranks},
                shard_receipt=receipt, identity=identity, workspace_bytes=tp4_expert_workspace(),
                workers=args.workers, direct_io=not args.buffered_io,
                progress=lambda state: print(json.dumps(state), file=sys.stderr, flush=True))
            result = {'seconds': round(time.time() - started, 1),
                      'layout_sha256': cs.colsplit4_mxfp4_kernel_layout()['layout_sha256'],
                      'ranks': {str(rank): {'pack_bytes': value['pack_bytes'], 'pack_sha256': value['pack_sha256'],
                                            'index_sha256': _sha(args.output_root / f'rank{rank}' / 'index.json')}
                                for rank, value in indexes.items()}}
        elif args.command == 'verify-colsplit4':
            from mirage.adapters import deepseek_v41_tp4_experts as tx
            receipt = _json(args.shard_receipt)
            _require(receipt.get('manifest_file_sha256') == identity['source_manifest_sha256'],
                     'shard receipt belongs to another manifest')
            result = tx.verify_tp4_expert_package(args.package, args.rank, args.source, grid,
                                                  shard_receipt=receipt, identity=identity,
                                                  workspace_bytes=tp4_expert_workspace(),
                                                  workers=args.workers)
        elif args.command == 'derive-pair':
            result = derive_colsplit_pair(
                args.rank0, args.rank1, args.output, source_verification=args.source_verification,
                mem_total_bytes={0: args.rank0_mem_total_bytes, 1: args.rank1_mem_total_bytes},
                resident_states=args.resident_states, workers=args.workers, direct_io=not args.buffered_io,
                reserve_bytes=args.reserve_gib * 1024**3, host_reserve_bytes=args.host_reserve_gib * 1024**3)
        elif args.command == 'verify':
            receipt = _pair_receipt(args.pair)
            stage = args.stage or args.pair / f'rank{args.rank}'
            sources = {}
            for rank in (0, 1):
                item = receipt['base'][str(rank)]
                index_path = Path(item['stage']) / f'model/experts/rank{rank}/index.json'
                _require(_sha(index_path) == item['expert_index_sha256'], f'EP2 rank {rank} index changed')
                sources[rank] = (_json(index_path), index_path.parent / 'experts.pack')
            result = cs.verify_colsplit_package(stage / f'model/experts/rank{args.rank}', args.rank, sources,
                                                layout_sha256=receipt['layout']['layout_sha256'],
                                                workers=args.workers)
        elif args.command == 'pair-config':
            result = pair_config(args.base_config, args.pair, args.output)
        elif args.command == 'draft':
            result = generation_draft(args.base_draft, args.pair, worker_stage=args.worker_stage,
                                      worker_mem_total_bytes=args.worker_mem_total_bytes, output=args.output)
        elif args.command == 'finalize-config':
            result = finalize_config(args.release, args.pair, transfer_stage=args.transfer_stage,
                                     worker_stage=args.worker_stage,
                                     worker_mem_total_bytes=args.worker_mem_total_bytes,
                                     resident_states=args.resident_states, active_limit=args.active_limit,
                                     output=args.output, host_reserve_bytes=args.host_reserve_gib * 1024**3)
        else:
            from . import deploy
            result = deploy.finalize_rank(_json(args.config))
    except (MirageError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
