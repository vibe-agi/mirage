"""Immutable NVFP4 candidate preparation and owned two-host lifecycle.

All remote configuration is explicit. The only injection boundary is ADAPTER;
CPU fakes replace that complete boundary and cannot fall through to real hosts.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request

from . import build, guard, prepare, native_performance
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE

DOMAIN = 'mirage.v41.nvfp4.generation.v1'
NATIVE_DOMAIN = 'mirage.v41.native.generation.v1'
NATIVE_DRAFT = 'mirage.v41.native.generation-draft'
# /dev/shm of the private IPC namespace: each NCCL communicator keeps a ~34 MB
# proxy pool there (NCCL_MAX_LOCAL_RANKS=72), so Docker's 64 MB default holds
# only one (MIRAGE_V41_SHARED_SPLIT=1 adds a side communicator).
SHM_SIZE = '256m'
TOKENIZER_SHA = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
DOCUMENTS = ('package-identity.json','kernel-layout.json','overlay-manifest.json',
             'overlay-provenance.json','overlay-verification.json','binding.json',
             'activation.json','memory-budget.json','nvfp4-profile.json','model/model.index.json',
             'model/plan.json')


class DeployError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise DeployError(message)


# The serving policy is part of the immutable generation document rather than
# a model-specific launcher constant.  Native admission checks the requested
# pool against the profile's actual memory budget before allocating it.
SESSION_POLICY_DEFAULTS = {
    'side_slots': 0,
    'side_positions': 0,
    'checkpoints': 8,
    'aux_checkpoints': 4,
    'checkpoint_interval': 8192,
}


def session_policy(manifest):
    supplied = manifest.get('session_policy', {})
    require(isinstance(supplied, dict) and set(supplied) <= set(SESSION_POLICY_DEFAULTS),
            'session policy fields differ')
    policy = dict(SESSION_POLICY_DEFAULTS)
    policy.update(supplied)
    require(all(type(value) is int and value >= 0 for value in policy.values()),
            'session policy values must be non-negative integers')
    require(policy['side_slots'] <= 16 and policy['checkpoints'] <= (1 << 30) and
            policy['aux_checkpoints'] <= (1 << 30),
            'session policy exceeds the native numeric range')
    require(policy['side_positions'] == 0 or policy['side_positions'] >= 2,
            'session policy side_positions must be 0 or at least 2')
    require(policy['side_positions'] <= 1_048_576,
            'session policy side_positions exceeds model capacity')
    require((policy['side_slots'] == 0 and policy['side_positions'] == 0) or
            (policy['side_slots'] > 0 and policy['side_positions'] >= 2),
            'session policy side slots and capacity must agree')
    if manifest.get('resident_states', 0):
        require(policy['side_slots'] == 0 and policy['side_positions'] == 0,
                'resident serving requires side slots to be zero')
    return policy


def descriptor(path):
    path = guard.regular(path)
    return {'path':str(path), 'bytes':path.stat().st_size, 'sha256':guard.sha(path)}


def verify(desc):
    require(set(desc) == {'path','bytes','sha256'}, 'file descriptor fields differ')
    actual = descriptor(desc['path'])
    require(actual == desc, 'file bytes differ')
    return Path(desc['path'])



def publish_json(path, value):
    """Atomic no-replace publication of a small immutable JSON document."""
    path = absolute(str(Path(path).absolute()))
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+os.urandom(12).hex())
    try:
        guard.put(temporary,value)
        os.link(temporary,path,follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)
    fd = os.open(path.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def digest(value):
    return build.canonical_digest(value, NATIVE_DOMAIN if _native_generation(value) else DOMAIN)


def _native_generation(manifest):
    return manifest.get('target', {}).get('architecture_profile') == NATIVE_1017_PROFILE


# Binary defaults when these are unset: Simple, runtime connect off, 16 channels.
# The rdma tuple is the historical two-rank closure (IB on, LL128, 2 channels).
# It is opt-in and does not change weights, attention Q/DQ, thinking, or context.
_NCCL_IDENTITY = ('NCCL_IB_DISABLE','NCCL_PROTO','NCCL_RUNTIME_CONNECT','NCCL_MAX_NCHANNELS')


def _nccl_transport(env):
    if type(env) is not dict: return None
    ib = env.get('NCCL_IB_DISABLE')
    proto = env.get('NCCL_PROTO', 'Simple')
    connect = env.get('NCCL_RUNTIME_CONNECT', '0')
    channels = env.get('NCCL_MAX_NCHANNELS', '16')
    if ib == '1' and proto == 'Simple' and connect == '0' and channels == '16':
        return 'socket'
    if (ib == '0' and env.get('NCCL_PROTO') == '^LL128' and
            env.get('NCCL_RUNTIME_CONNECT') == '0' and env.get('NCCL_MAX_NCHANNELS') == '2'):
        return 'rdma'
    return None


def _declared_nccl(env):
    return {key: env[key] for key in _NCCL_IDENTITY if key in env}


def _native_generation_policy(manifest):
    from mirage.adapters.deepseek_v41_native_promotion import validate_native_scheduling
    from mirage.errors import MirageError
    try:
        validate_native_scheduling(manifest.get('scheduling'))
        if 'performance' in manifest:
            native_performance.validate_policy(manifest['performance'])
    except MirageError as exc:
        raise DeployError(str(exc)) from exc
    require(type(manifest.get('resident_states')) is int and manifest['resident_states'] == 4 and
            type(manifest.get('active_limit')) is int and manifest['active_limit'] == 4,
            'native candidate requires resident4/active4')
    require(type(manifest['schema_version']) is int, 'native generation schema requires integer')
    if 'physical_lanes' in manifest:
        require(type(manifest['physical_lanes']) is int and manifest['physical_lanes'] == 1 and
                type(manifest['positions']) is list and len(manifest['positions']) == 4 and
                all(type(p) is int and p == 1048576 for p in manifest['positions']), 'native physical allocation differs')
    require(manifest['target'].get('served_model') == 'deepseek-v4.1-flash', 'native alias differs')
    require(manifest['hosts'][0].get('server_addr') == '192.0.2.10:18971', 'native canonical endpoint differs')
    for rank,host in enumerate(manifest['hosts']):
        require(type(host['rank']) is int and host['rank'] == rank, 'native host rank differs')
        require(type(host['network_env']) is dict and host['network_env'].keys() <=
                {'NCCL_SOCKET_IFNAME','NCCL_IB_DISABLE','NCCL_PROTO','NCCL_RUNTIME_CONNECT',
                 'NCCL_MAX_NCHANNELS','LD_LIBRARY_PATH'}, 'native runtime environment conflict')
        require(_nccl_transport(host['network_env']) in ('socket','rdma'),
                'native NCCL transport must be the socket default or the sealed rdma profile')
        rdma = _nccl_transport(host['network_env']) == 'rdma'
        require(('rdma' in host) == rdma, 'native RDMA requires the physical transport closure')
        if rdma:
            try:
                native_performance.validate_rdma(host['rdma'], reserved_paths=_runtime_mount_paths(host))
            except MirageError as exc:
                raise DeployError(str(exc)) from exc
            require('LD_LIBRARY_PATH' not in host['network_env'], 'native RDMA loader paths must come from the pinned closure')
        if 'acceptance' in host:
            require(host['acceptance'].get('kind') == 'mirage.v41.native.destination-acceptance',
                    'native destination acceptance kind differs')
        config = host['finalization']
        try:
            validate_native_scheduling(config.get('scheduling'))
        except MirageError as exc:
            raise DeployError(str(exc)) from exc
        require(type(config.get('additional_host_reserve_bytes')) is int and
                config['additional_host_reserve_bytes'] == 8*1024**3,
                'native additional reserve differs')
        require(config.get('scheduling') == manifest['scheduling'], 'native host/runtime scheduling differs')
    require(_declared_nccl(manifest['hosts'][0]['network_env']) ==
            _declared_nccl(manifest['hosts'][1]['network_env']),
            'native ranks must declare the same NCCL transport')


def _runtime_mount_paths(host):
    paths = [host[k] for k in ('stage','artifact_root','state_root','peer_key_file')]
    if 'runtime_driver' in host: paths.append(host['runtime_driver']['path'])
    paths.extend(row['runtime_path'] for row in host.get('runtime_driver_libraries',[]))
    return paths


def _validate_native_job_intervals(jobs):
    require(type(jobs) is list and bool(jobs), 'native jobs required')
    ids, intervals = set(), []
    for job in jobs:
        require(type(job) is dict and {'job_id','hosts','started_at','ended_at'} <= set(job),
                'complete native job interval required')
        identity, hosts = job['job_id'], job['hosts']
        require(type(identity) is str and bool(identity) and identity not in ids,
                'unique native job IDs required')
        ids.add(identity)
        require(type(hosts) is list and bool(hosts) and
                all(type(h) is str and bool(h) for h in hosts) and len(set(hosts)) == len(hosts),
                'distinct nonempty native job hosts required')
        start, end = job['started_at'], job['ended_at']
        require(all(type(v) in (int,float) and math.isfinite(v) for v in (start,end)) and start < end,
                'finite ordered native job bounds required')
        intervals.append((start,end))
    intervals.sort()
    require(all(a[1] <= b[0] for a,b in zip(intervals,intervals[1:])),
            'native GPU jobs overlap across the two-host reservation')


def relative(value):
    require(isinstance(value, str), 'relative path required')
    path = PurePosixPath(value)
    require(not path.is_absolute() and value == str(path) and '..' not in path.parts
            and value not in ('','.'), 'unsafe relative path')
    return Path(value)


def absolute(value, *, check_links=True):
    require(isinstance(value, str) and value.startswith('/') and '\x00' not in value
            and '\n' not in value, 'absolute path required')
    if check_links:
        require(not any(p.is_symlink() for p in (Path(value), *Path(value).parents)), 'symlink traversal rejected')
    return Path(value)


def protected_secret(path, *, peer=False):
    path = guard.regular(path)
    info = path.stat()
    require(info.st_uid in (0,os.getuid()) and stat.S_IMODE(info.st_mode) == 0o600,
            'secret file must have suitable owner and mode 0600')
    content = path.read_bytes()
    require((len(content) == 32 and any(content)) if peer else bool(content.strip()),
            'secret file invalid')
    return path


def materialize_stage(stage: Path, mounts: list[dict]) -> None:
    """Explicit regular-file copies for an unbound assembled stage; no hardlinks."""
    stage = absolute(str(Path(stage).absolute()))
    targets = [relative(row['target']) for row in mounts]
    require(len(set(targets)) == len(targets), 'duplicate mount target')
    admitted = []
    for row, target in zip(mounts, targets):
        destination = absolute(str(stage/target))
        source = guard.regular(row['source'])
        require(source != destination, 'materialization source aliases destination')
        verify({'path':str(source), 'bytes':row['bytes'], 'sha256':row['sha256']})
        require(not destination.exists() or (destination.is_file() and destination.stat().st_size == 0),
                'materialization would replace a nonempty target')
        admitted.append((source, destination, row))
    require(shutil.disk_usage(stage).free >= sum(row['bytes'] for _,_,row in admitted),
            'insufficient independent-copy disk space')
    for source, destination, row in admitted:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        verify({'path':str(destination),'bytes':row['bytes'],'sha256':row['sha256']})


def _composition(stage, common):
    from mirage.model_composition import load_composition_lock
    if 'composition' not in common:
        require(not (stage/'composition-lock.json').exists(), 'composition requires explicit release selection')
        return None
    pin = descriptor(stage/'composition-lock.json')
    require({k:pin[k] for k in ('bytes','sha256')} == common['composition'], 'release composition bytes differ')
    return load_composition_lock(stage/'composition-lock.json')


def _native_composition(composition):
    return composition is not None and composition.recipe.architecture_profile == NATIVE_1017_PROFILE


def _native_destination_policy(config):
    from mirage.adapters.deepseek_v41_native_promotion import (
        ADDITIONAL_HOST_RESERVE_BYTES, validate_native_scheduling)
    require(all(type(config.get(key)) is int for key in
        ('rank', 'resident_states', 'active_limit', 'mem_total_bytes', 'additional_host_reserve_bytes')),
        'native destination allocation requires integer facts')
    require(config['resident_states'] == config['active_limit'] == 4 and
            config['additional_host_reserve_bytes'] == ADDITIONAL_HOST_RESERVE_BYTES,
            'native destination allocation policy differs')
    validate_native_scheduling(config.get('scheduling'))


def _documents(composition, stage=None):
    """Acceptance-pinned stage documents; a TP2 column-split stage adds its
    derivation record (colsplit-provenance.json)."""
    if composition is None:
        if stage is not None and (Path(stage)/'colsplit-provenance.json').exists():
            return (*DOCUMENTS, 'colsplit-provenance.json')
        return DOCUMENTS
    if _native_composition(composition):
        from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
        return (*native_composition_files(patched=composition.replacement is not None),
                'model/plan.json', 'composition-lock.json', 'composition-receipt.json')
    base = tuple(name for name in DOCUMENTS if not name.startswith('overlay-'))
    return (*base, 'composition-lock.json', 'composition-receipt.json', 'source-lock.json',
            'config.json', 'hf_quant_config.json', 'model.safetensors.index.json', 'mounts.json',
            *(('overlay-manifest.json','overlay-provenance.json','overlay-verification.json')
              if composition.replacement is not None else ()))


def _release_composition(release):
    from mirage.model_composition import parse_composition_lock
    value = release['identity'].get('composition')
    require(('composition' in release['identity'].get('common',{})) == (value is not None), 'release composition selection differs')
    return None if value is None else parse_composition_lock(value)


def _package_observation(stage, rank, package, common, source):
    """Reuse producer admission and its full index/overlay/source joins."""
    row = {'rank':rank,'root':str(stage/'model'),'inventory':package['inventory'],
           'build_id':package['build_id'],'package_sha256':package['package_sha256']}
    composition = _composition(stage, common)
    observed, plan = build._package_mapping(row, rank, common, source,
                       **({"composition":composition} if composition is not None else {}))
    plan.pop("verification", None)
    return observed, plan



def _fast_package(stage, rank, package, common, source, expected):
    """Recheck a sealed release's metadata/declared closure, without payload I/O."""
    from mirage.model_package import verify_model_package
    composition = _composition(stage, common)
    native = _native_composition(composition)
    native_pins = ()
    if native:
        prepare._check_native_stage_namespace(stage)
        native_pins = build._native_package_pins(stage, composition)
        native_pins += build._native_file_pins([Path(package['inventory']['path']).expanduser(), source])
    inventory_path = verify(package['inventory'])
    require({k:v for k,v in package['inventory'].items() if k != 'path'} == expected['inventory'],
            'release package inventory pin differs')
    rows = guard.get(inventory_path)['files']
    root = stage/'model'
    for path in root.rglob('*'):
        require(not path.is_symlink() and (path.is_dir() or path.is_file()), 'package has unsafe file')
    require(sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()) ==
            sorted(row['path'] for row in rows), 'release package file closure differs')
    build._join_native_package_inventory(root,rows)
    verify_model_package(root,payload_hashes=False)
    require(guard.sha(root/'model.index.json') == expected['package_sha256'], 'release model index differs')
    for name,pin in expected['metadata'].items():
        observed = descriptor(stage/name)
        require({k:observed[k] for k in ('bytes','sha256')} == {k:pin[k] for k in ('bytes','sha256')},
                'release package metadata differs')
    observed_source = descriptor(source)
    require({k:observed_source[k] for k in ('bytes','sha256')} == common['source'], 'release source receipt differs')
    model = guard.get(root/'model.index.json')
    producer = guard.get(stage/'package-identity.json')
    require(producer['tp_rank'] == rank and producer['build_identity_sha256'] == expected['build_id'],
            'release package rank/producer differs')
    composition = _composition(stage, common)
    if composition is not None:
        # Full payload admission happened at release/reuse preparation. Exact
        # acceptance document pins precede local binding/stat validation on reuse.
        receipt = guard.get(stage/'composition-receipt.json')
        names = {'activation.json','binding.json','config.json','hf_quant_config.json',
                 'kernel-layout.json','memory-budget.json','model.safetensors.index.json',
                 'model/model.index.json','mounts.json','nvfp4-profile.json','package-identity.json','source-lock.json'}
        if native:
            from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
            names = set(native_composition_files(patched=composition.replacement is not None))
        replacement = None
        if composition.replacement is not None:
            names |= {'overlay-manifest.json','overlay-provenance.json','overlay-verification.json'}
            replacement = {'sha256':composition.replacement.file.sha256,
                           'transform':composition.replacement.transform,
                           'manifest_sha256':prepare._digest(guard.get(stage/'overlay-manifest.json'))}
        require(type(receipt.get('schema_version')) is int and type(receipt.get('tp_rank')) is int and
                receipt == {'schema_version':1,'kind':'mirage.v41-composition-receipt' if native else 'mirage.nvfp4-composition-receipt',
                'composition_sha256':composition.composition_sha256,
                'source_lock_sha256':composition.source.source_sha256,'tp_rank':rank,
                'model_index_sha256':expected['package_sha256'],
                'files':{name:guard.sha(guard.regular(stage/name)) for name in sorted(names)},
                'replacement':replacement}, 'composition receipt metadata differs')
    plan = {'model_identity':model['identity'],'plan':guard.get(root/'plan.json'),
            'overlay_id':None if composition is not None and composition.replacement is None else prepare._digest(guard.get(stage/'overlay-manifest.json')),
            'source_revision':producer['revision'],'layout_sha256':producer['kernel_layout_sha256']}
    if composition is not None:
        plan.update(composition_sha256=composition.composition_sha256,source_lock_sha256=composition.source.source_sha256)
    if native:
        from mirage.adapters.deepseek_v41_native_overlay import _check_pins
        plan.update(architecture_profile=NATIVE_1017_PROFILE, attention_profile='flash_1017_v1')
        _check_pins(native_pins)
        prepare._check_native_stage_namespace(stage)
    return expected,plan


def _rank_acceptance(stage, config, expected):
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
    from mirage.rule_h import read_mem_total
    composition = _composition(stage, config["common"])
    native = _native_composition(composition)
    native_pins = ()
    if native:
        from mirage.adapters.deepseek_v41_native_overlay import _check_pins
        prepare._check_native_stage_namespace(stage)
        native_pins = build._native_package_pins(stage, composition)
        native_pins += build._native_file_pins([
            Path(config['source_verification']['path']).expanduser(),
            Path(config['package']['inventory']['path']).expanduser()])
        _native_destination_policy(config)
        profile = guard.get(stage/'runtime-profile.json')
        prepare.validate_composition_profile(stage,profile,composition=composition)
        require(config['active_limit'] == profile['active_limit'] == 4 and
                config['additional_host_reserve_bytes'] == profile['additional_host_reserve_bytes'] and
                config['scheduling'] == profile['scheduling'], 'native destination policy differs')
    else:
        profile = guard.get(stage/'nvfp4-profile.json')
        layout = load_nvfp4_kernel_layout(stage/'kernel-layout.json')
        prepare.validate_nvfp4_profile(stage,profile,layout=layout,composition=composition)
    require(profile['rank'] == config['rank'] and profile['resident_states'] == config['resident_states'] and
            profile['active_limit'] == config['active_limit'] and
            profile['mem_total_bytes'] == config['mem_total_bytes'] == read_mem_total(), 'profile allocation differs')
    validate_model_activation(parse_model_activation_manifest(profile['activation'],base=stage))
    observed,plan = _fast_package(stage,config['rank'],config['package'],config['common'],
                                 verify(config['source_verification']),expected)
    result = {'schema_version':1,'kind':'mirage.v41.native.destination-acceptance' if native else 'mirage.v41.nvfp4.destination-acceptance',
            'rank':config['rank'],'mem_total_bytes':profile['mem_total_bytes'],'package':observed,
            'documents':{name:{k:v for k,v in descriptor(stage/name).items() if k != 'path'} for name in _documents(composition, stage)},
            'profile_sha256':profile['profile_sha256'],
            'activation_canonical_sha256':profile['activation_sha256'],
            'memory_budget_canonical_sha256':profile['memory_budget_sha256'],'plan':plan}
    if native:
        _check_pins(native_pins)
        prepare._check_native_stage_namespace(stage)
    return result


def _exact(left, right):
    """JSON canonical equality without Python's bool/int/float aliases."""
    return json.dumps(left,sort_keys=True,separators=(',',':'),allow_nan=False) == json.dumps(
        right,sort_keys=True,separators=(',',':'),allow_nan=False)


def _approved_acceptance(config, *, reader=None):
    reader = reader or _NativeEvidence()
    require('approved_acceptance' in config, 'native recovery requires approved acceptance')
    acceptance = reader.json(config['approved_acceptance'])
    require(type(acceptance) is dict and type(acceptance.get('schema_version')) is int and
            acceptance['schema_version'] == 1 and
            acceptance.get('kind') == 'mirage.v41.native.destination-acceptance' and
            type(acceptance.get('rank')) is int and acceptance['rank'] == config['rank'] and
            type(acceptance.get('mem_total_bytes')) is int and
            acceptance['mem_total_bytes'] == config['mem_total_bytes'] and
            _exact(acceptance.get('package'),config['expected_package']),
            'approved acceptance rank/package/MemTotal differs')
    reader.check()
    return acceptance


def _approved_host(manifest, host, release, reader):
    config = dict(host['finalization'],rank=host['rank'],
                  expected_package=release['identity']['packages'][host['rank']])
    approved = _approved_acceptance(config,reader=reader)
    require(_exact(host.get('acceptance'),approved), 'host acceptance differs from approval')
    require(approved['documents']['model/model.index.json']['sha256'] ==
            manifest['target']['package_sha256'][host['rank']] and
            approved['documents']['activation.json']['sha256'] ==
            manifest['target']['activation_sha256'][host['rank']], 'approved target bytes differ')
    return approved


def observe_rank(stage, config, acceptance):
    """Pinned binding bytes precede stat validation: changed payloads cannot rebind themselves."""
    for name,pin in acceptance['documents'].items():
        verify(dict(path=str(stage/name),**pin))
    observed = _rank_acceptance(stage,config,acceptance['package'])
    same = _exact(observed,acceptance) if acceptance.get('kind') == 'mirage.v41.native.destination-acceptance' else observed == acceptance
    require(same, 'sealed acceptance differs from current local facts')
    return observed

def finalize_rank(config: dict) -> dict:
    """Destination-local publication. An unchanged same-path rank may be reused."""
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    from mirage.model_binding import bind_model_package
    from mirage.rule_h import read_mem_total
    source = absolute(config['source_stage'])
    destination = absolute(config['stage'])
    rank = config['rank']
    require(type(rank) is int and rank in (0,1), 'invalid finalization rank')
    require(read_mem_total() == config['mem_total_bytes'], 'current host MemTotal differs')
    common = config['common']
    composition = _composition(source, common)
    native = _native_composition(composition)
    if native:
        if config.get('reuse_same_path'):
            require(config['reuse_same_path'] is True and source == destination,
                    'native reuse requires identical runtime path')
            reader = _NativeEvidence()
            approved = _approved_acceptance(config,reader=reader)
            reader.path(dict(config['approved_acceptance'],path=str(destination/'destination-completion.json')))
            observed = observe_rank(destination,config,approved)
            reader.check()
            return dict(observed,reuse_same_path=True)
        require('approved_acceptance' not in config, 'initial finalization rejects recovery approval')
    native_pins = ()
    if native:
        from mirage.adapters.deepseek_v41_native_overlay import _check_pins
        _native_destination_policy(config)
        prepare._check_native_stage_namespace(source)
        native_pins = build._native_package_pins(source, composition)
        native_pins += build._native_file_pins([
            Path(config['source_verification']['path']).expanduser(),
            Path(config['package']['inventory']['path']).expanduser()])
    def check_source():
        if native:
            _check_pins(native_pins)
            prepare._check_native_stage_namespace(source)
    source_receipt = verify(config['source_verification'])
    expected = config['expected_package']
    if native or config.get('reuse_same_path'):
        # Initial acceptance alone performs a complete portable byte audit.
        before,_ = _package_observation(source,rank,config['package'],common,source_receipt)
    else:
        before,_ = _fast_package(source,rank,config['package'],common,source_receipt,expected)
    require(_exact(before,expected) if native else before == expected, 'portable source differs from release')
    check_source()
    def inspect(stage):
        return _rank_acceptance(stage,config,before)

    if config.get('reuse_same_path'):
        require(source == destination, 'reuse requires identical runtime path')
        receipt = inspect(source)
        check_source()
        receipt['reuse_same_path'] = True
        return receipt
    require(source != destination and source not in destination.parents and destination not in source.parents,
            'destination aliases source')
    def publish(candidate):
        for path in source.rglob('*'):
            rel = path.relative_to(source)
            require(not path.is_symlink(), 'portable tree symlink rejected')
            if path.is_dir():
                (candidate/rel).mkdir(parents=True,exist_ok=True)
            elif path.is_file():
                guard.regular(path)
                if rel.as_posix() in ('binding.json','nvfp4-profile.json','publication.json','destination-completion.json','composition-receipt.json') or (native and rel.as_posix() == 'runtime-profile.json'):
                    continue
                (candidate/rel).parent.mkdir(parents=True,exist_ok=True)
                require(shutil.disk_usage(candidate).free >= path.stat().st_size, 'insufficient copy space')
                shutil.copyfile(path,candidate/rel)
                check_source()
            else:
                raise DeployError('portable tree contains nonregular file')
        seed = guard.get(candidate/'activation.json')
        seed.update(model_package_dir='model',binding_receipt='binding.json')
        guard.put(candidate/'activation.json',seed)
        bind_model_package(candidate/'model',candidate/'binding.json',
                           expected_model_index_sha256=before['package_sha256'])
        if native:
            require(config['active_limit'] == 4, 'native destination active_limit differs')
            profile = prepare.prepare_composition_profile(candidate,composition=composition,rank=rank,
                resident_states=config['resident_states'],mem_total_bytes=config['mem_total_bytes'],
                additional_host_reserve_bytes=config['additional_host_reserve_bytes'],scheduling=config['scheduling'])
            filename = 'runtime-profile.json'
        else:
            layout = load_nvfp4_kernel_layout(candidate/'kernel-layout.json')
            # Optional external host reserve beyond the budget baseline (production stages: 8 GiB).
            profile = prepare.prepare_nvfp4_profile(candidate,rank=rank,
                        resident_states=config['resident_states'],mem_total_bytes=config['mem_total_bytes'],layout=layout,
                        additional_host_reserve_bytes=config.get('additional_host_reserve_bytes',0),composition=composition)
            profile['active_limit'] = config['active_limit']
            profile.pop('profile_sha256')
            profile['profile_sha256'] = prepare._digest(profile)
            filename = 'nvfp4-profile.json'
        guard.put(candidate/'activation.json',profile['activation'])
        guard.put(candidate/'memory-budget.json',profile['memory_budget'])
        guard.put(candidate/filename,profile)
        if composition is not None:
            from mirage.adapters.deepseek_v41_native_overlay import write_nvfp4_composition_receipt, write_composition_receipt
            writer = write_composition_receipt if native else write_nvfp4_composition_receipt
            writer(candidate,rank=rank,composition=composition)
        check_source()
        receipt = inspect(candidate)
        # Completion is the final file; copied publication is never authority.
        guard.put(candidate/'destination-completion.json',receipt)
        check_source()
        if native:
            prepare._check_native_stage_namespace(candidate)
        return receipt
    def final_check(candidate):
        check_source()
        prepare._check_native_stage_namespace(candidate)
        completion_pins = build._native_file_pins([candidate/'destination-completion.json'])
        require(guard.get(candidate/'destination-completion.json') == inspect(candidate), 'final destination completion differs')
        _check_pins(completion_pins)
        check_source()
    prepare._publish_immutable(destination,publish,**({'final_check':final_check} if native else {}))
    receipt = inspect(destination)
    require(guard.get(destination/'destination-completion.json') == receipt, 'published completion differs')
    return receipt


def _release(manifest, *, reader=None):
    native = _native_generation(manifest)
    if native:
        reader = reader or _NativeEvidence()
        release = reader.json(manifest['release'])
    else:
        release = guard.get(verify(manifest['release']))
    family = 'native' if native else 'nvfp4'
    require(release.get('schema_version') == 1 and release.get('kind') == f'mirage.v41.{family}.pair-release',
            'pair release required')
    require(release['build_id'] == build.canonical_digest(release['identity'],
                f'mirage.v41.{family}.ordered-pair-release.v1'), 'pair release digest differs')
    require(_native_composition(_release_composition(release)) == native, 'release/generation profile differs')
    require([r['rank'] for r in release['identity']['hosts']] == [0,1], 'release rank order differs')
    if native: reader.check()
    return release


def _target(manifest, release):
    supplied = copy.deepcopy(manifest['target'])
    composition = _release_composition(release)
    require(supplied.pop('release_build_id', None) == release['build_id'] and
            supplied.get('schema_version') == (3 if composition else 2), 'target release/schema join required')
    if composition is not None:
        for name in ('architecture_profile','composition_sha256','source_layout_sha256'):
            require(name in supplied, 'target composition field missing')
            supplied.pop(name)
    supplied['schema_version'] = 1
    require(build.derive_target(supplied,release['build_id'],composition=composition) == manifest['target'], 'target differs')
    if composition is not None:
        for host in manifest['hosts']:
            acceptance = host['acceptance']
            require(acceptance['documents']['composition-lock.json'] == release['identity']['common']['composition'] and
                    acceptance['plan'].get('composition_sha256') == composition.composition_sha256 and
                    acceptance['plan'].get('source_lock_sha256') == composition.source.source_sha256,
                    'target destination composition differs')
    require(supplied['package_sha256'] == [h['acceptance']['documents']['model/model.index.json']['sha256']
                                          for h in manifest['hosts']], 'target model-index file bytes differ')
    require(supplied['activation_sha256'] == [h['acceptance']['documents']['activation.json']['sha256']
                                             for h in manifest['hosts']], 'target activation file bytes differ')
    require(supplied['build_id'] == release['identity']['packages'][0]['build_id'] ==
            release['identity']['packages'][1]['build_id'], 'package build identity differs')


def runtime_commands(manifest, host, state):
    stage = Path(host['stage'])
    target = str(state/'target.json')
    policy = session_policy(manifest)
    native = _native_generation(manifest)
    if native:
        _native_generation_policy(manifest)
        require(type(host.get('rank')) is int and host['rank'] in (0,1) and
                host == manifest['hosts'][host['rank']], 'native runtime host differs from generation')
    explicit = native or manifest.get('purpose') == 'diagnostic'
    joint_rows = str(manifest['scheduling']['joint_decode']) if explicit else '0'
    quantum = str(manifest['scheduling']['quantum']) if explicit else '4096'
    duty_percent = str(manifest['scheduling']['duty_percent']) if explicit else '50'
    argv = [host['native'],str(stage/'activation.json'),'--serve-session','--cluster',
            host['local_address'],host['peer_address'],str(manifest['tp_port']),host['peer_key_file'],
            manifest['generation_id'],manifest['connection_id']]
    env = {'PATH':'/usr/bin:/bin','LANG':'C','MIRAGE_V41_TP_RANK':str(host['rank']),
           'MIRAGE_V41_EXPERT_BACKEND':'mxfp4' if native else 'nvfp4','MIRAGE_TARGET_MANIFEST':target,
           'MIRAGE_SESSION_RESIDENT_STATES':str(manifest['resident_states']),
           'MIRAGE_SESSION_SIDE_SLOTS':str(policy['side_slots']),
           'MIRAGE_SESSION_AUX_POSITIONS':str(policy['side_positions']),
           'MIRAGE_SESSION_CHECKPOINTS':str(policy['checkpoints']),
           'MIRAGE_SESSION_AUX_CHECKPOINTS':str(policy['aux_checkpoints']),
           'MIRAGE_SESSION_CHECKPOINT_INTERVAL':str(policy['checkpoint_interval']),
           'MIRAGE_V41_CURSOR_STDIO':'1',
           'MIRAGE_V41_SPECULATE':'0','MIRAGE_V41_LOOKAHEAD':'0',
           'MIRAGE_V41_PREFILL_OVERLAP':'1' if manifest['scheduling']['prefill_overlap'] else '0',
           'MIRAGE_V41_JOINT_ROWS':joint_rows,
           'MIRAGE_TP2_ACTIVATION_DEADLINE_S':str(manifest['bounds']['activation_seconds'])}
    if native: env['MIRAGE_V41_NVFP4_PAIRED_GATHERED_QUANT'] = '0'
    env.update(host['network_env'])
    frontend = {'PATH':'/usr/bin:/bin','LANG':'C','MIRAGE_FRONTEND':'deepseek-v4.1' if native else 'deepseek-v4.1-nvfp4',
        'MIRAGE_TOKENIZER':host['tokenizer'],'MIRAGE_TARGET_MANIFEST':target,
        'MIRAGE_BACKEND':str(state/'attach'),'MIRAGE_CURSOR_BACKEND':'1',
        'MIRAGE_CURSOR_MAX_ACTIVE':str(manifest['active_limit']),'MIRAGE_CURSOR_QUANTUM':quantum,
        'MIRAGE_CURSOR_PREFILL_SCHEDULING':manifest['scheduling']['prefill_mode'],
        'MIRAGE_CURSOR_PREFILL_DUTY_PERCENT':duty_percent,
        'MIRAGE_CURSOR_JOINT_ROWS':joint_rows,'SERVER_ADDR':host.get('server_addr',''),
        'MIRAGE_CURSOR_READY_S':str(int(manifest['bounds']['ready_seconds'])),
        'MIRAGE_CURSOR_OPERATION_S':str(int(manifest['bounds']['request_seconds'])),
        'MIRAGE_CURSOR_SHUTDOWN_S':'5','MIRAGE_CURSOR_QUEUE_S':'5',
        'MIRAGE_CURSOR_REQUEST_S':str(int(manifest['bounds']['request_seconds'])),
        'MIRAGE_CURSOR_CANCEL_S':str(int(manifest['bounds']['request_seconds'])+1)}
    if manifest.get('purpose') == 'diagnostic' and 'contended_quantum' in manifest['scheduling']:
        frontend['MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM'] = str(manifest['scheduling']['contended_quantum'])
    if native and 'performance' in manifest:
        native_env, frontend_env = native_performance.environment(manifest['performance'])
        env.update(native_env); frontend.update(frontend_env)
    if native and 'rdma' in host:
        env.update(NCCL_IB_HCA=host['rdma']['hca'], NCCL_IB_GID_INDEX=str(host['rdma']['gid_index']))
    return argv,env,frontend


def _shape(manifest):
    expected = {'schema_version','kind','generation_id','connection_id','release','hosts','target',
                'resident_states','active_limit','positions','physical_lanes','scheduling','tp_port',
                'bounds','request','purpose','qualification','component_evidence','generation_sha256'}
    optional = {'session_policy'} | ({'performance'} if _native_generation(manifest) else set())
    require(expected <= set(manifest) <= expected | optional and manifest['schema_version'] == 1 and
            manifest['kind'] == (NATIVE_DOMAIN if _native_generation(manifest) else DOMAIN), 'final generation shape differs; draft is not launchable')
    body = dict(manifest); actual = body.pop('generation_sha256')
    require(digest(body) == actual, 'generation immutable digest differs')
    for key in ('generation_id','connection_id'):
        require(isinstance(manifest[key],str) and re.fullmatch('[a-f0-9]{64}',manifest[key]) and
                any(c != '0' for c in manifest[key]), 'nonzero 64-hex identity required')
    n, active = manifest['resident_states'],manifest['active_limit']
    require(type(n) is int and 1 <= n <= 8 and type(active) is int and 1 <= active <= n,
            'resident/active count outside public range')
    require(manifest['positions'] == [1_048_576]*n and manifest['physical_lanes'] == 1,
            'generation scheduling differs')
    session_policy(manifest)
    require(type(manifest['tp_port']) is int and 1024 <= manifest['tp_port'] <= 65534,
            'TP port and port+1 must be unprivileged valid ports')
    require(manifest['purpose'] in ('candidate','promoted','diagnostic'), 'generation purpose differs')
    require(manifest['purpose'] != 'promoted', 'promoted mode requires pending Task8/9 receipt integration')
    diagnostic = manifest['purpose'] == 'diagnostic'
    scheduling = manifest['scheduling']
    if _native_generation(manifest):
        _native_generation_policy(manifest)
    elif diagnostic:
        require(type(scheduling) is dict and
                set(prepare.SCHEDULING) <= set(scheduling) <= set(prepare.SCHEDULING) | {'contended_quantum'} and
                scheduling['prefill_mode'] in ('fixed','adaptive') and
                type(scheduling['duty_percent']) is int and 1 <= scheduling['duty_percent'] <= 100 and
                type(scheduling['prefill_overlap']) is bool and
                type(scheduling['quantum']) is int and 1 <= scheduling['quantum'] <= 32768 and
                type(scheduling['joint_decode']) is int and
                (scheduling['joint_decode'] == 0 or 2 <= scheduling['joint_decode'] <= min(active,n,8)) and
                all(type(scheduling[k]) is type(v) and scheduling[k] == v
                    for k,v in prepare.SCHEDULING.items() if k not in ('prefill_mode','duty_percent','prefill_overlap','joint_decode','quantum')),
                'generation scheduling differs')
        if 'contended_quantum' in scheduling:
            require(scheduling['prefill_mode'] == 'adaptive' and
                    type(scheduling['contended_quantum']) is int and
                    1 <= scheduling['contended_quantum'] <= scheduling['quantum'],
                    'generation contended quantum differs')
    else:
        require(scheduling == prepare.SCHEDULING, 'generation scheduling differs')
    require(set(manifest['bounds']) == {'activation_seconds','ready_seconds','request_seconds','qualification_seconds'},
            'generation bounds required')
    require(all(type(v) is int and 0 < v <= 7200
                for k,v in manifest['bounds'].items() if k != 'qualification_seconds'), 'generation bounds invalid')
    qualification = manifest['bounds']['qualification_seconds']
    require((diagnostic and qualification is None) or
            (type(qualification) is int and manifest['bounds']['ready_seconds'] <= qualification <= 7200),
            'qualification bound invalid')
    require(5 <= manifest['bounds']['request_seconds'] <= (3600 if diagnostic else 120),
            'request/qualification bounds invalid')
    require(set(manifest['request']) == {'prompt','max_tokens'} and
            isinstance(manifest['request']['prompt'],str) and 0 < len(manifest['request']['prompt']) <= 2048 and
            type(manifest['request']['max_tokens']) is int and 1 <= manifest['request']['max_tokens'] <= 64,
            'bounded real request required')
    require(len(manifest['hosts']) == 2 and [h['rank'] for h in manifest['hosts']] == [0,1] and
            manifest['hosts'][0]['host_id'] != manifest['hosts'][1]['host_id'], 'ordered unique hosts required')
    for host in manifest['hosts']:
        allowed_host = {'rank','host_id','stage','artifact_root','build_host','finalization','transport',
            'python','container_python','source_root','state_root','native','frontend','image_id',
            'driver','driver_version','container_runtime','container_runtime_version','runtime_driver',
            'runtime_driver_libraries','local_address','peer_address','links','network_env','tokenizer',
            'peer_key_file','server_addr','api_token_file','acceptance','boot_id','guard_program','guard_sha256','seccomp_policy'}
        if _native_generation(manifest): allowed_host.add('rdma')
        require(set(host) <= allowed_host, 'undeclared host configuration/secret material rejected')
        policy = host['seccomp_policy']; data = _seccomp_bytes()
        require(set(policy) == {'path','bytes','sha256'} and policy['bytes'] == len(data) and
                policy['sha256'] == hashlib.sha256(data).hexdigest(), 'generation seccomp identity differs')
        absolute(policy['path'],check_links=False)
        require(all(isinstance(value,str) and '\x00' not in value and '\n' not in value and '/stubs/' not in value
                    for value in host['network_env'].values()), 'runtime environment value invalid')
        for key in ('stage','native','frontend','artifact_root','state_root','python','source_root','tokenizer','peer_key_file'):
            absolute(host[key],check_links=False)
        require(ipaddress.ip_address(host['local_address']).version == 4 and
                ipaddress.ip_address(host['peer_address']).version == 4, 'socket TP2 requires explicit IPv4 endpoints')
        require(host['network_env'].keys() <= {'NCCL_SOCKET_IFNAME','NCCL_IB_DISABLE','NCCL_PROTO',
                    'NCCL_RUNTIME_CONNECT','NCCL_MAX_NCHANNELS','LD_LIBRARY_PATH'}, 'undeclared runtime policy')
        ib = host['network_env'].get('NCCL_IB_DISABLE')
        native_rdma = _native_generation(manifest) and _nccl_transport(host['network_env']) == 'rdma'
        require(ib in (('0','1') if diagnostic or native_rdma else ('1',)),
                'optional RDMA must remain disabled outside diagnostic mode or the sealed 1017 rdma profile')
        require(host['image_id'].startswith('sha256:') and re.fullmatch('sha256:[a-f0-9]{64}',host['image_id']),
                'immutable runtime image required')
        require(host['links'] and all(re.fullmatch('[A-Za-z0-9_.:-]+',v) for v in host['links']), 'required links missing')
        require(host['transport']['kind'] in ('local','ssh'), 'transport invalid')
        if host['transport']['kind'] == 'ssh':
            require(re.fullmatch('[A-Za-z0-9_.@:-]+',host['transport']['destination']), 'SSH destination invalid')
            absolute(host['transport']['known_hosts'])
    a,b = manifest['hosts']
    require(a['peer_address'] == b['local_address'] and b['peer_address'] == a['local_address'], 'TP endpoints differ')
    endpoint = a['server_addr'].rsplit(':',1)
    ipaddress.ip_address(endpoint[0])
    require(len(endpoint) == 2 and endpoint[1].isdigit() and 1024 <= int(endpoint[1]) <= 65535 and
            int(endpoint[1]) not in (manifest['tp_port'],manifest['tp_port']+1), 'HTTP/TP ports overlap')
    absolute(a['api_token_file'],check_links=False)



COMPONENT_GATES = {'fp8':('mirage_deepseek_v41_fp8_gemv_test',0),
    'engram-negative':('mirage_deepseek_v41_engram_hash_driver_test',2),
    'engram':('mirage_deepseek_v41_engram_hash_driver_test',0),
    'descriptor':('mirage_deepseek_v41_nvfp4_descriptor_contract_test',0),
    'nvfp4-ffn':('mirage_deepseek_v41_nvfp4_ffn_test',0)}


NATIVE_RECORD_FIELDS = ('launch','completion','guard','telemetry','stop')
NATIVE_EXCLUSIVITY_FIELDS = {'schema_version','kind','reservation_id','controller','hosts',
    'started_at','ended_at','prior','jobs'}
NATIVE_JOB_FIELDS = {'job_id','hosts','started_at','ended_at','observation','records'}


class _NativeEvidence:
    """Hash the same byte snapshots we parse; retain every ordinary-file identity."""
    def __init__(self):
        self.pins = []
        self.snapshots = {}

    def path(self, pin, *, retain=True):
        from mirage.io_reader import LocalFileIdentity
        require(type(pin) is dict and set(pin) == {'path','bytes','sha256'} and
                type(pin['bytes']) is int and pin['bytes'] >= 0 and type(pin['sha256']) is str and
                re.fullmatch('[a-f0-9]{64}',pin['sha256']), 'native file pin types differ')
        path = guard.regular(pin['path'])
        captured, = build._native_file_pins([path])
        digest, chunks, total = hashlib.sha256(), [], 0
        with path.open('rb') as stream:
            require(LocalFileIdentity.from_stat(os.fstat(stream.fileno())) == captured.file,
                    'native evidence changed before opening')
            while chunk := stream.read(1024*1024):
                digest.update(chunk); total += len(chunk)
                if retain: chunks.append(chunk)
            require(LocalFileIdentity.from_stat(os.fstat(stream.fileno())) == captured.file,
                    'native evidence changed while reading')
        require(total == pin['bytes'] and digest.hexdigest() == pin['sha256'], 'native evidence bytes differ')
        self.pins.append(captured)
        if retain: self.snapshots[path] = b''.join(chunks)
        guard.regular(path)
        require(LocalFileIdentity.from_stat(path.stat()) == captured.file, 'native evidence path identity changed')
        return path

    def json(self, pin):
        return self.load(self.path(pin))

    def load(self, path):
        return json.loads(self.snapshots[path])

    def text(self, path):
        return self.snapshots[path].decode('utf-8')

    def check(self):
        from mirage.adapters.deepseek_v41_native_overlay import _check_pins
        try:
            # regular() also rejects new symlink traversal at the final boundary.
            for pin in self.pins: guard.regular(pin.path)
            _check_pins(self.pins)
        except (OSError,ValueError) as exc:
            raise DeployError('native evidence ordinary-file identity changed') from exc


def _native_bounds(start, end):
    require(all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in (start,end)) and start < end,
            'finite native evidence bounds required')


def _native_identity(value):
    return type(value) is str and bool(value) and '\x00' not in value and '\n' not in value


def _validate_native_exclusivity(receipt, gate_intervals):
    require(type(receipt) is dict and set(receipt) == NATIVE_EXCLUSIVITY_FIELDS and
            type(receipt['schema_version']) is int and receipt['schema_version'] == 1 and
            receipt['kind'] == 'mirage.v41.native.exclusivity', 'native exclusivity shape differs')
    require(type(receipt['reservation_id']) is str and re.fullmatch('[a-f0-9]{64}',receipt['reservation_id']) and
            receipt['reservation_id'] != '0'*64, 'native reservation identity differs')
    controller = receipt['controller']
    require(type(controller) is dict and set(controller) == {'host_id','boot_id'} and
            all(_native_identity(v) for v in controller.values()), 'native controller identity required')
    hosts = receipt['hosts']
    require(type(hosts) is list and len(hosts) == 2 and
            all(type(h) is dict and set(h) == {'rank','host_id','boot_id'} and type(h['rank']) is int and
                h['rank'] == r and _native_identity(h['host_id']) and _native_identity(h['boot_id'])
                for r,h in enumerate(hosts)) and hosts[0]['host_id'] != hosts[1]['host_id'],
            'native ordered host/boot identities required')
    _native_bounds(receipt['started_at'],receipt['ended_at'])
    prior = receipt['prior']
    require(type(prior) is dict and set(prior) == {'ownership','stop','host_stops','observation','record_pins'}, 'native prior stop closure differs')
    ownership, aggregate, stops = prior['ownership'], prior['stop'], prior['host_stops']
    observation = prior['observation']
    require(set(prior['record_pins']) == {'ownership','stop','host_stops'} and
            set(observation) == {'schema_version','kind','reservation_id','controller','hosts','observed_at','records_sha256'} and
            type(observation['schema_version']) is int and observation['schema_version'] == 1 and
            observation['kind'] == 'mirage.v41.native.prior-stop-observation' and
            observation['reservation_id'] == receipt['reservation_id'] and observation['controller'] == controller and
            build._canonical(observation['hosts']) == build._canonical(hosts) and
            type(observation['observed_at']) in (int,float) and math.isfinite(observation['observed_at']) and
            receipt['started_at'] <= observation['observed_at'] <= receipt['ended_at'] and
            observation['records_sha256'] == build.canonical_digest(prior['record_pins'],
                'mirage.v41.native.prior-stop-records.v1'), 'native prior stop controller observation differs')
    stopped_at = observation['observed_at']
    generation = ownership['generation_id']
    require(type(generation) is str and re.fullmatch('[a-f0-9]{64}',generation) and generation != '0'*64 and
            aggregate['generation_id'] == generation and aggregate['confirmed_stopped'] is True and
            aggregate['state'] == 'stopped' and len(ownership['hosts']) == len(aggregate['hosts']) == len(stops) == 2,
            'native confirmed prior model stop required')
    for host,owner,result,stop in zip(hosts,ownership['hosts'],aggregate['hosts'],stops):
        require(all(owner[k] == host[k] and type(owner[k]) is type(host[k]) for k in host) and
                result['ok'] is True and result['value'] == stop and stop['generation_id'] == generation and
                type(stop['rank']) is int and stop['rank'] == host['rank'] and stop['boot_id'] == host['boot_id'] and
                stop['confirmed_stopped'] is True and stop['errors'] == [] and
                stop['pending_launch'] is False and stop['frontend_pending'] is False,
                'native prior host stop/ownership/boot join differs')
    jobs = receipt['jobs']
    _validate_native_job_intervals(jobs)
    declared = []
    for job in jobs:
        require(set(job) == NATIVE_JOB_FIELDS | {'record_pins'}, 'normalized native job shape differs')
        require(all(h in [host['host_id'] for host in hosts] for h in job['hosts']) and
                stopped_at <= job['started_at'] < job['ended_at'] <= receipt['ended_at'],
                'native job outside reservation')
        observation = job['observation']
        require(set(observation) == {'schema_version','kind','reservation_id','job_id','controller','hosts',
                'started_at','ended_at','records_sha256'} and type(observation['schema_version']) is int and
                observation['schema_version'] == 1 and observation['kind'] == 'mirage.v41.native.job-observation' and
                observation['controller'] == controller and observation['reservation_id'] == receipt['reservation_id'] and
                all(type(observation[k]) is type(job[k]) and observation[k] == job[k]
                    for k in ('job_id','hosts','started_at','ended_at')) and
                observation['records_sha256'] == build.canonical_digest(job['record_pins'],'mirage.v41.native.job-records.v1'),
                'native controller job observation differs')
        require(type(job['records']) is list and len(job['records']) == len(job['record_pins']) == len(job['hosts']),
                'native job host record closure differs')
        ranks = []
        for record,pins in zip(job['records'],job['record_pins']):
            require(set(record) == set(pins) == {'rank',*NATIVE_RECORD_FIELDS} and
                    type(record['rank']) is int and type(pins['rank']) is int and
                    record['rank'] == pins['rank'] and record['rank'] in (0,1), 'native record rank differs')
            host = hosts[record['rank']]; ranks.append(record['rank'])
            launch,completion,screen,stop = (record[k] for k in ('launch','completion','guard','stop'))
            require(launch['host_id'] == host['host_id'] and type(launch['rank']) is int and
                    launch['rank'] == host['rank'] and launch['boot_id'] == host['boot_id'] and
                    stop['boot_id'] == host['boot_id'] and stop['cid'] == launch['cid'] and
                    type(launch['cid']) is str and re.fullmatch('[a-f0-9]{64}',launch['cid']) and
                    ('job_id' not in launch or launch['job_id'] == job['job_id']), 'native job host/boot/CID join differs')
            require(completion['executed'] is True and completion['container_stopped'] is True and
                    completion['oom_killed'] is False and type(completion['container_exit_code']) is int and
                    type(screen['exit_code']) is int and screen['exit_code'] == completion['container_exit_code'] and
                    screen['child_stopped'] is True and screen['stop_reason'] is None and screen['timeout'] is False and
                    stop['confirmed_stopped'] is True, 'native job closure/guard failed')
            _native_bounds(launch['started_at'],completion['ended_at'])
            samples = record['telemetry']
            require(type(samples) is list and len(samples) >= 2, 'native local telemetry required')
            previous = None
            for sample in samples:
                require(all(type(sample[k]) in (int,float) and math.isfinite(sample[k])
                            for k in ('observed_at','now')) and sample['boot_id'] == host['boot_id'] and
                        guard.qualification_stop_reason(sample,previous) is None and
                        guard.qualification_stop_reason(sample,None) is None and
                        (previous is None or 0 <= sample['observed_at']-previous['observed_at'] <= 5),
                        'native local telemetry/boot/reserve failed')
                previous = sample
            require(samples[0]['observed_at'] <= launch['started_at'] < completion['ended_at'] <= samples[-1]['now'],
                    'native local telemetry coverage differs')
        require(ranks == sorted(set(ranks)) and [hosts[r]['host_id'] for r in ranks] == job['hosts'],
                'native job ordered hosts differ')
        declared.append({k:job[k] for k in ('job_id','hosts','started_at','ended_at')})
    require(type(gate_intervals) is list and declared == gate_intervals,
            'native declared job list differs from authenticated gate intervals')


def validate_native_exclusivity(receipt: dict, gate_intervals: list[dict]) -> None:
    """Pure validation of decoded, already byte-authenticated root evidence.

    The normalized shape retains serialized descriptor records as record_pins;
    prior/observations/records contain decoded bodies, telemetry a sample list.
    Controller times establish global order; host-local times only prove coverage.
    """
    try:
        _validate_native_exclusivity(receipt,gate_intervals)
    except (KeyError,TypeError,ValueError,IndexError) as exc:
        if isinstance(exc,DeployError): raise
        raise DeployError('malformed native exclusivity evidence') from exc


def _native_component_exclusivity(evidence, hosts, reader):
    try:
        receipt = reader.json(evidence['exclusivity'])
        require(set(receipt) == NATIVE_EXCLUSIVITY_FIELDS, 'native exclusivity shape differs')
        require(set(receipt['prior']) == {'ownership','stop','host_stops','observation'}, 'native prior evidence shape differs')
        original_jobs = copy.deepcopy(receipt['jobs'])
        prior_pins = {k:copy.deepcopy(receipt['prior'][k]) for k in ('ownership','stop','host_stops')}
        receipt['prior'] = {'record_pins':prior_pins,'observation':reader.json(receipt['prior']['observation']),
            'ownership':reader.json(receipt['prior']['ownership']),
            'stop':reader.json(receipt['prior']['stop']),
            'host_stops':[reader.json(pin) for pin in receipt['prior']['host_stops']]}
        intervals = []
        gates = {(row['rank'],gate['job_id']):gate for row in evidence['hosts'] for gate in row['gates'].values()}
        require(len(gates) == len(original_jobs) == 14, 'native component requires fourteen unique jobs')
        for job in receipt['jobs']:
            require(set(job) == NATIVE_JOB_FIELDS and len(job['records']) == len(job['hosts']) == 1,
                    'native component one-host job closure differs')
            job['record_pins'] = copy.deepcopy(job['records'])
            job['observation'] = reader.json(job['observation'])
            decoded = []
            for pins in job['record_pins']:
                require(set(pins) == {'rank',*NATIVE_RECORD_FIELDS}, 'native job record pin shape differs')
                gate = gates.pop((pins['rank'],job['job_id']))
                require(all(gate[k] == pins[k] for k in NATIVE_RECORD_FIELDS), 'native gate/job raw descriptors differ')
                record = {'rank':pins['rank']}
                for key in NATIVE_RECORD_FIELDS:
                    path = reader.path(pins[key])
                    record[key] = ([json.loads(line) for line in reader.text(path).splitlines() if line.strip()]
                                   if key == 'telemetry' else reader.load(path))
                decoded.append(record)
            job['records'] = decoded
            intervals.append({k:job['observation'][k] for k in ('job_id','hosts','started_at','ended_at')})
        require(not gates, 'native component job omitted')
        if hosts is not None:
            require(receipt['hosts'] == [{k:h[k] for k in ('rank','host_id','boot_id')} for h in hosts],
                    'native current runtime host boots differ')
        else:
            require([(h['rank'],h['host_id']) for h in receipt['hosts']] ==
                    [(h['rank'],h['host_id']) for h in evidence['hosts']], 'native component host identities differ')
        validate_native_exclusivity(receipt,intervals)
    except (KeyError,TypeError,ValueError,IndexError) as exc:
        if isinstance(exc,DeployError): raise
        raise DeployError('malformed native component exclusivity') from exc


NATIVE_COMPONENT_GATES = {
    'fp8': ('mirage_deepseek_v41_fp8_gemv_test', 0),
    'engram-positive': ('mirage_deepseek_v41_engram_hash_driver_test', 0),
    'engram-negative': ('mirage_deepseek_v41_engram_hash_driver_test', 2),
    'native-fp4': ('mirage_deepseek_v41_fp4_gemv_test', 0),
    'native-prefill-ffn': ('mirage_deepseek_v41_prefill_ffn_test', 0),
    'attention-1017-quant': ('mirage_deepseek_v41_decode_twins_test', 0),
    'attention-1017-wo': ('mirage_deepseek_v41_prefill_attention_test', 0),
}


def _validate_native_numerical(name, argv, stdout, assigned):
    arguments = {
        'native-fp4': ['--rounds=1'],
        'native-prefill-ffn': ['--rounds=1','--sizes=1,16,256,16384','--wave-pairs=4096'],
        'attention-1017-quant': [], 'attention-1017-wo': ['--components'],
    }
    require(argv[1:] == arguments[name], 'native gate exact command differs')
    if name == 'native-fp4':
        require('V4.1 fp4_gemv_m1 bit-exact gate passed' in stdout and
                'admitted cubins: SHA-256 pins verified (built-in)' in stdout,
                'native FP4 actual bit-exact/AOT execution missing')
        twin = next((a for a in assigned['aot']['cubins'] if a['path'].endswith('/fp4_gemv.cubin')), None)
        require(twin is not None and 'twin cubin SHA-256 '+twin['sha256'] in stdout,
                'native FP4 executed twin pin differs')
        counts = re.findall(r'owner-subset cases by route count 0\.\.6:((?: \d+){7}) \(x2 owners, capacity 1 and 16\)', stdout)
        require(counts and all(all(int(n) > 0 for n in row.split()) for row in counts),
                'native FP4 owner coverage missing')
        negative = re.findall(r'negative control \(one activation scale \+1 ulp for the twin\): mismatched=(\d+) \(must be > 0\)', stdout)
        tallies = re.findall(r'cases=(\d+) failed_cases=(\d+) values=(\d+) mismatched=(\d+)', stdout)
        require(negative and all(int(n) > 0 for n in negative) and tallies and
                all(int(c) > 0 and int(v) > 0 and f == m == '0' for c,f,v,m in tallies),
                'native FP4 numerical/negative control failed')
    elif name == 'native-prefill-ffn':
        coverage = re.findall(r'^native_prefill_coverage rows=(\d+) rounds=1 ordered_arrival=1 subset=1 mismatches=0$', stdout, re.M)
        require(coverage == ['1','16','256','16384'] and
                re.search(r'^GATE 1 round\(s\),', stdout, re.M) and
                re.search(r'TOTAL\s+values\s+[1-9]\d*\s+mismatches 0', stdout) and
                stdout.rstrip().endswith('PASS'), 'native prefill actual size/arrival/subset coverage missing')
    elif name == 'attention-1017-quant':
        require('attention profiles (N512 oracle, complete BF16 bytes + scratch guards): bit-identical' in stdout and
                re.search(r'decode twins: [1-9]\d* cases, 0 failing', stdout),
                'native 1017 quantization coverage missing')
    else:
        for rows in (1,2,4,8,16,33):
            for alias in (0,1):
                for check in ('attended','grouped WO-A','reused o_fp8','WO-B','attended tail',
                              'invalid WO profile','invalid WO leaves attended'):
                    label = f'PASS wo profile=1 rows={rows} alias_partial={alias} {check}: 0 / '
                    require(label in stdout, 'native 1017 WO byte/profile coverage missing')
        require(re.search(r'v41_prefill_attention_test: [1-9]\d* passed, 0 failed', stdout),
                'native 1017 WO final zero failures missing')


def validate_component_evidence(desc, release, hosts=None, _reader=None):
    """Narrow new wrapper around actual byte-pinned gate/guard/stop evidence.

    This is component correctness only, never a Task8/9 promotion grant.
    """
    native = release.get('kind') == 'mirage.v41.native.pair-release'
    reader = (_reader or _NativeEvidence()) if native else None
    evidence = reader.json(desc) if native else guard.get(verify(desc))
    gates = NATIVE_COMPONENT_GATES if native else COMPONENT_GATES
    if native:
        require(type(evidence['schema_version']) is int, 'native component schema requires integer')
    require(set(evidence) == ({'schema_version','kind','hosts','exclusivity'} if native else {'schema_version','kind','hosts'}) and evidence['schema_version'] == 1 and
            evidence['kind'] == ('mirage.v41.native.component-admission' if native else 'mirage.v41.nvfp4.component-admission') and len(evidence['hosts']) == 2,
            'new exact component evidence required')
    from .literals import FIXTURES
    fixture_hashes = {p.name:guard.sha(p) for p in (FIXTURES/'deepseek_v41_engram_hash').iterdir()
                      if p.name != 'README.md' and p.is_file()}
    for row,assigned in zip(evidence['hosts'],release['identity']['hosts']):
        if hosts is not None:
            runtime = hosts[assigned['rank']]
            for key in ('image_id','driver','driver_version','container_runtime','container_runtime_version','runtime_driver_libraries'):
                require(row.get(key) == runtime.get(key), 'component runtime/driver observation differs')
        for key in ('rank','host_id','local_build_id'):
            require(row.get(key) == assigned[key], 'component host/build join differs')
        require(row.get('artifact_bundle_id') == assigned['artifact_bundle']['bundle_id'] and
                row.get('aot_artifact_set_id') == assigned['aot']['artifact_set_id'], 'component artifact/AOT set differs')
        require(set(row['gates']) == set(gates), 'complete component gate inventory required')
        for name,(binary,exit_code) in gates.items():
            gate = row['gates'][name]
            require(set(gate) == ({'executable','launch','completion','guard','telemetry','stop','stdout','stderr','summary','job_id'} if native else {'executable','launch','completion','guard','telemetry','stop','stdout','stderr','summary'}),
                    'component raw evidence closure differs')
            paths = {key:(reader.path(pin,retain=key != 'executable') if native else verify(pin))
                     for key,pin in gate.items() if pin is not None and key != 'job_id'}
            artifact = next(item for item in assigned['artifacts'] if item['name'] == binary)
            require(gate['executable']['sha256'] == artifact['sha256'] and
                    gate['executable']['bytes'] == artifact['bytes'], 'component executable differs')
            launch,completion,screen,stop = ((reader.load(paths[k]) if native else guard.get(paths[k])) for k in ('launch','completion','guard','stop'))
            require(all(launch.get(k) == row[k] for k in ('rank','host_id','local_build_id','artifact_bundle_id','aot_artifact_set_id')),
                    'component launch identity differs')
            require(launch.get('executable_sha256') == artifact['sha256'] and
                    isinstance(launch.get('argv'),list) and launch['argv'] and
                    Path(launch['argv'][0]).name == binary and re.fullmatch('[a-f0-9]{64}',launch.get('cid','')),
                    'actual component launch required')
            require(completion.get('container_exit_code') == exit_code and completion.get('oom_killed') is False and
                    completion.get('container_stopped') is True and completion.get('executed') is True and
                    screen.get('exit_code') == exit_code and screen.get('child_stopped') is True and
                    screen.get('stop_reason') is None and screen.get('timeout') is False and
                    stop.get('confirmed_stopped') is True and stop.get('cid') == launch['cid'],
                    'component execution/guard/closure failed')
            samples = [json.loads(line) for line in
                       (reader.text(paths['telemetry']) if native else paths['telemetry'].read_text()).splitlines() if line.strip()]
            require(len(samples) >= 2, 'component telemetry before/after required')
            previous = None
            for sample in samples:
                require(guard.qualification_stop_reason(sample,previous) is None and
                        guard.qualification_stop_reason(sample,None) is None and
                        sample['boot_id'] == launch.get('boot_id'), 'component critical telemetry failed')
                require(previous is None or 0 <= sample['observed_at']-previous['observed_at'] <= 5,
                        'component telemetry gap exceeds five seconds')
                previous = sample
            require(samples[0]['observed_at'] <= launch['started_at'] <= completion['ended_at'] <= samples[-1]['now'],
                    'component telemetry does not cover execution')
            stdout = reader.text(paths['stdout']) if native else paths['stdout'].read_text()
            if native and name == 'fp8':
                flags = launch['argv'][1:]
                require(len(flags) == 3 and '--repeats=1' in flags and '--plugin-cases=3' in flags and
                        sum(flag.startswith('--cubins=/') for flag in flags) == 1, 'native FP8 fixed arguments differ')
            if native and name.startswith('engram'):
                flags = launch['argv'][1:]
                require(len(flags) == (3 if name == 'engram-negative' else 2) and
                        sum(flag.startswith('--fixture=/') for flag in flags) == 1 and
                        '--summary='+str(paths['summary']) in flags and
                        ('--negative' in flags) == (name == 'engram-negative'), 'native original Engram fixed arguments differ')
            if name == 'fp8':
                cases = re.findall(r'cases=12 failed=0 values=(\d+) mismatched=0 guard_violations=0',stdout)
                require(len(cases) == 8 and sum(map(int,cases)) == 700416 and
                        'cases=96 values=700416 mismatched=0' in stdout and
                        'cases=3 values=15360 mismatched=0' in stdout and
                        '--repeats=1' in launch['argv'] and '--plugin-cases=3' in launch['argv'],
                        'FP8 actual numerical/guard coverage differs')
            elif name.startswith('engram'):
                require(gate['summary'] is not None, 'Engram actual summary required')
                summary = reader.load(paths['summary']) if native else guard.get(paths['summary'])
                expected = {'schema':'mirage.v41.engram-hash-driver-test.v1','cases':2,
                    'module_load_count':1,'function_load_count':2,'executed_kernel_count':4,
                    'update_cache_launches':2,'hash_ngrams_launches':2,'hash_values_checked':528,
                    'cache_values_checked':64,'guard_checks':8,'guard_violations':0,'cache_mismatches':0,
                    'hash_mismatches':1 if name == 'engram-negative' else 0,
                    'negative_reference':name == 'engram-negative','skipped':False}
                require(all(summary.get(k) == value and (not native or type(summary.get(k)) is type(value))
                            for k,value in expected.items()) and
                        summary.get('fixture_sha256') == fixture_hashes and
                        ('--negative' in launch['argv']) == (name == 'engram-negative'),
                        'Engram execution/negative/original fixture differs')
                cubin = next(item for item in assigned['aot']['cubins'] if item['path'].endswith('/engram_hash.cubin'))
                require(summary.get('cubin_sha256') == cubin['sha256'], 'executed Engram cubin differs')
            elif native:
                _validate_native_numerical(name,launch['argv'],stdout,assigned)
            else:
                require(stdout.strip() == binary+': PASS' and len(launch['argv']) == 1,
                        'native descriptor/FFN actual PASS execution missing')
    if native:
        _native_component_exclusivity(evidence,hosts,reader)
        reader.check()
    return evidence

def validate_generation(manifest: dict) -> dict:
    _shape(manifest)
    native_reader = _NativeEvidence() if _native_generation(manifest) else None
    release = _release(manifest,reader=native_reader)
    _target(manifest,release)
    if manifest['purpose'] == 'diagnostic':
        require(manifest['component_evidence'] is None and manifest['qualification'] is None,
                'diagnostic mode must remain unqualified without component evidence')
    else:
        if native_reader is not None:
            validate_component_evidence(manifest['component_evidence'],release,manifest['hosts'],native_reader)
        else:
            validate_component_evidence(manifest['component_evidence'],release,manifest['hosts'])
    plans = []
    observations = []
    equal = _exact if native_reader is not None else lambda left,right:left == right
    for host, assigned, package in zip(manifest['hosts'],release['identity']['hosts'],release['identity']['packages']):
        require(host['host_id'] == assigned['host_id'] and equal(host['acceptance']['package'],package),
                'host/package release mapping differs')
        if native_reader is not None and host['finalization'].get('reuse_same_path'):
            _approved_host(manifest,host,release,native_reader)
        observed = ADAPTER.observe(host,manifest,release)
        require(equal(observed['acceptance'],host['acceptance']) and observed['local_build'] == assigned,
                'actual host/package/artifact join differs')
        require(observed['boot_id'] == host['boot_id'], 'host reboot requires new generation')
        require(guard.qualification_stop_reason(observed['telemetry'],None) is None, 'usable admission telemetry required')
        plans.append(observed['acceptance']['plan']); observations.append(observed)
    build._complementary_packages(plans)
    if manifest['purpose'] == 'promoted':
        raise DeployError('promoted mode requires pending Task8/9 receipt integration')
    else:
        require(manifest['qualification'] is None, 'candidate cannot inherit promotion')
    if native_reader is not None: native_reader.check()
    return {'valid':True,'generation_sha256':manifest['generation_sha256'],
            'release_build_id':release['build_id'],'observations':observations}


class LinuxAdapter:
    """Explicit bounded SSH/local operations; never shell-interpolate inputs."""
    def command(self, host, argv, *, payload=None, seconds=10, native=False, owned=False):
        transport = host['transport']
        if transport['kind'] == 'ssh':
            command = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                       '-o','UserKnownHostsFile='+transport['known_hosts'],
                       '-o','ConnectTimeout=5','-o','ServerAliveInterval=2','-o','ServerAliveCountMax=2',
                       transport['destination'],shlex.join(argv)]
        else:
            command = argv
        environment = {'PATH':'/usr/bin:/bin','HOME':str(Path.home()),'LANG':'C'}
        if native: environment['PYTHONDONTWRITEBYTECODE'] = '1'
        if owned:
            from .native_lifecycle import run_owned
            result = run_owned(command,input=None if payload is None else json.dumps(payload,allow_nan=False),
                               seconds=seconds,env=environment)
        else:
            result = subprocess.run(command,input=None if payload is None else json.dumps(payload,allow_nan=False),
                         capture_output=True,text=True,timeout=seconds,env=environment)
        require(result.returncode == 0, 'host operation failed (details withheld; inspect protected host state)')
        return json.loads(result.stdout)

    def source(self, host, operation, payload, seconds=7200, *, native=False):
        argv = ['env','PYTHONPATH='+host['source_root']+'/src:'+host['source_root'],
                host['python'],'-m','runtime.experiments.deepseek_v41.nvfp4.deploy',
                'host','--operation',operation]
        if native:
            argv.insert(2,'PYTHONDONTWRITEBYTECODE=1')
            argv.insert(4,'-B')
        if native and (operation == 'observe' or operation == 'prepare' and payload.get('reuse_same_path') is True):
            from . import native_lifecycle
            return native_lifecycle.source(self,host,argv,payload,min(seconds,native_lifecycle.METADATA_SECONDS))
        return self.command(host,argv,payload=payload,seconds=seconds,**({'native':True} if native else {}))

    def observe(self, host, manifest, release):
        return self.source(host,'observe',{'host':host,'manifest':manifest,'release':release},
                           **({'native':True} if _native_generation(manifest) else {}))

    def prepare(self, host, config, *, native=False):
        return self.source(host,'prepare',config,**({'native':True} if native else {}))

    def guard(self, host, command, generation_id, *, payload=None, seconds=10, remaining=None):
        argv = [host['python'],host['guard_program'],command,'--state-dir',
                str(Path(host['state_root'])/generation_id)]
        if remaining is not None:
            argv += ['--remaining',str(remaining)]
        if command == 'cleanup' and host.get('controller_id'):
            argv += ['--controller-id',host['controller_id']]
        return self.command(host,argv,payload=payload,seconds=seconds)

    def initialize(self, host, manifest, controller_id, secret):
        return self.source(host,'initialize',{'host':host,'manifest':manifest,
                    'controller_id':controller_id,'lease_key':secret.hex(),'release':_release(manifest)},seconds=20,
                           **({'native':True} if _native_generation(manifest) else {}))

    def renew(self, host, manifest, controller_id, sequence, secret):
        packet = guard.lease_packet({'generation_id':manifest['generation_id'],
              'controller_id':controller_id,'boot_id':host['boot_id']},sequence,secret)
        # 8 s: a starting rank can be slow to start the guard (page cache,
        # device copies); the lease itself lasts 30 s.
        return self.guard(host,'renew',manifest['generation_id'],payload=packet,seconds=8)

    def launch(self, host, manifest):
        return self.guard(host,'launch',manifest['generation_id'],seconds=4)

    def status(self, host, generation_id, *, native=False):
        return self.guard(host,'status',generation_id,seconds=8 if native else 4)

    def stop(self, host, generation_id, remaining):
        return self.guard(host,'cleanup',generation_id,seconds=max(.1,remaining),remaining=remaining)

    def request(self, host, manifest):
        return self.source(host,'request',{'host':host,'manifest':manifest},
                           seconds=manifest['bounds']['request_seconds']+2,
                           **({'native':True} if _native_generation(manifest) else {}))

    def health(self, host, manifest):
        return self.source(host,'health',{'host':host,'manifest':manifest},seconds=4,
                           **({'native':True} if _native_generation(manifest) else {}))

    def spawn_controller(self, state):
        native = _native_generation(guard.get(state/'manifest.json'))
        argv = [sys.executable] + (['-B'] if native else []) + [
            '-m','runtime.experiments.deepseek_v41.nvfp4.deploy','controller','--state-dir',str(state)]
        environment = {'PATH':'/usr/bin:/bin','HOME':str(Path.home()),'LANG':'C',
                       'PYTHONPATH':os.pathsep.join(sys.path)}
        if native: environment['PYTHONDONTWRITEBYTECODE'] = '1'
        log = os.open(state/'controller.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        try:
            child = subprocess.Popen(argv,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,
                env=environment)
        finally:
            os.close(log)
        identity = guard.process_identity(child.pid)
        require(identity is not None, 'controller exited before identity capture')
        guard.put(state/'controller.json',identity)
        return child


ADAPTER = LinuxAdapter()


def _install_guard(host):
    root = Path(host['state_root'])
    if not root.exists():
        guard.protect_directory(root,create=True)
    guard.protect_directory(root)
    source = Path(guard.__file__)
    target = root/('guard-'+guard.sha(source)+'.py')
    if not target.exists():
        fd = os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as stream:
            stream.write(source.read_bytes()); stream.flush(); os.fsync(stream.fileno())
    require(guard.sha(target) == guard.sha(source), 'installed standalone owner differs')
    return str(target)


def _seccomp_bytes():
    # Unmodified official Moby policy, pinned independently of runtime paths.
    source = Path(__file__).parent/'seccomp/moby-default.json'
    require(guard.sha(source) == '6416b47770785a41ac59073cdc77d9fe98517df2799dc83ef207e622de3053f6',
            'official seccomp base differs')
    policy = guard.get(source)
    added = ['io_uring_setup','io_uring_enter','io_uring_register']
    require(not any(set(row['names']) & set(added) for row in policy['syscalls']),
            'official seccomp base already declares io_uring')
    policy['syscalls'].append({'names':added,'action':'SCMP_ACT_ALLOW'})
    return (json.dumps(policy,sort_keys=True,separators=(',',':'))+'\n').encode()


def _seccomp_policy(host, *, install=False):
    data = _seccomp_bytes()
    expected = {'path':str(Path(host['state_root'])/('seccomp-'+hashlib.sha256(data).hexdigest()+'.json')),
                'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    path = Path(expected['path'])
    guard.protect_directory(path.parent)
    if install and not path.exists():
        publish_json(path,json.loads(data))
    require(descriptor(path) == expected, 'installed seccomp policy differs')
    if not install:
        require(host['seccomp_policy'] == expected, 'generation seccomp policy differs')
    return expected


def _frontend_runtime(host, assigned, *, install=False, check=False):
    """Derive a host frontend runtime solely from the retained build closure."""
    if host['rank'] != 0:
        return None
    root = Path(host['artifact_root'])
    closure_pin = assigned['runtime_libraries']['receipt']
    closure_path = root/closure_pin['path']
    require(descriptor(closure_path) == dict(path=str(closure_path),bytes=closure_pin['bytes'],
            sha256=closure_pin['sha256']), 'frontend closure receipt differs')
    closure = guard.get(closure_path)
    require(closure['libraries'] == assigned['runtime_libraries']['libraries'], 'frontend closure differs')
    rows = next(row['resolved'] for row in closure['binaries'] if row['name'] == 'mirage-model-server')
    directory = Path(host['state_root'])/('frontend-runtime-'+closure_pin['sha256'])
    if install:
        for path in (Path(host['state_root']),directory):
            if not path.exists(): guard.protect_directory(path,create=True)
            guard.protect_directory(path)
    else:
        guard.protect_directory(directory)
    files = []
    names = set()
    for row in rows:
        name = row['soname']
        require(name == Path(name).name and name not in names and name not in ('.','..'),
                'frontend runtime SONAME differs')
        names.add(name)
        pin = closure['libraries'][row['resolved_path']]
        source = root/pin['stored_path']
        require(descriptor(source) == dict(path=str(source),bytes=pin['bytes'],sha256=pin['sha256']),
                'retained frontend source differs')
        target = directory/name
        if install and not target.exists():
            fd = os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o500)
            with os.fdopen(fd,'wb') as out, source.open('rb') as stream:
                shutil.copyfileobj(stream,out); out.flush(); os.fsync(out.fileno())
        expected = dict(path=str(target),bytes=pin['bytes'],sha256=pin['sha256'])
        require(descriptor(target) == expected, 'retained frontend runtime differs')
        files.append(expected)
    loaders = [row for row in files if Path(row['path']).name == 'ld-linux-aarch64.so.1']
    require(len(loaders) == 1, 'pinned frontend loader missing')
    loader = loaders[0]
    argv = [loader['path'],'--inhibit-cache','--library-path',str(directory),host['frontend']]
    if check:
        result = guard.run(argv[:-1]+['--list',argv[-1]],seconds=5)
        resolved = []
        for line in result.stdout.splitlines():
            match = re.search(r'=>\s+(/\S+)',line) or re.search(r'^\s*(/\S+)',line)
            if match: resolved.append(match.group(1))
        require(result.returncode == 0 and 'not found' not in result.stdout and
                set(resolved) == {row['path'] for row in files}, 'frontend loader resolution differs')
    return {'argv':argv,'loader_sha256':loader['sha256'],'files':files}


def _observe_local(payload):
    from mirage.rule_h import read_mem_total
    host,manifest,release = (payload[k] for k in ('host','manifest','release'))
    if 'rdma' in host:
        _native_generation_policy(manifest)
        native_performance.verify_rdma(host['rdma'])
    require(not (Path(host['state_root'])/manifest['generation_id']).exists(),
            'generation attempt already used; prepare a new generation')
    assigned = release['identity']['hosts'][host['rank']]
    local, _ = build._pair_host(host['build_host'], **({'profile_id':NATIVE_1017_PROFILE} if _native_generation(manifest) else {}))
    require(local == assigned, 'assigned release bytes differ')
    require(host['artifact_root'] == host['build_host']['artifact_bundle']['root'],
            'runtime artifact root differs from verified bundle')
    for field,binary in (('native','mirage_deepseek_v41_serve'),('frontend','mirage-model-server')):
        item = next(row for row in assigned['artifacts'] if row['name'] == binary)
        require(host[field] == str(Path(host['artifact_root'])/item['path']), 'runtime executable path differs')
    require(guard.sha(guard.regular(host['guard_program'])) == host['guard_sha256'] == guard.sha(guard.__file__),
            'installed public owner bytes differ')
    _seccomp_policy(host)
    _frontend_runtime(host,assigned,check=True)
    package = release['identity']['packages'][host['rank']]
    config = dict(host['finalization'],source_stage=host['stage'],stage=host['stage'],reuse_same_path=True,
          rank=host['rank'],resident_states=manifest['resident_states'],active_limit=manifest['active_limit'],
          mem_total_bytes=host['acceptance']['mem_total_bytes'],common=release['identity']['common'],
          expected_package=package)
    if _native_generation(manifest) and host['finalization'].get('reuse_same_path'):
        reader = _NativeEvidence()
        _approved_host(manifest,host,release,reader)
        reader.path(dict(config['approved_acceptance'],path=str(Path(host['stage'])/'destination-completion.json')))
    acceptance = observe_rank(Path(host['stage']),config,host['acceptance'])
    if _native_generation(manifest) and host['finalization'].get('reuse_same_path'): reader.check()
    require(read_mem_total() == acceptance['mem_total_bytes'], 'host MemTotal changed')
    require(guard.sha(guard.regular(host['tokenizer'])) == TOKENIZER_SHA, 'pinned tokenizer differs')
    protected_secret(host['peer_key_file'],peer=True)
    if host['rank'] == 0:
        protected_secret(host['api_token_file'])
    driver = descriptor(host['driver']['path'])
    require(driver == host['driver'] and '/stubs/' not in driver['path'] and
            'libcuda' in Path(driver['path']).name, 'actual host libcuda required')
    version = Path('/proc/driver/nvidia/version').read_text().strip()
    require(version == host['driver_version'], 'NVIDIA driver version changed')
    require(descriptor(host['container_runtime']['path']) == host['container_runtime'], 'GPU runtime origin changed')
    runtime_version = guard.run([host['container_runtime']['path'],'--version'],seconds=3)
    require(runtime_version.returncode == 0 and runtime_version.stdout.strip() == host['container_runtime_version'],
            'GPU runtime version differs')
    for row in host.get('runtime_driver_libraries',[]):
        require(descriptor(row['host_file']['path']) == row['host_file'], 'host driver support bytes changed')
    addresses = guard.run(['ip','-j','address','show'],seconds=3)
    require(addresses.returncode == 0, 'runtime link addresses unavailable')
    interfaces = {row['ifname']:row for row in json.loads(addresses.stdout)}
    require(all(link in interfaces and 'UP' in interfaces[link].get('flags',[]) for link in host['links']),
            'required runtime interface unavailable')
    require(any(address.get('local') == host['local_address'] for link in host['links']
                for address in interfaces[link].get('addr_info',[])), 'assigned local address is absent')
    # Check both TP2 ports together before launch; the native listeners then own
    # the reservation. Unrelated races still fail kernel bind and trigger stop.
    endpoints = [(host['local_address'],manifest['tp_port']),
                 (host['local_address'],manifest['tp_port']+1)]
    if host['rank'] == 0:
        address,port = host['server_addr'].rsplit(':',1)
        endpoints.append((address,int(port)))
    sockets = []
    try:
        for address,port in endpoints:
            sock = socket.socket(socket.AF_INET,socket.SOCK_STREAM)
            sockets.append(sock); sock.bind((address,port))
    finally:
        for sock in sockets: sock.close()
    sample = guard.telemetry(host)
    return {'acceptance':acceptance,'local_build':local,'boot_id':guard.boot(),'telemetry':sample,
            'driver':driver,'driver_version':version,'container_runtime':host['container_runtime']}


def _qualification_deadline(manifest):
    seconds = manifest['bounds']['qualification_seconds']
    return None if seconds is None else guard.boottime() + seconds


def _initialize_local(payload):
    host, manifest = payload['host'],payload['manifest']
    state = Path(host['state_root'])/manifest['generation_id']
    require(guard.sha(guard.regular(host['guard_program'])) == host['guard_sha256'], 'standalone owner bytes differ')
    argv,env,frontend = runtime_commands(manifest,host,state)
    if 'rdma' in host: native_performance.verify_rdma(host['rdma'])
    policy = _seccomp_policy(host)
    security_options = ['no-new-privileges','seccomp='+Path(policy['path']).read_text().strip()]
    release = payload['release']
    require(release['build_id'] == manifest['target']['release_build_id'], 'release join differs')
    assigned = release['identity']['hosts'][host['rank']]
    native = next(row for row in assigned['artifacts'] if row['name'] == 'mirage_deepseek_v41_serve')
    frontend_runtime = _frontend_runtime(host,assigned)
    frontend_artifact = next(row for row in assigned['artifacts'] if row['name'] == 'mirage-model-server')
    require(str(Path(host['artifact_root'])/frontend_artifact['path']) == host['frontend'], 'frontend path differs')
    require(str(Path(host['artifact_root'])/native['path']) == host['native'], 'native path differs from artifact')
    files = [dict(path=str(Path(host['artifact_root'])/row['path']),bytes=row['bytes'],sha256=row['sha256'])
             for row in assigned['artifacts']+assigned['aot']['cubins']]
    # Runtime loader paths in the immutable image, not compiler stubs or retained copies.
    files += [dict(path=path,bytes=row['bytes'],sha256=row['sha256'])
              for path,row in assigned['runtime_libraries']['libraries'].items()]
    require(host['runtime_driver']['sha256'] == host['driver']['sha256'] and
            host['runtime_driver']['bytes'] == host['driver']['bytes'], 'runtime libcuda differs from host driver')
    files += [host['runtime_driver']]
    for row in host.get('runtime_driver_libraries',[]):
        actual = descriptor(row['host_file']['path'])
        require(actual == row['host_file'] and '/stubs/' not in row['runtime_path'],
                'driver support library origin differs')
        files.append(dict(path=row['runtime_path'],bytes=actual['bytes'],sha256=actual['sha256']))
    files += [dict(path=str(Path(host['stage'])/name),**pin) for name,pin in host['acceptance']['documents'].items()]
    target_bytes = (json.dumps(manifest['target'],sort_keys=True,separators=(',',':'))+'\n').encode()
    target_file = {'path':str(state/'target.json'),'bytes':len(target_bytes),
                   'sha256':hashlib.sha256(target_bytes).hexdigest()}
    files.extend((target_file,policy))
    mounts = [dict(source=host['stage'],target=host['stage'],readonly=True),
              dict(source=host['artifact_root'],target=host['artifact_root'],readonly=True),
              dict(source=host['state_root'],target=host['state_root'],readonly=True),
              dict(source=host['peer_key_file'],target=host['peer_key_file'],readonly=True)]
    if 'rdma' in host:
        require(not {row['runtime_path'] for row in host['rdma']['files']} & {row['path'] for row in files},
                'native RDMA runtime file collision')
        for row in host['rdma']['files']:
            pin = row['host_file']
            mounts.append(dict(source=pin['path'],target=row['runtime_path'],readonly=True))
            files.append(dict(pin,path=row['runtime_path']))
    require(len({row['target'] for row in mounts}) == len(mounts), 'runtime mounts overlap')
    generation = manifest['generation_id']
    name = 'mirage-nvfp4-'+generation+'-r'+str(host['rank'])
    intent = {'generation_id':generation,'controller_id':payload['controller_id'],
        'release_build_id':release['build_id'],'rank':host['rank'],'boot_id':host['boot_id'],
        'image':host['image_id'],'name':name,'unit':name+'.service','network':'host',
        'labels':{'mirage.generation':generation,'mirage.rank':str(host['rank']),
                  'mirage.release':release['build_id'],'mirage.boot':host['boot_id']},
        'mounts':mounts,'entrypoint':host['container_python'],
        'container_security':{'readonly':True,'user':str(os.getuid())+':'+str(os.getgid()),
          'cap_drop':['ALL'],'security_opt':security_options,
          'devices':[{'Driver':'','Count':-1,'DeviceIDs':None,'Capabilities':[['gpu']],'Options':{}}]},
        'seccomp_policy':policy,
        'container_args':[host['guard_program'],'entry','--state-dir',str(state)],
        'native_argv':argv,'native_env':env,'native_sha256':native['sha256'],
        'frontend_sha256':frontend_artifact['sha256'],'target_file_sha256':target_file['sha256'],
        'frontend':host['frontend'],'frontend_runtime':frontend_runtime,'frontend_env':frontend,'api_token_file':host.get('api_token_file'),
        'python':host['python'],'guard_program':host['guard_program'],'verify_files':files,
        'links':host['links'],'qualification_deadline':_qualification_deadline(manifest)}
    create = ['docker','create','--pull','never','--name',name,'--network','host','--gpus','all',
              '--read-only','--user',str(os.getuid())+':'+str(os.getgid()),'--cap-drop','ALL',
              '--security-opt','no-new-privileges','--security-opt','seccomp='+policy['path'],'--restart','no','--log-driver','none',
              '--ipc','private','--shm-size',SHM_SIZE,'--interactive','--entrypoint',intent['entrypoint']]
    if 'rdma' in host:
        intent['host_devices'] = copy.deepcopy(host['rdma']['devices'])
        intent['container_security'].update(
            device_nodes=[{'PathOnHost':d['path'],'PathInContainer':d['path'],'CgroupPermissions':'rw'}
                          for d in host['rdma']['devices']],
            ulimits=[{'Name':'memlock','Hard':-1,'Soft':-1}])
        create += ['--ulimit','memlock=-1:-1']
        for device in host['rdma']['devices']:
            create += ['--device',device['path']+':'+device['path']+':rw']
    for key,value in intent['labels'].items(): create += ['--label',key+'='+value]
    for row in mounts:
        require(',' not in row['source'] and ',' not in row['target'], 'Docker mount path contains comma')
        create += ['--mount','type=bind,src='+row['source']+',dst='+row['target']+',readonly']
    create += [host['image_id'],*intent['container_args']]
    intent['create_argv'] = create
    return guard.initialize(state,{'intent':intent,'target':manifest['target'],'lease_key':payload['lease_key']})


def _http_local(payload, request=False):
    host,manifest = payload['host'],payload['manifest']
    path = protected_secret(host['api_token_file'])
    token = path.read_text().strip()
    endpoint = host['server_addr']
    if endpoint.startswith('0.0.0.0:'):
        endpoint = '127.0.0.1:'+endpoint.rsplit(':',1)[1]
    data = None
    if request:
        data = json.dumps({'model':manifest['target']['served_model'],'max_tokens':manifest['request']['max_tokens'],
                 'stream':False,'messages':[{'role':'user','content':manifest['request']['prompt']}]}).encode()
    url = 'http://'+endpoint+('/v1/messages' if request else '/healthz')
    req = urllib.request.Request(url,data=data,headers={'x-api-key':token,
            'Authorization':'Bearer '+token,'Content-Type':'application/json','anthropic-version':'2023-06-01'})
    with urllib.request.urlopen(req,timeout=manifest['bounds']['request_seconds'] if request else 2) as response:
        body = response.read(1024*1024+1)
    require(len(body) <= 1024*1024, 'bounded response exceeded')
    return json.loads(body)



def _draft_shape(draft):
    require(draft.get('schema_version') == 1 and draft.get('kind') == (NATIVE_DRAFT if _native_generation(draft) else 'mirage.v41.nvfp4.generation-draft'),
            'draft schema/kind differs')
    require(isinstance(draft.get('hosts'),list) and len(draft['hosts']) == 2 and
            [h.get('rank') for h in draft['hosts']] == [0,1] and
            draft['hosts'][0]['host_id'] != draft['hosts'][1]['host_id'], 'draft host/rank mapping differs')
    if _native_generation(draft): _native_generation_policy(draft)
    else:
        require('performance' not in draft and all('rdma' not in h for h in draft['hosts']),
                'performance and physical RDMA policy are native-only')
    n,active = draft.get('resident_states'),draft.get('active_limit')
    require(type(n) is int and 1 <= n <= 8 and type(active) is int and 1 <= active <= n,
            'draft allocation range differs')
    session_policy(draft)
    for host in draft['hosts']:
        for key in ('stage','state_root','source_root','artifact_root'):
            absolute(host[key],check_links=False)
        config = host['finalization']
        absolute(config['source_stage'],check_links=False)
        require(type(config.get('mem_total_bytes')) is int and config['mem_total_bytes'] > 0,
                'independent observed MemTotal required for each rank')
        require(not config.get('reuse_same_path') or config['source_stage'] == host['stage'],
                'same-path reuse mapping differs')
        require(host['stage'] != host['state_root'], 'sealed stage cannot hold mutable owner state')
    require(type(draft.get('tp_port')) is int and 1024 <= draft['tp_port'] <= 65534,
            'draft TP port/port+1 invalid')

def prepare_generation(draft: dict, state_dir: Path, output: Path) -> dict:
    _draft_shape(draft)
    require(not Path(output).exists(), 'generation output already exists')
    manifest = copy.deepcopy(draft)
    manifest['kind'] = NATIVE_DOMAIN if _native_generation(manifest) else DOMAIN
    manifest['generation_id'] = os.urandom(32).hex()
    manifest['connection_id'] = os.urandom(32).hex()
    manifest.pop('generation_sha256',None)
    native_reader = _NativeEvidence() if _native_generation(manifest) else None
    release = _release(manifest,reader=native_reader)
    guard.protect_directory(state_dir,create=True)
    guard.put(Path(state_dir)/'preparation-intent.json',{'generation_id':manifest['generation_id']})
    for host in manifest['hosts']:
        config = dict(host['finalization'],host=host,rank=host['rank'],stage=host['stage'],
             resident_states=manifest['resident_states'],active_limit=manifest['active_limit'],
             common=release['identity']['common'],expected_package=release['identity']['packages'][host['rank']])
        approved = (_approved_host(manifest,host,release,native_reader)
                    if native_reader is not None and config.get('reuse_same_path') else None)
        observed = ADAPTER.prepare(host,config,**({'native':True} if native_reader is not None else {}))
        if approved is not None:
            require(_exact(observed['acceptance'],approved), 'preparation replaced approved acceptance')
        host.update(acceptance=approved if approved is not None else observed['acceptance'],boot_id=observed['boot_id'],
                    guard_program=observed['guard_program'],guard_sha256=observed['guard_sha256'],
                    seccomp_policy=observed['seccomp_policy'])
    base = dict(manifest['target'])
    if _native_generation(manifest):
        for key in ('release_build_id','architecture_profile','composition_sha256','source_layout_sha256'):
            base.pop(key,None)
        base['schema_version'] = 1
    base.update(package_sha256=[h['acceptance']['documents']['model/model.index.json']['sha256'] for h in manifest['hosts']],
                activation_sha256=[h['acceptance']['documents']['activation.json']['sha256'] for h in manifest['hosts']])
    manifest['target'] = build.derive_target(base,release['build_id'],composition=_release_composition(release))
    manifest['generation_sha256'] = digest(manifest)
    validate_generation(manifest)
    if native_reader is not None: native_reader.check()
    publish_json(Path(output),manifest)
    guard.put(Path(state_dir)/'preparation-completion.json',{'generation_sha256':manifest['generation_sha256']})
    return manifest


def _parallel_calls(calls, deadline):
    """Bounded daemon workers; never implicit executor shutdown beyond deadline."""
    results = [None]*len(calls)
    def work(index,call):
        try: results[index] = {'ok':True,'value':call()}
        except Exception as exc: results[index] = {'ok':False,'error':type(exc).__name__}
    threads = [threading.Thread(target=work,args=(i,call),daemon=True) for i,call in enumerate(calls)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(max(0,deadline-guard.boottime()))
    return [row or {'ok':False,'error':'deadline'} for row in results]


def _native_statuses(hosts, generation_id):
    """One ordered, finite phase; late completions cannot become readiness."""
    deadline = guard.boottime()+8
    results = _parallel_calls([lambda host=host: ADAPTER.status(host,generation_id,native=True)
                              for host in hosts],deadline)
    if guard.boottime() > deadline:
        return [{'ok':False,'error':'deadline'} for _ in hosts]
    return results


def _transition(state, name, **fields):
    with guard.locked(state,deadline=guard.boottime()+1):
        if (Path(state)/'cancel.json').exists() and name not in ('stopping','stopped','stop_unconfirmed'):
            raise DeployError('generation terminally cancelled')
        guard.put(Path(state)/'status.json',{'state':name,'ready':name == 'ready',**fields})


def start_generation(manifest: dict, state_dir: Path, *, on_controller_started=None) -> dict:
    """Validate before effects, install persistent controller, await real proof."""
    validation = validate_generation(manifest)
    state = guard.protect_directory(state_dir,create=True)
    guard.put(state/'manifest.json',manifest)
    _transition(state,'validated',validation=validation)
    controller_id = os.urandom(32).hex()
    owners = [{key:host[key] for key in ('rank','host_id','transport','python','state_root','guard_program','boot_id')}
              for host in manifest['hosts']]
    for owner in owners: owner['controller_id'] = controller_id
    # Ownership routes are durable before a controller or remote intent exists.
    guard.put(state/'ownership.json',{'generation_id':manifest['generation_id'],'hosts':owners})
    guard.put(state/'controller-intent.json',{'controller_id':controller_id,
        'boot_id':guard.boot(),'started_at':guard.boottime(),
        'qualification_deadline':_qualification_deadline(manifest)})
    fd = os.open(state/'lease.key',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as stream:
        stream.write(os.urandom(32)); stream.flush(); os.fsync(stream.fileno())
    try:
        ADAPTER.spawn_controller(state)
        if on_controller_started is not None:
            identity = guard.get(state/'controller.json')
            require(guard.process_identity(identity['pid']) == identity,
                    'controller lost before notification')
            on_controller_started(state,manifest)
        deadline = guard.boottime()+manifest['bounds']['ready_seconds']+manifest['bounds']['request_seconds']
        while guard.boottime() < deadline:
            status = generation_status(state)
            if status.get('ready') or status.get('state') in ('stopped','stop_unconfirmed'):
                return status
            controller = guard.get(state/'controller.json')
            if guard.process_identity(controller['pid']) != controller:
                raise DeployError('controller lost before ready')
            time.sleep(.2)
        raise DeployError('bounded readiness expired')
    except BaseException:
        stop_generation(state,'start_failed')
        raise


def stop_generation(state_dir: Path, reason: str) -> dict:
    """Usable without manifest, source tree, controller, frontend or model."""
    state = guard.protect_directory(state_dir)
    cancellation = guard.cancel(state,reason)
    owners = guard.get(state/'ownership.json')
    _transition(state,'stopping',reason=reason)
    deadline = guard.boottime()+guard.remaining(cancellation)
    calls = [lambda host=host: ADAPTER.stop(host,owners['generation_id'],
                max(.01,deadline-guard.boottime())) for host in owners['hosts']]
    results = _parallel_calls(calls,deadline)
    confirmed = all(row['ok'] and row['value'].get('confirmed_stopped') is True for row in results)
    result = {'state':'stopped' if confirmed else 'stop_unconfirmed','ready':False,
              'confirmed_stopped':confirmed,'reason':reason,'generation_id':owners['generation_id'],
              'deadline':cancellation['deadline'],'hosts':results}
    guard.put(state/'stop.json',result)
    _transition(state,result['state'],**{key:value for key,value in result.items() if key not in ('state','ready')})
    return result


def generation_status(state_dir: Path) -> dict:
    """Read-only local observation. Neither status nor HTTP renews authority."""
    state = guard.protect_directory(state_dir)
    status = guard.get(state/'status.json')
    if (state/'stop.json').exists():
        status['stop'] = guard.get(state/'stop.json')
    if (state/'controller.json').exists():
        identity = guard.get(state/'controller.json')
        status['controller_alive'] = guard.process_identity(identity['pid']) == identity
        if not status['controller_alive']:
            status['ready'] = False
    if status.get('ready') and (state/'ownership.json').exists():
        owners = guard.get(state/'ownership.json')
        native = (state/'manifest.json').exists() and _native_generation(guard.get(state/'manifest.json'))
        observations = (_native_statuses(owners['hosts'],owners['generation_id']) if native else
            _parallel_calls([lambda host=host: ADAPTER.status(host,owners['generation_id'])
                 for host in owners['hosts']],guard.boottime()+5))
        status['host_status'] = observations
        status['ready'] = all(row['ok'] and row['value'].get('owned_running') for row in observations)
    if (state/'cancel.json').exists():
        status['ready'] = False
        status['cancellation'] = guard.get(state/'cancel.json')
    return status


def _check_health(health, manifest):
    require(health.get('status') == 'ok' and health.get('provenance') == manifest['target'] and
            health.get('model') == manifest['target']['served_model'], 'health provenance differs')
    resident = health.get('resident') or {}
    if _native_generation(manifest):
        require(all(type(resident.get(k)) is int for k in
                    ('slot_count','active_limit','capacity','quantum','prefill_duty_percent')),
                'native health allocation/scheduling types differ')
    diagnostic = manifest.get('purpose') == 'diagnostic'
    scheduling = manifest.get('performance',manifest['scheduling']) if _native_generation(manifest) else manifest['scheduling']
    if 'performance' in manifest: native_performance.validate_policy(scheduling)
    quantum = scheduling['quantum'] if diagnostic or _native_generation(manifest) else 4096
    require(resident.get('slot_count') == manifest['resident_states'] and
            resident.get('active_limit') == manifest['active_limit'] and
            resident.get('capacity') == 1_048_576 and resident.get('quantum') == quantum and
            (not diagnostic or type(resident.get('quantum')) is int) and
            resident.get('prefill_duty_percent') == scheduling['duty_percent'] and
            resident.get('prefill_scheduling') == scheduling['prefill_mode'],
            'health allocation/scheduling differs')
    if (diagnostic or 'performance' in manifest) and scheduling.get('contended_quantum') is not None:
        adaptive = resident.get('adaptive_prefill')
        require(type(adaptive) is dict and
                type(adaptive.get('fixed_contended_tokens')) is int and
                adaptive['fixed_contended_tokens'] == scheduling['contended_quantum'],
                'health contended quantum differs')
    if manifest.get('purpose') == 'diagnostic' and manifest['scheduling']['joint_decode'] != 0:
        joint = resident.get('joint')
        require(type(joint) is dict and type(joint.get('effective_limit')) is int and
                joint['effective_limit'] == manifest['scheduling']['joint_decode'],
                'health joint negotiation differs')


def _check_real_response(response, manifest):
    require(response.get('type') == 'message' and response.get('role') == 'assistant' and
            response.get('model') == manifest['target']['served_model'] and response.get('stop_reason') in ('end_turn','max_tokens','stop_sequence'),
            'real response terminal state missing')
    count = (response.get('usage') or {}).get('output_tokens')
    require(type(count) is int and 0 < count <= manifest['request']['max_tokens'],
            'real nonzero bounded generation required')


# A renewal can fail transiently (a starting rank is slow to run its guard);
# the controller gives up only once a rank's renewals have failed for half the
# lease, well inside the guard's own expiry. The guard accepts the sequence
# numbers the failed attempts skipped (guard.LEASE_SEQUENCE_WINDOW).
RENEW_GRACE_SECONDS = guard.LEASE_SECONDS / 2


def _renew(host, manifest, controller_id, sequence, secret, renewed):
    rank = host['rank']
    try:
        ADAPTER.renew(host,manifest,controller_id,sequence,secret)
    except Exception:
        if guard.boottime() - renewed[rank] >= RENEW_GRACE_SECONDS:
            raise
        return
    renewed[rank] = guard.boottime()


def controller(state: Path):
    manifest = guard.get(state/'manifest.json')
    intent = guard.get(state/'controller-intent.json')
    secret = guard.regular(state/'lease.key').read_bytes()
    controller_id = intent['controller_id']
    sequences = [0,0]
    renewed = [None,None]  # boottime of each rank's lease start or last renewal
    previous = [None,None]
    deadline = intent['qualification_deadline']
    proof = []
    proof_thread = None
    native = _native_generation(manifest)
    try:
        require(intent['boot_id'] == guard.boot(), 'controller boot changed')
        _transition(state,'preparing')
        # All independent owners precede either model rank.
        for host in manifest['hosts']:
            require(not (state/'cancel.json').exists(), 'cancelled during owner setup')
            guard.put(state/('owner-intent-'+str(host['rank'])+'.json'),{'rank':host['rank']})
            ADAPTER.initialize(host,manifest,controller_id,secret)
            renewed[host['rank']] = guard.boottime()
        _transition(state,'starting')
        for rank in (1,0):
            ADAPTER.launch(manifest['hosts'][rank],manifest)
        _transition(state,'verifying')
        ready_deadline = guard.boottime()+manifest['bounds']['ready_seconds']
        while deadline is None or guard.boottime() < deadline:
            require(not (state/'cancel.json').exists(), 'controller cancellation')
            statuses = []
            if native:
                # Renew both owners before either full mapped-file hash pass.
                # One shared 8 s phase replaces two serial 4 s status calls.
                for rank,host in enumerate(manifest['hosts']):
                    sequences[rank] += 1
                    _renew(host,manifest,controller_id,sequences[rank],secret,renewed)
                results = _native_statuses(manifest['hosts'],manifest['generation_id'])
                require(all(row['ok'] for row in results),'native host status failed or timed out')
                statuses = [row['value'] for row in results]
            for rank,host in enumerate(manifest['hosts']):
                if not native:
                    sequences[rank] += 1
                    _renew(host,manifest,controller_id,sequences[rank],secret,renewed)
                    statuses.append(ADAPTER.status(host,manifest['generation_id']))
                observed = statuses[rank]
                if observed.get('stop'):
                    raise DeployError('independent host stopped')
                sample = observed.get('telemetry')
                if sample:
                    # now is refreshed host-locally in status, never controller time.
                    reason = guard.qualification_stop_reason(sample,previous[rank])
                    require(reason is None,'qualification guard: '+str(reason))
                    if guard.qualification_stop_reason(sample,None) is None:
                        previous[rank] = sample
            guard.put(state/'host-observations.json',statuses)
            if proof_thread is None:
                require(guard.boottime() < ready_deadline, 'readiness deadline expired')
                if all(row.get('owned_running') for row in statuses):
                    try: health = ADAPTER.health(manifest['hosts'][0],manifest)
                    except Exception: health = None
                    if health is not None:
                        _check_health(health,manifest)
                        guard.put(state/'health.json',health)
                        # Host status rehashes the original running executable and
                        # mapped libraries; provenance echo alone is insufficient.
                        require(all(row.get('artifacts_verified') for row in statuses), 'running artifacts unverified')
                        def request():
                            try: proof.append({'ok':True,'response':ADAPTER.request(manifest['hosts'][0],manifest)})
                            except Exception as exc: proof.append({'ok':False,'error':type(exc).__name__})
                        proof_thread = threading.Thread(target=request,daemon=True)
                        proof_thread.start()
                        proof_deadline = guard.boottime()+manifest['bounds']['request_seconds']+2
            elif not (state/'request.json').exists():
                require(guard.boottime() < proof_deadline, 'real request deadline expired')
                if proof:
                    require(proof[0]['ok'], 'real request failed')
                    _check_real_response(proof[0]['response'],manifest)
                    receipt = {'generation_sha256':manifest['generation_sha256'],
                         'release_build_id':manifest['target']['release_build_id'],
                         'scope':'bounded real model generation; Task8/9/10 pending',
                         'request':manifest['request'],'response':proof[0]['response'],
                         'host_observations':statuses,'health':guard.get(state/'health.json')}
                    guard.put(state/'request.json',receipt)
                    _transition(state,'ready',proof=receipt)
            time.sleep(1)
    except BaseException as exc:
        guard.put(state/'controller-failure.json',{'error':type(exc).__name__})
    finally:
        stop_generation(state,'controller_exit_or_qualification_bound')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','validate','start','status','stop','host','controller'))
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--state-dir',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reason',default='operator_stop')
    parser.add_argument('--operation',choices=('prepare','observe','initialize','health','request','materialize'))
    args = parser.parse_args()
    if args.command == 'host':
        payload = json.load(sys.stdin)
        if args.operation == 'prepare':
            host = payload.pop('host')
            if 'rdma' in host: native_performance.verify_rdma(host['rdma'])
            acceptance = finalize_rank(payload)
            acceptance.pop('reuse_same_path',None)
            owner = _install_guard(host)
            native = acceptance.get('kind') == 'mirage.v41.native.destination-acceptance'
            local, _ = build._pair_host(host['build_host'], **({'profile_id':NATIVE_1017_PROFILE} if native else {}))
            _frontend_runtime(host,local,install=True)
            policy = _seccomp_policy(host,install=True)
            result = {'acceptance':acceptance,'boot_id':guard.boot(),'guard_program':owner,'guard_sha256':guard.sha(owner),'seccomp_policy':policy}
        elif args.operation == 'observe': result = _observe_local(payload)
        elif args.operation == 'initialize': result = _initialize_local(payload)
        elif args.operation == 'health': result = _http_local(payload)
        elif args.operation == 'request': result = _http_local(payload,True)
        elif args.operation == 'materialize':
            materialize_stage(Path(payload['stage']),payload['mounts']); result = {'materialized':True}
        else: raise DeployError('host operation required')
    elif args.command == 'controller':
        require(args.state_dir is not None,'state directory required')
        controller(args.state_dir); return
    else:
        require(args.state_dir is not None,'state directory required')
        if args.command == 'stop': result = stop_generation(args.state_dir,args.reason)
        elif args.command == 'status': result = generation_status(args.state_dir)
        else:
            require(args.manifest is not None,'manifest required')
            manifest = guard.get(args.manifest)
            if args.command == 'prepare':
                require(args.output is not None,'prepare output required')
                result = prepare_generation(manifest,args.state_dir,args.output)
            elif args.command == 'validate': result = validate_generation(manifest)
            else: result = start_generation(manifest,args.state_dir)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        # Remote/front-end exceptions may contain credentials. Only class escapes.
        print('NVFP4 deployment failed: '+type(exc).__name__,file=sys.stderr)
        raise SystemExit(1)
