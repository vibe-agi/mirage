"""Byte-admitted native operator; deployment owns all controller/guard effects."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal

from mirage.adapters import deepseek_v41_composition_profile as profile
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_1017_PROFILE
from .. import build, deploy, guard, native_lifecycle, native_performance
from ..supervisor import operator_source_root

KIND = 'mirage.v41.native.operator'
FIELDS = {'schema_version','kind','recipe','release','architecture_profile','source_revision',
          'source_root','source_inventory','base','state_root','release_build_id','served_model',
          'policy_sha256','rollback_operator','rollback_config'}
NATIVE_FIELDS = {'operator_sha256','operator_config_sha256','architecture_profile','source_revision',
                 'source_root','release_build_id','served_model','policy_sha256'}
POLICY_DOMAIN = 'mirage.v41.native.operator-policy.v1'


def policy_sha256(manifest):
    """Retain legacy identity; bind each explicit runtime/transport selection."""
    if 'performance' not in manifest and not any('rdma' in h for h in manifest['hosts']):
        return build.canonical_digest(manifest['scheduling'], POLICY_DOMAIN)
    policy = {'scheduling':manifest['scheduling'], 'hosts':[
        {'rank':h['rank'],'network_env':h['network_env'], **({'rdma':h['rdma']} if 'rdma' in h else {})}
        for h in manifest['hosts']]}
    if 'performance' in manifest: policy['performance'] = manifest['performance']
    return build.canonical_digest(policy, POLICY_DOMAIN)


def runtime_source_roots():
    """All imported deployment authorities must originate in the pinned export."""
    return {Path(__file__).resolve().parents[5],
            *(Path(module.__file__).resolve().parents[4] for module in (build,deploy,guard,native_lifecycle,native_performance)),
            Path(profile.__file__).resolve().parents[3]}


def validate_runtime_source(config):
    deploy.require(runtime_source_roots() == {Path(config['source_root'])},
                   'imported native runtime source differs')


def admit(config, *, _reader=None):
    reader = _reader or deploy._NativeEvidence()
    deploy.require(type(config) is dict and set(config) == FIELDS,'native operator fields differ')
    deploy.require(type(config['schema_version']) is int and config['schema_version'] == 1 and
                   config['kind'] == KIND,'native operator schema/kind differs')
    for name,length in (('source_revision',40),('release_build_id',64),('policy_sha256',64)):
        deploy.require(type(config[name]) is str and re.fullmatch('[0-9a-f]{'+str(length)+'}',config[name]) is not None,
                       'native operator hash/revision differs')
    deploy.require(config['architecture_profile'] == NATIVE_1017_PROFILE and
                   config['served_model'] == 'deepseek-v4.1-flash','native operator profile/alias differs')
    for name in ('base','state_root','source_root'):
        deploy.absolute(config[name])
    operator = f"llc2-{config['source_revision'][:12]}-operator.py"
    deploy.require(Path(config['source_root']) == operator_source_root(config['base'],operator),
                   'native source root/tag differs')
    deploy.require(Path(config['state_root']).is_relative_to(Path(config['base'])) and
                   Path(config['state_root']) != Path(config['base']), 'native state root must be below base')
    for name in ('recipe','release','source_inventory','rollback_operator','rollback_config'):
        reader.path(config[name],retain=name in ('recipe','release','source_inventory'))
    draft = reader.load(Path(config['recipe']['path']))
    deploy.require(draft.get('kind') == deploy.NATIVE_DRAFT and deploy._native_generation(draft),
                   'native recipe required')
    deploy._draft_shape(draft)
    from ..native_lifecycle import budgets
    budgets(draft)
    for host in draft['hosts']:
        finalization = host['finalization']
        deploy.require(finalization.get('reuse_same_path') is True and
            finalization['source_stage'] == host['stage'], 'native operator requires finalized same-path reuse')
        reader.path(finalization['source_verification'],retain=False)
        reader.path(finalization['package']['inventory'],retain=False)
    deploy.require(draft['release'] == config['release'], 'native recipe release descriptor differs')
    release = deploy._release(draft,reader=reader)
    deploy.require(release.get('kind') == 'mirage.v41.native.pair-release' and
                   release['identity'].get('architecture_profile') == NATIVE_1017_PROFILE and
                   release['build_id'] == config['release_build_id'] == draft['target'].get('release_build_id'),
                   'native release identity differs')
    for host in draft['hosts']:
        deploy._approved_host(draft,host,release,reader)
    base_target = dict(draft['target'])
    for key in ('release_build_id','architecture_profile','composition_sha256','source_layout_sha256'):
        base_target.pop(key,None)
    base_target['schema_version'] = 1
    deploy.require(build.derive_target(base_target,release['build_id'],
                   composition=deploy._release_composition(release)) == draft['target'],
                   'native recipe target differs')
    deploy.require(draft['target'].get('served_model') == config['served_model'] and
                   policy_sha256(draft) == config['policy_sha256'],'native target/policy differs')
    root, identity = build._tree({'root':config['source_root'],'inventory':config['source_inventory']},'native source')
    deploy.require(str(root) == config['source_root'],'native source canonical path differs')
    host = draft['hosts'][0]
    deploy.require(host['source_root'] == config['source_root'] and all(
        Path(h['source_root']).name == root.name for h in draft['hosts']), 'native host source root differs')
    inventory = reader.load(Path(config['source_inventory']['path']))
    for row in inventory['files']:
        reader.path(dict(row,path=str(root/row['path'])),retain=False)
    local = reader.json(host['build_host']['local_receipt'])
    deploy.require(build.canonical_digest(local['identity'],
        'mirage.v41.native.local-identity-receipt.v1') == release['identity']['hosts'][0]['identity_receipt_id'],
        'native local receipt/release source identity differs')
    source = local['identity']['inputs']['source']
    deploy.require(source.get('revision') == config['source_revision'] and all(
        source.get(key) == value for key,value in identity.items()), 'native source/build pin differs')
    reader.check()
    return draft


def check_admission(config, reader):
    """Retain file identities and the complete installed source namespace."""
    reader.check()
    root = Path(config['source_root'])
    expected = {row['path'] for row in reader.load(Path(config['source_inventory']['path']))['files']}
    actual = set()
    for path in root.rglob('*'):
        deploy.require(not path.is_symlink(),'native source namespace changed')
        if path.is_file(): actual.add(path.relative_to(root).as_posix())
        else: deploy.require(path.is_dir(),'native source namespace changed')
    deploy.require(actual == expected,'native source namespace changed')


def load(config_path, expected_sha256, *, _reader=None):
    reader = _reader or deploy._NativeEvidence()
    path = guard.regular(config_path)
    try:
        config = reader.json({'path':str(path),'bytes':path.stat().st_size,'sha256':expected_sha256})
    except ValueError as exc:
        raise deploy.DeployError('native operator config bytes differ') from exc
    return config, admit(config,_reader=reader)


def supervisor_pins(config, script, config_path):
    return {**{key:config[key] for key in NATIVE_FIELDS - {'operator_sha256','operator_config_sha256'}},
            'operator_sha256':guard.sha(script),'operator_config_sha256':guard.sha(config_path)}


def current_manifest(config, current):
    """Read-only local identity joins; no host operations or lease renewals."""
    state = deploy.absolute(current['state'])
    deploy.require(state.parent == Path(config['state_root']), 'native current state root differs')
    manifest = guard.get(state/'manifest.json')
    deploy._shape(manifest)
    deploy.require(manifest['generation_id'] == current['generation_id'] and
        manifest['target']['release_build_id'] == config['release_build_id'] and
        manifest['release'] == config['release'] and
        manifest['target']['architecture_profile'] == config['architecture_profile'] and
        manifest['target']['served_model'] == config['served_model'] and
        policy_sha256(manifest) == config['policy_sha256'] and
        manifest['hosts'][0]['source_root'] == config['source_root'], 'native current generation differs')
    # Recovery retains the approved destination byte hashes as well as policy.
    draft = guard.get(deploy.verify(config['recipe']))
    deploy.require(deploy._exact(manifest['target'],draft['target']), 'native current target differs')
    for host, approved in zip(manifest['hosts'],draft['hosts']):
        deploy.require(deploy._exact(host['acceptance'],approved['acceptance']) and
            deploy._exact(host['finalization'],approved['finalization']), 'native current approval differs')
    ownership = guard.get(state/'ownership.json')
    deploy.require(ownership['generation_id'] == current['generation_id'], 'native ownership differs')
    return manifest


def main(config_path: Path, expected_sha256: str, argv: list[str] | None = None) -> int:
    reader = deploy._NativeEvidence()
    config,draft = load(config_path,expected_sha256,_reader=reader)
    validate_runtime_source(config)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('start','status','stop'))
    args = parser.parse_args(argv)
    base = Path(config['base'])
    if args.command == 'start':
        from .. import native_lifecycle as life
        root = Path(config['state_root'])
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        owner = life.owner_lock(config)
        owner.__enter__()
        try:
            token = os.environ.get('MIRAGE_NATIVE_START_ATTEMPT')
            attempt = life.claim(config,token) if token else life.claim(config,life.begin(config)['id'])
        except BaseException:
            owner.__exit__(None,None,None)
            raise
        state = Path(attempt['state'])
        nonce = attempt['id']
        previous = signal.signal(signal.SIGTERM,life.interrupted)
        previous_alarm = signal.signal(signal.SIGALRM,life.interrupted)
        life.ACTIVE = (config,attempt)
        successful = False
        signal.setitimer(signal.ITIMER_REAL,life.budgets(draft)['preparation_seconds'])
        try:
            manifest = deploy.prepare_generation(draft,root/(nonce+'-preparation'),root/(nonce+'-generation.json'))
            check_admission(config,reader)
            def announced(owned_state,owned_manifest):
                signal.setitimer(signal.ITIMER_REAL,draft['bounds']['ready_seconds']+draft['bounds']['request_seconds'])
                check_admission(config,reader)
                deploy.require(owned_state == state and owned_manifest == manifest,'controller notification identity differs')
                guard.put(base/'first-model-smoke-current.json',
                    {'state':str(state),'generation_id':manifest['generation_id']})
                print(json.dumps({'phase':'controller_started','state':str(state)}),flush=True)
            result = deploy.start_generation(manifest,state,on_controller_started=announced)
            successful = result.get('ready') is True
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            # Do not interrupt the bounded existing stop protocol on a second TERM.
            signal.signal(signal.SIGTERM,signal.SIG_IGN)
            try:life.finish(config,attempt,successful=successful)
            finally:
                life.ACTIVE = None
                signal.signal(signal.SIGTERM,previous)
                signal.signal(signal.SIGALRM,previous_alarm)
                owner.__exit__(None,None,None)
    else:
        current = guard.get(base/'first-model-smoke-current.json')
        current_manifest(config,current)
        state = Path(current['state'])
        result = deploy.generation_status(state) if args.command == 'status' else deploy.stop_generation(state,'operator_stop')
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)
    return 0 if args.command != 'start' or result.get('ready') is True else 1
