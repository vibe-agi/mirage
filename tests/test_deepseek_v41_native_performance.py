"""Runtime policy and physical RDMA closure admission, without GPU operations."""
import copy
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mirage.errors import MirageError
from runtime.experiments.deepseek_v41.nvfp4 import deploy, guard
from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as op
from test_deepseek_v41_native_deploy import native_manifest, _reseal


PERFORMANCE = dict(schema_version=1, resident_device_copy=True, shared_split=True,
    lookahead=True, lookahead_k=3, prefill_mode='fixed', quantum=16384,
    duty_percent=75, contended_quantum=None)


def rdma_closure(tmp_path):
    root = '/usr/lib/aarch64-linux-gnu/'
    names = ['libibverbs.so.1', 'libnl-3.so.200', 'libnl-route-3.so.200',
             'libmlx5.so.1.24.50.0', 'libibverbs/libmlx5-rdmav34.so']
    paths = [root + name for name in names] + ['/etc/libibverbs.d/mlx5.driver']
    files = []
    for index, target in enumerate(paths):
        path = tmp_path / ('rdma-file-' + str(index))
        path.write_bytes(('rdma closure ' + str(index)).encode())
        files.append(dict(host_file=deploy.descriptor(path), runtime_path=target))
    return dict(schema_version=1, files=files, devices=[
        dict(path='/dev/infiniband/rdma_cm', major=12, minor=64),
        dict(path='/dev/infiniband/uverbs0', major=12, minor=192)],
        hca='rocep1s0f0', gid_index=3, memlock=dict(soft=-1, hard=-1))


def admit_rdma(m, tmp_path):
    for host in m['hosts']:
        host['network_env'] = dict(NCCL_IB_DISABLE='0', NCCL_PROTO='^LL128',
                                  NCCL_RUNTIME_CONNECT='0', NCCL_MAX_NCHANNELS='2')
        folder = tmp_path / ('rdma-rank-' + str(host['rank']))
        folder.mkdir()
        host['rdma'] = rdma_closure(folder)
    return _reseal(m)


def test_performance_module_has_closed_validation():
    from runtime.experiments.deepseek_v41.nvfp4 import native_performance as perf
    result = perf.validate_policy(PERFORMANCE)
    assert result == PERFORMANCE and result is not PERFORMANCE


@pytest.mark.parametrize('changes', [dict(shared_split=1), dict(lookahead='1'),
    dict(resident_device_copy=None), dict(schema_version=True), dict(lookahead_k=True),
    dict(lookahead_k=0), dict(lookahead_k=7), dict(quantum=4096), dict(quantum=16384.0),
    dict(duty_percent=50), dict(prefill_mode='auto'), dict(contended_quantum=8192),
    dict(prefill_mode='adaptive'), dict(extra=True), dict(schema_version=2),
    dict(duty_percent=True), dict(duty_percent=101), dict(quantum=32769), dict(lookahead_k=1.0),
    dict(prefill_mode='adaptive', contended_quantum=True),
    dict(prefill_mode='adaptive', contended_quantum=8193)])
def test_performance_rejects_unsupported_values(changes):
    from runtime.experiments.deepseek_v41.nvfp4 import native_performance as perf
    with pytest.raises(MirageError): perf.validate_policy(dict(PERFORMANCE, **changes))


@pytest.mark.parametrize('adaptive', [False, True])
def test_runtime_policy_emits_explicit_flags_without_rewriting_model(tmp_path, monkeypatch, adaptive):
    m, _ = native_manifest(tmp_path, monkeypatch)
    immutable = copy.deepcopy((m['target'], m['scheduling'], [h['finalization'] for h in m['hosts']]))
    m['performance'] = dict(PERFORMANCE)
    if adaptive:
        m['performance'].update(prefill_mode='adaptive', quantum=32768, duty_percent=100, contended_quantum=8192)
    _reseal(m)
    deploy._shape(m)
    _, env, frontend = deploy.runtime_commands(m, m['hosts'][0], Path('/owned'))
    assert env['MIRAGE_V41_RESIDENT_DEVICE_COPY'] == '1'
    assert env['MIRAGE_V41_SHARED_SPLIT'] == env['MIRAGE_V41_LOOKAHEAD'] == '1'
    assert env['MIRAGE_V41_LOOKAHEAD_K'] == '3'
    assert env['MIRAGE_V41_SPECULATE'] == env['MIRAGE_V41_JOINT_ROWS'] == '0'
    assert frontend['MIRAGE_CURSOR_QUANTUM'] == ('32768' if adaptive else '16384')
    assert frontend['MIRAGE_CURSOR_PREFILL_DUTY_PERCENT'] == ('100' if adaptive else '75')
    assert frontend['MIRAGE_CURSOR_PREFILL_SCHEDULING'] == ('adaptive' if adaptive else 'fixed')
    if adaptive: assert frontend['MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM'] == '8192'
    else: assert 'MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM' not in frontend
    assert (m['target'], m['scheduling'], [h['finalization'] for h in m['hosts']]) == immutable
    m['performance'].update(resident_device_copy=False, shared_split=False, lookahead=False)
    _, env, _ = deploy.runtime_commands(m, m['hosts'][0], Path('/owned'))
    assert 'MIRAGE_V41_RESIDENT_DEVICE_COPY' not in env
    assert env['MIRAGE_V41_SHARED_SPLIT'] == env['MIRAGE_V41_LOOKAHEAD'] == '0'


def test_legacy_policy_hash_and_environment_remain_identical(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    assert op.policy_sha256(m) == deploy.build.canonical_digest(m['scheduling'], op.POLICY_DOMAIN)
    _, env, _ = deploy.runtime_commands(m, m['hosts'][0], Path('/owned'))
    assert 'MIRAGE_V41_RESIDENT_DEVICE_COPY' not in env and 'MIRAGE_V41_SHARED_SPLIT' not in env
    assert 'MIRAGE_V41_LOOKAHEAD_K' not in env


def test_rdma_environment_alone_is_not_physical_admission(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    for host in m['hosts']:
        host['network_env'].update(NCCL_IB_DISABLE='0', NCCL_PROTO='^LL128',
                                  NCCL_RUNTIME_CONNECT='0', NCCL_MAX_NCHANNELS='2')
    with pytest.raises(deploy.DeployError): deploy._shape(_reseal(m))


@pytest.mark.parametrize('fault', ['extra', 'pin-bool', 'duplicate', 'missing-file', 'destination',
    'device', 'major-bool', 'memlock', 'gid-bool', 'gid-range', 'hca', 'socket', 'mount-collision',
    'driver-collision', 'loader-path'])
def test_rdma_rejects_incomplete_or_unsafe_closure(tmp_path, monkeypatch, fault):
    m, _ = native_manifest(tmp_path, monkeypatch)
    admit_rdma(m, tmp_path)
    h = m['hosts'][0]; r = h['rdma']
    if fault == 'extra': r['extra'] = True
    if fault == 'pin-bool': r['files'][0]['host_file']['bytes'] = True
    if fault == 'duplicate': r['files'].append(copy.deepcopy(r['files'][0]))
    if fault == 'missing-file': r['files'].pop()
    if fault == 'destination': r['files'][0]['runtime_path'] = '/tmp/libibverbs.so.1'
    if fault == 'device': r['devices'][0]['path'] = '/dev/mem'
    if fault == 'major-bool': r['devices'][0]['major'] = True
    if fault == 'memlock': r['memlock']['soft'] = 65536
    if fault == 'gid-bool': r['gid_index'] = True
    if fault == 'gid-range': r['gid_index'] = 256
    if fault == 'hca': r['hca'] = 'mlx5_0,mlx5_1'
    if fault == 'socket': h['network_env'] = dict(NCCL_IB_DISABLE='1')
    if fault == 'mount-collision': h['stage'] = '/usr/lib/aarch64-linux-gnu'
    if fault == 'driver-collision': h['runtime_driver_libraries'] = [dict(runtime_path=r['files'][0]['runtime_path'])]
    if fault == 'loader-path': h['network_env']['LD_LIBRARY_PATH'] = '/tmp/injected'
    with pytest.raises(deploy.DeployError): deploy._shape(_reseal(m))


def test_rdma_hardware_selection_can_differ_but_logical_tuple_cannot(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    admit_rdma(m, tmp_path)
    m['hosts'][1]['rdma'].update(hca='mlx5_1', gid_index=1)
    deploy._shape(_reseal(m))
    _, env, _ = deploy.runtime_commands(m, m['hosts'][1], Path('/owned'))
    assert env['NCCL_IB_HCA'] == 'mlx5_1' and env['NCCL_IB_GID_INDEX'] == '1'
    m['hosts'][1]['network_env']['NCCL_MAX_NCHANNELS'] = '3'
    with pytest.raises(deploy.DeployError): deploy._shape(_reseal(m))


def test_rdma_bytes_and_character_device_identity_are_rechecked(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_performance as perf
    r = rdma_closure(tmp_path)
    observed = {d['path']: SimpleNamespace(st_mode=stat.S_IFCHR | 0o660,
        st_rdev=os.makedev(d['major'], d['minor'])) for d in r['devices']}
    original = Path.lstat
    monkeypatch.setattr(Path, 'lstat', lambda path: observed[str(path)] if str(path) in observed else original(path))
    perf.verify_rdma(r)
    observed[r['devices'][0]['path']].st_rdev = os.makedev(12, 65)
    with pytest.raises((MirageError, ValueError)): perf.verify_rdma(r)
    observed[r['devices'][0]['path']].st_rdev = os.makedev(12, 64)
    path = Path(r['files'][0]['host_file']['path'])
    path.write_bytes(path.read_bytes()[::-1])
    with pytest.raises((MirageError, ValueError)): perf.verify_rdma(r)


@pytest.mark.parametrize('operation', ['prepare','observe'])
def test_host_metadata_operations_reject_mutated_rdma_before_effects(tmp_path, monkeypatch, operation):
    import io
    import json
    m, _ = native_manifest(tmp_path, monkeypatch)
    admit_rdma(m, tmp_path)
    host = m['hosts'][0]
    path = Path(host['rdma']['files'][0]['host_file']['path'])
    path.write_bytes(path.read_bytes()[::-1])
    if operation == 'observe':
        with pytest.raises(MirageError, match='bytes differ'):
            deploy._observe_local(dict(host=host, manifest=m, release={}))
    else:
        monkeypatch.setattr(sys, 'argv', ['deploy','host','--operation','prepare'])
        monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps(dict(host=host))))
        with pytest.raises(MirageError, match='bytes differ'): deploy.main()


def test_rdma_pin_requires_an_ordinary_source_without_symlink_traversal(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_performance as perf
    r = rdma_closure(tmp_path)
    row = r['files'][0]
    link = tmp_path/'source-link'
    link.symlink_to(row['host_file']['path'])
    row['host_file']['path'] = str(link)
    with pytest.raises(guard.GuardError, match='symlink traversal'): perf.verify_rdma(r)


def test_every_runtime_and_transport_selection_changes_operator_identity(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    m['performance'] = dict(PERFORMANCE)
    baseline = op.policy_sha256(m)
    for key, value in [('resident_device_copy', False), ('shared_split', False),
                       ('lookahead', False), ('lookahead_k', 4), ('quantum', 32768), ('duty_percent', 100)]:
        changed = copy.deepcopy(m); changed['performance'][key] = value
        assert op.policy_sha256(changed) != baseline

    admit_rdma(m, tmp_path)
    baseline = op.policy_sha256(m)
    assert op.policy_sha256(copy.deepcopy(m)) == baseline
    for name in ['pin', 'device', 'hca', 'tuple']:
        changed = copy.deepcopy(m); h = changed['hosts'][0]
        if name == 'pin': h['rdma']['files'][0]['host_file']['sha256'] = 'f' * 64
        if name == 'device': h['rdma']['devices'][0]['minor'] += 1
        if name == 'hca': h['rdma']['hca'] = 'mlx5_1'
        if name == 'tuple': h['network_env']['NCCL_MAX_NCHANNELS'] = '3'
        assert op.policy_sha256(changed) != baseline


def test_initialize_rdma_closure_is_readonly_verified_and_device_pinned(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    admit_rdma(m, tmp_path)
    host = m['hosts'][1]
    host.update(state_root=str(tmp_path/'state'), container_python='/usr/bin/python3',
                driver=dict(bytes=1, sha256='d'*64),
                runtime_driver=dict(path='/lib/libcuda.so.1', bytes=1, sha256='d'*64))
    host['guard_program'] = deploy._install_guard(host)
    host['guard_sha256'] = guard.sha(host['guard_program'])
    host['seccomp_policy'] = deploy._seccomp_policy(host, install=True)
    m['performance'] = dict(PERFORMANCE)
    artifacts = [dict(name=name, path=path, bytes=1, sha256='e'*64) for name, path in
                 [('mirage_deepseek_v41_serve','serve'), ('mirage-model-server','frontend')]]
    assigned = dict(artifacts=artifacts, aot=dict(cubins=[]), runtime_libraries=dict(libraries={}))
    release = dict(build_id=m['target']['release_build_id'], identity=dict(hosts=[{}, assigned]))
    monkeypatch.setattr(deploy, '_frontend_runtime', lambda *args: {})
    observed = {d['path']: SimpleNamespace(st_mode=stat.S_IFCHR | 0o660,
        st_rdev=os.makedev(d['major'], d['minor'])) for d in host['rdma']['devices']}
    original = Path.lstat
    monkeypatch.setattr(Path, 'lstat', lambda path: observed[str(path)] if str(path) in observed else original(path))
    monkeypatch.setattr(guard, 'initialize', lambda state, spec: spec['intent'])
    monkeypatch.setattr(guard, 'boottime', lambda: 100.0)
    payload = dict(host=host, manifest=m, release=release, controller_id='c'*64, lease_key='0'*64)
    intent = deploy._initialize_local(payload)
    for row in host['rdma']['files']:
        assert dict(source=row['host_file']['path'], target=row['runtime_path'], readonly=True) in intent['mounts']
        assert dict(row['host_file'], path=row['runtime_path']) in intent['verify_files']
    assert intent['host_devices'] == host['rdma']['devices']
    assert intent['container_security']['ulimits'] == [dict(Name='memlock', Hard=-1, Soft=-1)]
    assert intent['container_security']['device_nodes'] == [dict(PathOnHost=d['path'],
        PathInContainer=d['path'], CgroupPermissions='rw') for d in host['rdma']['devices']]
    argv = intent['create_argv']
    assert 'memlock=-1:-1' in argv and argv.count('--device') == 2
    assert '--privileged' not in argv
    assert intent['native_env']['MIRAGE_V41_LOOKAHEAD_K'] == '3'
    intent['image_labels'] = dict(image_id=intent['image'], labels={})
    row = dict(id='9'*64, image=intent['image'], name='/'+intent['name'], labels=intent['labels'],
        path=intent['entrypoint'], args=intent['container_args'], network='host', restart='no',
        mounts=[dict(Source=r['source'], Destination=r['target'], RW=False) for r in intent['mounts']],
        **copy.deepcopy(intent['container_security']))
    monkeypatch.setattr(guard, 'boot', lambda: host['boot_id'])
    guard.check_container(row, intent)
    row['device_nodes'] = []
    with pytest.raises(guard.GuardError): guard.check_container(row, intent)
    row['device_nodes'] = copy.deepcopy(intent['container_security']['device_nodes'])
    row['ulimits'][0]['Soft'] = 65536
    with pytest.raises(guard.GuardError): guard.check_container(row, intent)
    row['ulimits'] = copy.deepcopy(intent['container_security']['ulimits'])
    observed[host['rdma']['devices'][0]['path']].st_mode = stat.S_IFREG | 0o660
    guard.check_container(row, intent)
    with pytest.raises(guard.GuardError): guard.verify_devices(intent['host_devices'])
    observed[host['rdma']['devices'][0]['path']].st_mode = stat.S_IFCHR | 0o660
    destination = host['rdma']['files'][0]['runtime_path']
    assigned['runtime_libraries']['libraries'][destination] = dict(bytes=1, sha256='e'*64)
    with pytest.raises(deploy.DeployError, match='collision'): deploy._initialize_local(payload)
    assigned['runtime_libraries']['libraries'].pop(destination)
    Path(host['rdma']['files'][0]['host_file']['path']).write_bytes(b'changed after preparation')
    with pytest.raises((MirageError, ValueError), match='bytes differ'): deploy._initialize_local(payload)


def test_adaptive_health_uses_runtime_policy(tmp_path, monkeypatch):
    m, _ = native_manifest(tmp_path, monkeypatch)
    m['performance'] = dict(PERFORMANCE, prefill_mode='adaptive', quantum=32768,
                            duty_percent=100, contended_quantum=8192)
    health = dict(status='ok', model=m['target']['served_model'], provenance=m['target'],
        resident=dict(slot_count=4, active_limit=4, capacity=1048576, quantum=32768,
            prefill_duty_percent=100, prefill_scheduling='adaptive',
            adaptive_prefill=dict(fixed_contended_tokens=8192)))
    deploy._check_health(health, m)
    health['resident']['adaptive_prefill']['fixed_contended_tokens'] = 16384
    with pytest.raises(deploy.DeployError): deploy._check_health(health, m)


def test_installed_guard_loads_and_checks_devices_without_repository_imports(tmp_path):
    owner = tmp_path/'standalone-guard.py'
    owner.write_bytes(Path(guard.__file__).read_bytes())
    device = tmp_path/'ordinary-file'
    device.write_bytes(b'not a device')
    code = ("import runpy, sys; m=runpy.run_path(sys.argv[1], run_name='standalone_guard'); "
            "m['verify_devices']([dict(path=sys.argv[2], major=1, minor=1)])")
    result = subprocess.run([sys.executable, '-I', '-c', code, str(owner), str(device)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and 'runtime character device identity differs' in result.stderr
    result = subprocess.run([sys.executable, '-I', str(owner), '--help'],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0 and 'entry' in result.stdout


def _rdma_owned_container(tmp_path, monkeypatch, fault):
    from test_deepseek_v41_nvfp4_deploy import _owned_container_fixture
    intent, row = _owned_container_fixture(tmp_path, monkeypatch)
    device = dict(path='/dev/infiniband/uverbs0', major=12, minor=192)
    intent['host_devices'] = [device]
    security = dict(device_nodes=[dict(PathOnHost=device['path'], PathInContainer=device['path'],
                                      CgroupPermissions='rw')],
                    ulimits=[dict(Name='memlock', Soft=-1, Hard=-1)])
    intent['container_security'] = security
    row.update(copy.deepcopy(security))
    source = tmp_path/'pinned-library'
    source.write_bytes(b'rdma library')
    intent['mounts'] = [dict(source=str(source), target='/usr/lib/aarch64-linux-gnu/libibverbs.so.1', readonly=True)]
    row['mounts'] = [dict(Source=str(source), Destination=intent['mounts'][0]['target'], RW=False)]
    guard.put(tmp_path/'intent.json', intent)
    monkeypatch.setattr(guard, 'boottime', lambda: 100.0)
    original = Path.lstat
    def device_stat(path):
        if str(path) != device['path']: return original(path)
        if fault == 'missing': raise FileNotFoundError(device['path'])
        return SimpleNamespace(st_mode=(stat.S_IFREG if fault == 'type' else stat.S_IFCHR) | 0o660,
            st_rdev=os.makedev(13 if fault == 'major' else 12, 193 if fault == 'minor' else 192))
    monkeypatch.setattr(Path, 'lstat', device_stat)
    return intent, row


@pytest.mark.parametrize('fault', ['missing','type','major','minor'])
@pytest.mark.parametrize('foreign_cid', [False,True])
def test_cleanup_can_remove_exact_owned_container_after_rdma_device_drift(tmp_path, monkeypatch, fault, foreign_cid):
    _, row = _rdma_owned_container(tmp_path, monkeypatch, fault)
    if foreign_cid: row['id'] = 'd'*64
    reads = iter((row, None))
    monkeypatch.setattr(guard, 'inspect_container', lambda *a, **kw: next(reads))
    removed = []
    monkeypatch.setattr(guard, 'run', lambda argv, **kw:
                        removed.append(argv) or subprocess.CompletedProcess(argv, 0))
    result = guard.cleanup(tmp_path, 'RDMA device drift')
    if foreign_cid:
        assert not result['confirmed_stopped'] and result['errors']
        assert removed == []
    else:
        assert result['confirmed_stopped'] and result['errors'] == []
        assert removed == [['docker','rm','--force','c'*64]]


@pytest.mark.parametrize('fault', ['missing','type','major','minor'])
def test_runtime_status_rejects_rdma_device_drift(tmp_path, monkeypatch, fault):
    intent, row = _rdma_owned_container(tmp_path, monkeypatch, fault)
    guard.put(tmp_path/'target.json', dict(target='test'))
    intent['target_file_sha256'] = guard.sha(tmp_path/'target.json')
    guard.put(tmp_path/'intent.json', intent)
    guard.put(tmp_path/'lease.json', dict(boot_id='boot-a', received_at=100))
    monkeypatch.setattr(guard, 'inspect_container', lambda *a, **kw: row)
    with pytest.raises((OSError, guard.GuardError)): guard.observe_status(tmp_path)


def _runner_before_create(tmp_path, monkeypatch, fault):
    from test_deepseek_v41_nvfp4_deploy import _guard_sample
    intent, _ = _rdma_owned_container(tmp_path, monkeypatch, fault)
    for name in ('container.json','create-intent.json','create-terminal.json'):
        (tmp_path/name).unlink()
    intent['create_argv'] = ['docker','create','CPU-fake-image']
    guard.put(tmp_path/'intent.json', intent)
    guard.put(tmp_path/'lease.json', dict(boot_id='boot-a', received_at=100))
    guard.put(tmp_path/'launch.json', dict(launched=True))
    monkeypatch.setattr(guard, 'process_identity', lambda pid: dict(pid=pid, boot_id='boot-a'))
    monkeypatch.setattr(guard, 'telemetry', lambda intent: _guard_sample(now=100, observed_at=100))
    monkeypatch.setattr(guard, 'inspect_container', lambda *a, **kw: None)
    docker_calls = []
    monkeypatch.setattr(guard, 'run', lambda argv, **kw:
                        docker_calls.append(argv) or subprocess.CompletedProcess(argv, 1))
    return docker_calls


@pytest.mark.parametrize('fault', ['missing','type','major','minor'])
def test_runner_precreate_device_fault_closes_without_uncertain_submission(tmp_path, monkeypatch, fault):
    docker_calls = _runner_before_create(tmp_path, monkeypatch, fault)
    with pytest.raises((OSError, guard.GuardError)): guard.runner(tmp_path)
    assert docker_calls == []
    assert not (tmp_path/'create-intent.json').exists()
    stopped = guard.get(tmp_path/'stop.json')
    assert stopped['confirmed_stopped'] and not stopped['pending_launch']
    assert guard.cleanup(tmp_path, 'repeat cleanup') == stopped


def test_runner_uncertain_docker_submit_still_requires_positive_closure(tmp_path, monkeypatch):
    docker_calls = _runner_before_create(tmp_path, monkeypatch, 'healthy')
    with pytest.raises(guard.GuardError, match='create failed or uncertain'): guard.runner(tmp_path)
    assert docker_calls == [['docker','create','CPU-fake-image']]
    assert (tmp_path/'create-intent.json').exists() and not (tmp_path/'create-terminal.json').exists()
    stopped = guard.get(tmp_path/'stop.json')
    assert not stopped['confirmed_stopped'] and stopped['pending_launch']
    repeated = guard.cleanup(tmp_path, 'repeat cleanup')
    assert not repeated['confirmed_stopped'] and repeated['pending_launch']
