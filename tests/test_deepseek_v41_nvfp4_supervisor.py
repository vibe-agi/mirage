"""Recovery decisions without SSH, GPUs, real sleeps or service mutations."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import subprocess

import pytest

from runtime.experiments.deepseek_v41.nvfp4 import supervisor as s


@pytest.fixture
def rig(tmp_path, monkeypatch):
    home = tmp_path / 'supervisor'
    home.mkdir()
    monkeypatch.setattr(s, 'BASE', tmp_path)
    monkeypatch.setattr(s, 'HOME', home)
    monkeypatch.setattr(s, 'PAUSE', tmp_path / 'supervisor.pause')
    clock = [10000.0]
    monkeypatch.setattr(s.time, 'time', lambda: clock[0])
    monkeypatch.setattr(s.time, 'monotonic', lambda: clock[0])
    current = {'generation_id': 'a' * 64, 'state': str(tmp_path / 'generation')}
    for name, value in {
        'log': None, 'healthy': False, 'peers_ready': True,
        'current_state': current, 'status_of': ('stopped', 0),
        'host_stop_confirmed': True, 'stop': 'stopped',
        'start': ('new-generation', 'ready'),
        'config': {'operator': 'llc2-5801937e18c3-operator.py'},
        'temperatures': {'head': 50.0, 'worker': 56.0},
    }.items():
        monkeypatch.setattr(s, name, Mock(return_value=value))
    supervisor = s.Supervisor()

    def tick(seconds=20):
        clock[0] += seconds
        supervisor.tick()

    def cool():
        for _ in range(3):
            tick()
        assert status()['state'] == 'cooling'

    def status():
        return json.loads((home / 'status.json').read_text())

    return SimpleNamespace(supervisor=supervisor, tick=tick, cool=cool,
                           status=status, clock=clock, current=current)


def test_transient_health_failure_does_not_restart(rig):
    rig.tick()
    rig.tick()
    s.healthy.return_value = True
    rig.tick()
    assert rig.status()['state'] == 'healthy'
    assert rig.supervisor.failures == 0
    s.peers_ready.assert_not_called()
    s.start.assert_not_called()


def test_restart_requires_both_hosts_cool_for_one_minute(rig):
    s.temperatures.return_value = {'head': 50, 'worker': 85}
    rig.cool()
    rig.tick(120)
    assert rig.status()['reason'] == 'temperature-high'
    s.start.assert_not_called()
    s.temperatures.return_value = {'head': 60, 'worker': 65}
    rig.tick()
    rig.tick()
    rig.tick()
    s.start.assert_not_called()
    rig.tick()
    s.start.assert_called_once()
    assert rig.status()['state'] == 'healthy'
    assert not s.PAUSE.exists()


@pytest.mark.parametrize('readings,reason', [
    ({'head': 66, 'worker': 50}, 'temperature-high'),
    ({'head': 50, 'worker': 66}, 'temperature-high'),
    ({'head': None, 'worker': 50}, 'temperature-unavailable'),
    ({'head': 50, 'worker': None}, 'temperature-unavailable'),
])
def test_hot_or_unknown_sample_resets_cooling_window(rig, readings, reason):
    rig.cool()
    rig.tick(40)
    s.temperatures.return_value = readings
    rig.tick()
    assert rig.status()['reason'] == reason
    s.temperatures.return_value = {'head': 50, 'worker': 56}
    rig.tick()
    rig.tick(40)
    s.start.assert_not_called()
    rig.tick()
    s.start.assert_called_once()


def test_manual_pause_never_expires_implicitly(rig):
    s.PAUSE.touch()
    rig.tick(7200)
    assert rig.status()['state'] == 'paused'
    s.healthy.assert_not_called()
    s.start.assert_not_called()
    assert s.PAUSE.exists()
    s.PAUSE.unlink()
    rig.cool()
    rig.tick(60)
    s.start.assert_called_once()


def test_pause_created_during_preflight_prevents_launch(rig):
    rig.cool()

    def readings():
        s.PAUSE.touch()
        return {'head': 50, 'worker': 56}

    s.temperatures.side_effect = readings
    rig.tick(60)
    assert rig.status()['state'] == 'paused'
    s.start.assert_not_called()
    assert not (s.HOME / 'recovery.json').exists()


def test_unreachable_worker_cannot_admit_restart(rig):
    s.peers_ready.return_value = False
    for _ in range(4):
        rig.tick()
    assert rig.status()['state'] == 'waiting-for-peers'
    s.stop.assert_not_called()
    s.start.assert_not_called()


def test_uncertain_stop_is_retried_even_when_restart_budget_exhausted(rig):
    rig.supervisor.restarts = [rig.clock[0]] * 3
    s.host_stop_confirmed.return_value = False
    for _ in range(3):
        rig.tick()
    s.stop.assert_called_once()
    assert rig.status()['state'] == 'stop-unconfirmed-not-restarting'
    s.start.assert_not_called()
    s.temperatures.assert_not_called()
    assert len(rig.supervisor.restarts) == 3
    rig.tick()
    s.stop.assert_called_once()
    rig.tick(40)
    assert s.stop.call_count == 2
    s.host_stop_confirmed.return_value = True
    rig.tick(60)
    rig.tick(60)
    assert rig.status()['state'] == 'restart-budget-exhausted'
    s.start.assert_not_called()


def test_ready_but_unhealthy_generation_is_cleaned_up_before_cooling(rig):
    s.status_of.return_value = ('ready', 0)
    rig.cool()
    s.stop.assert_called_once_with(rig.current['state'], 'llc2-5801937e18c3-operator.py')
    assert s.host_stop_confirmed.call_count == 2
    s.start.assert_not_called()


def test_restart_budget_survives_supervisor_restart_and_expires(rig):
    attempts = [rig.clock[0]] * 3
    s.put_json(s.HOME / 'recovery.json', {'restarts': attempts})
    restored = s.Supervisor()
    assert restored.restarts == attempts
    for _ in range(3):
        restored.tick()
    rig.clock[0] += 60
    restored.tick()
    assert rig.status()['state'] == 'restart-budget-exhausted'
    assert rig.status()['retry_at'] == attempts[0] + 3600
    s.start.assert_not_called()
    rig.clock[0] = attempts[0] + 3600
    restored.tick()
    s.start.assert_called_once()
    assert s.Supervisor().restarts == [rig.clock[0]]


def test_launch_exception_still_consumes_persisted_attempt(rig):
    rig.cool()
    s.start.side_effect = subprocess.TimeoutExpired('operator', 900)
    with pytest.raises(subprocess.TimeoutExpired):
        rig.tick(60)
    assert s.Supervisor().restarts == [rig.clock[0]]


def test_existing_start_is_not_interrupted(rig):
    s.status_of.return_value = ('starting', rig.clock[0])
    for _ in range(6):
        rig.tick()
    assert rig.status()['state'] == 'starting'
    s.peers_ready.assert_not_called()
    s.stop.assert_not_called()
    s.start.assert_not_called()


def test_concurrent_generation_change_prevents_launch(rig):
    rig.cool()
    s.current_state.side_effect = [rig.current, dict(rig.current, generation_id='b' * 64)]
    rig.tick(60)
    assert rig.status()['state'] == 'recovery-state-changed'
    s.start.assert_not_called()


@pytest.mark.parametrize('history', [{'restarts': [float('nan')]}, {'restarts': [True]},
                                    {'restarts': 'invalid'}, {'restarts': [-1]}])
def test_invalid_restart_history_is_not_silently_reset(rig, history):
    (s.HOME / 'recovery.json').write_text(json.dumps(history))
    with pytest.raises(ValueError, match='invalid restart history'):
        s.Supervisor()


@pytest.mark.parametrize('stdout,code,expected', [
    ('56\n', 0, 56), ('N/A\n', 0, None), ('nan\n', 0, None),
    ('50\n51\n', 0, None), ('50\n', 1, None), ('-1\n', 0, None),
])
def test_temperature_probe_rejects_unusable_observations(monkeypatch, stdout, code, expected):
    run = Mock(return_value=SimpleNamespace(stdout=stdout, returncode=code))
    monkeypatch.setattr(s.subprocess, 'run', run)
    assert s.temperatures() == {'head': expected, 'worker': expected}


def test_temperature_probe_timeout_is_unknown(monkeypatch):
    monkeypatch.setattr(s.subprocess, 'run', Mock(side_effect=subprocess.TimeoutExpired('query', 15)))
    assert s.temperatures() == {'head': None, 'worker': None}


def test_failed_stop_probe_is_not_a_confirmation(monkeypatch):
    monkeypatch.setattr(s.subprocess, 'run', Mock(return_value=SimpleNamespace(
        stdout='True\n', returncode=1)))
    assert s.host_stop_confirmed('a' * 64) is False


def test_native_operator_keeps_supervisor_filename_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(s,'BASE',tmp_path)
    env=s.source_env('llc2-012345abcdef-operator.py')
    root=tmp_path/'latest-012345abcdef-source'
    assert env['PYTHONPATH'] == f'{root}/src:{root}'
    for name in ('native-012345abcdef-operator.py','../llc2-012345abcdef-operator.py',
                 'llc2-012345ABCDEf-operator.py','llc2-012345abcdef0-operator.py'):
        with pytest.raises(ValueError): s.source_env(name)


@pytest.mark.parametrize('value',[None,{}, {'operator':'x','native':None},
    {'operator':'llc2-012345abcdef-operator.py','extra':True}])
def test_supervisor_config_is_closed(tmp_path,monkeypatch,value):
    monkeypatch.setattr(s,'HOME',tmp_path)
    (tmp_path/'config.json').write_text(json.dumps(value))
    with pytest.raises(ValueError): s.config()


def test_standalone_legacy_supervisor_mapping_needs_no_runtime_import(tmp_path):
    """Installed supervisor is copied away from the source package."""
    from pathlib import Path
    source=Path(s.__file__).read_text()
    namespace={'__name__':'standalone_supervisor','__package__':None}
    exec(compile(source,'standalone_supervisor','exec'),namespace)
    namespace['BASE']=tmp_path
    assert namespace['source_env']('llc2-012345abcdef-operator.py')['PYTHONPATH']==(
        f'{tmp_path}/latest-012345abcdef-source/src:{tmp_path}/latest-012345abcdef-source')
