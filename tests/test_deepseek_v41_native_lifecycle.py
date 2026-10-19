"""Owned native preparation bounds with inert children, never model processes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


def test_native_budget_covers_slow_preparation_and_readiness():
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    budget=life.budgets({'bounds':{'ready_seconds':7200,'request_seconds':120}})
    assert budget['preparation_seconds'] > 900
    assert budget['start_seconds'] == budget['preparation_seconds']+7320
    assert budget['metadata_seconds'] == 300


def test_attempt_blocks_retry_until_confirmed_closure(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    config={'base':str(tmp_path),'state_root':str(tmp_path/'generations')}
    attempt=life.begin(config)
    with pytest.raises(ValueError,match='closure'):life.begin(config)
    # A new supervisor process sees the same durable ownership barrier.
    assert json.loads(life.attempt_path(config).read_text())['closed'] is False
    life.finish(config,attempt,successful=False)
    assert life.begin(config)['id'] != attempt['id']


def test_unacknowledged_operation_survives_failed_attempt(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    config={'base':str(tmp_path),'state_root':str(tmp_path/'generations')}
    attempt=life.begin(config)
    life.operation(config,attempt,{'id':'a','host':{},'record':str(tmp_path/'remote.json')})
    assert life.finish(config,attempt,successful=False) is False
    with pytest.raises(ValueError,match='closure'):life.begin(config)
    life.acknowledge(config,attempt,'a')
    assert life.finish(config,attempt,successful=False) is True
    life.begin(config)


def test_owned_expiry_reaps_process_group(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    marker=tmp_path/'late'
    code='import time; from pathlib import Path; time.sleep(1); Path('+repr(str(marker))+').touch()'
    with pytest.raises(subprocess.TimeoutExpired):
        life.run_owned([sys.executable,'-c',code],seconds=.05)
    time.sleep(1.1)
    assert not marker.exists()


def test_host_watchdog_records_expiry_and_explicit_closure(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    record=tmp_path/'operation.json'
    result=life.host_run(record,.05,[sys.executable,'-c','import time; time.sleep(60)'],'')
    assert result['closed'] is True and result['returncode'] != 0
    assert json.loads(record.read_text()) == result


def test_watchdog_interruption_during_group_closure_is_unconfirmed(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    from types import SimpleNamespace
    child=SimpleNamespace(pid=12345,returncode=0,communicate=lambda **kw:('', ''))
    monkeypatch.setattr(life.subprocess,'Popen',lambda *a,**kw:child)
    monkeypatch.setattr(life.os,'killpg',lambda *a:None)  # leader reaped; group still exists
    def interrupt(_):raise InterruptedError('watchdog during group observation')
    monkeypatch.setattr(life.time,'sleep',interrupt)
    record=tmp_path/'interrupted-closure.json'
    result=life.host_run(record,.05,['inert-placeholder'],'')
    assert result['closed'] is False
    assert json.loads(record.read_text())['closed'] is False


def test_interrupted_process_construction_cannot_acknowledge_closure(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    def interrupt(*a,**kw):raise InterruptedError('process construction interrupted')
    monkeypatch.setattr(life.subprocess,'Popen',interrupt)
    record=tmp_path/'interrupted-construction.json'
    assert life.host_run(record,.05,['inert-placeholder'],'')['closed'] is False
    assert json.loads(record.read_text())['closed'] is False


def test_main_does_not_treat_host_record_interruption_as_stalled_input(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    import io
    record=tmp_path/'operation.json'
    monkeypatch.setattr(life.sys,'argv',['watchdog','run',str(record),'.05','inert-placeholder'])
    monkeypatch.setattr(life.sys,'stdin',io.StringIO('payload'))
    monkeypatch.setattr(life.signal,'signal',lambda *a:None)
    monkeypatch.setattr(life.signal,'setitimer',lambda *a:None)
    def interrupt(*a):
        record.write_text('{"closed":false}')
        raise InterruptedError('host record interrupted')
    monkeypatch.setattr(life,'host_run',interrupt)
    with pytest.raises(InterruptedError):life.main()
    assert json.loads(record.read_text())['closed'] is False


def test_reconciliation_cannot_close_a_live_operator(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    config={'base':str(tmp_path),'state_root':str(tmp_path/'generations')}
    attempt=life.begin(config)
    with life.owner_lock(config):
        assert life.reconcile(config,attempt,None) is False
        with pytest.raises(ValueError,match='closure'):life.begin(config)
    assert life.reconcile(config,attempt,None) is True
    life.begin(config)


def test_reconciliation_requires_remote_ack_and_generation_cleanup(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life, deploy
    from types import SimpleNamespace
    config={'base':str(tmp_path),'state_root':str(tmp_path/'generations')}
    attempt=life.begin(config)
    state=Path(attempt['state']);state.mkdir(parents=True);(state/'ownership.json').write_text('{}')
    item={'id':'b','host':{'python':sys.executable},'record':str(tmp_path/'remote.json')}
    life.operation(config,attempt,item)
    remote={'closed':False};stopped=[False];calls=[]
    adapter=SimpleNamespace(command=lambda *a,**kw:remote)
    monkeypatch.setattr(deploy,'stop_generation',lambda state,reason:calls.append(state) or {'confirmed_stopped':stopped[0]})
    assert life.reconcile(config,attempt,adapter) is False
    remote['closed']=True
    assert life.reconcile(config,attempt,adapter) is False
    with pytest.raises(ValueError,match='closure'):life.begin(config)
    stopped[0]=True
    assert life.reconcile(config,attempt,adapter) is True
    assert calls==[state,state,state]
    life.begin(config)


def test_host_watchdog_bounds_stalled_input_independently(tmp_path):
    from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life
    record=tmp_path/'stalled.json'
    code=('from runtime.experiments.deepseek_v41.nvfp4 import native_lifecycle as life; '
          'life.TRANSPORT_GRACE=.05; life.main()')
    child=subprocess.Popen([sys.executable,'-B','-c',code,'run',str(record),'.05',sys.executable,'-c','pass'],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        assert child.wait(timeout=5)==0  # stdin deliberately remains open
        assert json.loads(record.read_text())['closed'] is True
        assert json.loads(child.stdout.read())['returncode']==124
    finally:
        child.kill() if child.poll() is None else None
        child.communicate(timeout=5)


def test_legacy_supervisor_start_keeps_exact_subprocess_contract(tmp_path,monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import supervisor as supervisor
    from types import SimpleNamespace
    operator='llc2-012345abcdef-operator.py'
    monkeypatch.setattr(supervisor,'BASE',tmp_path)
    monkeypatch.setattr(supervisor,'config',lambda:{'operator':operator})
    monkeypatch.setattr(supervisor,'status_of',lambda state:('ready',0))
    monkeypatch.setattr(supervisor,'healthy',lambda:True)
    calls=[]
    def run(argv,**kw):
        calls.append((argv,kw))
        return SimpleNamespace(returncode=0,stdout=json.dumps({'phase':'controller_started','state':'owned'})+'\n')
    monkeypatch.setattr(supervisor.subprocess,'run',run)
    assert supervisor.start(operator)==('owned','ready')
    assert calls==[(['python3',operator,'start'],{'cwd':tmp_path,'env':supervisor.source_env(operator),
        'capture_output':True,'text':True,'timeout':900})]


def test_initial_native_copy_keeps_full_audit_source_bound(monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    adapter=deploy.LinuxAdapter();calls=[]
    monkeypatch.setattr(adapter,'command',lambda *a,**kw:calls.append((a,kw)) or {})
    host={'source_root':'/export','python':'/usr/bin/python3'}
    adapter.prepare(host,{'reuse_same_path':False},native=True)
    args,kwargs=calls[0]
    assert kwargs['seconds']==7200 and kwargs['native'] is True
    assert 'owned' not in kwargs
    assert 'runtime.experiments.deepseek_v41.nvfp4.deploy' in args[1]
    assert '-B' in args[1] and 'PYTHONDONTWRITEBYTECODE=1' in args[1]
