"""Native start ownership and finite metadata children; legacy transport is unchanged.

The attempt barrier is durable before the operator is spawned. Missing remote
closure never expires into permission to retry. Only a watchdog's reaped-child
acknowledgement and existing generation cleanup can close that barrier.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

METADATA_SECONDS = 300
TRANSPORT_GRACE = 15
CLOSE_SECONDS = 150
ACTIVE = None


class ClosureUnconfirmed(RuntimeError):
    def __init__(self, group):
        super().__init__('owned process group closure unconfirmed')
        self.group=group


def budgets(draft):
    bounds = draft['bounds']
    for name in ('ready_seconds','request_seconds'):
        if type(bounds[name]) is not int or not 0 < bounds[name] <= 7200:
            raise ValueError('invalid native start bounds')
    # Two preparation calls + two observations in each of the two validations,
    # plus one metadata allowance for local admission/publication work.
    preparation = 7*(METADATA_SECONDS+TRANSPORT_GRACE)
    return {'metadata_seconds':METADATA_SECONDS,'preparation_seconds':preparation,
            'start_seconds':preparation+bounds['ready_seconds']+bounds['request_seconds']}


def attempt_path(config):
    return Path(config['base'])/'native-start-attempt.json'


def _put(path, value):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    temporary=path.with_name(path.name+'.'+os.urandom(8).hex())
    fd=os.open(temporary,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(value,stream,sort_keys=True,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


@contextmanager
def _locked(config):
    path=attempt_path(config)
    with open(path.with_suffix('.lock'),'a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield path


@contextmanager
def owner_lock(config):
    with open(attempt_path(config).with_suffix('.owner.lock'),'a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def begin(config):
    with _locked(config) as path:
        if path.exists() and not json.loads(path.read_text()).get('closed'):
            raise ValueError('native previous start closure unconfirmed')
        nonce=os.urandom(16).hex()
        attempt={'id':nonce,'state':str(Path(config['state_root'])/nonce),
                 'closed':False,'claimed':False,'operations':[]}
        _put(path,attempt)
        return attempt


def _update(config, attempt, change):
    with _locked(config) as path:
        value=json.loads(path.read_text())
        if value['id'] != attempt['id']:raise ValueError('native attempt identity differs')
        change(value)
        _put(path,value)
        return value


def claim(config, token):
    attempt=json.loads(attempt_path(config).read_text())
    if token != attempt['id'] or attempt['closed'] or attempt['claimed']:
        raise ValueError('native attempt already claimed or mismatched')
    def claimed(value):
        if value['claimed'] or value['closed']:raise ValueError('native attempt already claimed')
        value['claimed']=True
    return _update(config,attempt,claimed)


def operation(config, attempt, record):
    _update(config,attempt,lambda value:value['operations'].append(record))


def acknowledge(config, attempt, operation_id):
    def ack(value):
        value['operations']=[row for row in value['operations'] if row['id'] != operation_id]
    _update(config,attempt,ack)


def finish(config, attempt, *, successful):
    from . import deploy
    state=Path(attempt['state'])
    confirmed=True
    if not successful and (state/'ownership.json').exists():
        try:confirmed=deploy.stop_generation(state,'native_start_cancelled').get('confirmed_stopped') is True
        except Exception:confirmed=False
    result=_update(config,attempt,lambda value:value.update(
        closed=confirmed and not value['operations'] and 'unconfirmed_group' not in value,successful=successful))
    return result['closed']


def _signal_group(child, sig):
    try:os.killpg(child.pid,sig)
    except ProcessLookupError:pass


def run_owned(argv, *, seconds, input=None, grace=5, _closure=None, **kwargs):
    child=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                           text=True,start_new_session=True,**kwargs)
    try:
        stdout,stderr=child.communicate(input=input,timeout=seconds)
        return subprocess.CompletedProcess(argv,child.returncode,stdout,stderr)
    finally:
        # While the leader is unreaped its PID/group cannot be recycled. Never
        # signal a reaped leader's numeric group: an uncertain surviving group
        # remains a durable closure failure instead of authorizing a blind kill.
        if child.returncode is None:
            _signal_group(child,signal.SIGTERM)
            try:child.communicate(timeout=grace)
            except subprocess.TimeoutExpired:
                if child.returncode is None:_signal_group(child,signal.SIGKILL)
                try:child.communicate(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    raise ClosureUnconfirmed(child.pid) from exc
        deadline=time.monotonic()+5
        while True:
            try:os.killpg(child.pid,0)
            except ProcessLookupError:break
            if time.monotonic() >= deadline:
                raise ClosureUnconfirmed(child.pid)
            time.sleep(.02)
        # Only this completed observation authorizes an acknowledgement. An
        # interrupt can also arrive during spawn, reaping or this cleanup loop.
        if _closure is not None:_closure['closed']=True


def interrupted(signum, frame):
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    signal.setitimer(signal.ITIMER_REAL,0)
    raise InterruptedError('native owned operation cancelled')


def host_run(record, seconds, argv, payload):
    record=Path(record)
    if record.exists():raise ValueError('native operation identity already exists')
    _put(record,{'closed':False})
    result={'closed':False,'returncode':1,'stdout':''}
    closure={'closed':False}
    try:
        completed=run_owned(argv,seconds=seconds,input=payload,_closure=closure)
        result.update(returncode=completed.returncode,stdout=completed.stdout,closed=closure['closed'])
    except (subprocess.TimeoutExpired,InterruptedError):
        result.update(closed=closure['closed'],returncode=124)
    finally:_put(record,result)
    return result


def source(adapter,host,argv,payload,seconds):
    operation_id=os.urandom(16).hex()
    record=str(Path(host['state_root'])/'native-preparation'/f'{operation_id}.json')
    item={'id':operation_id,'host':host,'record':record}
    if ACTIVE is not None:operation(*ACTIVE,item)
    wrapper=['env','PYTHONPATH='+host['source_root']+'/src:'+host['source_root'],
             'PYTHONDONTWRITEBYTECODE=1',host['python'],'-B','-m',__name__,
             'run',record,str(seconds),*argv]
    result=adapter.command(host,wrapper,payload=payload,seconds=seconds+TRANSPORT_GRACE,native=True,owned=True)
    if result.get('closed') is not True:raise ValueError('native source closure unconfirmed')
    if ACTIVE is not None:acknowledge(*ACTIVE,operation_id)
    if result['returncode'] != 0:raise ValueError('native metadata operation failed after closure')
    return json.loads(result['stdout'])


def reconcile(config, attempt, adapter):
    """Only reconcile after the operator has released its live ownership lock."""
    try:
        with owner_lock(config):return _reconcile(config,attempt,adapter)
    except BlockingIOError:return False


def _reconcile(config, attempt, adapter):
    """Read durable host acknowledgements; absent/unreachable records stay open."""
    value=json.loads(attempt_path(config).read_text())
    if 'unconfirmed_group' in value:
        try:os.killpg(value['unconfirmed_group'],0)
        except ProcessLookupError:
            _update(config,attempt,lambda row:row.pop('unconfirmed_group'))
        else:return False
    for item in value['operations']:
        host=item['host']
        argv=[host['python'],'-B','-c',
              'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))))',item['record']]
        try:
            result=adapter.command(host,argv,seconds=TRANSPORT_GRACE,native=True,owned=True)
            if result.get('closed') is True:acknowledge(config,attempt,item['id'])
        except Exception:pass
    return finish(config,attempt,successful=False)


def main():
    if len(sys.argv)<5 or sys.argv[1]!='run':raise ValueError('native watchdog arguments differ')
    seconds=float(sys.argv[3])
    if not 0 < seconds <= METADATA_SECONDS:raise ValueError('native metadata bound invalid')
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGALRM,interrupted)
    signal.setitimer(signal.ITIMER_REAL,seconds+TRANSPORT_GRACE)
    try:
        try:payload=sys.stdin.read()
        except InterruptedError:
            # This catch covers only input receipt, before any child exists.
            result={'closed':True,'returncode':124,'stdout':''}
            _put(Path(sys.argv[2]),result)
        else:result=host_run(sys.argv[2],seconds,sys.argv[4:],payload)
    finally:signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
