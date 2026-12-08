#!/usr/bin/env python3
"""Mirage V4.1 serving supervisor (runs on the Head as a lingering user unit).

Restarts the serving generation after a crash or a reboot, and only after both
hosts' guards confirm that the previous generation stopped. It never restarts
while a stop is uncertain or either GPU is hot. Cooling and restart backoff
expire automatically; supervisor.pause is reserved for manual maintenance.

Configuration: supervisor/config.json, {"operator": "<operator script name>"}.
Log: supervisor/supervisor.log (JSON lines). Current recovery state and durable
restart history: supervisor/{status,recovery}.json. No API key is read or used:
/healthz is unauthenticated.
"""
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.request

BASE = Path(os.environ.get('MIRAGE_SUPERVISOR_BASE', '/home/mirage/mirage-nvfp4-20261008'))
HOME = BASE / 'supervisor'
PAUSE = BASE / 'supervisor.pause'
WORKER = 'mirage@198.51.100.21'
KNOWN_HOSTS = BASE / 'first-model-smoke-known-hosts'
INTERVAL_S = 20
FAILURES_BEFORE_ACTION = 3
MAX_RESTARTS_PER_HOUR = 3
RESTART_MAX_TEMP_C = 65
COOL_STABLE_SECONDS = 60
RETRY_SECONDS = 60
STARTING_STATES = {'diagnostic_prepared', 'preparing', 'starting', 'verifying'}


def log(event, **fields):
    row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), event=event, **fields)
    with open(HOME / 'supervisor.log', 'a') as stream:
        stream.write(json.dumps(row) + '\n')


def config():
    value = json.loads((HOME / 'config.json').read_text())
    if type(value) is not dict or set(value) not in ({'operator'}, {'operator','native'}):
        raise ValueError('supervisor config fields differ')
    source_env(value['operator'])
    if 'native' in value:
        if (os.environ.get('PYTHONPATH') != source_env(value['operator'])['PYTHONPATH'] or
                os.environ.get('PYTHONDONTWRITEBYTECODE') != '1'):
            raise ValueError('native supervisor pinned environment differs')
        sys.dont_write_bytecode = True
        from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as native
        pins = value['native']
        if type(pins) is not dict or set(pins) != native.NATIVE_FIELDS:
            raise ValueError('native supervisor fields differ')
        for key in ('operator_sha256','operator_config_sha256','release_build_id','policy_sha256'):
            if type(pins[key]) is not str or re.fullmatch('[0-9a-f]{64}',pins[key]) is None:
                raise ValueError('native supervisor hash differs')
        script = BASE / value['operator']
        if native.guard.sha(native.guard.regular(script)) != pins['operator_sha256']:
            raise ValueError('native operator script bytes differ')
        admitted,_ = native.load(script.with_suffix('.json'),pins['operator_config_sha256'])
        native.validate_runtime_source(admitted)
        if any(pins[key] != admitted[key] for key in pins
               if key not in ('operator_sha256','operator_config_sha256')) or admitted['base'] != str(BASE) or (
                   str(operator_source_root(BASE,value['operator'])) != admitted['source_root']):
            raise ValueError('native supervisor identity differs')
    return value


def put_json(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with open(temporary, 'w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def operator_source_root(base, operator):
    match = re.fullmatch(r'llc2-([0-9a-f]{12})-operator\.py',operator)
    if match is None:
        raise ValueError('invalid operator filename')
    return Path(base) / f'latest-{match.group(1)}-source'


def source_env(operator):
    source = operator_source_root(BASE,operator)
    return dict(os.environ, PYTHONPATH=f'{source}/src:{source}')


def healthy():
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:18971/healthz', timeout=5) as response:
            health = json.load(response)
        selected = config()
        if 'native' in selected:
            from runtime.experiments.deepseek_v41.nvfp4 import deploy
            from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as native
            admitted,_ = native.load((BASE/selected['operator']).with_suffix('.json'),
                                     selected['native']['operator_config_sha256'])
            current = current_state()
            if current is None:
                return False
            manifest = native.current_manifest(admitted,current)
            deploy._check_health(health,manifest)
        return health.get('status') == 'ok' and health.get('backend_failure') is None
    except Exception:
        return False


def current_state():
    path = BASE / 'first-model-smoke-current.json'
    return json.loads(path.read_text()) if path.exists() else None


def status_of(state_dir):
    path = Path(state_dir) / 'status.json'
    if not path.exists():
        return None, None
    return json.loads(path.read_text()).get('state'), path.stat().st_mtime


def native_starting(current):
    """Bounded immunity only for the matching live, admitted controller."""
    selected = config()
    if 'native' not in selected:
        return False
    from runtime.experiments.deepseek_v41.nvfp4 import deploy
    guard = deploy.guard
    from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as native
    admitted,_ = native.load((BASE/selected['operator']).with_suffix('.json'),
                             selected['native']['operator_config_sha256'])
    try:
        manifest = native.current_manifest(admitted,current)
        state = Path(current['state'])
        intent = guard.get(state/'controller-intent.json')
        identity = guard.get(state/'controller.json')
        ownership = guard.get(state/'ownership.json')
        now = guard.boottime()
        started = intent['started_at']
        bound = manifest['bounds']['ready_seconds'] + manifest['bounds']['request_seconds']
        return (type(started) in (int,float) and math.isfinite(started) and
                intent['boot_id'] == guard.boot() and 0 <= now-started < bound and
                len(ownership['hosts']) == 2 and all(
                    owner['controller_id'] == intent['controller_id'] and
                    all(owner[key] == host[key] for key in
                        ('rank','host_id','transport','python','state_root','guard_program','boot_id'))
                    for owner,host in zip(ownership['hosts'],manifest['hosts'])) and
                guard.process_identity(identity['pid']) == identity and not (state/'cancel.json').exists())
    except (ValueError, OSError, KeyError, TypeError):
        return False


def worker_command(argv, transport=None):
    known_hosts = transport['known_hosts'] if transport is not None else KNOWN_HOSTS
    worker = transport['destination'] if transport is not None else WORKER
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', f'UserKnownHostsFile={known_hosts}', '-o', 'ConnectTimeout=5',
            '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2',
            worker, shlex.join(argv)]


def native_gpus_idle(operator):
    """Fresh cooperative exclusivity observations; unrelated jobs are never killed."""
    selected = config()
    if selected['operator'] != operator or 'native' not in selected:
        raise ValueError('native operator selection changed')
    from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as native
    _,draft = native.load((BASE/operator).with_suffix('.json'),
                          selected['native']['operator_config_sha256'])
    query = ['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']
    try:
        for host in draft['hosts']:
            transport = host['transport']
            argv = query if transport['kind'] == 'local' else worker_command(query,transport)
            result = subprocess.run(argv,capture_output=True,text=True,timeout=15)
            if result.returncode != 0 or result.stdout.strip():
                return False
        return True
    except (OSError, subprocess.TimeoutExpired):
        return False


def peers_ready():
    """Worker reachable and both Docker daemons answering (after a boot the
    stop's single 130 s window must not be spent on an unreachable host)."""
    local = subprocess.run(['docker', 'info', '--format', '{{.ID}}'], capture_output=True, timeout=30)
    remote = subprocess.run(worker_command(['docker', 'info', '--format', '{{.ID}}']),
                            capture_output=True, timeout=40)
    return local.returncode == 0 and remote.returncode == 0


def host_stop_confirmed(generation):
    if re.fullmatch(r'[0-9a-f]{64}', generation) is None:
        raise ValueError('invalid generation id')
    root = 'first-model-perf-owners-v3'
    path = str(BASE / root / generation / 'stop.json')
    check = ['python3', '-c', f"import json;print(json.load(open({path!r})).get('confirmed_stopped') is True)"]
    local = subprocess.run(check, capture_output=True, text=True, timeout=30)
    remote = subprocess.run(worker_command(check),
                            capture_output=True, text=True, timeout=40)
    return (local.returncode == remote.returncode == 0 and
            local.stdout.strip() == remote.stdout.strip() == 'True')


def temperatures():
    """Fresh, read-only observations. Unknown/failed readings never admit a start."""
    query = ['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits']
    readings = {}
    for host, argv in [('head', query), ('worker', worker_command(query))]:
        readings[host] = None
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=15)
            value = float(result.stdout.strip())
            if result.returncode == 0 and math.isfinite(value) and 0 <= value < 120:
                readings[host] = value
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return readings


def stop(state_dir, operator):
    result = subprocess.run(['python3', '-m', 'runtime.experiments.deepseek_v41.nvfp4.deploy', 'stop',
                             '--state-dir', str(state_dir), '--reason', 'supervisor-recovery'],
                            cwd=BASE, env=source_env(operator), capture_output=True, text=True, timeout=300)
    try:
        return json.loads(result.stdout).get('state')
    except ValueError:
        return f'stop-failed rc={result.returncode}'


def start(operator):
    selected = config()
    if selected['operator'] != operator:
        raise ValueError('operator selection changed')
    if 'native' in selected:
        return native_start(operator,selected)
    result = subprocess.run(['python3', operator, 'start'], cwd=BASE, env=source_env(operator),
                            capture_output=True, text=True, timeout=900)
    started = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
    state = next((row['state'] for row in started if row.get('phase') == 'controller_started'), None)
    if state is None:
        return None, f'start-failed rc={result.returncode}'
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        current, _ = status_of(state)
        if current == 'ready' and healthy():
            return state, 'ready'
        if current in ('stopped', 'stop_unconfirmed', 'failed'):
            return state, current
        time.sleep(5)
    return state, 'ready-timeout'


def native_start(operator, selected):
    from runtime.experiments.deepseek_v41.nvfp4 import deploy, native_lifecycle as life
    from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as native
    admitted,draft=native.load((BASE/operator).with_suffix('.json'),
                              selected['native']['operator_config_sha256'])
    attempt=life.begin(admitted)
    env=dict(source_env(operator),MIRAGE_NATIVE_START_ATTEMPT=attempt['id'])
    failure=None
    try:
        result=life.run_owned(['python3',operator,'start'],cwd=BASE,env=env,
                             seconds=life.budgets(draft)['start_seconds'],grace=life.CLOSE_SECONDS)
        if result.returncode == 0:
            current=current_state()
            if current is not None and current['state']==attempt['state']:
                state,_=status_of(attempt['state'])
                if state=='ready' and healthy() and json.loads(life.attempt_path(admitted).read_text())['closed']:
                    return attempt['state'],'ready'
    except BaseException as exc:
        failure=exc
        if isinstance(exc,life.ClosureUnconfirmed):
            life._update(admitted,attempt,lambda row:row.update(closed=False,unconfirmed_group=exc.group))
    # The operator is reaped before any reconciliation/cleanup. Controller
    # ownership may exist even if its notification never reached stdout.
    closed=life.reconcile(admitted,attempt,deploy.ADAPTER)
    if failure is not None and not isinstance(failure,(subprocess.TimeoutExpired,OSError,life.ClosureUnconfirmed)):
        raise failure
    return attempt['state'],'start-failed' if closed else 'closure-unconfirmed'


class Supervisor:
    def __init__(self):
        self.failures = 0
        self.cool_since = None
        self.cool_generation = None
        self.retry_at = 0
        self.phase = None
        history = HOME / 'recovery.json'
        self.restarts = json.loads(history.read_text())['restarts'] if history.exists() else []
        if not isinstance(self.restarts, list) or any(
                type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in self.restarts):
            raise ValueError('invalid restart history')

    def report(self, state, **fields):
        row = dict(state=state, checked_at=time.time(), failures=self.failures,
                   restarts_last_hour=sum(t > time.time() - 3600 for t in self.restarts), **fields)
        put_json(HOME / 'status.json', row)
        phase = (state, fields.get('reason'))
        if phase != self.phase:
            log(state, **fields)
            self.phase = phase

    def paused(self):
        if PAUSE.exists():
            self.failures = 0
            self.cool_since = None
            self.report('paused', reason='manual-maintenance', pause_file=str(PAUSE))
            return True
        return False

    def tick(self):
        if self.paused():
            return
        if healthy():
            self.failures = 0
            self.cool_since = None
            self.retry_at = 0
            self.report('healthy')
            return
        self.failures += 1
        if self.failures < FAILURES_BEFORE_ACTION:
            self.report('unhealthy', checks_before_action=FAILURES_BEFORE_ACTION)
            return
        current = current_state()
        if current is not None:
            state, mtime = status_of(current['state'])
            if ((state in STARTING_STATES and time.time() - (mtime or 0) < 900) or
                    (state == 'validated' and native_starting(current))):
                self.cool_since = None
                self.report('starting', generation=current['generation_id'], controller_state=state)
                return  # a start is in progress (ours or an operator's)
        if time.time() < self.retry_at:
            self.report('retry-backoff', retry_at=self.retry_at)
            return
        if not peers_ready():
            self.cool_since = None
            self.report('waiting-for-peers')
            return
        selected = config()
        operator = selected['operator']
        source_env(operator)  # validate before any mutation
        if self.paused():
            return
        if current is not None:
            # Cleanup is required even when the restart budget is exhausted.
            # A stopped controller alone does not prove that both hosts stopped.
            confirmed = host_stop_confirmed(current['generation_id'])
            if state != 'stopped' or not confirmed:
                self.cool_since = None
                log('stopping', generation=current['generation_id'][:12], state=state,
                    result=stop(current['state'], operator))
                confirmed = host_stop_confirmed(current['generation_id'])
            if not confirmed:
                self.retry_at = time.time() + RETRY_SECONDS
                self.report('stop-unconfirmed-not-restarting', generation=current['generation_id'],
                            retry_at=self.retry_at)
                return

        if 'native' in selected:
            from runtime.experiments.deepseek_v41.nvfp4 import deploy, native_lifecycle as life
            from runtime.experiments.deepseek_v41.nvfp4.ops import native_operator as native
            barrier=BASE/'native-start-attempt.json'
            if barrier.exists() and not json.loads(barrier.read_text()).get('closed'):
                admitted,_=native.load((BASE/operator).with_suffix('.json'),
                    selected['native']['operator_config_sha256'])
                if not life.reconcile(admitted,json.loads(barrier.read_text()),deploy.ADAPTER):
                    self.report('start-closure-unconfirmed')
                    return
        if 'native' in selected and not native_gpus_idle(operator):
            self.cool_since = None
            self.report('waiting-for-gpu-idle')
            return

        generation = current['generation_id'] if current else None
        if generation != self.cool_generation:
            self.cool_since = None
            self.cool_generation = generation
        observed = temperatures()
        if any(observed.get(host) is None for host in ('head', 'worker')):
            self.cool_since = None
            self.report('cooling', reason='temperature-unavailable', temperatures=observed)
            return
        if max(observed.values()) > RESTART_MAX_TEMP_C:
            self.cool_since = None
            self.report('cooling', reason='temperature-high', temperatures=observed,
                        restart_max_temp_c=RESTART_MAX_TEMP_C)
            return
        now = time.monotonic()
        if self.cool_since is None:
            self.cool_since = now
        remaining = max(0, COOL_STABLE_SECONDS - (now - self.cool_since))
        if remaining:
            self.report('cooling', reason='temperature-stabilizing', temperatures=observed,
                        stable_seconds_remaining=round(remaining, 1))
            return

        self.restarts = [t for t in self.restarts if t > time.time() - 3600]
        if len(self.restarts) >= MAX_RESTARTS_PER_HOUR:
            # Keep checking; the window expires without a manual reset.
            self.report('restart-budget-exhausted', retry_at=min(self.restarts) + 3600,
                        temperatures=observed)
            return
        if 'native' in selected and not native_gpus_idle(operator):
            self.cool_since = None
            self.report('waiting-for-gpu-idle')
            return
        if self.paused():
            return
        if current_state() != current or config() != selected:
            self.cool_since = None
            self.report('recovery-state-changed')
            return
        self.restarts.append(time.time())
        put_json(HOME / 'recovery.json', {'restarts': self.restarts})
        self.cool_since = None
        self.report('starting', operator=operator, temperatures=observed)
        state, outcome = start(operator)
        log('start-finished', state=str(state), outcome=outcome)
        self.failures = 0
        self.report('healthy' if outcome == 'ready' else 'start-failed', outcome=outcome,
                    generation_state=str(state))


def main():
    HOME.mkdir(exist_ok=True)
    log('supervisor-start', pid=os.getpid())
    supervisor = Supervisor()
    while True:
        try:
            supervisor.tick()
        except Exception as exc:  # keep supervising; never crash-loop on a transient error
            supervisor.cool_since = None
            supervisor.retry_at = time.time() + RETRY_SECONDS
            log('error', error=f'{type(exc).__name__}: {exc}'[:300])
            supervisor.report('error', reason=type(exc).__name__, retry_at=supervisor.retry_at)
        time.sleep(INTERVAL_S)


if __name__ == '__main__':
    main()
