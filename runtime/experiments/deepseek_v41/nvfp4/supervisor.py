#!/usr/bin/env python3
"""Mirage V4.1 serving supervisor (runs on the Head as a lingering user unit).

Restarts the serving generation after a crash or a reboot, and only after both
hosts' guards confirm that the previous generation stopped. It never restarts
while a stop is uncertain, rate-limits restarts, and does nothing while
supervisor.pause exists (maintenance, experiments).

Configuration: supervisor/config.json, {"operator": "<operator script name>"}.
Log: supervisor/supervisor.log (JSON lines). No API key is read or used:
/healthz is unauthenticated.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

BASE = Path(os.environ.get('MIRAGE_SUPERVISOR_BASE', '/home/null/mirage-nvfp4-20261008'))
HOME = BASE / 'supervisor'
PAUSE = BASE / 'supervisor.pause'
WORKER = 'null@10.10.12.21'
KNOWN_HOSTS = BASE / 'first-model-smoke-known-hosts'
INTERVAL_S = 20
FAILURES_BEFORE_ACTION = 3
MAX_RESTARTS_PER_HOUR = 3
STARTING_STATES = {'diagnostic_prepared', 'preparing', 'starting', 'verifying'}


def log(event, **fields):
    row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), event=event, **fields)
    with open(HOME / 'supervisor.log', 'a') as stream:
        stream.write(json.dumps(row) + '\n')


def config():
    return json.loads((HOME / 'config.json').read_text())


def source_env(operator):
    tag = re.search(r'([0-9a-f]{12})-operator\.py$', operator).group(1)
    source = BASE / f'latest-{tag}-source'
    return dict(os.environ, PYTHONPATH=f'{source}/src:{source}')


def healthy():
    try:
        with urllib.request.urlopen('http://127.0.0.1:18971/healthz', timeout=5) as response:
            health = json.load(response)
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


def peers_ready():
    """Worker reachable and both Docker daemons answering (after a boot the
    stop's single 130 s window must not be spent on an unreachable host)."""
    local = subprocess.run(['docker', 'info', '--format', '{{.ID}}'], capture_output=True, timeout=30)
    remote = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                             '-o', f'UserKnownHostsFile={KNOWN_HOSTS}', '-o', 'ConnectTimeout=5', WORKER,
                             'docker info --format {{.ID}}'], capture_output=True, timeout=40)
    return local.returncode == 0 and remote.returncode == 0


def host_stop_confirmed(generation):
    root = 'first-model-perf-owners-v3'
    check = (f"python3 -c \"import json;print(json.load(open('{BASE}/{root}/{generation}/stop.json'))"
             f".get('confirmed_stopped') is True)\"")
    local = subprocess.run(['bash', '-c', check], capture_output=True, text=True, timeout=30)
    remote = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                             '-o', f'UserKnownHostsFile={KNOWN_HOSTS}', WORKER, check],
                            capture_output=True, text=True, timeout=40)
    return local.stdout.strip() == 'True' and remote.stdout.strip() == 'True'


def stop(state_dir, operator):
    result = subprocess.run(['python3', '-m', 'runtime.experiments.deepseek_v41.nvfp4.deploy', 'stop',
                             '--state-dir', str(state_dir), '--reason', 'supervisor-recovery'],
                            cwd=BASE, env=source_env(operator), capture_output=True, text=True, timeout=300)
    try:
        return json.loads(result.stdout).get('state')
    except ValueError:
        return f'stop-failed rc={result.returncode}'


def start(operator):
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


def main():
    HOME.mkdir(exist_ok=True)
    log('supervisor-start', pid=os.getpid())
    failures, restarts, paused_logged = 0, [], False
    while True:
        time.sleep(INTERVAL_S)
        if PAUSE.exists():
            if not paused_logged:
                log('paused')
                paused_logged = True
            failures = 0
            continue
        paused_logged = False
        if healthy():
            failures = 0
            continue
        failures += 1
        if failures < FAILURES_BEFORE_ACTION:
            continue
        current = current_state()
        if current is not None:
            state, mtime = status_of(current['state'])
            if state in STARTING_STATES and time.time() - (mtime or 0) < 900:
                continue  # a start is in progress (ours or an operator's)
        restarts = [t for t in restarts if time.time() - t < 3600]
        if len(restarts) >= MAX_RESTARTS_PER_HOUR:
            if failures % 30 == FAILURES_BEFORE_ACTION:
                log('restart-budget-exhausted', restarts_last_hour=len(restarts))
            continue
        try:
            if not peers_ready():
                if failures % 15 == FAILURES_BEFORE_ACTION:
                    log('waiting-for-peers')
                continue
            operator = config()['operator']
            if current is not None:
                state, _ = status_of(current['state'])
                if state != 'stopped':
                    log('stopping', generation=current['generation_id'][:12], state=state,
                        result=stop(current['state'], operator))
                if not host_stop_confirmed(current['generation_id']):
                    log('stop-unconfirmed-not-restarting', generation=current['generation_id'][:12])
                    restarts.append(time.time())  # back off; needs a human or a later confirmation
                    continue
            restarts.append(time.time())
            log('starting', operator=operator)
            state, outcome = start(operator)
            log('start-finished', state=str(state), outcome=outcome)
            failures = 0
        except Exception as exc:  # keep supervising; never crash-loop on a transient error
            log('error', error=f'{type(exc).__name__}: {exc}'[:300])


if __name__ == '__main__':
    main()
