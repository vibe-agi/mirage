"""NVFP4 host ownership. Standard-library-only so cleanup survives checkout loss.

The public controller installs an immutable copy in a mode-0700 generation
state directory. User systemd owns the runner and an independent ExecStopPost.
No function in this module interprets a name or PID as sufficient ownership.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time

LEASE_SECONDS = 30.0
# A renewal may skip sequence numbers the guard never committed (the
# controller's call timed out before this process took the lock); any strictly
# newer authenticated sequence within this window renews, so a lost renewal
# does not end the generation while replays stay rejected.
LEASE_SEQUENCE_WINDOW = 16
STOP_SECONDS = 130.0
# Grace for missing or aging telemetry, from the last usable observation. A
# rank's start pins ~81 GB of arena and copies its device image; with a large
# page cache that reclaim stalls NVML past a few seconds on both hosts (every
# start failed telemetry_stale with the former 5 s on 2026-10-12). Known
# hazards (temperature, memory, reboot, link loss) still stop at once.
TELEMETRY_GRACE_SECONDS = 20.0
# One nvidia-smi query; a slower one leaves the sample unusable for its turn.
TELEMETRY_QUERY_SECONDS = 5


class GuardError(ValueError):
    pass


def qualification_stop_reason(sample: dict, previous: dict | None) -> str | None:
    """Pure explicit samples; previous must be the last actually usable sample.

    Missing telemetry has at most TELEMETRY_GRACE_SECONDS of grace from that observation,
    never from the latest failed read. Known hazards always take precedence.
    """
    if (not sample.get('boot_id') or sample.get('boot_id') != sample.get('expected_boot_id') or
            previous and sample.get('boot_id') != previous.get('boot_id')):
        return 'host_reboot'
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)
    now, observed = sample.get('now'), sample.get('observed_at')
    if not number(now) or not number(observed) or observed > now:
        return 'telemetry_unknown'
    links = sample.get('links')
    if isinstance(links, dict) and any(v is False for v in links.values()):
        return 'required_link_lost'
    temp, available = sample.get('gpu_temperature_c'), sample.get('mem_available_bytes')
    throttle = sample.get('hardware_throttle_count')
    if number(temp) and temp >= 85:
        return 'gpu_temperature'
    if number(available) and available <= 8 * 2**30:
        return 'mem_available'
    before = previous.get('hardware_throttle_count') if previous else None
    if number(throttle) and number(before):
        if throttle < before:
            return 'telemetry_counter_reset'
        if throttle > before:
            return 'hardware_thermal_throttle'
    usable = (all(number(v) for v in (temp,available,throttle)) and throttle >= 0 and
              isinstance(links,dict) and bool(links) and all(v is True for v in links.values()))
    if usable:
        return 'telemetry_stale' if now-observed > TELEMETRY_GRACE_SECONDS else None
    # A prior partially unknown sample may not extend execution authority.
    if previous and qualification_stop_reason(dict(previous, now=previous.get('observed_at')), None) is None:
        return 'telemetry_stale' if now-previous['observed_at'] > TELEMETRY_GRACE_SECONDS else None
    return 'telemetry_unknown'


def boottime():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def boot():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def regular(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)) or not stat.S_ISREG(path.stat().st_mode):
        raise GuardError('regular file without symlink traversal required')
    return path


def protect_directory(path, *, create=False):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise GuardError('state symlink rejected')
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise GuardError('state must be owned mode 0700')
    return path


def get(path):
    return json.loads(regular(path).read_text())


def put(path, value):
    """Atomic, fsynced mode-0600 state mutation; callers serialize with lock."""
    path = Path(path)
    data = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    pending = path.with_name('.' + path.name + '.' + os.urandom(12).hex())
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as out:
        out.write(data); out.flush(); os.fsync(out.fileno())
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def locked(state, *, deadline=None):
    protect_directory(state)
    fd = os.open(Path(state) / 'lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if deadline is not None and boottime() >= deadline:
                    raise GuardError('state lock deadline')
                time.sleep(.02)
        yield
    finally:
        os.close(fd)


def _cancel_unlocked(state, reason, now, boot_id):
    path = Path(state) / 'cancel.json'
    if path.exists():
        return get(path)
    row = {'cancelled': True, 'reason': reason, 'first_stop': now,
           'deadline': now + STOP_SECONDS, 'boot_id': boot_id}
    put(path, row)
    return row


def cancel(state, reason, *, now=None, boot_id=None, remaining_seconds=None):
    now = boottime() if now is None else now
    boot_id = boot() if boot_id is None else boot_id
    with locked(state, deadline=boottime()+1):
        row = _cancel_unlocked(state, reason, now, boot_id)
        if remaining_seconds is not None:
            deadline = now + max(0, min(STOP_SECONDS, remaining_seconds))
            if deadline < row['deadline']:
                row['deadline'] = deadline
                put(Path(state) / 'cancel.json', row)
        return row


def remaining(cancellation, *, now=None, boot_id=None):
    now = boottime() if now is None else now
    boot_id = boot() if boot_id is None else boot_id
    if cancellation['boot_id'] != boot_id:
        return 0
    return max(0, cancellation['deadline'] - now)


def initialize_lease(state, intent, *, now=None):
    with locked(state, deadline=boottime()+1):
        if (Path(state)/'lease.json').exists() or (Path(state)/'cancel.json').exists():
            raise GuardError('lease cannot be reinitialized')
        row = {'generation_id': intent['generation_id'], 'controller_id': intent['controller_id'],
               'boot_id': intent['boot_id'], 'sequence': 0,
               'received_at': boottime() if now is None else now}
        put(Path(state)/'lease.json', row)
        return row


def lease_packet(intent, sequence, secret):
    body = {key: intent[key] for key in ('generation_id', 'controller_id', 'boot_id')}
    body['sequence'] = sequence
    body['auth'] = hmac.new(secret, json.dumps(body, sort_keys=True, separators=(',', ':')).encode(), hashlib.sha256).hexdigest()
    return body


def accept_lease(state, packet, secret, *, now=None, boot_id=None):
    now = boottime() if now is None else now
    boot_id = boot() if boot_id is None else boot_id
    with locked(state, deadline=boottime()+1):
        old = get(Path(state)/'lease.json')
        if (Path(state)/'cancel.json').exists():
            raise GuardError('terminal cancellation')
        if boot_id != old['boot_id'] or now - old['received_at'] >= LEASE_SECONDS:
            _cancel_unlocked(state, 'lease_expired', now, boot_id)
            raise GuardError('lease expired')
        sequence = packet.get('sequence')
        if (type(sequence) is not int or
                not old['sequence'] < sequence <= old['sequence'] + LEASE_SEQUENCE_WINDOW):
            raise GuardError('lease authentication/sequence differs')
        expected = lease_packet(old, sequence, secret)
        if (set(packet) != set(expected) or
                any(packet.get(k) != expected[k] for k in expected if k != 'auth') or
                not isinstance(packet.get('auth'), str) or
                not hmac.compare_digest(packet['auth'], expected['auth'])):
            raise GuardError('lease authentication/sequence differs')
        old.update(sequence=packet['sequence'], received_at=now)
        put(Path(state)/'lease.json', old)
        return old


def authority(state, *, lock_held=False):
    if (Path(state)/'cancel.json').exists():
        raise GuardError('terminal cancellation')
    lease = get(Path(state)/'lease.json')
    if lease['boot_id'] != boot() or boottime() - lease['received_at'] >= LEASE_SECONDS:
        if lock_held:
            _cancel_unlocked(state,'lease_expired',boottime(),boot())
        else:
            cancel(state, 'lease_expired')
        raise GuardError('lease expired')
    return lease


def process_identity(pid):
    root = Path('/proc') / str(pid)
    try:
        fields = (root/'stat').read_text().rsplit(')', 1)[1].split()
        info = (root/'exe').stat()
        return {'boot_id': boot(), 'pid': pid, 'start_ticks': int(fields[19]),
                'exe': str((root/'exe').resolve()), 'exe_device': info.st_dev,
                'exe_inode': info.st_ino, 'exe_sha256': sha(root/'exe')}
    except FileNotFoundError:
        return None


def signal_owned(identity, sig):
    if process_identity(identity['pid']) != identity:
        return 'absent' if process_identity(identity['pid']) is None else 'identity_changed'
    try:
        fd = os.pidfd_open(identity['pid'])
    except ProcessLookupError:
        return 'absent'
    try:
        if process_identity(identity['pid']) != identity:
            return 'identity_changed'
        signal.pidfd_send_signal(fd, sig)
        return 'signalled'
    finally:
        os.close(fd)


def run(argv, seconds=5, *, deadline=None, stdin=None):
    if deadline is not None:
        seconds = min(seconds, deadline-boottime())
    if seconds <= 0:
        raise GuardError('outer deadline expired')
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(Path.home()), 'LANG': 'C',
           'XDG_RUNTIME_DIR': f'/run/user/{os.getuid()}',
           'DBUS_SESSION_BUS_ADDRESS': f'unix:path=/run/user/{os.getuid()}/bus'}
    return subprocess.run(argv, input=stdin, capture_output=True, text=True,
                          timeout=seconds, env=env, check=False)


# Never request Config.Env: API-token material must not enter logs or receipts.
INSPECT = '{"id":{{json .Id}},"image":{{json .Image}},"name":{{json .Name}},"labels":{{json .Config.Labels}},"path":{{json .Path}},"args":{{json .Args}},"running":{{json .State.Running}},"pid":{{json .State.Pid}},"mounts":{{json .Mounts}},"network":{{json .HostConfig.NetworkMode}},"restart":{{json .HostConfig.RestartPolicy.Name}},"devices":{{json .HostConfig.DeviceRequests}},"device_nodes":{{json .HostConfig.Devices}},"ulimits":{{json .HostConfig.Ulimits}},"readonly":{{json .HostConfig.ReadonlyRootfs}},"user":{{json .Config.User}},"cap_drop":{{json .HostConfig.CapDrop}},"security_opt":{{json .HostConfig.SecurityOpt}}}'


def _validate_image_labels(image_id, record):
    if (not isinstance(image_id,str) or not re.fullmatch('sha256:[a-f0-9]{64}',image_id) or
            not isinstance(record,dict) or set(record) != {'image_id','labels'} or
            record['image_id'] != image_id or not isinstance(record['labels'],dict) or
            any(not isinstance(k,str) or not k or not isinstance(v,str)
                for k,v in record['labels'].items())):
        raise GuardError('immutable image label provenance differs')
    return record


def observe_image_labels(image_id):
    """Bounded immutable image metadata only: never inspect Config.Env."""
    if not isinstance(image_id,str) or not re.fullmatch('sha256:[a-f0-9]{64}',image_id):
        raise GuardError('immutable image label query requires full image ID')
    selected = '{"image_id":{{json .Id}},"labels":{{json .Config.Labels}}}'
    result = run(['docker','image','inspect','--format',selected,image_id],seconds=3)
    if result.returncode:
        raise GuardError('immutable image label observation unavailable')
    record = json.loads(result.stdout)
    if isinstance(record,dict) and record.get('labels') is None:
        record['labels'] = {}
    return _validate_image_labels(image_id,record)


def _ownership_labels(intent):
    inherited = _validate_image_labels(intent['image'],intent.get('image_labels'))['labels']
    declared = intent['labels']
    if (not isinstance(declared,dict) or
            any(not isinstance(k,str) or not k or not isinstance(v,str) for k,v in declared.items())):
        raise GuardError('declared ownership labels differ')
    # Docker's explicit --label values override inherited values. Preserve the
    # established ownership namespace; vendor labels remain non-authoritative.
    return {k:v for k,v in dict(inherited,**declared).items() if k.startswith('mirage.')}


def inspect_container(identifier, *, deadline):
    result = run(['docker', 'container', 'inspect', '--format', INSPECT, identifier], deadline=deadline)
    if result.returncode == 1 and any(('no such '+noun+': '+identifier).lower() in result.stderr.lower()
                                    for noun in ('object', 'container')):
        return None
    if result.returncode:
        raise GuardError('container inspect unavailable')
    return json.loads(result.stdout)


def verify_devices(devices):
    """Check the admitted character devices on host and inside the container."""
    for device in devices:
        path = Path(device['path'])
        info = path.lstat()
        if (any(p.is_symlink() for p in path.parents) or not stat.S_ISCHR(info.st_mode) or
                os.major(info.st_rdev) != device['major'] or os.minor(info.st_rdev) != device['minor']):
            raise GuardError('runtime character device identity differs')


def check_container(row, intent):
    # Ownership must remain provable after a hardware fault so cleanup can
    # remove the exact owned CID. Runtime health is checked by its callers.
    if not row or not re.fullmatch('[a-f0-9]{64}', row.get('id', '')):
        raise GuardError('full container identity missing')
    if (boot() != intent['boot_id'] or row['image'] != intent['image'] or
            row['name'] != '/'+intent['name'] or
            {k:v for k,v in (row['labels'] or {}).items() if k.startswith('mirage.')} != _ownership_labels(intent) or
            row['path'] != intent['entrypoint'] or row['args'] != intent['container_args'] or
            row['network'] != intent['network'] or row['restart'] != 'no'):
        raise GuardError('container ownership differs')
    if 'container_security' in intent:
        security = intent['container_security']
        if any(row.get(key) != value for key,value in security.items()):
            raise GuardError('container device/user/security ownership differs')
    observed = sorted((m['Source'], m['Destination'], m['RW']) for m in row['mounts'])
    expected = sorted((m['source'], m['target'], not m['readonly']) for m in intent['mounts'])
    if observed != expected:
        raise GuardError('container mount ownership differs')


def owned_container(state, intent, *, deadline):
    receipt = Path(state)/'container.json'
    if receipt.exists():
        original = get(receipt)
        row = inspect_container(original['cid'], deadline=deadline)
        if row:
            check_container(row, intent)
            if row['id'] != original['cid']:
                raise GuardError('original CID differs')
        return row
    row = inspect_container(intent['name'], deadline=deadline)
    if row:
        check_container(row, intent)
        put(receipt, {'cid': row['id'], 'recovered': True})
    return row


def _cleanup_previous_boot(state, intent, report):
    """A reboot ended every unit, runner and process of the intent's boot, and
    owned containers use restart=no, so none can run again. Remove the exact
    recorded container if it survived as exited, verify its absence, and only
    then confirm. A running or substituted container is never touched."""
    deadline = boottime() + 30
    try:
        receipt = state/'container.json'
        if receipt.exists():
            cid = get(receipt)['cid']
            row = inspect_container(cid, deadline=deadline)
            if row is not None:
                if row.get('id') != cid or row.get('running') or row.get('restart') != 'no':
                    raise GuardError('previous-boot container is not an exited owned container')
                run(['docker', 'rm', '--force', cid], seconds=20, deadline=deadline)
                if inspect_container(cid, deadline=deadline) is not None:
                    raise GuardError('previous-boot container remains')
            report['cid'] = cid
        report.update(confirmed_stopped=True, previous_boot=intent['boot_id'],
                      pending_launch=False, frontend_pending=False)
    except Exception as exc:
        report['errors'].append('reboot:'+type(exc).__name__)
    put(state/'stop.json', report)
    return report


@contextmanager
def _cleanup_locked(state, *, deadline):
    fd = os.open(Path(state) / 'cleanup.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if boottime() >= deadline:
                    raise GuardError('cleanup lock deadline')
                time.sleep(.05)
        yield
    finally:
        os.close(fd)


def cleanup(state, reason, *, remaining_seconds=None):
    """Independent stop, no imports from deployment/source/model packages."""
    state = protect_directory(state)
    cancelled = cancel(state, reason, remaining_seconds=remaining_seconds)
    intent = get(state/'intent.json')
    report = {'confirmed_stopped': False, 'reason': reason, 'errors': [],
              'generation_id': intent['generation_id'], 'rank': intent['rank'],
              'deadline': cancelled['deadline'], 'boot_id': boot()}
    deadline = cancelled['deadline'] if cancelled['boot_id'] == boot() else boottime()
    # The runner's ExecStopPost and a controller stop can clean up concurrently.
    # Serialize them on a dedicated lock (the state lock has 1 s holders), and
    # never downgrade a stop already confirmed on this boot: an observed absence
    # is a fact, and an overlapping loser must not block the next generation.
    with _cleanup_locked(state, deadline=deadline):
        prior = state/'stop.json'
        if prior.exists():
            previous = get(prior)
            if previous.get('confirmed_stopped') is True and previous.get('boot_id') == boot():
                return previous
        if intent['boot_id'] != boot():
            return _cleanup_previous_boot(state, intent, report)
        # A frontend failure must not suppress exact-CID or pending-create cleanup.
        frontend = state/'frontend.json'
        if frontend.exists():
            try:
                report['frontend_signal'] = signal_owned(get(frontend), signal.SIGKILL)
            except Exception as exc:
                report['errors'].append('frontend:'+type(exc).__name__)
        try:
            row = owned_container(state, intent, deadline=deadline)
            if row:
                report['cid'] = row['id']
                result = run(['docker', 'rm', '--force', row['id']], seconds=20, deadline=deadline)
                report['remove_exit'] = result.returncode
                row = inspect_container(row['id'], deadline=deadline)
                if row is None and result.returncode == 0:
                    put(state/'create-removal.json',{'cid':report['cid'],'removed':True,
                        'absence_verified':True,'boot_id':boot(),'at':boottime()})
            pending = (state/'create-intent.json').exists() and not (state/'create-terminal.json').exists()
            # Absence alone never closes an uncertain create. Require positive exact
            # CID recovery/removal plus the original submitter's proven disappearance.
            if pending and row is None and (state/'create-removal.json').exists():
                removal = get(state/'create-removal.json')
                submitted = get(state/'create-intent.json').get('process')
                original = get(state/'container.json')
                if (submitted and process_identity(submitted['pid']) != submitted and
                        removal['cid'] == original['cid'] and removal['removed'] and
                        removal['absence_verified'] and removal['boot_id'] == boot()):
                    put(state/'create-terminal.json',{'cid':original['cid'],'reconciled':True,
                        'submitter_closed':True,'at':boottime()})
                    pending = False
            report['pending_launch'] = pending
            frontend_pending = ((state/'frontend-intent.json').exists() and not frontend.exists() and
                                not (state/'frontend-terminal.json').exists())
            frontend_dead = not frontend.exists() or process_identity(get(frontend)['pid']) != get(frontend)
            report['frontend_pending'] = frontend_pending
            report['confirmed_stopped'] = row is None and not pending and frontend_dead and not frontend_pending
        except Exception as exc:
            report['errors'].append('container:'+type(exc).__name__)
        put(state/'stop.json', report)
        return report


def io_uring_probe(*, native=False):
    """Bounded prerequisite in the actual container, before native/model exec.

    No mapped ring, submission, model file, GPU call or persistent allocation.
    Linux AArch64 syscall ABI; the only registered file is /dev/null.
    """
    if type(native) is not bool:
        raise GuardError('io_uring prerequisite profile selection requires boolean')
    import ctypes
    import platform
    if sys.platform != 'linux' or platform.machine() != 'aarch64':
        raise GuardError('io_uring prerequisite requires Linux AArch64')
    libc = ctypes.CDLL(None,use_errno=True)
    libc.syscall.restype = ctypes.c_long
    ring = harmless = None
    previous = signal.getsignal(signal.SIGALRM)
    def timeout(signum, frame):
        raise GuardError('io_uring prerequisite five-second deadline')
    signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,5)
    def invoke(number,*args):
        result = libc.syscall(number,*args)
        if result < 0:
            raise GuardError('io_uring prerequisite syscall '+str(number)+' errno '+str(ctypes.get_errno()))
        return result
    try:
        parameters = ctypes.create_string_buffer(120)
        ring = invoke(425,ctypes.c_uint(2),ctypes.byref(parameters))
        harmless = os.open('/dev/null',os.O_RDONLY|os.O_CLOEXEC)
        files = (ctypes.c_int*1)(harmless)
        registered = invoke(427,ctypes.c_int(ring),ctypes.c_uint(2),ctypes.byref(files),ctypes.c_uint(1))
        entered = invoke(426,ctypes.c_int(ring),ctypes.c_uint(0),ctypes.c_uint(0),ctypes.c_uint(0),
                         ctypes.c_void_p(),ctypes.c_size_t(0))
        unregistered = invoke(427,ctypes.c_int(ring),ctypes.c_uint(3),ctypes.c_void_p(),ctypes.c_uint(0))
        if any(value != 0 for value in (registered,entered,unregistered)):
            raise GuardError('io_uring prerequisite unexpected result')
        return {'schema_version':1,'kind':'mirage.v41.native.io-uring-prerequisite' if native else 'mirage.v41.nvfp4.io-uring-prerequisite',
                'setup':0,'register':registered,'enter':entered,'unregister':unregistered,'entries':2}
    finally:
        if harmless is not None: os.close(harmless)
        if ring is not None: os.close(ring)
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def entry(state):
    """Runs inside container after any daemon delay, immediately before native."""
    state = protect_directory(state)
    intent = get(state/'intent.json')
    authority(state)
    verify_devices(intent.get('host_devices',[]))
    for item in intent['verify_files']:
        path = regular(item['path'])
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise GuardError('entry artifact differs')
    authority(state)
    if intent['native_env'].get('MIRAGE_V41_EXPERT_BACKEND') == 'mxfp4':
        io_uring_probe(native=True)
    else:
        io_uring_probe()
    authority(state)
    os.execve(intent['native_argv'][0], intent['native_argv'], intent['native_env'])


def attach(state):
    """One owned stdin/stdout stream, attached before native emits ready."""
    state = protect_directory(state)
    intent = get(state/'intent.json')
    if intent['rank'] != 0:
        raise GuardError('only rank0 has a cursor stream')
    with locked(state, deadline=boottime()+5):
        authority(state)
        if (state/'attach-intent.json').exists():
            raise GuardError('attach is single-use')
        row = owned_container(state, intent, deadline=boottime()+5)
        if not row or row['running']:
            raise GuardError('attach requires owned unstarted container')
        put(state/'attach-intent.json', {'cid': row['id'], 'process': process_identity(os.getpid())})
    authority(state)
    os.execve('/usr/bin/docker', ['docker', 'start', '--attach', '--interactive', row['id']],
              {'PATH':'/usr/bin:/bin','HOME':str(Path.home())})


def runner(state):
    state = protect_directory(state)
    intent = get(state/'intent.json')
    put(state/'runner.json', process_identity(os.getpid()))
    try:
        while not (state/'launch.json').exists():
            authority(state)
            time.sleep(.1)
        authority(state)
        baseline = telemetry(intent)
        reason = qualification_stop_reason(baseline,None)
        if reason: raise GuardError(reason)
        put(state/'telemetry.json',baseline)
        with locked(state, deadline=boottime()+5):
            authority(state,lock_held=True)
            verify_devices(intent.get('host_devices',[]))
            put(state/'create-intent.json', {'process': process_identity(os.getpid()), 'at':boottime()})
        created = run(intent['create_argv'], seconds=15)
        if created.returncode:
            raise GuardError('container create failed or uncertain')
        row = owned_container(state, intent, deadline=boottime()+5)
        if not row:
            raise GuardError('created container missing')
        put(state/'create-terminal.json', {'cid':row['id'], 'at':boottime()})
        authority(state)
        if intent['rank'] == 1:
            put(state/'start-intent.json', {'cid':row['id']})
            started = run(['docker', 'start', row['id']])
            if started.returncode:
                raise GuardError('container start uncertain')
        put(state/'created.json', {'cid':row['id']})
        frontend = start_frontend(state,intent)
        captured = False
        previous = baseline
        while True:
            authority(state)
            if intent['qualification_deadline'] is not None and boottime() >= intent['qualification_deadline']:
                raise GuardError('qualification bound expired')
            sample = telemetry(intent)
            reason = qualification_stop_reason(sample,previous)
            put(state/'telemetry.json',sample)
            if reason: raise GuardError(reason)
            if qualification_stop_reason(sample,None) is None: previous = sample
            if frontend is not None and frontend.poll() is not None:
                raise GuardError('frontend exited')
            verify_devices(intent.get('host_devices',[]))
            row = owned_container(state, intent, deadline=boottime()+5)
            if not row:
                raise GuardError('container disappeared')
            if row['running']:
                current = process_identity(row['pid'])
                if not current:
                    raise GuardError('container process disappeared')
                if not captured and current['exe_sha256'] != intent['native_sha256']:
                    time.sleep(.1); continue
                if not captured:
                    put(state/'container-process.json', current)
                    captured = True
                elif current != get(state/'container-process.json'):
                    raise GuardError('container process changed')
            elif captured:
                raise GuardError('container exited')
            time.sleep(.2)
    except BaseException:
        cleanup(state, 'runner_exit')
        raise



def telemetry(intent):
    observed = boottime()
    sample = {'now':observed,'observed_at':observed,'boot_id':boot(),
              'expected_boot_id':intent['boot_id'],'links':{},'gpu_temperature_c':None,
              'mem_available_bytes':None,'hardware_throttle_count':None}
    try:
        fields = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        sample['mem_available_bytes'] = int(fields['MemAvailable'].split()[0])*1024
    except (OSError, ValueError, KeyError):
        pass
    for link in intent['links']:
        try:
            sample['links'][link] = Path('/sys/class/net',link,'carrier').read_text().strip() == '1'
        except OSError:
            sample['links'][link] = None
    try:
        result = run(['nvidia-smi','--query-gpu=temperature.gpu,clocks_event_reasons_counters.hw_thermal_slowdown',
                      '--format=csv,noheader,nounits'],seconds=TELEMETRY_QUERY_SECONDS)
        rows = result.stdout.strip().splitlines()
        if result.returncode == 0 and len(rows) == 1:
            values = [part.strip() for part in rows[0].split(',')]
            for key,value in zip(('gpu_temperature_c','hardware_throttle_count'),values):
                try: sample[key] = float(value)
                except ValueError: pass
    except (OSError,subprocess.TimeoutExpired):
        pass
    sample['now'] = boottime()
    return sample


def initialize(state, specification):
    """Called by the controller only after guard installation during prepare.

    The root lock serializes intent publication with cancellation tombstones.
    No unit/container is created if any previous owned generation is unresolved.
    """
    state = Path(state)
    root = protect_directory(state.parent)
    with locked(root,deadline=boottime()+5):
        if state.exists():
            raise GuardError('generation attempt cannot be reused')
        prior = root/'active.json'
        if prior.exists():
            old = Path(get(prior)['state'])
            if not (old/'stop.json').exists() or not get(old/'stop.json')['confirmed_stopped']:
                raise GuardError('previous generation is not confirmed stopped')
        intent = dict(specification['intent'])
        observed_labels = observe_image_labels(intent['image'])
        if 'image_labels' in intent and intent['image_labels'] != observed_labels:
            raise GuardError('supplied image label provenance differs')
        intent['image_labels'] = observed_labels
        _ownership_labels(intent)
        protect_directory(state,create=True)
        if intent['boot_id'] != boot() or intent['generation_id'] != state.name:
            raise GuardError('host generation/boot differs')
        put(state/'intent.json',intent)
        # Secret transport is stdin only; never retain specification or its hash.
        key = bytes.fromhex(specification['lease_key'])
        if len(key) != 32:
            raise GuardError('lease key length invalid')
        fd = os.open(state/'lease.key',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as stream:
            stream.write(key); stream.flush(); os.fsync(stream.fileno())
        put(state/'target.json',specification['target'])
        initialize_lease(state,intent)
        put(root/'active.json',{'state':str(state),'generation_id':intent['generation_id']})
        # Python launcher is an actual executable; no shell/whitespace parsing.
        script = '#!'+intent['python']+'\nimport os\nos.execv('+repr(intent['python'])+', '+repr(
            [intent['python'],intent['guard_program'],'attach','--state-dir',str(state)])+')\n'
        attach_path = state/'attach'
        fd = os.open(attach_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o700)
        with os.fdopen(fd,'w') as out:
            out.write(script); out.flush(); os.fsync(out.fileno())
        cleanup_argv = [intent['python'],intent['guard_program'],'cleanup','--state-dir',str(state)]
        # systemd property syntax has its own quoting, not shell syntax.
        def unit_arg(value):
            return '"'+value.replace('\\','\\\\').replace('"','\\"').replace('%','%%')+'"'
        stop = ' '.join(unit_arg(v) for v in cleanup_argv)
        unit = ['systemd-run','--user','--unit',intent['unit'],'--property=Type=exec',
                '--property=Restart=no','--property=KillMode=control-group',
                '--property=TimeoutStartSec=10s','--property=TimeoutStopSec=130s',
                '--property=UMask=0077','--property=ExecStopPost='+stop,
                '--',intent['python'],intent['guard_program'],'runner','--state-dir',str(state)]
        put(state/'unit-intent.json',{'argv':unit})
        result = run(unit,seconds=10)
        if result.returncode:
            raise GuardError('unit launch uncertain')
        put(state/'unit-terminal.json',{'submitted':True})
        return {'installed':True,'generation_id':intent['generation_id']}


def tombstone_cleanup(state, reason, remaining_seconds=None, controller_id=None):
    state = Path(state)
    with locked(state.parent,deadline=boottime()+5):
        if (state/'intent.json').exists() and controller_id is not None:
            if get(state/'intent.json').get('controller_id') != controller_id:
                raise GuardError('stop controller ownership differs')
        if not state.exists():
            protect_directory(state,create=True)
            cancel(state,reason,remaining_seconds=remaining_seconds)
            row = {'confirmed_stopped':True,'reason':'terminal_prelaunch_cancellation',
                   'generation_id':state.name,'pending_launch':False}
            put(state/'stop.json',row)
            return row
        if not (state/'intent.json').exists():
            cancel(state,reason,remaining_seconds=remaining_seconds)
            return get(state/'stop.json')
    return cleanup(state,reason,remaining_seconds=remaining_seconds)


def start_frontend(state, intent):
    if intent['rank'] != 0:
        return None
    authority(state)
    token_path = regular(intent['api_token_file'])
    info = token_path.stat()
    if info.st_uid not in (0,os.getuid()) or stat.S_IMODE(info.st_mode) != 0o600:
        raise GuardError('API token protection differs')
    environment = dict(intent['frontend_env'])
    environment['MIRAGE_API_KEY'] = token_path.read_text().strip()
    if not environment['MIRAGE_API_KEY']:
        raise GuardError('empty API token')
    runtime = intent['frontend_runtime']
    for item in runtime['files']:
        path = regular(item['path'])
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise GuardError('frontend runtime bytes differ')
    if sha(regular(intent['frontend'])) != intent['frontend_sha256']:
        raise GuardError('frontend executable bytes differ')
    # Cancellation cannot report absence between this final check and intent.
    # After publication, any slow spawn/capture remains pending until resolved.
    with locked(state,deadline=boottime()+1):
        authority(state,lock_held=True)
        put(state/'frontend-intent.json',{'argv':runtime['argv'],
                                         'process':process_identity(os.getpid())})
    # Keep credentials out of exception strings, command line and receipts.
    log = os.open(state/'frontend.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        child = subprocess.Popen(runtime['argv'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                 env=environment)
    finally:
        os.close(log)
    identity = process_identity(child.pid)
    if identity is None:
        try:
            code = child.wait(timeout=.1)
            put(state/'frontend-terminal.json',{'exit_code':code,'reaped':True})
        except subprocess.TimeoutExpired:
            pass
        raise GuardError('frontend exited before identity capture')
    put(state/'frontend.json',identity)
    if (state/'cancel.json').exists():
        signal_owned(identity,signal.SIGKILL)
        raise GuardError('frontend captured after terminal cancellation')
    return child


def observe_status(state):
    """Fresh read-only observations; never adopts IDs, cancels or renews."""
    state = protect_directory(state)
    output = {p.stem:get(p) for p in state.glob('*.json') if p.name in
              ('runner.json','lease.json','stop.json','cancel.json','container.json',
               'container-process.json','frontend.json')}
    def finish():
        # Mapped-library hashing can outlast several owner samples. Return the
        # authoritative latest sample and host-local return time, not entry time.
        if (state/'telemetry.json').exists():
            output['telemetry'] = get(state/'telemetry.json')
            output['telemetry']['now'] = boottime()
        return output
    output.update(owned_running=False,artifacts_verified=False)
    if 'stop' in output or 'cancel' in output or 'container' not in output:
        return finish()
    intent = get(state/'intent.json')
    if sha(state/'target.json') != intent['target_file_sha256']:
        raise GuardError('running target file bytes differ')
    output['target_file_sha256'] = intent['target_file_sha256']
    lease = output.get('lease',{})
    if lease.get('boot_id') != boot() or boottime()-lease.get('received_at',0) >= LEASE_SECONDS:
        return finish()
    row = inspect_container(output['container']['cid'],deadline=boottime()+3)
    check_container(row,intent)
    verify_devices(intent.get('host_devices',[]))
    original = output.get('container-process')
    if not row['running'] or not original or process_identity(row['pid']) != original:
        return finish()
    if intent['rank'] == 0:
        frontend = output.get('frontend')
        if not frontend or process_identity(frontend['pid']) != frontend:
            return finish()
        if frontend['exe_sha256'] != intent['frontend_runtime']['loader_sha256']:
            raise GuardError('running frontend loader bytes differ')
    allowed = {item['sha256'] for item in intent['verify_files']}
    def mapped_files(pid):
        root = Path('/proc')/str(pid)
        mapped = {}
        for line in (root/'maps').read_text().splitlines():
            fields = line.split(None,5)
            if len(fields) == 6 and 'x' in fields[1] and fields[5].startswith('/'):
                path = fields[5]
                if path.endswith(' (deleted)'):
                    raise GuardError('running mapped file deleted')
                if path not in mapped:
                    full_sha = sha(root/'root'/path.lstrip('/'))
                    if full_sha not in allowed:
                        raise GuardError('running mapped executable/library outside pinned closure')
                    mapped[path] = full_sha
        return mapped
    mapped = mapped_files(row['pid'])
    if intent['rank'] == 0:
        frontend_maps = mapped_files(output['frontend']['pid'])
        if frontend_maps.get(intent['frontend']) != intent['frontend_sha256']:
            raise GuardError('running frontend mapping differs')
        output['frontend_mapped_libraries'] = frontend_maps
    if original['exe_sha256'] != intent['native_sha256'] or not mapped:
        raise GuardError('running native bytes differ')
    output.update(owned_running=True,artifacts_verified=True,mapped_libraries=mapped,
                  release_build_id=intent['release_build_id'],rank=intent['rank'],
                  generation_id=intent['generation_id'])
    return finish()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('runner','cleanup','entry','attach','renew','launch','status','init','sample','io-probe'))
    parser.add_argument('--state-dir', type=Path)
    parser.add_argument('--remaining', type=float)
    parser.add_argument('--controller-id')
    args = parser.parse_args()
    if args.command == 'io-probe':
        print(json.dumps(io_uring_probe())); return
    if args.state_dir is None: parser.error('--state-dir is required for ownership commands')
    state = args.state_dir
    if args.command == 'init':
        print(json.dumps(initialize(state,json.load(sys.stdin)))); return
    if args.command == 'cleanup':
        print(json.dumps(tombstone_cleanup(state,'independent_stop',args.remaining,args.controller_id))); return
    state = protect_directory(state)
    if args.command == 'sample':
        print(json.dumps(telemetry(get(state/'intent.json')))); return
    if args.command == 'runner': runner(state)
    elif args.command == 'entry': entry(state)
    elif args.command == 'attach': attach(state)
    elif args.command == 'cleanup':
        print(json.dumps(cleanup(state, 'independent_stop', remaining_seconds=args.remaining)))
    elif args.command == 'renew':
        secret = regular(state/'lease.key').read_bytes()
        print(json.dumps(accept_lease(state, json.load(sys.stdin), secret)))
    elif args.command == 'launch':
        authority(state)
        put(state/'launch.json', {'requested':True})
        print('{}')
    else:
        print(json.dumps(observe_status(state)))


if __name__ == '__main__':
    main()
