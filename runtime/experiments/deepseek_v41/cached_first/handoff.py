"""Bounded handoff of the retained four-slot 1M service; import performs no I/O.

Local: capture|pause|restore|resume --root OP. Remote internal actions:
remote-capture|remote-check|remote-ready|remote-restore --root OP --rank 0|1.
Root performs paired baseline stop and case cleanup separately. Never SIGTERM the
passive guard. Controller-host loss or an unresolved launch intent requires
external recovery; this helper is deliberately not a supervisor.
"""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import uuid

CASE = 'http4-business-service'
CASES = tuple('http4-cached-' + x for x in ('a1','b1','b2','a2','a3','b3'))
REMOTE_ROOT = '/home/mirage/mirage-cached-first-measure-20261005'
BUSINESS_ROOT = Path('/home/mirage/mirage-business-ready-20261005')
LOCAL_BUSINESS = Path('/home/developer/.cache/mirage-ops/v41-business-ready-20261005')
FRONTEND = '157594223c9b24519f7e034670a08954883682c9b22ed9c259967d168e06b6cb'
LAUNCHER = '7a53f06e6ceb7cdb61def7dc5b23fd7a14667d0ffc8780627195fd48862bb00d'
HOST_SHA = '17dcc6da742485dc74bb195a49b87120d289e5eda251ccb01349d2552013c01d'
GUARD_SHA = 'e0033180b5b8aedc99df351b4c58d48c73afbb23a1a18d0d4813a6a0630b7ae0'
ACTIVATION_SHA = '07f521a82a1b62cb3626e6af10536fa112b5f08672133af5f5544cbb79a2ba23'
IMAGE = 'sha256:091778405b17fe042096e53ac20f21b4d220e5398ffbf752548f529a4536c834'
TEST_LABEL = 'cached-first-20261005'
PYTHON_SHA = 'a2f33a6e006989270f4340528eb61f8f97366e00a5d1b602ac8672ea44fc56ae'
SERVING_CODE_SHA = '57f7af970e4669fc8f38ddd071f173078151106bf403fcecacc7019491fa8287'
PIDFD_SOURCE_SHA = 'd2d505363c40fd4ff635767df0e35eee14eb9184120beec479910da09cd2ab2a'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not path.is_symlink() and path.stat().st_uid == os.getuid(), 'unsafe operations directory')
    path.chmod(0o700)


def save_bytes(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def save(path, value):
    save_bytes(path, (json.dumps(value, sort_keys=True, indent=2)+'\n').encode())


def atomic_save(path, value):
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    save(temp, value)
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def proc_identity(pid):
    proc = Path('/proc', str(pid))
    fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid':pid, 'ticks':fields[19], 'sha256':digest(proc/'exe'), 'state':fields[0]}


def same_process(actual, expected):
    return all(actual[k] == expected[k] for k in ('pid','ticks','sha256'))


def safe_sample(value, baseline):
    require(value['boot_id'] == baseline['boot_id'], 'boot changed')
    require(value['temperature_c'] < 85 and value['mem_available'] >= 8*2**30, 'temperature/memory unsafe')
    require(value['links'] and all(v == '1' for v in value['links'].values()), 'link down')
    for prefix in ('hw','sw'):
        require(value['thermal'][prefix+'_thermal_slowdown'].lower() != 'active', 'thermal active')
        key = prefix+'_thermal_counter'
        require(int(value['thermal'][key].split()[0]) <= int(baseline['thermal'][key].split()[0]), 'new thermal event')


def healthy(row):
    require(row['running'] and row['frontend_alive'] and row.get('health_http') == 200, 'baseline not ready')
    h = row['health']; r = h.get('resident') or {}
    require(h['status'] == 'ok' and h.get('backend_failure') is None and
            h['max_positions'] == 1048576 and h['output_window_policy'] == 'reserve_full_budget' and
            h['side_window_policy'] == 'none' and h['side_window'] is None and
            h['rollback'] == 'exact' and h['fork'] is True and
            all(r[k] == v for k,v in dict(namespace=CASE,capacity=1048576,slot_count=4,
                                          quantum=4096,prefill_duty_percent=50).items()) and
            len(h['slots']) == 4 and all(s['capacity'] == 1048576 for s in h['slots']), '1M health policy mismatch')
    require(all(type(r[k]) is int and r[k] == 0 for k in ('active','queued','cancelling')), 'service not idle')


def python_frame_from_memory(base, read_at):
    """Pinned CPython3.10 metadata only: never inspect locals, env or value stacks.

    Offsets were derived with offsetof against installed Python3.10 headers and
    verified against the exact interpreter SHA and live code metadata read-only.
    f_lasti428 is bytecode offset856, Controller.run's final self.sleep call.
    """
    def pointer(address):
        require(address > 0,'Python frame null pointer')
        return int.from_bytes(read_at(address,8),'little')
    interp = pointer(base+0x5aab20+32)
    require(pointer(interp) == 0,'multiple Python interpreters')
    thread = pointer(interp+8)
    require(pointer(thread+8) == 0,'multiple Python threads')
    frame = pointer(thread+24)
    code = pointer(frame+32)
    bytecode = pointer(code+48)
    size = pointer(bytecode+16)
    require(0 < size <= 4096,'Python bytecode size invalid')
    return {'python_sha256':PYTHON_SHA,'single_interpreter':True,'single_thread':True,
            'lasti':int.from_bytes(read_at(frame+96,4),'little',signed=True),
            'bytecode_bytes':size,'bytecode_sha256':hashlib.sha256(read_at(bytecode+32,size)).hexdigest()}


def python_frame(pid):
    interpreter = Path('/usr/bin/python3.10')
    require(digest(interpreter) == PYTHON_SHA,'Python interpreter SHA changed')
    stat = interpreter.stat()
    proc = Path('/proc',str(pid))
    maps = [line.split() for line in (proc/'maps').read_text().splitlines()]
    rows = [r for r in maps if len(r) == 6 and r[5] == str(interpreter) and int(r[2],16) == 0]
    require(len(rows) == 1 and int(rows[0][4]) == stat.st_ino and
            [int(v,16) for v in rows[0][3].split(':')] == [os.major(stat.st_dev),os.minor(stat.st_dev)],
            'mapped Python interpreter identity changed')
    base = int(rows[0][0].split('-')[0],16)
    fd = os.open(proc/'mem',os.O_RDONLY)
    try:
        def read_at(address,size):
            data = os.pread(fd,size,address)
            require(len(data) == size,'Python metadata read incomplete')
            return data
        return python_frame_from_memory(base,read_at)
    finally:
        os.close(fd)


class Monitor:
    def __init__(self, root, business_root=LOCAL_BUSINESS, sleep=time.sleep, run=subprocess.run):
        self.root, self.br, self.sleep = Path(root), Path(business_root), sleep
        self.run = run
    def check(self, expected=None, paused=None):
        source = self.br/'run-business-service.py'
        require(digest(source) == GUARD_SHA, 'guard source changed')
        require(digest(self.br/'business-activation.json') == ACTIVATION_SHA, 'guard activation changed')
        record = read(self.br/'business-service-controller/controller-identity.json')
        require(record['pid'] == 1300259 and str(record['startticks']) == '32633515' and
                record['source_sha256'] == GUARD_SHA, 'guard record changed')
        actual = proc_identity(record['pid'])
        require(actual['ticks'] == str(record['startticks']) and actual['state'] not in ('Z','X'), 'stale guard PID')
        self.pidfd_action(actual)
        argv = Path('/proc',str(actual['pid']),'cmdline').read_bytes().split(b'\0')
        require(os.fsencode(source) in argv, 'guard command changed')
        identity = {**{k:actual[k] for k in ('pid','ticks','sha256')},
                    'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'source_sha256':digest(source)}
        if expected is not None:
            require(identity == expected, 'guard identity changed')
        if paused is not None:
            require((actual['state'] == 'T') == paused, 'guard pause state mismatch')
        return identity
    def native_pidfd(self, expected, sig):
        action = {None:'check',signal.SIGSTOP:'STOP',signal.SIGCONT:'CONT'}[sig]
        source = self.root/'pidfd_linux_arm64.go'
        executable = self.root/'pidfd-signal-arm64'
        try:
            manifest = read(self.root/'pidfd-helper.json')
            require(manifest['source_sha256'] == PIDFD_SOURCE_SHA == digest(source) and
                    manifest['binary_sha256'] == digest(executable) and
                    manifest['goos'] == 'linux' and manifest['goarch'] == 'arm64' and
                    manifest['cgo_enabled'] == 0 and manifest['go_version'], 'native pidfd provenance mismatch')
            header = executable.read_bytes()[:20]
            require(header[:6] == b'\x7fELF\x02\x01' and int.from_bytes(header[18:20],'little') == 183 and
                    os.access(executable,os.X_OK), 'native pidfd executable ABI mismatch')
        except (OSError,ValueError,KeyError) as exc:
            raise RuntimeError('native pidfd helper unavailable or invalid') from exc
        require(same_process(proc_identity(expected['pid']),expected),'guard changed before native pidfd')
        result = self.run([str(executable),'--pid',str(expected['pid']),'--ticks',expected['ticks'],
                           '--sha256',expected['sha256'],'--action',action],
                          capture_output=True,text=True,timeout=5)
        require(result.returncode == 0,'native pidfd operation failed')
        receipt = json.loads(result.stdout)
        require(same_process(receipt,expected) and receipt['action'] == action and receipt['pidfd'] is True,
                'native pidfd receipt mismatch')
    def pidfd_action(self, expected, sig=None):
        require(sig in (None,signal.SIGSTOP,signal.SIGCONT),'prohibited guard signal')
        try:
            fd = os.pidfd_open(expected['pid'])
        except OSError as exc:
            if exc.errno != errno.ENOSYS:raise
            return self.native_pidfd(expected,sig)
        try:
            require(same_process(proc_identity(expected['pid']),expected),'guard changed while opening pidfd')
            if sig is not None:
                try:
                    signal.pidfd_send_signal(fd,sig)
                except OSError as exc:
                    if exc.errno != errno.ENOSYS:raise
                    self.native_pidfd(expected,sig)
        finally:
            os.close(fd)
    def send(self, expected, sig):
        require(sig in (signal.SIGSTOP,signal.SIGCONT), 'prohibited guard signal')
        self.check(expected)
        # Revalidate all source/boot identity immediately before the pidfd action.
        self.check(expected)
        self.pidfd_action(expected,sig)
        for _ in range(100):
            try:
                self.check(expected, paused=sig == signal.SIGSTOP)
                return
            except RuntimeError:
                self.sleep(.01)
        raise RuntimeError('guard pause state did not settle')
    def observe_boundary(self, expected):
        proc = Path('/proc',str(expected['pid']))
        header = (proc/'exe').read_bytes()[:20]
        require(header[:4] == b'\x7fELF' and len(header) == 20, 'guard executable ABI unknown')
        tasks = sorted(p.name for p in (proc/'task').iterdir())
        controller = self.br/'business-service-controller'
        return {'elf_class':header[4], 'elf_endian':header[5],
                'elf_machine':int.from_bytes(header[18:20],'little'), 'tasks':tasks,
                'children':(proc/'task'/str(expected['pid'])/'children').read_text().split(),
                'syscall':[int(v,0) for v in (proc/'syscall').read_text().split()],
                'frame':python_frame(expected['pid']),
                'serving':read(controller/'progress.json').get('state') == 'serving',
                'incident':any((controller/name).exists() for name in ('incident.json','run-summary.json'))}
    def quiescent(self, expected, paused=None):
        self.check(expected,paused)
        try:
            row = self.observe_boundary(expected)
        except (OSError,ValueError) as exc:
            raise RuntimeError('guard quiescent boundary unobservable') from exc
        # /proc/exe is AArch64 Rosetta even though platform.machine() is x86_64.
        # Only the observed ELF64 little-endian AArch64 pselect6 ABI is supported.
        require((row['elf_class'],row['elf_endian'],row['elf_machine']) == (2,1,183),
                'guard quiescent ABI unsupported')
        call = row['syscall']
        sleeping = (len(call) == 9 and call[0] == 72 and call[1:5] == [0,0,0,0] and
                    call[5] > 0 and call[6] == 0)
        # This kernel reports only -1/SP/PC after SIGSTOP; never infer a safe
        # continuation from those registers or child drain alone. The stopped
        # top Python frame must prove the exact serving-loop C sleep call.
        stopped_registers = paused is True and len(call) == 3 and call[0] == -1
        frame = row['frame']
        require(row['tasks'] == [str(expected['pid'])] and not row['children'] and
                row['serving'] and not row['incident'] and (sleeping or stopped_registers) and
                frame == {'python_sha256':PYTHON_SHA,'single_interpreter':True,'single_thread':True,
                          'lasti':428,'bytecode_bytes':958,'bytecode_sha256':SERVING_CODE_SHA},
                'guard not at quiescent serving sleep')
        # Pinned Controller.run at this CALL_METHOD has joined pair()'s executor
        # and checked every result. No timeout frame or unchecked row can survive.
        return {'elf_machine':183,'syscall':call[0],'single_task':True,'no_children':True,
                'serving':True,'frame':frame}
    def suspend(self, expected, already_paused=False):
        # Called only before a pause receipt authorizes touching baseline ranks.
        # Failed captures are immediately continued while baseline remains intact.
        if already_paused:
            try:
                return {'after':self.quiescent(expected,paused=True)}
            except RuntimeError:
                self.send(expected,signal.SIGCONT)
        for _ in range(40):
            self.check(expected,paused=False)
            try:
                before = self.quiescent(expected,paused=False)
            except RuntimeError:
                self.sleep(.05)
                continue
            self.send(expected,signal.SIGSTOP)
            try:
                after = self.quiescent(expected,paused=True)
                return {'before':before,'after':after}
            except Exception:
                self.send(expected,signal.SIGCONT)
        raise RuntimeError('guard quiescent pause not established; baseline must remain untouched')
    def cursor(self, rows):
        path = self.br/'business-service-controller/telemetry.jsonl'
        return (path.stat().st_ino, path.stat().st_size, time.time(),
                {rank:row['sample']['monotonic'] for rank,row in rows.items()})
    def advanced(self, cursor):
        path = self.br/'business-service-controller/telemetry.jsonl'
        with path.open('rb') as stream:
            st = os.fstat(stream.fileno())
            if st.st_ino == cursor[0] and st.st_size >= cursor[1]:
                stream.seek(cursor[1])
            rows = []
            for line in stream:
                try: rows.append(json.loads(line))
                except ValueError: pass  # A concurrent final line may still be incomplete.
        return {r.get('rank') for r in rows if r.get('received',0) > cursor[2] and
                r.get('sample',{}).get('monotonic',-1) > cursor[3].get(str(r.get('rank')),float('inf'))} == {0,1}


class External:
    def __init__(self, run=subprocess.run):
        self.run = run
    def call(self, rank, action):
        argv = ['python3', REMOTE_ROOT+'/handoff.py', 'remote-'+action,
                '--root',REMOTE_ROOT,'--rank',str(rank)]
        # Hash the reviewed copy before executing it, on every remote action.
        check = 'import hashlib;from pathlib import Path;assert hashlib.sha256(Path('+repr(REMOTE_ROOT+'/handoff.py')+').read_bytes()).hexdigest()=='+repr(digest(__file__))
        command = shlex.join(['python3','-c',check])+' && '+shlex.join(argv)
        p = self.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=3',
                      '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/developer/.cache/mirage-ops/known_hosts',
                      'mirage@192.0.2.'+str(10+rank),command],capture_output=True,text=True,timeout=370 if action=='restore' else 40)
        require(p.returncode == 0, 'rank%d remote %s failed (private remote logs required)' % (rank,action))
        return json.loads(p.stdout)


class Handoff:
    def __init__(self, root, external=None, monitor=None, sleep=time.sleep):
        self.root = Path(root);self.external = external or External()
        self.monitor = monitor or Monitor(root);self.sleep = sleep
    def load(self):
        capture = read(self.root/'capture.json')
        require(digest(self.root/'capture.json') == (self.root/'capture.sha256').read_text().strip(), 'capture hash changed')
        require(capture['source_sha256'] == digest(__file__), 'handoff source changed')
        self.monitor.check(capture['guard'])
        return capture
    def pair(self, action):
        return {str(rank):self.external.call(rank,action) for rank in (0,1)}
    def validate(self, rows, capture, original=False):
        for rank,row in rows.items():
            old = capture['ranks'][rank]
            require(all(row[k] == old[k] for k in ('rank','container_id','boot_id','image','identity_sha256','config_sha256','capture_sha256')), 'baseline identity changed')
            safe_sample(row['sample'], old['sample'])
            require(row['running'], 'baseline rank stopped')
            if original:
                require(row['native'] == old['native'] and row['frontend'] == old['frontend'], 'current service changed')
        healthy(rows['0'])
    def capture(self):
        private_dir(self.root)
        if (self.root/'capture.json').exists(): raise FileExistsError('capture already exists')
        guard = self.monitor.check(paused=False)
        rows = self.pair('capture')
        value = {'schema_version':1,'source_sha256':digest(__file__),'guard':guard,'ranks':rows}
        self.validate(rows,value,original=True)
        self.monitor.check(guard,paused=False)
        self.validate(self.pair('check'),value,original=True)
        save(self.root/'capture.json',value)
        save_bytes(self.root/'capture.sha256',(digest(self.root/'capture.json')+'\n').encode())
        return {'captured':True,'capture_sha256':digest(self.root/'capture.json')}
    def pause(self):
        capture = self.load()
        value = {'capture_sha256':digest(self.root/'capture.json'),'guard':capture['guard'],'paused':True}
        if (self.root/'pause.json').exists():
            self.paused(capture)
        else:
            intent = self.root/'pause-intent.json'
            if intent.exists():
                require(read(intent) == value,'pause intent mismatch')
            else:
                self.monitor.check(capture['guard'],paused=False)
                self.validate(self.pair('check'),capture,original=True)
                save(intent,value)
            already_paused = False
            try:
                self.monitor.check(capture['guard'],paused=True)
                already_paused = True
            except RuntimeError:
                self.monitor.check(capture['guard'],paused=False)
            value['boundary'] = self.monitor.suspend(capture['guard'],already_paused=already_paused)
            self.monitor.check(capture['guard'],paused=True)
            # Preserve recovery authority even if the post-pause service check fails.
            save(self.root/'pause.json',value)
        self.validate(self.pair('check'),capture,original=True)
        return value
    def paused(self, capture):
        pause = read(self.root/'pause.json')
        require(pause['capture_sha256'] == digest(self.root/'capture.json') and pause['guard'] == capture['guard'], 'pause receipt mismatch')
        require('boundary' in pause,'pause lacks quiescent boundary receipt')
        self.monitor.quiescent(capture['guard'],paused=True)
    def restore(self):
        capture = self.load();self.paused(capture)
        # Both hosts must clear ownership checks before either retained rank starts.
        rows = self.pair('ready')
        for rank,row in rows.items():
            old = capture['ranks'][rank]
            require(all(row[k] == old[k] for k in ('container_id','boot_id','identity_sha256','config_sha256','capture_sha256')), 'remote restoration authority changed')
            safe_sample(row['sample'],old['sample'])
        # Every remote restore repeats its local checks immediately before mutation.
        for rank in (1,0):
            self.monitor.check(capture['guard'],paused=True)
            self.external.call(rank,'restore')
        rows = self.pair('check');self.validate(rows,capture)
        value = {'capture_sha256':digest(self.root/'capture.json'),'pause_sha256':digest(self.root/'pause.json'),'ranks':rows}
        if (self.root/'restored.json').exists():
            save(self.root/('restored.previous.'+uuid.uuid4().hex+'.json'),read(self.root/'restored.json'))
        atomic_save(self.root/'restored.json',value)
        return {'restored':True,'receipt_sha256':digest(self.root/'restored.json'),'frontend':rows['0']['frontend']}
    def resume(self):
        capture = self.load();self.paused(capture)
        restored = read(self.root/'restored.json')
        require(restored['capture_sha256'] == digest(self.root/'capture.json') and restored['pause_sha256'] == digest(self.root/'pause.json'), 'restore receipt mismatch')
        rows = self.pair('check');self.validate(rows,capture)
        require(all(rows[r]['frontend'] == restored['ranks'][r]['frontend'] and rows[r]['native'] == restored['ranks'][r]['native'] for r in rows), 'restored process identity changed')
        cursor = self.monitor.cursor(rows)
        self.monitor.send(capture['guard'],signal.SIGCONT)
        try:
            for _ in range(30):
                self.monitor.check(capture['guard'],paused=False)
                if self.monitor.advanced(cursor):
                    try:
                        self.monitor.quiescent(capture['guard'],paused=False)
                    except RuntimeError:
                        self.sleep(.1)
                        continue
                    self.validate(self.pair('check'),capture)
                    value = {'resumed':True,'restore_sha256':digest(self.root/'restored.json')}
                    save(self.root/('resume.'+uuid.uuid4().hex+'.json'),value)
                    return value
                self.sleep(1)
            raise RuntimeError('fresh monitor telemetry missing')
        except Exception:
            self.monitor.send(capture['guard'],signal.SIGSTOP)
            raise


class Remote:
    def __init__(self, root, rank, business_root=BUSINESS_ROOT, run=subprocess.run,
                 popen=subprocess.Popen, sleep=time.sleep, clock=time.monotonic):
        self.root,self.rank,self.br = Path(root),rank,Path(business_root)
        self.work = self.br/('gate-'+CASE); self.cap = self.root/'baseline-capture'
        self.run,self.popen,self.sleep,self.clock = run,popen,sleep,clock
    def command(self, argv, timeout=10):
        p = self.run(argv,capture_output=True,text=True,timeout=timeout)
        require(p.returncode == 0, 'remote command failed; inspect protected logs')
        return p.stdout
    def boot(self):return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    def inspect(self, cid, absent=False):
        p = self.run(['docker','inspect',cid],capture_output=True,text=True,timeout=5)
        missing_errors = ('No such object: '+cid, 'Error: No such object: '+cid,
                          'error: no such object: '+cid)
        if absent and p.returncode == 1 and p.stdout.strip() in ('','[]') and p.stderr.strip() in missing_errors:
            return None
        require(p.returncode == 0,'container inspect failed')
        return json.loads(p.stdout)[0]
    def running_ids(self):return self.command(['docker','ps','--no-trunc','-q']).split()
    def alive(self, meta):
        require(meta['boot_id'] == self.boot(),'frontend boot changed')
        try:actual = proc_identity(meta['pid'])
        except FileNotFoundError:return False
        require(same_process(actual,meta),'frontend PID/executable changed')
        return actual['state'] not in ('Z','X')
    def status(self):
        require(digest(self.br/'business-service-host.py') == HOST_SHA,'frozen host source changed')
        return json.loads(self.command(['python3',str(self.br/'business-service-host.py'),str(self.rank),'status',CASE],15))
    def snapshot(self):
        identity = read(self.work/'identity.json')
        require(identity['rank'] == self.rank and identity['case'] == CASE and identity['boot_id'] == self.boot(),'baseline identity/boot mismatch')
        info = self.inspect(identity['id'])
        require(info['Id'] == identity['id'] and info['Image'] == IMAGE and info['HostConfig']['AutoRemove'] is False and
                info['Config']['Labels'].get('mirage.qual') == 'prefill-duty-20261005','baseline native identity mismatch')
        status = self.status()
        require(status['state']['Running'] == info['State']['Running'],'native changed during sample')
        config = {k:info[k] for k in ('Id','Image','Config','HostConfig','Mounts')}
        # Docker may reorder Mounts; preserve full objects and duplicates, and
        # leave every other array (including nested mount options) order-sensitive.
        config['Mounts'] = sorted(info['Mounts'],key=lambda mount:json.dumps(mount,sort_keys=True))
        row = {'rank':self.rank,'container_id':info['Id'],'image':info['Image'],'boot_id':self.boot(),
               'identity_sha256':digest(self.work/'identity.json'),
               'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
               'running':info['State']['Running'],'sample':status['sample'],'native':None,'frontend':None,
               **{k:v for k,v in status.items() if k in ('frontend_alive','health_http','health')}}
        if row['running']:
            # The SSH user cannot read root-owned host /proc/PID/exe. PID1 in
            # this verified retained container has the same kernel startticks;
            # Docker inspect supplies its host PID. Never broaden host permissions.
            host_pid = info['State']['Pid']
            require(type(host_pid) is int and host_pid > 0 and info['State']['StartedAt'],
                    'native identity missing host PID/start')
            code = ("import hashlib,json;from pathlib import Path; p=Path('/proc/1'); "
                    "raw=(p/'stat').read_text(); fields=raw.rsplit(')',1)[1].split(); "
                    "print(json.dumps({'pid':int(raw.split(' ',1)[0]),'ticks':fields[19],"
                    "'sha256':hashlib.sha256((p/'exe').read_bytes()).hexdigest(),'state':fields[0]}))")
            try:
                native = json.loads(self.command(['docker','exec','--user','0',info['Id'],
                                                 'python3','-c',code],5))
                require(type(native['pid']) is int and native['pid'] == 1 and
                        isinstance(native['ticks'],str) and native['ticks'].isdigit() and
                        native['state'] not in ('Z','X') and isinstance(native['sha256'],str) and
                        len(native['sha256']) == 64 and all(c in '0123456789abcdef' for c in native['sha256']),
                        'native identity invalid inside container')
            except (ValueError,KeyError,TypeError) as exc:
                raise RuntimeError('native identity invalid inside container') from exc
            after = self.inspect(info['Id'])
            require(after['Id'] == info['Id'] and after['Image'] == info['Image'] and
                    after['State']['Running'] is True and after['State']['Pid'] == host_pid and
                    after['State']['StartedAt'] == info['State']['StartedAt'], 'native changed during capture')
            row['native'] = {'pid':host_pid,'ticks':native['ticks'],'sha256':native['sha256']}
        if self.rank == 0:
            meta = read(self.work/'frontend-identity.json')
            row['frontend'] = {k:meta[k] for k in ('pid','ticks','sha256','boot_id')}
            row['frontend_alive'] = self.alive(meta)
            require(meta['sha256'] == FRONTEND,'frontend SHA changed')
        return row
    def files(self):
        return {p.name:{'path':str(p),'sha256':digest(p)} for p in self.cap.iterdir() if p.is_file() and p.name != 'capture.json'}
    def load(self):
        value = read(self.cap/'capture.json')
        require(digest(self.cap/'capture.json') == (self.cap/'capture.sha256').read_text().strip(), 'remote capture hash changed')
        require(value['source_sha256'] == digest(__file__),'remote handoff source changed')
        for name,ref in value['files'].items():
            require(Path(ref['path']) == self.cap/name and digest(self.cap/name) == ref['sha256'],'private capture changed')
        require(value['row']['boot_id'] == self.boot(),'captured host boot changed')
        return value
    def check(self):
        value = self.load();row = self.snapshot();old = value['row']
        require(all(row[k] == old[k] for k in ('rank','container_id','boot_id','image','identity_sha256','config_sha256')), 'captured baseline changed')
        safe_sample(row['sample'],old['sample'])
        if self.rank == 0:
            require(digest(self.br/'service-target/release/mirage-model-server') == FRONTEND and
                    digest(self.work/'launch-observed-backend.sh') == LAUNCHER,'baseline binary/launcher changed')
        return {**row,'files':value['files'],'capture_sha256':digest(self.cap/'capture.json')}
    def capture(self):
        private_dir(self.root)
        self.cap.mkdir(mode=0o700)  # Never reuse or overwrite even a partial capture.
        row = self.snapshot();require(row['running'],'current native missing')
        safe_sample(row['sample'],row['sample'])
        require(self.running_ids() == [row['container_id']],'unknown running container')
        save(self.cap/'original-identity.json',read(self.work/'identity.json'))
        save(self.cap/'original-container.json',self.inspect(row['container_id']))
        if self.rank == 0:
            healthy(row);meta = read(self.work/'frontend-identity.json')
            save(self.cap/'old-frontend-identity.json',meta)
            proc = Path('/proc',str(meta['pid']))
            for name,source in [('frontend-environ',proc/'environ'),('frontend-cmdline',proc/'cmdline'),
                                ('frontend-launcher',self.work/'launch-observed-backend.sh')]:
                save_bytes(self.cap/name,source.read_bytes())
            save(self.cap/'frontend-cwd.json',{'cwd':str((proc/'cwd').resolve())})
            env = dict(item.split(b'=',1) for item in (self.cap/'frontend-environ').read_bytes().split(b'\0') if b'=' in item)
            require(env.get(b'MIRAGE_BACKEND') == os.fsencode(self.work/'launch-observed-backend.sh'),'unexpected current launcher')
            require(digest(self.cap/'frontend-launcher') == LAUNCHER and digest(proc/'exe') == FRONTEND,'captured binary/launcher changed')
        after = self.snapshot()
        require(all(after[k] == row[k] for k in ('container_id','native','frontend','identity_sha256','config_sha256')), 'service changed during capture')
        value = {'schema_version':1,'source_sha256':digest(__file__),'row':row,'files':self.files()}
        save(self.cap/'capture.json',value)
        save_bytes(self.cap/'capture.sha256',(digest(self.cap/'capture.json')+'\n').encode())
        return self.check()
    def tests_stopped(self, baseline_id):
        epochs = read(self.root/'gate-epochs.json')
        require(set(epochs) == set(CASES),'unexpected test case set')
        require(set(self.running_ids()) <= {baseline_id},'unknown or test container running')
        for case in CASES:
            work = self.root/('gate-'+case)
            name = 'mirage-http-'+case+'-r'+str(self.rank)
            info = self.inspect(name,absent=True)
            if not work.exists():
                require(info is None,'case container without ownership')
                continue
            record_path = work/'identity.json' if (work/'identity.json').exists() else work/'prepare-intent.json'
            if not record_path.exists():
                record_path = self.root/('prepare-intent-'+case+'-r'+str(self.rank)+'.json')
            require(record_path.exists(),'case ownership unknown')
            record = read(record_path)
            require(record['boot_id'] == self.boot() and record['rank'] == self.rank and record['case'] == case and record['image'] == IMAGE,'case ownership mismatch')
            if 'id' not in record:
                require(record['name'] == name and record['label'] == TEST_LABEL and
                        [record['deployment'],record['connection']] == [epochs[case]['deployment'],epochs[case]['connection']], 'prepare authority mismatch')
            if 'id' in record:
                require(info is not None,'retained test container missing')
            if info is not None:
                require(info['Name'] == '/'+name and info['Image'] == IMAGE and
                        info['Config']['Labels'].get('mirage.qual') == TEST_LABEL and
                        info['Config']['Cmd'][-2:] == [epochs[case]['deployment'],epochs[case]['connection']], 'case container ownership mismatch')
                if 'id' in record:require(info['Id'] == record['id'],'case container ID changed')
                require(not info['State']['Running'],'test rank still running')
            if self.rank == 0 and (work/'frontend-identity.json').exists():
                require(not self.alive(read(work/'frontend-identity.json')),'test frontend still running')
            if self.rank == 0 and (work/'frontend.log').exists() and not (work/'frontend-identity.json').exists():
                raise RuntimeError('test frontend launch outcome unknown')
    def ready(self):
        value = self.load();row = self.check()
        self.tests_stopped(value['row']['container_id'])
        return row
    def restore(self):
        value = self.load();old = value['row'];row = self.ready()
        if not row['running']:
            require(row['sample']['temperature_c'] < 70 and row['sample']['mem_available'] > 80*2**30, 'restore cooldown/memory unsafe')
        if self.rank == 1:
            if not row['running']:
                self.command(['docker','start',old['container_id']],15)
            return self.check()
        # A prior valid launch can be discovered after a lost SSH reply.
        pending = self.cap/'new-frontend-identity.json'
        if not row['frontend_alive'] and pending.exists():
            meta = read(pending)
            require(self.alive(meta),'restoration frontend exited; recovery pending')
            atomic_save(self.work/'frontend-identity.json',meta)
            row = self.check()
        if not row['frontend_alive']:
            require(not row['running'],'partial baseline stop: Head native still running')
            require(not (self.cap/'restore-intent.json').exists(),'frontend launch outcome unknown; recovery pending')
            safe_sample(row['sample'],old['sample'])
            raw = (self.cap/'frontend-environ').read_bytes()
            env = {os.fsdecode(k):os.fsdecode(v) for k,v in (item.split(b'=',1) for item in raw.split(b'\0') if b'=' in item)}
            argv = [os.fsdecode(v) for v in (self.cap/'frontend-cmdline').read_bytes().split(b'\0') if v]
            executable = self.br/'service-target/release/mirage-model-server'
            require(argv and Path(argv[0]) == executable,'captured argv executable mismatch')
            save(self.cap/'restore-intent.json',{'capture_sha256':digest(self.cap/'capture.json'),'wall':time.time()})
            fd = os.open(self.work/'frontend.log',os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)
            with os.fdopen(fd,'ab') as stream:
                process = self.popen(argv,cwd=read(self.cap/'frontend-cwd.json')['cwd'],env=env,
                                     stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
            for _ in range(100):
                require(process.poll() is None,'frontend exited before identity publication')
                actual = proc_identity(process.pid)
                if actual['sha256'] == FRONTEND:break
                self.sleep(.01)
            require(actual['sha256'] == FRONTEND,'frontend exec identity timeout')
            meta = {**read(self.cap/'old-frontend-identity.json'),**{k:actual[k] for k in ('pid','ticks','sha256')},'boot_id':self.boot()}
            require(self.alive(meta),'frontend failed identity verification')
            save(pending,meta)
            atomic_save(self.work/'frontend-identity.json',meta)
        deadline = self.clock()+330
        while self.clock() < deadline:
            row = self.check()
            require(row['frontend_alive'],'restored frontend exited')
            if row.get('health_http') == 200:
                healthy(row)
                return row
            self.sleep(1)
        raise RuntimeError('restored 1M readiness deadline')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('capture','pause','restore','resume','remote-capture','remote-check','remote-ready','remote-restore'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--rank',type=int,choices=(0,1))
    args = parser.parse_args(argv)
    require(__debug__,'runtime checks required')
    if args.action.startswith('remote-'):
        require(args.rank is not None,'remote action requires rank')
        target = Remote(args.root,args.rank);action = args.action.removeprefix('remote-')
    else:
        require(args.rank is None,'local action prohibits rank')
        target = Handoff(args.root);action = args.action
    try:
        private_dir(args.root)
        fd = os.open(args.root/'handoff.lock',os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            print(json.dumps(getattr(target,action)()))
    except Exception as exc:
        # Never echo subprocess output, argv, environment, or private capture data.
        reason = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        parser.exit(1,'handoff '+action+' failed: '+reason+'; recovery pending\n')


if __name__ == '__main__':main()
