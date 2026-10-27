#!/usr/bin/env python3
"""Copy files between ring neighbours over plain TCP, verifying every file.

  ringcopy.py serve --root DIR --bind IP:PORT [--bind ...] [--allow M.json] [--lifetime S]
  ringcopy.py fetch --manifest M.json --dest DIR --server IP:PORT [--server ...] [--streams N] [--state F]

The manifest maps relative paths to {size, oid, sha256}: sha256 for LFS files, otherwise the
git blob sha1 in oid. A received file is renamed into place only after its size and hash match,
so a serving peer can relay files as soon as they land (it answers NOTREADY before that).
Both ends drop the page cache behind them (GB10 memory is shared with the GPU).

Provenance: written for the 2026-10-21 checkpoint copy between our Sparks (443.7 GB in 106 s);
mirage_packages.py (build-packages) ships rank stages with it. Additions since: ``--allow``
(serve only the manifest's paths), ``--lifetime``, ``--state``, ``--wait`` (the verified-file ledger outside
DEST) and existing destination files: never overwritten -- a file already at its path is hashed
and accepted when it equals the manifest entry, otherwise the fetch fails.
"""
import argparse, hashlib, json, os, queue, socket, struct, sys, threading, time

CHUNK = 64 << 20


def drop(fd, off=0, length=0):
    try:
        os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def safe_path(root, rel):
    if rel.startswith('/') or '..' in rel.split('/'):
        raise ValueError(rel)
    return os.path.join(root, rel)


def handle(conn, root, allow=None):
    f = conn.makefile('rb')
    try:
        for line in f:
            cmd, _, rel = line.decode().strip().partition(' ')
            if cmd == 'BYE':
                return
            path = safe_path(root, rel)
            if cmd != 'GET' or (allow is not None and rel not in allow) or not os.path.isfile(path):
                conn.sendall(struct.pack('>q', -1))
                continue
            fd = os.open(path, os.O_RDONLY)
            try:
                size = os.fstat(fd).st_size
                conn.sendall(struct.pack('>q', size))
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                off = 0
                while off < size:
                    n = os.sendfile(conn.fileno(), fd, off, min(CHUNK, size - off))
                    if n == 0:
                        raise IOError('sendfile returned 0')
                    drop(fd, off, n)
                    off += n
            finally:
                os.close(fd)
    finally:
        conn.close()


def serve(args):
    allow = set(json.load(open(args.allow))) if args.allow else None
    if args.lifetime:
        threading.Timer(args.lifetime, lambda: os._exit(0)).start()
    socks = []
    for b in args.bind:
        host, port = b.rsplit(':', 1)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, int(port)))
        s.listen(16)
        socks.append(s)
        print(f'serving {args.root} on {b}', flush=True)

    def loop(s):
        while True:
            c, _ = s.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=handle, args=(c, args.root, allow), daemon=True).start()

    ts = [threading.Thread(target=loop, args=(s,), daemon=True) for s in socks]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise IOError('peer closed')
        got += k
    return bytes(buf)


def file_digest(path, meta):
    """The manifest digest kind of a local file (sha256, else the git blob sha1)."""
    size = os.path.getsize(path)
    h = hashlib.sha256() if meta.get('sha256') else hashlib.sha1(b'blob %d\0' % size)
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while True:
            block = os.pread(fd, CHUNK, off)
            if not block:
                break
            h.update(block)
            drop(fd, off, len(block))
            off += len(block)
    finally:
        os.close(fd)
    return h.hexdigest()


def fetch_one(sock, rel, meta, dest):
    final = safe_path(dest, rel)
    if os.path.lexists(final):  # never overwrite: accept an equal file, refuse anything else
        want = meta.get('sha256') or meta['oid']
        if os.path.islink(final) or not os.path.isfile(final) or os.path.getsize(final) != meta['size'] \
                or file_digest(final, meta) != want:
            raise IOError(f'{rel}: {final} exists and differs from the manifest; refusing to overwrite')
        return want
    sock.sendall(f'GET {rel}\n'.encode())
    size = struct.unpack('>q', recv_exact(sock, 8))[0]
    if size < 0:
        return 'notready'
    if size != meta['size']:
        raise IOError(f'{rel}: peer size {size}, manifest {meta["size"]}')
    os.makedirs(os.path.dirname(final) or '.', exist_ok=True)
    tmp = final + '.partial'
    if meta.get('sha256'):
        h, want = hashlib.sha256(), meta['sha256']
    else:
        h, want = hashlib.sha1(b'blob %d\0' % size), meta['oid']
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        left, since_sync, off = size, 0, 0
        while left:
            k = sock.recv_into(view, min(CHUNK, left))
            if k == 0:
                raise IOError('peer closed mid-file')
            h.update(view[:k])
            w = 0
            while w < k:
                w += os.write(fd, view[w:k])
            left -= k
            since_sync += k
            if since_sync >= (1 << 30):
                os.fdatasync(fd)
                drop(fd, 0, 0)
                since_sync = 0
        os.fsync(fd)
        drop(fd, 0, 0)
    finally:
        os.close(fd)
    got = h.hexdigest()
    if got != want:
        os.unlink(tmp)
        raise IOError(f'{rel}: hash {got}, manifest {want}')
    os.rename(tmp, final)
    return got


def fetch(args):
    man = json.load(open(args.manifest))
    os.makedirs(args.dest, exist_ok=True)
    state_path = args.state or os.path.join(args.dest, '.ringcopy-verified.json')
    os.makedirs(os.path.dirname(state_path) or '.', exist_ok=True)
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    todo = [r for r in man if not (r in state and os.path.isfile(safe_path(args.dest, r))
                                   and os.path.getsize(safe_path(args.dest, r)) == man[r]['size'])]
    todo.sort(key=lambda r: -man[r]['size'])
    q = queue.Queue()
    for r in todo:
        q.put(r)
    lock = threading.Lock()
    waiting = {}
    errors = []
    done_bytes = [0]
    t0 = time.time()

    def worker(i):
        host, port = args.server[i % len(args.server)].rsplit(':', 1)
        sock = socket.create_connection((host, int(port)), timeout=600)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 << 20)
        try:
            while True:
                try:
                    rel = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    res = fetch_one(sock, rel, man[rel], args.dest)
                except Exception as e:  # noqa: BLE001
                    with lock:
                        errors.append(f'{rel}: {e}')
                    print(f'ERROR {rel}: {e}', flush=True)
                    return
                if res == 'notready':
                    with lock:
                        first = waiting.setdefault(rel, time.time())
                    if time.time() - first > args.wait:
                        with lock:
                            errors.append(f'{rel}: the server has not offered it for {args.wait} s')
                        print(f'ERROR {rel}: not offered by the server (missing, or outside its --allow)', flush=True)
                        return
                    q.put(rel)
                    time.sleep(min(5, args.wait))
                    continue
                with lock:
                    state[rel] = res
                    done_bytes[0] += man[rel]['size']
                    json.dump(state, open(state_path + '.tmp', 'w'), indent=1, sort_keys=True)
                    os.replace(state_path + '.tmp', state_path)
                    el = time.time() - t0
                    print(f'ok {rel} {man[rel]["size"]} total={done_bytes[0]/1e9:.1f}GB '
                          f'{done_bytes[0]/1e9/max(el,1e-9):.2f}GB/s files={len(state)}/{len(man)}', flush=True)
        finally:
            try:
                sock.sendall(b'BYE\n')
            except OSError:
                pass
            sock.close()

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(args.streams)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    complete = all(r in state for r in man)
    print(f'DONE complete={complete} verified={len(state)}/{len(man)} errors={len(errors)} '
          f'elapsed={time.time()-t0:.0f}s', flush=True)
    sys.exit(0 if complete and not errors else 1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('serve')
    s.add_argument('--root', required=True)
    s.add_argument('--bind', action='append', required=True)
    s.add_argument('--allow', help='manifest JSON: serve only its paths')
    s.add_argument('--lifetime', type=int, default=0, help='exit after this many seconds (0: never)')
    f = sub.add_parser('fetch')
    f.add_argument('--manifest', required=True)
    f.add_argument('--dest', required=True)
    f.add_argument('--server', action='append', required=True)
    f.add_argument('--streams', type=int, default=4)
    f.add_argument('--state', help='verified-file ledger (default DEST/.ringcopy-verified.json)')
    f.add_argument('--wait', type=int, default=900,
                   help='give up on a file the server has not offered for this long (a relay still receiving)')
    a = p.parse_args()
    serve(a) if a.cmd == 'serve' else fetch(a)


if __name__ == '__main__':
    main()
