"""The chip, in a process of its own.

RELION's ranks run on the system Open MPI, and ttnn ships a second Open MPI that tt-metal always
initialises. Both in one address space abort the rank ("MPI_Init invoked more than once"). So each rank's
bridge starts one of these servers with mpirun's variables removed; it owns the rank's chip (the inherited
TT_VISIBLE_DEVICES) and does the matmuls.

Protocol, one JSON line per request on stdin, one line back:
    {"shm": <name>, "shape": [nc, m, kc, n], "client": {...}, "lhs_key": <str, optional>}  ->  "ok"
"lhs_key" keeps lhs on the chip: a request with the key of the lhs already held skips its upload (the
bridge does not even write it into the segment), a new key replaces it. The coarse pass keys its
reference projections by iteration, so a batch ships only its particles.
"sum0": true adds the nc partial products on the chip (fp32) and returns only out[0] = their sum.
"client" carries the bridge's cumulative counters (round trips, copies, bytes); the server only echoes the
last one in its exit line, so the WALLMAP gets the client side without RELION having to flush anything.
The shared-memory segment holds lhs [nc, m, kc], rhs [nc, kc, n] and out [nc, m, n], float32, back to back.

A request with "op": "d2" is the resident diff2 (tt_relion/resident.py): the chip projects the reference and
returns d2 [R, O] for R (particle, translation) rows of N particles, "dims" = [N, R, O, P]. Its segment holds,
float32 and back to back: the model [nvox, 2] (only when "model_sent"), eul [O, 9], x [P], y [P], xr [N, P],
xi [N, P], w [N, P], tx [R], ty [R], the particle of each row [R], then out.
"model" = [key, X, Y, Z, initY, initZ, maxR2, pf, nvox]; "ref_key" marks an orientation set to keep on the chip.

"op": "splat" and "splat_read" are the back-projection on the chip (tt_relion/splat.py serve): batches of weighted
images go into a volume resident in the chip's DRAM, and one read an iteration returns it as float64.
EOF on stdin closes the device and exits.

TT_RELION_GUEST=1: the chip also serves the other ranks of the job while its own rank leaves it idle (between two
of RELION's jobs, and after its last one, when the ranks still working have batches queued). They connect to a
socket and speak the same protocol, "d2" only and never with a model: a guest whose model is not the one held
gets "no". The owner's requests always go first. guest_paths() names the socket and the state file guests read.
"""
import json
import os
import selectors
import socket
import sys
import time

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
_SRV_THREADS = os.environ.get("TT_RELION_SERVER_THREADS", "1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = _SRV_THREADS


def guest_paths(chip):
    """The socket guests connect to and the state file they read (and flock while they use the chip): float64
    time the owner's last request ended (inf while any request runs), then the held model's key, 64 bytes."""
    stem = "tt_relion_%d_chip%s" % (os.getuid(), chip)
    return "/tmp/%s.sock" % stem, "/dev/shm/%s.state" % stem


class _Stdin:
    """stdin by lines, with a look at the next line when it has already arrived (peek, never waits)."""

    def __init__(self, fd=0):
        self.fd, self.buf = fd, b""

    def _fill(self, wait):
        import select
        if not wait and not select.select([self.fd], [], [], 0)[0]:
            return False
        got = os.read(self.fd, 1 << 16)
        self.buf += got
        return bool(got)

    def peek(self):
        while b"\n" not in self.buf and self._fill(False):
            pass
        return self.buf.partition(b"\n")[0].decode() if b"\n" in self.buf else None

    def __iter__(self):
        while True:
            while b"\n" not in self.buf:
                if not self._fill(True):
                    return
            line, _, self.buf = self.buf.partition(b"\n")
            yield line.decode()


STDIN = _Stdin()


class _ListenServer:
    """Serve multiple local clients (e.g. MPI worker ranks sharing one chip) over an AF_UNIX socket,
    with non-blocking peek() so TT_RELION_OVERLAP can prefetch the next request while the chip runs."""

    def __init__(self, sock_path, idle_exit=0.0):
        self.sock_path = sock_path
        self.idle_exit = idle_exit
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        self.ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.ls.bind(sock_path)
        self.ls.listen(64)
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.ls, selectors.EVENT_READ)
        self.buf, self.segs, self.conns = {}, {}, {}
        self.seen_any = False
        self.empty_since = None
        self.rr = []

    def _poll(self, timeout):
        events = self.sel.select(timeout=timeout)
        for key, _ in events:
            if key.fileobj is self.ls:
                c = self.ls.accept()[0]
                fd = c.fileno()
                self.sel.register(c, selectors.EVENT_READ)
                self.buf[fd], self.segs[fd], self.conns[fd] = b"", {}, c
                self.rr.append(fd)
                self.seen_any = True
                self.empty_since = None
                continue
            fd = key.fd
            try:
                got = os.read(fd, 1 << 16)
            except OSError:
                got = b""
            if got:
                self.buf[fd] += got
            else:
                self.sel.unregister(key.fileobj)
                key.fileobj.close()
                for s_ in self.segs.pop(fd, {}).values():
                    s_.close()
                self.buf.pop(fd, None)
                self.conns.pop(fd, None)
                if fd in self.rr:
                    self.rr.remove(fd)
                if not self.conns and self.seen_any:
                    self.empty_since = time.time()
        return bool(events)

    def peek(self):
        src = next((fd for fd in self.rr if fd in self.buf and b"\n" in self.buf[fd]), None)
        if src is None:
            self._poll(0)
            src = next((fd for fd in self.rr if fd in self.buf and b"\n" in self.buf[fd]), None)
        if src is None:
            return None, None
        return self.buf[src].partition(b"\n")[0].decode(), self.segs[src]

    def __iter__(self):
        try:
            while True:
                src = next((fd for fd in self.rr if fd in self.buf and b"\n" in self.buf[fd]), None)
                if src is None:
                    timeout = None
                    if self.idle_exit > 0.0 and self.seen_any and not self.conns:
                        if self.empty_since is None:
                            self.empty_since = time.time()
                        rem = self.idle_exit - (time.time() - self.empty_since)
                        if rem <= 0.0:
                            return
                        timeout = rem
                    if not self._poll(timeout):
                        if (self.idle_exit > 0.0 and self.seen_any and not self.conns
                                and self.empty_since is not None
                                and (time.time() - self.empty_since) >= self.idle_exit):
                            return
                    continue
                # Rotate round-robin so two MPI ranks share the chip fairly
                self.rr.remove(src)
                self.rr.append(src)
                line, _, self.buf[src] = self.buf[src].partition(b"\n")
                c = self.conns[src]
                def _say(a, sock=c):
                    try:
                        sock.sendall(a.encode())
                    except OSError:
                        pass
                yield line.decode(), _say, self.segs[src], False
        finally:
            for c in list(self.conns.values()):
                try:
                    c.close()
                except OSError:
                    pass
            for d_ in self.segs.values():
                for s_ in d_.values():
                    try:
                        s_.close()
                    except Exception:
                        pass
            try:
                self.ls.close()
            except OSError:
                pass
            if os.path.exists(self.sock_path):
                try:
                    os.unlink(self.sock_path)
                except OSError:
                    pass


def _listen_requests(sock_path, idle_exit=0.0):
    return iter(_ListenServer(sock_path, idle_exit=idle_exit))


def _requests(reply, chip, held):
    """The requests in the order they are served, as (line, say, segs, guest): say writes the reply, segs is that
    client's shared segments by name. Without TT_RELION_GUEST that is stdin, line by line."""
    if os.environ.get("TT_RELION_GUEST", "0") in ("", "0"):
        segs = {}
        for line in STDIN:
            yield line, reply.write, segs, False
        return
    import mmap
    import selectors
    import socket
    import struct
    sock, state = guest_paths(chip)
    for f in (sock, state):
        if os.path.exists(f):
            os.unlink(f)
    with open(state, "wb+") as f:
        f.write(struct.pack("d", float("inf")) + b" " * 64)
        f.flush()
        st = mmap.mmap(f.fileno(), 72)
    ls = socket.socket(socket.AF_UNIX)
    ls.bind(sock)
    ls.listen(64)
    sel = selectors.DefaultSelector()
    sel.register(0, selectors.EVENT_READ)
    sel.register(ls, selectors.EVENT_READ)
    buf, segs, t_own = {0: b""}, {0: {}}, time.time()     # by file descriptor; 0 is the owner
    try:
        while True:
            st[:] = struct.pack("d", t_own) + held().ljust(64).encode()
            src = next((k for k in [0] + [k for k in buf if k] if b"\n" in buf[k]), None)
            if src is None:
                for key, _ in sel.select():
                    if key.fileobj is ls:
                        c = ls.accept()[0]
                        sel.register(c, selectors.EVENT_READ)
                        buf[c.fileno()], segs[c.fileno()] = b"", {}
                        continue
                    k = key.fd
                    got = os.read(k, 1 << 16)
                    if got:
                        buf[k] += got
                    elif k == 0:
                        return
                    else:
                        sel.unregister(key.fileobj)
                        key.fileobj.close()
                        for s_ in segs.pop(k).values():
                            s_.close()
                        del buf[k]
                continue
            st[:8] = struct.pack("d", float("inf"))
            line, _, buf[src] = buf[src].partition(b"\n")
            yield line.decode(), (reply.write if src == 0 else (lambda a, k=src: os.write(k, a.encode()))), segs[src], src != 0
            if src == 0:
                t_own = time.time()
    finally:
        os.unlink(sock)
        os.unlink(state)


def _d2_views(req, shm, np):
    """A d2 request's segment, its part sizes, and its parts: model, eul, x, y, xr, xi, w, tx, ty, pn, [prior/shells], out."""
    N, R, O, P = req["dims"]
    nvox = req["model"][8]
    # "prior": [window, cap]: the candidate form. The segment then carries -log of the orientation prior [O]
    # and of the offset prior [R] after pn, and room for cap candidates (row int32, orientation int32, delta
    # float32) and the particles' best values [N] float64; the reply is "ok <n>", n = -1 when cap is too small.
    pr = req.get("prior")
    sizes = [2 * nvox if req.get("model_sent") else 0, 9 * O, P, P, N * P, N * P, N * P, R, R, R]
    # "own": [on_1 .. on_N]: every particle against its own orientations (Resident.d2_own). eul then holds the
    # sets one after the other, O their sum, and the reply the particles' [T_i, on_i] blocks one after the other;
    # "own_out" is the length of that.
    # "shells": S with "own": each pixel's shell [P] follows pn, and after the blocks, on an even word, come
    # the sums by shell as float64, "rows_out" of them ([on_i, T_i + 1, S] per particle).
    own, nsh, nrow = req.get("own"), int(req.get("shells", 0)), int(req.get("rows_out", 0))
    rows_f32 = bool(req.get("rows_f32"))
    sizes += [P] if nsh else []
    row_words = nrow if rows_f32 else (1 + 2 * nrow)
    sizes += [O, R, 3 * int(pr[1]) + 2 * N] if pr else [(int(req["own_out"]) if own else R * O) + (row_words if nsh else 0)]
    buf = np.ndarray((sum(sizes),), np.float32, shm.buf)
    parts = []
    pos = 0
    for sz in sizes:
        parts.append(buf[pos:pos + sz])
        pos += sz
    return buf, sizes, parts


def _d2_multi2d_views(req, shm, np):
    """A d2_multi2d request's segment: mdls [K*nvox*2 or 0], eul, x, y, xr, xi, w, tx, ty, pn, out [R*O]."""
    N, R, O, P, K = req["dims"]
    nvox = req["geom"][5]
    sizes = [2 * K * nvox if req.get("models_sent") else 0, 9 * O, P, P, N * P, N * P, N * P, R, R, R, R * O]
    buf = np.ndarray((sum(sizes),), np.float32, shm.buf)
    parts = []
    pos = 0
    for sz in sizes:
        parts.append(buf[pos:pos + sz])
        pos += sz
    return buf, sizes, parts


def _pix_key(P, x, y, cache, np):
    hit = cache.get(P)
    if hit is not None and np.array_equal(x, hit[1]) and np.array_equal(y, hit[2]):
        return hit[0]
    key = (P, x.tobytes(), y.tobytes())
    if len(cache) >= 8:
        cache.clear()
    cache[P] = (key, x.copy(), y.copy())
    return key


def _ires_i64(P, ires, cache, np):
    """Cache float32 -> int64 shell-index conversion across batches with identical pixel layout."""
    hit = cache.get(P)
    if hit is not None and np.array_equal(ires, hit[0]):
        return hit[1]
    i64 = ires.astype(np.int64)
    if len(cache) >= 8:
        cache.clear()
    cache[P] = (ires.copy(), i64)
    return i64


def _ahead(res, ahead, segs, np, pix_cache, ires_cache=None, peek_fn=None):
    """Resident.hook (TT_RELION_OVERLAP), while the chip runs a phase of this request: when the next request has
    arrived and is a d2 of the own form on the held model, make its host operands now (ahead)."""
    if peek_fn is not None:
        line, segs = peek_fn()
    else:
        line = STDIN.peek()
    if line is None or segs is None or line == ahead[0]:
        return
    ahead[:] = line, None, None
    try:
        r = json.loads(line)
    except ValueError:
        return
    ahead[2] = r
    if (r.get("op") != "d2" or not (r.get("own") or r.get("prior")) or r.get("model_sent") or not r.get("staged")
            or r["model"][0] != res.model_key):
        return
    name = r["shm"].lstrip("/")
    if name not in segs:                # attached as the loop would (a staged client: nothing is closed)
        from multiprocessing import shared_memory
        segs[name] = shared_memory.SharedMemory(name=r["shm"])
        segs[name].unlink()
    N, R, O, P = r["dims"]
    _, _, (mdl, eul, x, y, xr, xi, w, tx, ty, pn, *_rest) = _d2_views(r, segs[name], np)
    args = _pix_key(P, x, y, pix_cache, np), xr.reshape(N, P), xi.reshape(N, P), w.reshape(N, P)
    nsh = int(r.get("shells", 0))
    ir = _ires_i64(P, _rest[0], ires_cache, np) if (r.get("own") and nsh and ires_cache is not None) else (_rest[0].astype(np.int64) if (r.get("own") and nsh) else None)
    ahead[1] = (res.prep_own_shells(*args, x, y, ir, nsh) if (r.get("own") and nsh) else
                res.prep_own(*args, x, y) if r.get("own") else
                res.prep_d2(*args, tx, ty, pn.astype(np.int64), x, y, ref_key=r.get("ref_key"),
                            has_prior=bool(r.get("prior"))))


def _tune_glibc_malloc():
    """Keep large host staging / D2H / numpy buffers on the heap instead of mmap/munmap per call."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        libc.mallopt(-3, 1024 * 1024 * 1024) # M_MMAP_THRESHOLD = 1 GB (keeps 752MB splat read_cubes_f32 on heap)
        libc.mallopt(-1, -1)                 # M_TRIM_THRESHOLD = disabled
    except Exception:
        pass


def main():
    _tune_glibc_malloc()
    import signal
    listen_sock = None
    idle_exit = 0.0
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--listen" and i + 1 < len(args):
            listen_sock = args[i + 1]
            i += 2
        elif args[i] == "--idle-exit" and i + 1 < len(args):
            idle_exit = float(args[i + 1])
            i += 2
        else:
            i += 1
    if not listen_sock:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # a stopped run closes stdin: the loop ends and the totals print
    reply = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                       # library chatter goes to stderr, never into the protocol
    from multiprocessing import shared_memory

    import numpy as np
    import torch
    try:
        torch.set_num_threads(max(1, int(_SRV_THREADS)))
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    slots = int(os.environ.get("TT_RELION_OPEN_SLOTS", "4"))
    cid = os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]
    if cid.isdigit():
        from tt_cryo.primitives.device import pin
        pin(int(cid))
    import ttnn
    from tt_cryo.refine.resident import open_device_2cq
    if slots > 0:
        import fcntl
        slot = (int(cid) if cid.isdigit() else os.getpid()) % slots
        with open("/tmp/tt_relion_open_%d_%d.lock" % (os.getuid(), slot), "a+") as lfd:
            fcntl.flock(lfd, fcntl.LOCK_EX)
            try:
                dev = open_device_2cq(device_id=0)
            finally:
                fcntl.flock(lfd, fcntl.LOCK_UN)
    else:
        dev = open_device_2cq(device_id=0)
    guest_mode = os.environ.get("TT_RELION_GUEST", "0") not in ("", "0")
    ahead = [None, None, None]          # TT_RELION_OVERLAP: [line, pre, parsed_req] for the next request
    pix_cache = {}                      # P -> (pkey, x_copy, y_copy) to avoid per-batch tobytes() copies
    ires_cache = {}                     # P -> (ires_f32_copy, ires_i64) to avoid per-batch int64 conversions
    res = None                          # the resident diff2 state of this chip
    if os.environ.get("TT_RELION_RESIDENT", "") not in ("", "0"):
        from tt_cryo.refine.resident import Resident
        n = int(os.environ.get("TT_RELION_DIGITS", "13"))
        n2 = max(n, int(os.environ.get("TT_RELION_NORM_DIGITS", "0")))
        nc = int(os.environ.get("TT_RELION_COARSE_DIGITS", "0")) or None
        nc2 = int(os.environ.get("TT_RELION_COARSE_NORM_DIGITS", "0")) or None
        res = Resident(dev, n, n2, nc, nc2)
        res.free = res._dram_free()
    if not listen_sock:
        reply.write("ready\n")
        reply.flush()
    cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, sys.argv[1]),
                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                          packer_l1_acc=True)
    shm = None
    held_key, held = None, None
    spl, spl_n, spl_s = None, 0, 0.0    # the resident back-projection volume, its requests and the seconds in them
    batchlog = os.environ.get("TT_RELION_BATCHLOG", "") not in ("", "0")
    seen = {}                           # the op's phase seconds at the last batch line
    t_open, calls, client = time.time(), 0, {}
    wavg_n, wavg_s = 0, 0.0             # wavg requests and the seconds in them
    up = mm = down = 0.0
    cpu0 = None
    listen_srv = _ListenServer(listen_sock, idle_exit=idle_exit) if listen_sock else None
    listen_peek = listen_srv.peek if listen_srv is not None else None
    req_iter = (iter(listen_srv) if listen_srv is not None
                else _requests(reply, cid, lambda: (res.model_key if res is not None else None) or ""))
    for line, say, segs, guest in req_iter:
        if res is not None and res.hook is None and not guest_mode:
            from tt_cryo.refine import resident
            if resident.OVERLAP:
                res.hook = lambda: _ahead(res, ahead, segs, np, pix_cache, ires_cache, peek_fn=listen_peek)
        req = ahead[2] if (ahead[0] == line and ahead[2] is not None) else json.loads(line)
        t0 = time.time()
        if cpu0 is None:
            cpu0 = time.process_time()
        name = req["shm"].lstrip("/")
        if res is not None and getattr(res, "_pending_rpc", None) is not None:
            is_pipe_d2_own = (
                req.get("op") == "d2" and bool(req.get("own")) and not req.get("prior")
                and not req.get("model_sent") and not guest and bool(req.get("staged"))
                and req["model"][0] == res.model_key and not req.get("drop")
            )
            if not is_pipe_d2_own:
                res.flush_pending()
        if name not in segs:
            if not req.get("staged"):   # a client with one segment at a time: it is done with the one before
                for s_ in segs.values():
                    s_.close()
                segs.clear()
            segs[name] = shared_memory.SharedMemory(name=req["shm"])
            segs[name].unlink() # both sides have it mapped: the memory now goes with the two processes, however they end
        for d in req.get("drop", ()):   # a staged client alternates two segments and names the ones it replaced
            s_ = segs.pop(d.lstrip("/"), None)
            if s_ is not None:
                s_.close()
        shm = segs[name]
        if req.get("op") in ("splat", "splat_read"):
            from tt_cryo.refine import splat
            prev_spl = spl
            def _carry(old, new):
                if old is not None and new is not None and old is not new and hasattr(new, "slept_s"):
                    for _a in ("slept_s", "sync_spin_s", "prep_s", "put_s", "enq_s", "read_s", "init_s"):
                        setattr(new, _a, getattr(new, _a, 0.0) + getattr(old, _a, 0.0))
                return new
            try:
                spl = _carry(prev_spl, splat.serve(spl, req, shm.buf, lambda r, pf, cap, icap: splat.Chip(dev, r, pf, planes=cap, images=icap)))
            except RuntimeError as e:
                if "Out of Memory" not in str(e):
                    raise
                if spl is not None and hasattr(spl, "close"):
                    spl.close()
                    spl = None
                if res is not None and hasattr(res, "evict_all"):
                    res.evict_all(keep_active=True)
                try:
                    spl = _carry(prev_spl, splat.serve(spl, req, shm.buf, lambda r, pf, cap, icap: splat.Chip(dev, r, pf, planes=cap, images=icap)))
                except RuntimeError as e2:
                    if "Out of Memory" not in str(e2):
                        raise
                    if spl is not None and hasattr(spl, "close"):
                        spl.close()
                        spl = None
                    if res is not None and hasattr(res, "evict_all"):
                        res.evict_all(keep_active=False)
                    try:
                        spl = _carry(prev_spl, splat.serve(spl, req, shm.buf, lambda r, pf, cap, icap: splat.Chip(dev, r, pf, planes=cap, images=icap)))
                    except RuntimeError as e3:
                        if "Out of Memory" not in str(e3):
                            raise
                        if spl is not None and hasattr(spl, "close"):
                            spl.close()
                            spl = None
                        say("no\n")
                        continue
            spl_n, spl_s = spl_n + 1, spl_s + time.time() - t0
            mm += time.time() - t0        # the chip is busy with it: counted in busy_s
            if batchlog:
                split = " up %.4f run %.4f" % spl.t if req["op"] == "splat" else ""       # the batch's upload and kernel seconds
                print("TTSPLAT %.4f %.4f %s %s%s" % (t0, time.time() - t0, req["op"], " ".join(str(d) for d in req["dims"]), split),
                      file=sys.stderr, flush=True)
            say("ok\n")
            continue
        if req.get("op") == "wavg":
            # RELION's wavg sums of N particles as shell sums (Resident.wavg_shells). The segment (wavg_wire): float64 w [O, T]
            # (normalised, 0 where not significant) and out [3, shells] (parts, XA, AA), then float32 eul [O, 9],
            # x, y, shell of each pixel, image re, im, g (what multiplies the projection) [P] each, tx, ty [T].
            # "no" when this chip does not hold the model: the caller runs RELION's kernel.
            from tt_cryo.refine import wavg_wire
            P, shells = req["dims"]
            on, nt = req["on"], req["nt"]
            if res is None or req["model_key"] not in res.models:
                say("no\n")
                continue
            res.activate_model(req["model_key"])
            buf = np.ndarray((wavg_wire.words(P, shells, on, nt)[2],), np.float32, shm.buf)
            x, y, ires, eul, w, xr, xi, g, tx, ty, d = wavg_wire.unpack(buf, P, shells, on, nt)
            res.set_radius(req["maxR2"])
            import zlib
            ir = _ires_i64(P, ires, ires_cache, np)
            key = (P, shells, zlib.crc32(ires.tobytes()), zlib.crc32(x.tobytes() + y.tobytes()))
            t1, c1 = time.time(), time.process_time()
            got = res.wavg_shells(key, x, y, ir, shells, eul, np.array(on), w, xr, xi, g, tx, ty)
            d[:] = np.concatenate([np.concatenate(v) for v in got])
            O, T = sum(on), len(on)       # logged below: orientations and particles of the request
            del d, eul, x, y, ires, xr, xi, g, tx, ty, buf
            wavg_n, wavg_s = wavg_n + 1, wavg_s + time.time() - t1
            mm += time.time() - t1        # the chip is busy with it: counted in busy_s
            if batchlog:
                # then the call's process cpu-s and its seconds in image build, upload, kernel + read, fold
                print("TTW %.4f %.4f %d %d %d %.4f %s" % (t0, time.time() - t0, O, T, P, time.process_time() - c1,
                                                          " ".join("%.4f" % v for v in res.wavg_phase)), file=sys.stderr, flush=True)
            say("ok\n")
            continue
        if req.get("op") == "d2_multi2d":
            if guest:
                say("no\n")
                continue
            if res is None:
                from tt_cryo.refine.resident import Resident
                n = int(os.environ.get("TT_RELION_DIGITS", "13"))
                n2 = max(n, int(os.environ.get("TT_RELION_NORM_DIGITS", "0")))
                nc = int(os.environ.get("TT_RELION_COARSE_DIGITS", "0")) or None
                nc2 = int(os.environ.get("TT_RELION_COARSE_NORM_DIGITS", "0")) or None
                res = Resident(dev, n, n2, nc, nc2)
                from tt_cryo.refine import resident
                if resident.OVERLAP and not guest_mode:
                    res.hook = lambda: _ahead(res, ahead, segs, np, pix_cache, ires_cache, peek_fn=listen_peek)
            ref_key = req.get("ref_key")
            if not req.get("models_sent") and not res.has_multi2d(ref_key):
                say("miss\n")
                continue
            N, R, O, P, K = req["dims"]
            X, Y, initY, maxR2, pf, nvox = req["geom"]
            buf, sizes, (mdls, eul, x, y, xr, xi, w, tx, ty, pn, out) = _d2_multi2d_views(req, shm, np)
            res.set_pixels(_pix_key(P, x, y, pix_cache, np), x, y)
            t1 = time.time()
            res.d2_multi2d(
                ref_key,
                mdls.reshape(K, nvox, 2) if req.get("models_sent") else None,
                eul.reshape(O, 9),
                req["cls_counts"],
                X, Y, initY, maxR2, pf,
                xr.reshape(N, P), xi.reshape(N, P), w.reshape(N, P),
                tx, ty, pn.astype(np.int64), x, y,
                out.reshape(R, O),
            )
            del mdls, eul, x, y, xr, xi, w, tx, ty, pn, out, buf
            up, mm = up + t1 - t0, mm + time.time() - t1
            if batchlog:
                res.c["cpu_s"] = time.process_time() - cpu0
                print("TTB %.4f %.4f %.4f %.4f %d %d %d %d" % (t0, time.time() - t0, res.c["host_s"], res.c["dev_s"],
                                                             N, R, O, P), file=sys.stderr, flush=True)
                ph = {k: v for k, v in res.c.items() if k.endswith("_s") or k == "cand_dense"}
                print("TTP %d %d read_req=%.4f " % (N, P, t1 - t0) + " ".join(
                    "%s=%.4f" % (k[:-2] if k.endswith("_s") else k, v - seen.get(k, 0.0))
                    for k, v in ph.items() if v > seen.get(k, 0.0)), file=sys.stderr, flush=True)
                seen = ph
                print("TTC %s %.4f %.4f %d" % (cid, t0, time.time() - t0, N), file=sys.stderr, flush=True)
            client = req.get("client", client)
            calls += 1
            say("ok\n")
            continue
        if req.get("op") == "d2":
            if guest and (res is None or req.get("model_sent") or req["model"][0] not in res.models):
                say("no\n")
                continue
            if res is None:
                from tt_cryo.refine.resident import Resident
                # base-4 digits; 13 is at the float32 floor of the operands. TT_RELION_NORM_DIGITS gives the norm
                # product sum w |P|^2 its own count (0 = the same): both its factors are positive, so what a short
                # product drops does not cancel as in the cross term.
                n = int(os.environ.get("TT_RELION_DIGITS", "13"))
                n2 = max(n, int(os.environ.get("TT_RELION_NORM_DIGITS", "0")))
                nc = int(os.environ.get("TT_RELION_COARSE_DIGITS", "0")) or None
                nc2 = int(os.environ.get("TT_RELION_COARSE_NORM_DIGITS", "0")) or None
                res = Resident(dev, n, n2, nc, nc2)
                from tt_cryo.refine import resident
                if resident.OVERLAP and not guest_mode:
                    res.hook = lambda: _ahead(res, ahead, segs, np, pix_cache, ires_cache, peek_fn=listen_peek)
            N, R, O, P = req["dims"]
            key, X, Y, Z, initY, initZ, maxR2, pf, nvox = req["model"]
            pr, own, nsh, nrow = req.get("prior"), req.get("own"), int(req.get("shells", 0)), int(req.get("rows_out", 0))
            buf, sizes, (mdl, eul, x, y, xr, xi, w, tx, ty, pn, *pri, out) = _d2_views(req, shm, np)
            if req.get("model_sent"):
                if spl is not None and hasattr(spl, "flush"):
                    spl.flush()
                if spl is not None and nvox * 64 > 6 * (1 << 30):
                    if hasattr(spl, "close"):
                        spl.close()
                    spl = None
                    if hasattr(res, "evict_all"):
                        res.evict_all()
                    ttnn.synchronize_device(dev)
                try:
                    res.set_model(key, mdl.reshape(nvox, 2), X, Y, Z, initY, initZ, maxR2, pf)
                except RuntimeError as exc:
                    if "Out of Memory" not in str(exc) or spl is None:
                        raise
                    if hasattr(spl, "close"):
                        spl.close()
                    spl = None
                    if hasattr(res, "evict_all"):
                        res.evict_all()
                    ttnn.synchronize_device(dev)
                    res.set_model(key, mdl.reshape(nvox, 2), X, Y, Z, initY, initZ, maxR2, pf)
            elif key not in res.models:
                del mdl, eul, x, y, xr, xi, w, tx, ty, pn, pri, out, buf
                say("miss\n")
                continue
            else:
                res.activate_model(key, maxR2)
            res.set_radius(maxR2)       # the pass's, not the model's: coarse and fine cut one model at two radii
            res.set_pixels(_pix_key(P, x, y, pix_cache, np), x, y)
            t1 = time.time()
            ncand, ovf_name = None, None
            pre = ahead[1] if ahead[0] == line else None
            ahead[:] = None, None, None
            if pr:
                cap = int(pr[1])
                if own:
                    rr, oo, dl, best = res.d2_own(eul.reshape(O, 9), own, xr.reshape(N, P), xi.reshape(N, P), w.reshape(N, P),
                                                  tx, ty, pn.astype(np.int64), x, y, pre=pre,
                                                  prior=(pri[0].astype(np.float64), pri[1].astype(np.float64), float(pr[0])))
                else:
                    rr, oo, dl, best = res.d2(eul.reshape(O, 9), xr.reshape(N, P), xi.reshape(N, P), w.reshape(N, P), tx, ty,
                                              pn.astype(np.int64), x, y, req.get("ref_key"),
                                              prior=(pri[0].astype(np.float64), pri[1].astype(np.float64), float(pr[0])), pre=pre)
                ncand = len(rr)
                if ncand <= cap:
                    out[:ncand].view(np.int32)[:] = rr
                    out[cap:cap + ncand].view(np.int32)[:] = oo
                    out[2 * cap:2 * cap + ncand] = dl
                    out[3 * cap:].view(np.float64)[:] = best
                else:
                    # Overflow: return candidates in a one-shot shared segment instead of re-running d2 on chip.
                    from multiprocessing import resource_tracker
                    best_off = (3 * ncand + 1) & ~1
                    ovf = shared_memory.SharedMemory(create=True, size=4 * (best_off + 2 * N))
                    resource_tracker.unregister(ovf._name, "shared_memory")
                    obuf = np.ndarray((best_off + 2 * N,), np.float32, ovf.buf)
                    obuf[:ncand].view(np.int32)[:] = rr
                    obuf[ncand:2 * ncand].view(np.int32)[:] = oo
                    obuf[2 * ncand:3 * ncand] = dl
                    obuf[best_off:].view(np.float64)[:] = best
                    del obuf
                    ovf_name = ovf.name
                    ovf.close()
            elif own:
                from tt_cryo.refine.resident import DEFERRED_RPC
                own_out = int(req["own_out"])
                rows_f32 = bool(req.get("rows_f32"))
                if nsh:
                    if rows_f32:
                        at = sum(sizes[:-1]) + own_out
                        out_rows = buf[at:at + nrow]
                    else:
                        at = (sum(sizes[:-1]) + own_out + 1) & ~1
                        out_rows = buf[at:at + 2 * nrow].view(np.float64)
                else:
                    out_rows = None
                out_d2 = out[:own_out]
                defer_rpc = None
                if (not guest_mode and not guest and req.get("staged") and not batchlog
                        and res.multi_cq and not (nsh and rows_f32 and out_rows is None)):
                    def _can_defer(_peek=listen_peek):
                        if _peek is not None:
                            return _peek()[0] is not None
                        return STDIN.peek() is not None
                    _req_client = req.get("client", client)
                    _keep_views = (buf, out_d2, out_rows)
                    def _on_done(_say=say, _t0=t0, _t1=t1, _rc=_req_client, _kv=_keep_views):
                        nonlocal up, mm, calls, client
                        up += _t1 - _t0
                        mm += time.time() - _t1
                        client = _rc
                        calls += 1
                        _say("ok\n")
                    defer_rpc = (_can_defer, _on_done)
                got = res.d2_own(eul.reshape(O, 9), own, xr.reshape(N, P), xi.reshape(N, P), w.reshape(N, P), tx, ty,
                                 pn.astype(np.int64), x, y,
                                 **(dict(ires=_ires_i64(P, pri[0], ires_cache, np), shells=nsh, pre=pre, out_rows=out_rows, out_d2=out_d2, defer_rpc=defer_rpc)
                                    if nsh else dict(pre=pre, out_d2=out_d2, defer_rpc=defer_rpc)))
                if got is DEFERRED_RPC:
                    del mdl, eul, x, y, xr, xi, w, tx, ty, pn, pri, out, buf, out_rows, out_d2
                    continue
                if nsh:
                    got, rows = got
                    if rows is not None:
                        flat_r = np.concatenate([r.ravel() for r in rows])
                        out_rows[:] = flat_r.astype(np.float32, copy=False) if rows_f32 else flat_r
                del out_rows
                if got is not None:
                    out_d2[:] = np.concatenate([b.ravel() for b in got])
                del out_d2
            else:
                res.d2(eul.reshape(O, 9), xr.reshape(N, P), xi.reshape(N, P), w.reshape(N, P), tx, ty,
                       pn.astype(np.int64), x, y, req.get("ref_key"), out.reshape(R, O))
            del mdl, eul, x, y, xr, xi, w, tx, ty, pn, pri, out, buf
            up, mm = up + t1 - t0, mm + time.time() - t1
            if batchlog:                # one line per batch: start, wall, the op's host and chip seconds so far, N R O P
                res.c["cpu_s"] = time.process_time() - cpu0
                print("TTB %.4f %.4f %.4f %.4f %d %d %d %d" % (t0, time.time() - t0, res.c["host_s"], res.c["dev_s"],
                                                             N, R, O, P), file=sys.stderr, flush=True)
                # and this batch's own seconds: reading the request, then each phase of the op
                # (cand_dense counts the orientation chunks whose candidates overflowed and came back whole)
                ph = {k: v for k, v in res.c.items() if k.endswith("_s") or k == "cand_dense"}
                print("TTP %d %d read_req=%.4f " % (N, P, t1 - t0) + " ".join(
                    "%s=%.4f" % (k[:-2] if k.endswith("_s") else k, v - seen.get(k, 0.0))
                    for k, v in ph.items() if v > seen.get(k, 0.0)), file=sys.stderr, flush=True)
                seen = ph
                # whose batch it was (chip, start, wall, N): 32 servers write one log and a TTB line names no chip
                print("TT%s %s %.4f %.4f %d" % ("CG"[guest], cid, t0, time.time() - t0, N), file=sys.stderr, flush=True)
            if not guest:
                client = req.get("client", client)
            calls += 1
            if ncand is None:
                say("ok\n")
            elif ovf_name is not None:
                say("ok %d %s\n" % (ncand, ovf_name))
            else:
                say("ok %d\n" % ncand)
            continue
        nc, m, kc, n = req["shape"]
        buf = np.ndarray((nc * m * kc + nc * kc * n + nc * m * n,), np.float32, shm.buf)
        lhs = buf[:nc * m * kc].reshape(nc, m, kc)
        rhs = buf[nc * m * kc:nc * m * kc + nc * kc * n].reshape(nc, kc, n)
        out = buf[nc * m * kc + nc * kc * n:].reshape(nc, m, n)
        key = req.get("lhs_key")
        if key is not None and key == held_key:
            a = held
        else:
            a = ttnn.from_torch(torch.from_numpy(lhs), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            if key is not None:
                if held is not None:
                    ttnn.deallocate(held)
                held_key, held = key, a
        b = ttnn.from_torch(torch.from_numpy(rhs), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        ttnn.synchronize_device(dev)
        t1 = time.time()
        c = ttnn.matmul(a, b, compute_kernel_config=cfg)
        if req.get("sum0") and nc > 1:
            parts = [ttnn.slice(c, [i, 0, 0], [i + 1, m, n]) for i in range(nc)]
            acc = parts[0]
            for p_ in parts[1:]:
                nxt = ttnn.add(acc, p_)
                if acc is not parts[0]:
                    ttnn.deallocate(acc)
                acc = nxt
            for p_ in parts:
                ttnn.deallocate(p_)
            ttnn.deallocate(c)
            c = acc
        ttnn.synchronize_device(dev)
        t2 = time.time()
        r = ttnn.to_torch(c).numpy()
        out.reshape(-1)[:r.size] = r.reshape(-1)
        if a is not held:
            ttnn.deallocate(a)
        ttnn.deallocate(b)
        ttnn.deallocate(c)
        del lhs, rhs, out, buf
        t3 = time.time()
        up, mm, down = up + t1 - t0, mm + t2 - t1, down + t3 - t2
        client = req.get("client", client)
        calls += 1
        say("ok\n")
    if res is not None:
        res.flush_pending()
    # The WALLMAP reads this (perf/rlx/wallmap.py). busy_s = up + mm + down; mm_s is the matmul alone,
    # synchronised; the client fields are the bridge's (round trip incl. the server, shm copies, bytes).
    # Print before close_device so teardown time is excluded from cpu_s and totals flush even if teardown hangs.
    if spl_n:
        extra = ""
        if spl is not None and hasattr(spl, "slept_s"):
            extra = " slept_s=%.3f spin_s=%.3f prep_s=%.3f put_s=%.3f enq_s=%.3f read_s=%.3f init_s=%.3f" % (
                spl.slept_s, spl.sync_spin_s,
                getattr(spl, "prep_s", 0.0), getattr(spl, "put_s", 0.0),
                getattr(spl, "enq_s", 0.0), getattr(spl, "read_s", 0.0),
                getattr(spl, "init_s", 0.0))
        print("TTSPLATS chip=%s calls=%d s=%.3f%s" % (os.environ.get("TT_VISIBLE_DEVICES", "?"), spl_n, spl_s, extra), file=sys.stderr, flush=True)
    if spl is not None and hasattr(spl, "close"):
        spl.close()
    if wavg_n:
        print("TTWAVG chip=%s calls=%d s=%.3f" % (os.environ.get("TT_VISIBLE_DEVICES", "?"), wavg_n, wavg_s), file=sys.stderr, flush=True)
    print("TTDEV chip=%s calls=%d busy_s=%.3f up_s=%.3f mm_s=%.3f down_s=%.3f life_s=%.3f client=%s"
          % (os.environ.get("TT_VISIBLE_DEVICES", "?"), calls, up + mm + down, up, mm, down,
             time.time() - t_open, json.dumps(client, separators=(",", ":"))), file=sys.stderr, flush=True)
    if res is not None:                 # the resident op's own split: host operand build vs chip, and row fill
        # cpu_s: this process's CPU seconds from the first request on, all threads (a wait on the device keeps a host
        # thread busy)
        res.c["cpu_s"] = round(time.process_time() - (cpu0 or 0.0), 2)
        print("TTRES chip=%s %s" % (os.environ.get("TT_VISIBLE_DEVICES", "?"),
                                    json.dumps(res.c, separators=(",", ":"))), file=sys.stderr, flush=True)
    ttnn.close_device(dev)
    if os.environ.get("TT_RELION_FAST_EXIT", "1") not in ("", "0"):
        # Device is already closed cleanly (ttnn.close_device ~2 ms) and all stats are flushed;
        # skip C++/UMD static destructors that add ~0.65 s of exit teardown per server.
        try:
            reply.flush()
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    main()
