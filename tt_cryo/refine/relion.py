"""The kernels RELION calls, on the RELION side of the bridge.

RELION hands these functions raw memoryviews over its own buffers, so nothing is copied on the way
in. Every entry point returns True when it handled the call and False to decline it, in which case
RELION runs its own kernel: an unsupported shape, a missing device or a disagreeing environment must
degrade to the CPU path, never fail the refinement.

The numerics are RELION's, transcribed from src/acc/cpu/cpu_kernels/diff2.h, cpu_utils.h and
src/acc/acc_projectorkernel_impl.h, for the 3D-reference / 2D-data case that 3D auto-refine runs.
One deliberate difference: RELION accumulates per 256-pixel block, this reduces the whole image at
once. That changes the last bits and nothing else, and TT_RELION_CHECK=1 measures the residual
against RELION's own value rather than asserting it.

Both of RELION's difference passes are the same computation. The coarse pass wants the whole
orientation x translation matrix; the fine pass wants a sparse subset of the entries of the same
matrix, over a different (significant) orientation set, plus a per-image constant. So there is one
core, _dense_diff2, and two entry points.

Backend selected by TT_RELION_BACKEND:
  torch     torch on the host. Exact, slow, and the arm that proves the plumbing.
  ttnn      the device path: projection on the host (the torch code below), the orientation x
            translation cross term on the chip. See _device_cross.
  nullbase  decline the instant the hook is entered. Computes nothing, touches no buffer.
  null      do the buffer traffic the device path will do, then decline.

nullbase and null exist to price the bridge itself. A device kernel cannot beat RELION's own coarse
kernel if merely entering Python costs more than the kernel does, and neither the reference wall nor
the shape arm answers that: the reference never crosses into Python, and the shape arm crosses AND
writes a log line with an np.unique per fine call, so its wall carries an instrument the real path
does not have. Three walls -- reference, nullbase, null -- separate the crossing from the marshalling
from the compute.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
import queue
import threading
import time

import numpy as np

_BACKEND = os.environ.get("TT_RELION_BACKEND", "torch")
_ORI_CHUNK = int(os.environ.get("TT_RELION_ORI_CHUNK", "32"))
_CHECK = os.environ.get("TT_RELION_CHECK", "") not in ("", "0")
# TT_RELION_DEV_CHUNK: orientations per device matmul. Larger amortises the launch, smaller bounds
# the host copy of the projected references.
_DEV_CHUNK = int(os.environ.get("TT_RELION_DEV_CHUNK", "1024"))
_FIDELITY = os.environ.get("TT_RELION_FIDELITY", "HiFi3")
_SPLIT = int(os.environ.get("TT_RELION_SPLIT", "3"))
_KCHUNK = int(os.environ.get("TT_RELION_KCHUNK", "256"))
# The K-chunk partials are added on the chip in fp32 and one product comes back instead of K/_KCHUNK
# of them. 400-particle smoke on BH: poses identical 400/400, MaxValueProb within 2.1e-5, readback
# 1.25 -> 0.12 s per chip (results/e2e_bt). TT_RELION_SUM0=0 sums them on the host in float64.
_SUM0 = os.environ.get("TT_RELION_SUM0", "1") not in ("", "0")
# TT_RELION_TRACE=<path>: append one line per call with the shape, a hash of the euler set and a
# hash of the reference. Answers "is the coarse orientation set shared across particles" from a
# real run rather than from reading RELION's sampling code.
_TRACE = os.environ.get("TT_RELION_TRACE", "")
# TT_RELION_SHAPE=<path>: append one line per FINE call with the shape only, and keep declining.
# The fine pass runs on a data-dependent significant subset, so its orientation count, its job
# count and its density are properties of the refinement rather than of the code. This logs them
# from the reference arm, where every call declines and the run costs what RELION's own run costs.
_SHAPE = os.environ.get("TT_RELION_SHAPE", "")
# TT_RELION_DUMP=<path>: write the first call's raw inputs to <path>.<pid>.npz and keep going.
# The separable-interpolant study needs RELION's own padded model and its own orientation set at
# the real operating point; reconstructing either from RELION's source is guesswork.
_DUMP = os.environ.get("TT_RELION_DUMP", "")
_DUMP_N = int(os.environ.get("TT_RELION_DUMP_N", "1"))
_dumped = [0]
_stats = {"handled": 0, "declined": 0, "fine_handled": 0, "fine_declined": 0}


# TT_RELION_TORCH_THREADS=<n>: torch's intra-op thread count inside the bridge. RELION already
# parallelises over --j threads per rank and runs several ranks per box, so torch's default (one
# thread per core, per process) multiplies that by the core count. Unset leaves torch alone.
_TORCH_THREADS = int(os.environ.get("TT_RELION_TORCH_THREADS", "0"))
_torch_ready = [False]


def _torch():
    import torch
    # set_grad_enabled is thread-local and RELION calls this from every one of its --j threads, so
    # it stays per call. set_num_threads is process-wide, so it is set once.
    torch.set_grad_enabled(False)
    if _TORCH_THREADS > 0 and not _torch_ready[0]:
        torch.set_num_threads(_TORCH_THREADS)
        _torch_ready[0] = True
    return torch


def _project(t, mdl, x, y, e, mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ,
             maxR2_padded, padding_factor, inside=None):
    """AccProjectorKernel::project3Dmodel (mdlZ > 0) and project2Dmodel (mdlZ == 0), PROJECTOR_NO_TEXTURES.

    e is [C, 9], x and y are [P]. Returns ref_real, ref_imag as [C, P]. inside: the radius test [C, P] decided
    elsewhere (a float64 reference keeps RELION's float32 decision, which is a rule, not a rounding).
    """
    pf = padding_factor
    xp = (e[:, 0:1] * x + e[:, 1:2] * y) * pf
    yp = (e[:, 3:4] * x + e[:, 4:5] * y) * pf
    if mdlZ == 0:
        if inside is None:
            inside = (xp * xp + yp * yp).trunc().to(t.int64) <= maxR2_padded
        invers = xp < 0
        xp = t.where(invers, -xp, xp)
        yp = t.where(invers, -yp, yp)
        x0 = xp.floor()
        fx = xp - x0
        y0 = yp.floor()
        fy = yp - y0
        base = (y0.to(t.int64) - mdlInitY) * mdlX + x0.to(t.int64)
        nvox = mdlX * mdlY
        base = base.clamp(0, max(0, nvox - mdlX - 2))
        c = [mdl.index_select(0, (base + o).reshape(-1)).reshape(base.shape + (2,)) for o in (0, 1, mdlX, mdlX + 1)]
        dx0 = c[0] + (c[1] - c[0]) * fx.unsqueeze(-1)
        dx1 = c[2] + (c[3] - c[2]) * fx.unsqueeze(-1)
        ref = dx0 + (dx1 - dx0) * fy.unsqueeze(-1)
        ref_r = ref[..., 0]
        ref_i = t.where(invers, -ref[..., 1], ref[..., 1])
        zero = t.zeros((), dtype=ref_r.dtype)
        return t.where(inside, ref_r, zero), t.where(inside, ref_i, zero)
    zp = (e[:, 6:7] * x + e[:, 7:8] * y) * pf

    # RELION truncates the radius test to int, so 4.9 becomes 4. trunc, not round and not floor.
    if inside is None:
        inside = (xp * xp + yp * yp + zp * zp).trunc().to(t.int64) <= maxR2_padded

    # Hermitian pair for the negative-x half space.
    invers = xp < 0
    xp = t.where(invers, -xp, xp)
    yp = t.where(invers, -yp, yp)
    zp = t.where(invers, -zp, zp)

    x0 = xp.floor()
    fx = xp - x0
    y0 = yp.floor()
    fy = yp - y0
    z0 = zp.floor()
    fz = zp - z0

    mdlXY = mdlX * mdlY
    base = ((z0.to(t.int64) - mdlInitZ) * mdlXY
            + (y0.to(t.int64) - mdlInitY) * mdlX
            + x0.to(t.int64))
    # Outside the radius RELION never evaluates the interpolation; here the gather is
    # unconditional, so clamp it in bounds and mask the result afterwards.
    nvox = mdlXY * mdlZ
    base = base.clamp(0, nvox - mdlXY - mdlX - 2)

    off = (0, 1, mdlX, mdlX + 1, mdlXY, mdlXY + 1, mdlXY + mdlX, mdlXY + mdlX + 1)
    c = [mdl.index_select(0, (base + o).reshape(-1)).reshape(base.shape + (2,)) for o in off]

    def lerp(a, b, f):
        return a + (b - a) * f.unsqueeze(-1)

    dx00 = lerp(c[0], c[1], fx)
    dx10 = lerp(c[2], c[3], fx)
    dx01 = lerp(c[4], c[5], fx)
    dx11 = lerp(c[6], c[7], fx)
    dxy0 = lerp(dx00, dx10, fy)
    dxy1 = lerp(dx01, dx11, fy)
    ref = lerp(dxy0, dxy1, fz)

    ref_r = ref[..., 0]
    ref_i = t.where(invers, -ref[..., 1], ref[..., 1])
    zero = t.zeros((), dtype=ref_r.dtype)
    return t.where(inside, ref_r, zero), t.where(inside, ref_i, zero)


_srv = []            # this rank's device servers, one per chip
_prewarm_srvs = None # device servers spawned asynchronously by prewarm(), before first _server()
_free = None         # queue of idle servers; a --j thread takes one for one matmul
_lock = threading.Lock()
_tl = threading.local()   # the server this thread used last (its bridge seconds are booked to it)
# The python the device server runs on. RELION embeds CPython, so sys.executable is RELION itself.
_PYTHON = os.environ.get("TT_RELION_PYTHON", "python3")
_MPI_ENV = ("OMPI_", "PMIX_", "OPAL_", "ORTE_", "PRTE_")


class _Server:
    """One chip's device server (tt_relion/device_server.py) and the shared memory it reads."""
    guest = False

    def __init__(self, chip=None, wait_ready=True):
        self.chip = chip
        self._env = {k: v for k, v in os.environ.items() if not k.startswith(_MPI_ENV)}
        # the server's numpy products are small (a request's weights by its lane sums): OpenBLAS would wake a thread per
        # core for each and leave them spinning, 14 cpu-s per wall-s on a 64-thread host with no wall gained
        self._env.setdefault("OPENBLAS_NUM_THREADS", "1")
        # device servers allocate and free transient >2 MB numpy arrays (1.5 GB model pages, per-batch operands);
        # inherited GLIBC_TUNABLES=glibc.malloc.hugetlb=1 + default NUMPY_MADVISE_HUGEPAGE=1 trigger synchronous Linux
        # THP compaction (defrag=madvise), stalling 16 concurrent servers for ~24 s at final model upload
        self._env.pop("GLIBC_TUNABLES", None)
        self._env.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
        if chip is not None:
            self._env["TT_VISIBLE_DEVICES"] = chip
        self.p = None
        self._start()
        if wait_ready:
            self.wait_ready()
        self.lock = threading.Lock()
        self.shm = None
        self.lhs_key = None                 # key of the lhs this server's chip holds
        self.model_key = None               # most recently used model key (resident diff2)
        self.held_models = set()            # model keys currently cached on this chip
        self.c = {"calls": 0, "bytes": 0, "rt_s": 0.0, "copy_s": 0.0, "lock_s": 0.0}   # echoed into the server's exit line
        # staged hand-over (TT_RELION_STAGE): two requests may be with the server at once, each in a segment of its own
        self.segs, self.busy, self.drop = {}, [False, False], []
        self.sent = self.got = 0            # staged requests written / replies read: replies come in that order
        self.turn = threading.Condition(threading.Lock())
        self.inflight = 0                   # batches reserved on, sent to or running on this chip (under _glock)
        self.t_sent = 0.0                   # timestamp when the last request was written (oldest-running tie-break)

    def _shared_sock_path(self):
        explicit = os.environ.get("TT_RELION_SERVER_SOCK", "").strip()
        if explicit:
            return explicit, False
        shared = os.environ.get("TT_RELION_SHARED_CHIP", "auto").strip().lower()
        if shared in ("0", "false", "no", "off"):
            return None, False
        world_size = int(os.environ.get("OMPI_COMM_WORLD_SIZE", os.environ.get("PMI_SIZE", "1")) or "1")
        if shared != "1" and world_size <= 1:
            return None, False
        if os.environ.get("RLX_RANK_CHIPS", "").strip():
            return None, False
        cid = (self.chip or os.environ.get("TT_VISIBLE_DEVICES", "0")).split(",")[0].strip() or "0"
        job = (os.environ.get("OMPI_MCA_orte_ess_jobid")
               or os.environ.get("PMIX_NAMESPACE")
               or str(os.getppid()))
        safe_job = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in job)[:48]
        return "/tmp/tt_relion_shared_%d_chip%s_%s.sock" % (os.getuid(), cid, safe_job), True

    def _start(self):
        import subprocess
        sock_path, auto_spawn = self._shared_sock_path()
        self._sock_path = sock_path
        self._auto_spawn = auto_spawn
        self._sock = None
        if sock_path:
            if auto_spawn:
                import fcntl
                lock_path = sock_path + ".lock"
                with open(lock_path, "a+") as lfd:
                    fcntl.flock(lfd, fcntl.LOCK_EX)
                    try:
                        if not self._try_connect(sock_path):
                            lfd.seek(0)
                            old_pid = lfd.read().strip()
                            alive = False
                            if old_pid.isdigit():
                                try:
                                    os.kill(int(old_pid), 0)
                                    alive = True
                                except OSError:
                                    alive = False
                            if not alive:
                                pin = ["taskset", "-c", _SERVER_CPUS] if _SERVER_CPUS else []
                                idle_s = os.environ.get("TT_RELION_SHARED_IDLE_S", "0.15")
                                sp = subprocess.Popen(
                                    pin + [_PYTHON, "-m", "tt_cryo.refine.device_server", _FIDELITY,
                                           "--listen", sock_path, "--idle-exit", idle_s],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    env=self._env, start_new_session=True,
                                )
                                lfd.seek(0)
                                lfd.truncate()
                                lfd.write(str(sp.pid))
                                lfd.flush()
                    finally:
                        fcntl.flock(lfd, fcntl.LOCK_UN)
            return
        pin = ["taskset", "-c", _SERVER_CPUS] if _SERVER_CPUS else []
        self.p = subprocess.Popen(pin + [_PYTHON, "-m", "tt_cryo.refine.device_server", _FIDELITY],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self._env, text=True)

    def _try_connect(self, sock_path):
        import socket
        import types
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            c.connect(sock_path)
        except OSError:
            c.close()
            return False
        self._sock = c
        self.p = types.SimpleNamespace(
            stdin=c.makefile("w", buffering=1),
            stdout=c.makefile("r", buffering=1),
            poll=lambda: None,
            wait=lambda timeout=None: 0,
            terminate=lambda: c.close(),
        )
        return True

    def wait_ready(self, retries=3):
        """Wait for the server's 'ready' handshake after open_device; respawn on transient FW-init timeout."""
        if getattr(self, "_sock_path", None):
            if self._sock is not None:
                return
            deadline = time.time() + float(os.environ.get("TT_RELION_SHARED_WAIT_S", "60.0"))
            while time.time() < deadline:
                if self._try_connect(self._sock_path):
                    return
                time.sleep(0.05)
            raise RuntimeError("shared device server sock=%s timed out waiting to connect" % self._sock_path)
        for attempt in range(retries + 1):
            line = self.p.stdout.readline().strip()
            if line == "ready":
                return
            rc = self.p.wait()
            if attempt == retries:
                raise RuntimeError("device server chip=%s failed to open (rc=%s, got=%r)" % (self.chip, rc, line))
            print("tt_relion.relion: device server chip=%s failed to open (rc=%s), retrying (%d/%d)"
                  % (self.chip, rc, attempt + 1, retries), file=sys.stderr, flush=True)
            time.sleep(1.0)
            self._start()

    def _segment(self, need, k=None):
        """float32 view of this server's shared segment, at least need bytes (k: of its staged slot k). A segment
        has a name only until the server attaches (it unlinks it), so a rank that is stopped or killed leaves nothing
        in /dev/shm."""
        from multiprocessing import resource_tracker, shared_memory
        shm = self.shm if k is None else self.segs.get(k)
        if shm is None or shm.size < need:
            prev_sz = shm.size if shm is not None else 0
            if shm is not None:
                if k is not None:
                    self.drop.append(shm.name)      # the server holds every staged segment until told
                shm.close()
            alloc_sz = max(need, (prev_sz * 3) // 2 if prev_sz else (4 * 1024 * 1024))
            alloc_sz = (alloc_sz + 65535) & ~65535
            shm = shared_memory.SharedMemory(create=True, size=alloc_sz)
            resource_tracker.unregister(shm._name, "shared_memory")
            if k is None:
                self.shm = shm
            else:
                self.segs[k] = shm
        return np.ndarray((need // 4,), np.float32, shm.buf)

    def matmul(self, lhs, rhs, lhs_key=None, sum0=False):
        """lhs [nc, m, kc] @ rhs [nc, kc, n] -> [nc, m, n], float32, on the chip.

        lhs_key: keep lhs on the chip under this key; a later call with the same key skips the upload.
        sum0: add the nc products on the chip and return [1, m, n].
        """
        nc, m, kc = lhs.shape
        n = rhs.shape[2]
        need = 4 * (lhs.size + rhs.size + nc * m * n)
        with self.lock:
            with self.turn:                 # never between a staged request and its reply
                while self.got != self.sent:
                    self.turn.wait()
            t0 = time.time()
            buf = self._segment(need)
            if lhs_key is None or lhs_key != self.lhs_key:
                buf[:lhs.size] = lhs.reshape(-1)
            buf[lhs.size:lhs.size + rhs.size] = rhs.reshape(-1)
            t1 = time.time()
            req = {"shm": self.shm.name, "shape": [nc, m, kc, n], "client": self.c}
            if lhs_key is not None:
                req["lhs_key"] = lhs_key
            if sum0:
                req["sum0"] = True
            self.p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self.p.stdin.flush()
            if self.p.stdout.readline().strip() != "ok":
                raise RuntimeError("device server died, rc=%s" % self.p.poll())
            t2 = time.time()
            if lhs_key is not None:
                self.lhs_key = lhs_key
            out = buf[lhs.size + rhs.size:lhs.size + rhs.size + (1 if sum0 else nc) * m * n]
            out = out.reshape(-1, m, n).copy()
            del buf
            c = self.c
            c["calls"] += 1
            c["bytes"] += need
            c["rt_s"] = round(c["rt_s"] + t2 - t1, 4)
            c["copy_s"] = round(c["copy_s"] + t1 - t0 + time.time() - t2, 4)
        return out


    def d2(self, mdl_mv, model, eul, x, y, xr, xi, w, tx, ty, pn, ref_key, prior=None, own=None, shells=None,
           keep=None, corr_scale=1.0):
        """Resident diff2 on this chip (device_server "d2"): float32 [R, O], row r = particle pn[r] at translation
        (tx[r], ty[r]). model = [key, X, Y, Z, initY, initZ, maxR2, pf, nvox]; the volume is shipped only when this
        chip does not hold that key.

        prior = (lo [O], lt [R], window, cap), float32 -log priors: the candidate form. Returns (row int32,
        orientation int32, delta float32, best float64 [N]) for the samples within window of each particle's best,
        or None when there are more than cap of them (the caller asks for the dense matrix instead).

        own = [on_1 .. on_N]: eul holds the particles' own orientation sets one after the other, and the result is the
        list of their float32 [T_i, on_i] blocks: each particle is scored on its own set only.

        shells = (ires float32 [P], S) with own: each pixel's resolution shell (-1: in none, w is 0 there). Returns
        (blocks, rows), rows[i] float64 [on_i, T_i + 1, S]: the same sums by shell, as Resident.d2_own says."""
        N, R = xr.shape[0], tx.size
        O, P = eul.shape[0], x.shape[0]
        # Staged: the request is written while the chip may still run the batch before it, into the slot's own
        # segment; the server reads it the moment it has answered that one. The lock covers the writing only, and
        # the replies are read in the order the requests were written.
        k, lock_held = None, True
        t_lk0 = time.time()
        self.lock.acquire()
        lock_wait = time.time() - t_lk0
        try:
            held_models = getattr(self, "held_models", None)
            if held_models is None:
                held_models = self.held_models = ({self.model_key} if self.model_key is not None else set())
            send = model[0] not in held_models
            if _STAGE:
                if send:
                    # Keep large one-time model uploads on slot 0 so slot 1 never grows to hold a 1.4 GB volume.
                    with self.turn:
                        while self.got != self.sent or self.busy[0]:
                            self.turn.wait()
                        k = 0
                        self.busy[0] = True
                else:
                    with self.turn:
                        k = self.busy.index(False)
                        self.busy[k] = True
            head_parts = ([np.frombuffer(mdl_mv, dtype=np.float32)] if send else []) + [eul, x, y]
            tail_parts = [tx, ty, pn]
            if prior is not None:
                cap = int(prior[3])
                tail_parts += [np.asarray(prior[0], np.float32), np.asarray(prior[1], np.float32)]
            own_arr = None
            if own is not None:
                own_arr = np.asarray(own, np.int64)
                pn_i64 = pn if pn.dtype == np.int64 else pn.astype(np.int64)
                nt = np.bincount(pn_i64, minlength=N)
                nout = int((nt * own_arr).sum())
            nrow = 0
            rows_f32 = False
            if shells is not None:
                tail_parts.append(shells[0])
                nrow = int(((nt + 1) * own_arr).sum()) * shells[1]
                rows_f32 = bool(_SHELL_F32 and (not _native_wavg_fused or _native_wavg_fused_f32))
            img_sz = N * P
            in_floats = sum(a.size for a in head_parts) + 3 * img_sz + sum(a.size for a in tail_parts)
            row_words = nrow if rows_f32 else (1 + 2 * nrow)
            need = 4 * (in_floats + ((R * O if own is None else nout) if prior is None else 3 * cap + 2 * N)
                        + (row_words if nrow else 0))
            t0 = time.time()
            buf = self._segment(need, k)
            shm_name = (self.shm if k is None else self.segs[k]).name
            if k is not None and not send:
                self.lock.release()
                lock_held = False
            o = 0
            for a in head_parts:
                buf[o:o + a.size] = a.reshape(-1)
                o += a.size
            if keep is not None:
                from tt_cryo.refine import fast_ops
                keep_i32 = keep if keep.dtype == np.int32 else np.ascontiguousarray(keep, dtype=np.int32)
                if fast_ops.gather_img3_fast(xr, xi, w, keep_i32,
                                             buf[o:o + img_sz], buf[o + img_sz:o + 2 * img_sz],
                                             buf[o + 2 * img_sz:o + 3 * img_sz], corr_scale):
                    o += 3 * img_sz
                else:
                    np.take(xr, keep, axis=1, out=buf[o:o + img_sz].reshape(N, P)); o += img_sz
                    np.take(xi, keep, axis=1, out=buf[o:o + img_sz].reshape(N, P)); o += img_sz
                    np.take(w, keep, axis=1, out=buf[o:o + img_sz].reshape(N, P))
                    if corr_scale != 1.0:
                        buf[o:o + img_sz] *= corr_scale
                    o += img_sz
            else:
                from tt_cryo.refine import fast_ops
                if fast_ops.copy_img3_fast(xr, xi, w,
                                           buf[o:o + img_sz], buf[o + img_sz:o + 2 * img_sz],
                                           buf[o + 2 * img_sz:o + 3 * img_sz], corr_scale):
                    o += 3 * img_sz
                else:
                    buf[o:o + img_sz] = xr.reshape(-1); o += img_sz
                    buf[o:o + img_sz] = xi.reshape(-1); o += img_sz
                    if corr_scale != 1.0:
                        np.multiply(w.reshape(-1), corr_scale, out=buf[o:o + img_sz])
                    else:
                        buf[o:o + img_sz] = w.reshape(-1)
                    o += img_sz
            for a in tail_parts:
                buf[o:o + a.size] = a.reshape(-1)
                o += a.size
            t1 = time.time()
            if not lock_held:
                t_lk1 = time.time()
                self.lock.acquire()
                lock_wait += time.time() - t_lk1
                lock_held = True
            req = {"op": "d2", "shm": shm_name, "dims": [N, R, O, P],
                   "model": model, "model_sent": send,
                   "client": self.c}
            if ref_key is not None:
                req["ref_key"] = ref_key
            if prior is not None:
                req["prior"] = [float(prior[2]), cap]
            if own is not None:
                req["own"], req["own_out"] = (own if isinstance(own, list) else [int(v) for v in own]), nout
            if nrow:
                req["shells"], req["rows_out"] = int(shells[1]), nrow
                if rows_f32:
                    req["rows_f32"] = 1
            if k is not None:
                req["staged"] = 1
                if self.drop:
                    req["drop"], self.drop = self.drop, []
            self.p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self.p.stdin.flush()
            self.model_key = model[0]
            self.held_models.add(model[0])
            self.t_sent = t1
            _staged()
            if k is not None:
                my, self.sent = self.sent, self.sent + 1
                self.lock.release()
                lock_held = False
                with self.turn:
                    while self.got != my:
                        self.turn.wait()
            ans = self.p.stdout.readline().split()
            if k is not None:
                with self.turn:
                    self.got += 1
                    self.turn.notify_all()
            if ans[:1] == ["miss"]:
                self.held_models.discard(model[0])
                if self.model_key == model[0]:
                    self.model_key = None
                raise _ModelMiss
            if ans[:1] == ["no"]:
                raise _NotHeld
            if ans[:1] != ["ok"]:
                raise RuntimeError("device server died, rc=%s" % self.p.poll())
            t2 = time.time()
            if own is not None and prior is None:
                own_list = own if isinstance(own, list) else [int(v) for v in own]
                nt_list = nt.tolist()
                flat = buf[o:o + nout].copy()
                out = []
                pos = 0
                for t_, n_ in zip(nt_list, own_list):
                    sz = t_ * n_
                    out.append(flat[pos:pos + sz].reshape(t_, n_))
                    pos += sz
                if nrow:
                    if rows_f32:
                        rbuf = buf[o + nout:o + nout + nrow].copy()
                    else:
                        at = (o + nout + 1) & ~1
                        rbuf = buf[at:at + 2 * nrow].view(np.float64).copy()
                    sh_s = shells[1]
                    rows_out = []
                    pos = 0
                    for t_, n_ in zip(nt_list, own_list):
                        sz = n_ * (t_ + 1) * sh_s
                        rows_out.append(rbuf[pos:pos + sz].reshape(n_, t_ + 1, sh_s))
                        pos += sz
                    out = (out, rows_out)
            elif prior is None:
                out = buf[o:o + R * O].reshape(R, O).copy()
            elif int(ans[1]) < 0:
                out = None
            elif len(ans) >= 3:
                from multiprocessing import shared_memory
                n = int(ans[1])
                best_off = (3 * n + 1) & ~1
                ovf = shared_memory.SharedMemory(name=ans[2])
                try:
                    ovf.unlink()
                    obuf = np.ndarray((best_off + 2 * N,), np.float32, ovf.buf)
                    out = (obuf[:n].view(np.int32).copy(), obuf[n:2 * n].view(np.int32).copy(),
                           obuf[2 * n:3 * n].copy(), obuf[best_off:].view(np.float64).copy())
                    del obuf
                finally:
                    ovf.close()
            else:
                n = int(ans[1])
                out = (buf[o:o + n].view(np.int32).copy(), buf[o + cap:o + cap + n].view(np.int32).copy(),
                       buf[o + 2 * cap:o + 2 * cap + n].copy(), buf[o + 3 * cap:o + 3 * cap + 2 * N].view(np.float64).copy())
            del buf
            with self.turn:                 # rt_s of a staged request counts its wait behind the batch before it
                c = self.c
                c["calls"] += 1
                c["bytes"] += need
                c["rt_s"] = round(c["rt_s"] + t2 - t1, 4)
                c["copy_s"] = round(c["copy_s"] + t1 - t0 + time.time() - t2, 4)
                c["lock_s"] = round(c.get("lock_s", 0.0) + lock_wait, 4)
        finally:
            if lock_held:
                self.lock.release()
            if k is not None:
                with self.turn:
                    self.busy[k] = False
                    self.turn.notify_all()
        return out

    def d2_multi2d(self, mdls_mvs, geom6, cls_counts, eul, x, y, xr, xi, w, tx, ty, pn, ref_key):
        """Batched multi-class 2D coarse diff2 on this chip (device_server "d2_multi2d"): float32 [R, O]."""
        N, R = xr.shape[0], tx.size
        O, P, K = eul.shape[0], x.shape[0], len(cls_counts)
        k, held_lock = None, True
        self.lock.acquire()
        try:
            held_m = getattr(self, "held_multi2d", None)
            if held_m is None:
                held_m = self.held_multi2d = set()
            send = ref_key is None or ref_key not in held_m
            if _STAGE:
                if send:
                    with self.turn:
                        while self.got != self.sent or self.busy[0]:
                            self.turn.wait()
                        k = 0
                        self.busy[0] = True
                else:
                    with self.turn:
                        k = self.busy.index(False)
                        self.busy[k] = True
            mdl_parts = [np.frombuffer(mv, dtype=np.float32) for mv in mdls_mvs] if send else []
            parts = mdl_parts + [eul, x, y, xr, xi, w, tx, ty, pn]
            need = 4 * (sum(a.size for a in parts) + R * O)
            t0 = time.time()
            buf = self._segment(need, k)
            o = 0
            for a in parts:
                buf[o:o + a.size] = a.reshape(-1)
                o += a.size
            t1 = time.time()
            req = {
                "op": "d2_multi2d",
                "shm": (self.shm if k is None else self.segs[k]).name,
                "dims": [N, R, O, P, K],
                "geom": list(geom6),
                "cls_counts": [int(c) for c in cls_counts],
                "models_sent": send,
                "client": self.c,
            }
            if ref_key is not None:
                req["ref_key"] = ref_key
            if k is not None:
                req["staged"] = 1
                if self.drop:
                    req["drop"], self.drop = self.drop, []
            self.p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self.p.stdin.flush()
            if ref_key is not None:
                held_m.clear()
                held_m.add(ref_key)
            self.t_sent = t1
            _staged()
            if k is not None:
                my, self.sent = self.sent, self.sent + 1
                self.lock.release()
                held_lock = False
                with self.turn:
                    while self.got != my:
                        self.turn.wait()
            ans = self.p.stdout.readline().split()
            if k is not None:
                with self.turn:
                    self.got += 1
                    self.turn.notify_all()
            if ans[:1] == ["miss"]:
                if ref_key is not None:
                    held_m.discard(ref_key)
                raise _ModelMiss
            if ans[:1] == ["no"]:
                raise _NotHeld
            if ans[:1] != ["ok"]:
                raise RuntimeError("device server died, rc=%s" % self.p.poll())
            t2 = time.time()
            out = buf[o:o + R * O].reshape(R, O).copy()
            del buf
            with self.turn:
                c = self.c
                c["calls"] += 1
                c["bytes"] += need
                c["rt_s"] = round(c["rt_s"] + t2 - t1, 4)
                c["copy_s"] = round(c["copy_s"] + t1 - t0 + time.time() - t2, 4)
        finally:
            if held_lock:
                self.lock.release()
            if k is not None:
                with self.turn:
                    self.busy[k] = False
                    self.turn.notify_all()
        return out

    def wavg(self, model_key, maxR2, x, y, ires, shells, items):
        """The wavg sums of N particles of one pixel grid as shell sums from this chip (device_server "wavg"):
        float64 [N, 3, shells] (parts, XA, AA), or None when the chip does not hold the model. items: per particle
        (eul [O, 9], xr, xi, g [P], tx, ty [T], w float64 [O, T] normalised and 0 where not significant); layout in
        wavg_wire. The request goes alone: it waits for the staged replies before it and holds the lock until its
        own is read."""
        from multiprocessing import resource_tracker, shared_memory
        from tt_cryo.refine import wavg_wire
        on, nt = [int(it[0].shape[0]) for it in items], [int(it[4].size) for it in items]
        nw, n64, n32 = wavg_wire.words(x.size, shells, on, nt)
        need = 4 * n32
        with self.lock:
            with self.turn:
                while self.got != self.sent:
                    self.turn.wait()
            shm = getattr(self, "wshm", None)
            drop = []
            if shm is None or shm.size < need:
                if shm is not None:
                    drop.append(shm.name)
                    shm.close()
                shm = self.wshm = shared_memory.SharedMemory(create=True, size=need + need // 2)
                resource_tracker.unregister(shm._name, "shared_memory")
            buf = np.ndarray((n32,), np.float32, shm.buf)
            wavg_wire.pack(buf, x, y, ires, shells, items)
            req = {"op": "wavg", "shm": shm.name, "staged": 1, "dims": [int(x.size), shells], "on": on, "nt": nt,
                   "model_key": model_key, "maxR2": maxR2}
            if drop:
                req["drop"] = drop
            self.p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
            out = buf[2 * nw:2 * n64].view(np.float64).reshape(len(items), 3, shells).copy() if ans[:1] == ["ok"] else None
            del buf
            if ans[:1] not in (["ok"], ["no"]):
                raise RuntimeError("device server died, rc=%s" % self.p.poll())
        return out


    def _alone(self, req, need, fill):
        """One request outside the staged hand-over, in a segment of its own kind: waits for the staged replies before
        it, holds the lock until its own is read. fill(mem) writes the request; returns the segment's memory."""
        from multiprocessing import resource_tracker, shared_memory
        with self.turn:
            while self.got != self.sent:
                self.turn.wait()
        shm = getattr(self, "sshm", None)
        if shm is None or shm.size < need:
            if shm is not None:
                req["drop"] = [shm.name]
                shm.close()
            shm = self.sshm = shared_memory.SharedMemory(create=True, size=need)
            resource_tracker.unregister(shm._name, "shared_memory")
        fill(shm.buf)
        self.p.stdin.write(json.dumps(dict(req, shm=shm.name, staged=1), separators=(",", ":")) + "\n")
        self.p.stdin.flush()
        if self.p.stdout.readline().split()[:1] != ["ok"]:
            raise RuntimeError("device server died, rc=%s" % self.p.poll())
        return shm.buf

    def splat(self, arrays, r, pf, cap, icap):
        """A batch of the back-projection into this chip's resident volume (device_server "splat"): arrays as
        splat.Host.batch takes them (eul, wimg, cnt, timg, tw, rows), cap / icap the planes and images a chip holds
        at once."""
        from tt_cryo.refine import fast_ops, splat
        dims = (len(arrays[0]), len(arrays[3]), len(arrays[5]), r)
        bf16 = os.environ.get("TT_RELION_SPLAT_BF16", "0") not in ("", "0")

        def fill(mem):
            vs = splat.views(mem, *dims, bf16=bf16)
            for i, (v, a) in enumerate(zip(vs, arrays)):
                if bf16 and i == 5:
                    fast_ops.pack_f32_to_bf16_u32(a, v)
                else:
                    v[:] = a

        with self.lock:
            self.splat_rp = (int(r), int(pf))
            req = {"op": "splat", "dims": [*dims, pf, cap, icap]}
            if bf16:
                req["bf16"] = 1
            self._alone(req, 4 * splat.words(*dims, bf16=bf16), fill)

    def splat_read(self, shape, init):
        """This chip's back-projection volume, float64 [Z, Y, X, 3] in RELION's layout; the chip starts again from zero."""
        with self.lock:
            mem = self._alone({"op": "splat_read", "dims": [*shape, *init]}, 8 * 3 * int(np.prod(shape)), lambda mem: None)
            return np.ndarray((*shape, 3), np.float64, mem).copy()

    def splat_read_into(self, out, shape, init, out_lock):
        """Read compact cubes directly from shm and accumulate into out [Z, Y, X, 3] (float32 or float64)."""
        from tt_cryo.refine import fast_ops, splat
        rp = getattr(self, "splat_rp", None)
        if rp is None:
            return
        r, pf = rp
        use_f32 = (out.dtype == np.float32)
        use_bf16 = use_f32 and os.environ.get("TT_RELION_SPLAT_READ_BF16", "0") not in ("", "0")
        elem_bytes = 2 if use_bf16 else (4 if use_f32 else 8)
        org_def = splat.cubes(r, pf, splat.CUBE)
        def _cube_stride(c_val):
            n_el = ((c_val + 1) ** 3) * 3
            return (n_el + 1) & ~1 if use_bf16 else n_el
        need = 16 + elem_bytes * len(org_def) * _cube_stride(splat.CUBE)
        if r <= 32:
            need = max(need, 16 + elem_bytes * len(splat.cubes(r, pf, 8)) * _cube_stride(8))
        req = {"op": "splat_read", "dims": [*shape, *init], "compact": 1}
        if use_bf16:
            req["bf16_read"] = 1
        elif use_f32:
            req["f32"] = 1
        with self.lock:
            mem = self._alone(req, need, lambda mem: None)
            C, n_cubes = (int(v) for v in np.ndarray((2,), np.int64, mem))
            if n_cubes <= 0:
                return
            S = C + 1
            org = org_def if C == splat.CUBE else splat.cubes(r, pf, C)
            if use_bf16:
                sums = np.ndarray((n_cubes, (S**3 * 3 + 1) & ~1), np.uint16, mem, 16)
            else:
                sums = np.ndarray((n_cubes, S**3 * 3), np.float32 if use_f32 else np.float64, mem, 16)
            with out_lock:
                fast_ops.splat_add_cubes_fast(out, sums, org, shape, init, S)


class _ModelMiss(Exception):
    """The chip evicted this model from its LRU cache; caller retries with model_sent=True."""


class _NotHeld(Exception):
    """The guest chip does not hold the batch's model (any more)."""


class _Guest(_Server):
    """A chip of another rank of the job (TT_RELION_GUEST, device_server._requests): used for one batch at a time while
    its own rank leaves it idle and it holds the model this rank works on. Followers of a half set end RELION's jobs
    seconds apart and each stops for more than a second between two jobs; their chips then take the batches queued
    in the ranks still working."""
    guest = True

    def _start(self):
        self.state = self.fd = None
        self.tried, self.claimed = 0.0, False

    def wait_ready(self, retries=0):
        pass

    def claim(self, key, now):
        """True when the chip is idle, holds model key and is now this rank's until release()."""
        import fcntl
        import mmap
        import socket
        import struct
        import types
        if self.state is None:
            if now - self.tried < 1.0:
                return False
            self.tried = now
            from tt_cryo.refine.device_server import guest_paths
            sock, state = guest_paths(self.chip)
            try:
                c = socket.socket(socket.AF_UNIX)
                c.connect(sock)
                self.fd = os.open(state, os.O_RDONLY)
                self.state = mmap.mmap(self.fd, 72, prot=mmap.PROT_READ)
            except OSError:         # that rank's server is not up (yet)
                return False
            self.p = types.SimpleNamespace(stdin=c.makefile("w"), stdout=c.makefile("r"), poll=lambda: None)
        idle = lambda: (now - struct.unpack("d", self.state[:8])[0] > _GUEST_IDLE     # noqa: E731
                        and self.state[8:72].decode() == key)
        if not idle():
            return False
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:             # another rank's batch is on it
            return False
        self.claimed = True
        if not idle():
            self.release()
            return False
        self.model_key = key
        return True

    def release(self):
        import fcntl
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        self.claimed = False


# TT_RELION_GUEST=1: on. TT_RELION_GUEST_MS: how long a chip's own rank must have left it alone (0 = guests off)
_GUEST_IDLE = (float(os.environ.get("TT_RELION_GUEST_MS", "100")) / 1e3
               if os.environ.get("TT_RELION_GUEST", "0") not in ("", "0") else 0.0)
_guests = None       # the job's other chips


def _guest():
    """Under _glock: an idle chip of another rank that holds the model this rank's chips hold, claimed until _done
    (or until the lock is let go without a batch booked on it: the next call gives it back)."""
    global _guests
    if _guests is None:
        own, e = {s.chip for s in _srv}, os.environ
        job = [c for c in e.get("RLX_CHIP_LIST", "").split(",") if c] or [
            str(int(e.get("RLX_CHIP_BASE", "0")) + i) for i in range(int(e.get("RLX_CHIPS", "32")))]     # rank.sh's defaults
        _guests = [_Guest(c) for c in job if c not in own]
    for g in _guests:
        if g.claimed and not g.inflight:
            g.release()
    key = max(_srv, key=lambda v: v.t_sent).model_key
    if key is None:
        return None
    now = time.time()
    return next((g for g in _guests if g.inflight == 0 and g.claim(key, now)), None)


def prewarm():
    """Spawn this rank's device_server subprocess(es) asynchronously (wait_ready=False) so Python/torch/ttnn
    import and open_device overlap with RELION's pre-iteration CPU setup (noise spectra, references).
    Safe to call multiple times or from a background thread; no-op unless TT_RELION_BACKEND=ttnn."""
    global _prewarm_srvs
    if _BACKEND != "ttnn":
        return False
    if os.environ.get("TT_RELION_PREWARM", "1") in ("", "0"):
        return False
    with _lock:
        if _free is not None or _prewarm_srvs is not None:
            return False
        chips = [c for c in os.environ.get("RLX_RANK_CHIPS", "").split(",") if c] or [None]
        _prewarm_srvs = [_Server(c, wait_ready=False) for c in chips]
        return True


def shutdown():
    """Close stdin on all live or prewarmed device_server subprocesses and wait for clean exit."""
    global _prewarm_srvs
    with _lock:
        srvs = list(_srv) + (list(_prewarm_srvs) if _prewarm_srvs is not None else [])
        _prewarm_srvs = None
    for s in srvs:
        try:
            if s.p is not None and s.p.stdin is not None and not s.p.stdin.closed:
                s.p.stdin.close()
            if getattr(s, "_sock", None) is not None:
                s._sock.close()
        except Exception:
            pass
    for s in srvs:
        try:
            if s.p is not None and s.p.poll() is None:
                s.p.wait(timeout=5)
        except Exception:
            try:
                s.p.terminate()
            except Exception:
                pass


atexit.register(shutdown)


def _server(own=False):
    """One of this rank's chips, taken until _free.put. RLX_RANK_CHIPS="a,b,..." gives a rank several chips
    (one server each), so fewer ranks, and so less host memory, can still drive every chip."""
    global _free, _prewarm_srvs
    if _free is None:
        with _lock:
            if _free is None:
                if _prewarm_srvs is not None:
                    srvs = _prewarm_srvs
                    _prewarm_srvs = None
                else:
                    chips = [c for c in os.environ.get("RLX_RANK_CHIPS", "").split(",") if c] or [None]
                    srvs = [_Server(c, wait_ready=False) for c in chips]
                try:
                    for s in srvs:
                        s.wait_ready()
                except Exception:
                    for s in srvs:
                        try:
                            s.p.stdin.close()
                        except Exception:
                            pass
                    for s in srvs:
                        try:
                            s.p.wait(timeout=5)
                        except Exception:
                            pass
                    raise
                _srv.extend(srvs)
                q = queue.Queue()
                for s in _srv:
                    q.put(s)
                _free = q
    s = _tl.__dict__.pop("reserved", None)
    if s is not None and own and getattr(s, "guest", False):
        _done(s)
        s = None
    if s is None and _STAGE:
        with _gcv:
            s = _idle(guests=not own)
            while s is None:
                _gcv.wait(0.05)
                s = _idle(guests=not own)
            _reserve(s)
    elif s is None:
        s = _free.get()
    _tl.srv = s
    return s


def _idle(full=False, guests=True):
    """Staged hand-over, under _glock: a chip with nothing on it, or, for a full batch, one that runs a batch and has
    none waiting behind it (that batch is then with the server before the chip is free). Ties go to the chip whose
    running batch started earliest (finishes soonest). With every chip of the rank running, an idle chip of another
    rank comes before the place behind a running batch (_guest). Chips running an exclusive op (_alone_busy, e.g.
    splat) are skipped so d2 batches do not block behind self.lock."""
    avail = [v for v in _srv if not getattr(v, "_alone_busy", False)]
    if not avail:
        return _guest() if (_GUEST_IDLE and guests) else None
    s = min(avail, key=lambda v: (v.inflight, getattr(v, "t_sent", 0.0)))
    if s.inflight and _GUEST_IDLE and guests:
        s = _guest() or s
    return s if s.inflight == 0 or (full and s.inflight == 1) else None


def _reserve(s):
    """Under _glock: a batch is booked on the chip. An idle chip has waited since its last batch came home: under a
    second that is booked as starve (the rank had no batch for it), over a second as long (between iterations and
    jobs); from here until the request is written (_staged) it waits for this leader, booked as lead."""
    if s.inflight == 0:
        _tl.t_res = now = time.time()
        gap = now - getattr(s, "t_free", now)
        _gaps["starve" if gap < 1.0 else "long"] += gap
    s.inflight += 1


def _done(s):
    """The chip is given back: its batch is home (or never left)."""
    _tl.__dict__.pop("t_res", None)
    if _STAGE:
        with _gcv:
            s.inflight -= 1
            if s.inflight == 0:
                s.t_free = time.time()
            if getattr(s, "guest", False):     # (a test's stand-in chip has no such field)
                s.release()
            _gcv.notify_all()
    else:
        _free.put(s)


_SPLAT_BATCH = int(os.environ.get("TT_RELION_SPLAT_CHIP_BATCH", "2048"))         # planes a chip takes in one batch (splat.nplanes), and half as many images


def splat_batch(eul, wimg, cnt, timg, tw, rows, O, K, n, r, pf):
    """The back-projection of O orientations with K terms over n images on a chip of this rank (whichever is free;
    every chip keeps a volume of its own). The first six are buffers of 32-bit words, splat.fields(O, K, n, r):
    RELION's matrices, each orientation's weight image and term count, each term's shifted image and weight (<= 1),
    then the images (row y + r, pixel x, two words). At most TT_RELION_SPLAT_CHIP_BATCH planes (splat.nplanes) and
    half as many images."""
    from tt_cryo.refine import splat
    arrays = [np.frombuffer(b, dtype, int(np.prod(shape))).reshape(shape) for b, (_, dtype, shape) in zip((eul, wimg, cnt, timg, tw, rows), splat.fields(O, K, n, r))]
    s = _server()
    with _gcv:
        s._alone_busy = True
    try:
        s.splat(arrays, r, int(pf), _SPLAT_BATCH, _SPLAT_BATCH // 2)
        s.splats = True
    finally:
        with _gcv:
            s._alone_busy = False
            _gcv.notify_all()
        _done(s)


def splat_volume(out_mv, Z, Y, X, init_z, init_y):
    """Adds the volumes of this rank's chips to out, [Z, Y, X, 3] float32 or float64 (voxel (x, y, z) at
    [z - init_z, y - init_y, x]; real, imag, weight). The chips start again from zero."""
    dt = np.float32 if out_mv.nbytes == Z * Y * X * 3 * 4 else np.float64
    out = np.frombuffer(out_mv, dt, Z * Y * X * 3).reshape(Z, Y, X, 3)
    active = [s for s in _srv if getattr(s, "splats", False)]
    if not active:
        return
    out_lock = threading.Lock()
    if len(active) == 1:
        s = active[0]
        if hasattr(s, "splat_read_into") and getattr(s, "splat_rp", None) is not None:
            s.splat_read_into(out, (Z, Y, X), (init_z, init_y), out_lock)
        else:
            out += s.splat_read((Z, Y, X), (init_z, init_y))
        s.splats = False
        return
    from concurrent.futures import ThreadPoolExecutor, as_completed
    def _read_one(s, dst=out):
        if hasattr(s, "splat_read_into") and getattr(s, "splat_rp", None) is not None:
            s.splat_read_into(dst, (Z, Y, X), (init_z, init_y), out_lock)
        else:
            vol = s.splat_read((Z, Y, X), (init_z, init_y))
            with out_lock:
                dst += vol
    use_compact = all(hasattr(s, "splat_read_into") and getattr(s, "splat_rp", None) is not None for s in active)
    env_w = os.environ.get("TT_RELION_SPLAT_READ_WORKERS", "")
    if env_w and int(env_w) > 0:
        n_workers = min(len(active), int(env_w))
    elif use_compact:
        vol_bytes = Z * Y * X * (12 if dt == np.float32 else 24)
        n_workers = min(len(active), 2) if vol_bytes > (1 << 30) else len(active)
    else:
        n_workers = 1 if (Z * Y * X * 24 > (1 << 30)) else len(active)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_read_one, s): s for s in active}
        for fut in as_completed(futs):
            fut.result()
            futs[fut].splats = False


def _matmul(lhs, rhs, lhs_key=None, sum0=False):
    """On whichever of this rank's chips is idle."""
    s = _server(own=True)
    try:
        return s.matmul(lhs, rhs, lhs_key, sum0)
    finally:
        _done(s)


def _book(key, dt):
    srv = getattr(_tl, "srv", None)              # the torch backend has no server to book to
    if srv is None:
        return
    c = srv.c
    c[key] = round(c.get(key, 0.0) + dt, 4)


def _bf16_split(t, a, k):
    """a = a[0] + ... + a[k-1], every part exactly representable in bf16.

    Measured on Wormhole (perf/rlx/parity_cross.py): fp32 operands that are exact in tf32 still come
    out of the matrix unit with a fidelity-dependent error (HiFi4 9e-5 relative, HiFi2 1e-3), so it
    does not multiply tf32 exactly. bf16 parts are exact in whatever format the unit reads.
    """
    parts = []
    for _ in range(k - 1):
        hi = (a.view(t.int32) & ~0xFFFF).view(t.float32)
        parts.append(hi)
        a = a - hi
    return parts + [a]


def _device_cross(t, ref, shw, ref_key=None):
    """C[o, t] = sum_p ref[o, p] * shw[t, p] on the chip, fp32 in, fp32 accumulate.

    ref [O, K] and shw [T, K] are real (real and imaginary parts concatenated along K). Both are
    split into _SPLIT bf16 parts and C = sum over i + j < _SPLIT of a_i . b_j, which drops terms of
    relative size 2^-24 at _SPLIT=3. All of it is ONE matmul: the left operand is [a_0 | a_1 | ...]
    and output column block j collects b_j against every a_i with i + j < _SPLIT.
    """
    k, n, kk = _SPLIT, shw.shape[0], ref.shape[1]
    kc = _KCHUNK if _KCHUNK > 0 else k * kk
    nc = -(-(k * kk) // kc)
    pad = nc * kc - k * kk
    lhs = _lhscache.get(ref_key) if ref_key is not None else None
    if lhs is None:          # ref_key: the same ref recurs (a coarse iteration), so split it once and keep it on chip
        lhs = t.cat(_bf16_split(t, ref, k), 1)
        if pad:
            lhs = t.nn.functional.pad(lhs, (0, pad))
        lhs = lhs.reshape(lhs.shape[0], nc, kc).permute(1, 0, 2).contiguous().numpy()
        if ref_key is not None:
            _lhscache.clear()
            _lhscache[ref_key] = lhs
    bs = _bf16_split(t, shw, k)
    rhs = t.zeros(k * kk, k * n, dtype=t.float32)
    for i in range(k):
        for j in range(k - i):
            rhs[i * kk:(i + 1) * kk, j * n:(j + 1) * n] = bs[j].T
    # With exact products the chip still loses bits in accumulation, so K is cut into _KCHUNK runs,
    # each its own batch entry, summed on the host in float64. Measured at box 64 (parity_cross.py):
    # max |d2 error| 0.54 unchunked, 0.35 at 256, 0.25 at 64; fp32 torch is 0.005.
    if pad:
        rhs = t.nn.functional.pad(rhs, (0, 0, 0, pad))
    rhs = rhs.reshape(nc, kc, rhs.shape[1])
    out = _matmul(lhs, rhs.numpy(), None if ref_key is None else ref_key.hex(), _SUM0)
    return t.from_numpy(out).double().sum(0).reshape(-1, k, n).sum(1)


def _window(d2, lo, lt, pn, n, window):
    """The candidate form from a dense diff2 [R, O] (backends that hold the matrix on the host): the samples whose
    d2 + lo[o] + lt[r] lies within window of their particle's best, as (row int32, orientation int32, delta float32,
    best float64 [n]) in row order. Same contract as the chip's Resident.d2(prior=)."""
    e = d2.astype(np.float64) + np.asarray(lo, np.float64)[None, :] + np.asarray(lt, np.float64)[:, None]
    best = np.full(n, np.inf)
    np.minimum.at(best, pn, e.min(1))
    dl = e - best[pn][:, None]
    r, o = np.nonzero(dl < window)
    return r.astype(np.int32), o.astype(np.int32), dl[r, o].astype(np.float32), best


_CAND_CAP = int(os.environ.get("TT_RELION_CAND_CAP", str(1 << 20)))     # candidates a batch may return before it falls back


# RELION hands over every pixel of the coarse or fine image and gives the ones it does not score (past the
# resolution limit, and the origin) a weight of exactly zero: 21 % of the image in a 3D refinement. A pixel no
# particle of the batch weights adds exactly nothing to any of the three sums, so the chip is not given it: 1300
# points become 1021 on a 50-pixel coarse pass, one 1024-point chunk instead of two. TT_RELION_PIX_DROP=0: all.
_PIX_DROP = os.environ.get("TT_RELION_PIX_DROP", "1") not in ("", "0")
_support_of = {}        # pixel grid -> bool [P], the pixels some particle has weighted. It only grows.


_pix_coords_cache = {}
_pix_id_set = set()
_shells_cache = {}
_mkey_cache = [None, None]


def _pixel_coords(image_size, imgX, imgY, maxR):
    """Cached (x, y, xy_hex) float32 Fourier pixel coordinates for a given image grid."""
    key = (int(image_size), int(imgX), int(imgY), int(maxR))
    ent = _pix_coords_cache.get(key)
    if ent is not None:
        return ent
    import hashlib
    pix = np.arange(image_size, dtype=np.int64)
    x = (pix % imgX).astype(np.float32)
    yi = pix // imgX
    y = np.where(yi > maxR, yi - imgY, yi).astype(np.float32)
    xy_hex = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()[:16]
    ent = (x, y, xy_hex)
    _pix_id_set.add((id(x), id(y)))
    _pix_coords_cache[key] = ent
    return ent


def _support(x, y, corr):
    """-> the indices of the pixels to hand over (ascending), or None for all of them. One set per pixel grid: a
    batch that weights a pixel outside it widens it, so the chip sees few distinct sets and never a wrong one."""
    if not _PIX_DROP:
        return None
    pkey = (id(x), id(y))
    key = pkey if pkey in _pix_id_set else (x.size, hash(x.tobytes()), hash(y.tobytes()))
    ent = _support_of.get(key)
    if ent is not None:
        keep, keep_idx, inv_idx = ent
        if inv_idx.size == 0:
            return None
        from tt_cryo.refine import fast_ops
        c2 = np.asarray(corr, np.float32).reshape(-1, x.size)
        if not fast_ops.any_nonzero_cols_fast(c2, inv_idx):
            return keep_idx
    nz = np.asarray(corr).reshape(-1, x.size).any(axis=0)
    with _lock:
        ent = _support_of.get(key)
        keep = None if ent is None else ent[0]
        if keep is None or nz[~keep].any():
            keep = nz if keep is None else keep | nz
            if keep.all() or not keep.any():
                keep_idx, inv_idx = None, np.empty(0, np.int32)
            else:
                keep_idx = np.flatnonzero(keep).astype(np.int32)
                inv_idx = np.flatnonzero(~keep).astype(np.int32)
            _support_of[key] = (keep, keep_idx, inv_idx)
        else:
            keep_idx = ent[1]
    return keep_idx


_eul_seen = [None, None]
_xy_keep_cache = {}


def _eul_hex(eul):
    """sha256 of a shared orientation set; the array the last batch brought is not hashed again."""
    import hashlib
    last, hx = _eul_seen
    if last is not eul:
        hx = hashlib.sha256(eul.tobytes()).hexdigest()
        _eul_seen[:] = [eul, hx]
    return hx


def _resident_d2(mdl_mv, eul, x, y, img_r, img_i, corr, tx, ty, pn, geom, shared, prior=None, own=None, shells=None):
    """diff2 [R, O] from the resident chip op, row r = particle pn[r] at (tx[r], ty[r]). shared: the orientation set
    is the iteration's (a global coarse pass), so the chip keeps its projections; otherwise it is this call's own and
    is used once. shells = (ires [P], S) with own: -> (blocks, rows by shell or None); None when a pixel outside every
    shell carries weight (the shell rows would not add up to d2)."""
    import hashlib
    mdlX, mdlY, mdlZ = geom[:3]
    nvox = mdlX * mdlY * (mdlZ if mdlZ > 0 else 1)
    mkey = _model_key(mdl_mv, geom)
    if _mkey_cache[0] == mkey:
        mhex = _mkey_cache[1]
    else:
        mhex = hashlib.sha256(repr(mkey).encode()).hexdigest()
        _mkey_cache[:] = [mkey, mhex]
    model = [mhex, *geom, nvox]
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    keep = _support(x, y, corr)
    img_r = f32(img_r).reshape(-1, x.size)
    img_i = f32(img_i).reshape(-1, x.size)
    corr_2d = f32(corr).reshape(-1, x.size)
    xyk = (id(x), id(y), None if keep is None else id(keep))
    xy_ent = _xy_keep_cache.get(xyk)
    if xy_ent is None:
        xk, yk = (x, y) if keep is None else (x[keep], y[keep])
        xy_hex = hashlib.sha256(xk.tobytes() + yk.tobytes()).hexdigest()[:16]
        if len(_xy_keep_cache) >= 64:
            _xy_keep_cache.clear()
        xy_ent = _xy_keep_cache[xyk] = (xk, yk, xy_hex)
    x, y, xy_hex = xy_ent
    rows = shells is not None
    if rows:
        skey = (id(shells[0]), None if keep is None else id(keep))
        sent = _shells_cache.get(skey)
        if sent is None:
            ires = shells[0] if keep is None else shells[0][keep]
            neg_local = np.flatnonzero(ires < 0)
            neg_orig = (neg_local if keep is None else keep[neg_local]).astype(np.int32)
            sent = _shells_cache[skey] = (f32(ires), neg_orig)
        ires_f32, neg_orig = sent
        from tt_cryo.refine import fast_ops
        shells = None if (neg_orig.size > 0 and fast_ops.any_nonzero_cols_fast(corr_2d, neg_orig)) else (ires_f32, shells[1])
    ref_key = ("%s.%s.%d.%s.%d" % (model[0], _eul_hex(eul), x.size, xy_hex, geom[5]) if shared else None)
    prior_arg = None if prior is None else (f32(prior[0]), f32(prior[1]), float(prior[2]), _CAND_CAP)
    tail = (f32(tx), f32(ty), pn, ref_key, prior_arg, own) + ((shells,) if shells is not None else ())
    wrap = (lambda got: (got, None)) if rows and shells is None else (lambda got: got)
    s = _server()
    def _call(srv):
        if isinstance(srv, _Server):
            return srv.d2(mdl_mv, model, eul, x, y, img_r, img_i, corr_2d, *tail, keep=keep, corr_scale=0.5)
        ir_s = img_r if keep is None else img_r[:, keep]
        ii_s = img_i if keep is None else img_i[:, keep]
        c_s = (corr_2d if keep is None else corr_2d[:, keep]) * 0.5
        return srv.d2(mdl_mv, model, eul, x, y, ir_s, ii_s, c_s, *tail)
    try:
        if getattr(s, "guest", False):
            try:
                if model[0] not in s.held_models:
                    raise _NotHeld
                return wrap(_call(s))
            except _NotHeld:        # the model changed since the chip was picked: one of the rank's own
                _done(s)
                s = _server(own=True)
        try:
            return wrap(_call(s))
        except _ModelMiss:
            return wrap(_call(s))
    finally:
        _done(s)


def _resident_d2_multi2d(mdls_mvs, eul, cls_counts, x, y, img_r, img_i, corr, tx, ty, pn, geom, shared):
    """Batched multi-class 2D coarse diff2 [R, sum(cls_counts)] on the resident chip op."""
    import hashlib
    mdlX, mdlY, mdlInitY, maxR2_padded, padding_factor = geom
    nvox = mdlX * mdlY
    geom6 = (mdlX, mdlY, mdlInitY, maxR2_padded, padding_factor, nvox)
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    keep = _support(x, y, corr)
    if keep is not None:
        x, y = x[keep], y[keep]
        img_r, img_i, corr = (np.asarray(a).reshape(-1, a.shape[-1])[:, keep] for a in (img_r, img_i, corr))
    if shared:
        mgeom = (mdlX, mdlY, 0, mdlInitY, 0, maxR2_padded, padding_factor)
        mhashes = [repr(_model_key(mv, mgeom)) for mv in mdls_mvs]
        set_hex = hashlib.sha256("|".join(mhashes).encode()).hexdigest()[:32]
        cnt_hex = hashlib.sha256(np.asarray(cls_counts, np.int64).tobytes()).hexdigest()[:16]
        xy_hex = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()[:16]
        ref_key = "%s.%s.%s.%d.%s.%d" % (set_hex, cnt_hex, _eul_hex(eul), x.size, xy_hex, maxR2_padded)
    else:
        ref_key = None
    args = (mdls_mvs, geom6, cls_counts, eul, x, y, f32(img_r), f32(img_i), f32(corr) * 0.5,
            f32(tx), f32(ty), f32(pn), ref_key)
    s = _server(own=True)
    try:
        try:
            return s.d2_multi2d(*args)
        except _ModelMiss:
            return s.d2_multi2d(*args)
    finally:
        _done(s)


def _dense_diff2(t, mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv,
                 mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
                 padding_factor, imgX, imgY,
                 orientation_num, translation_num, image_size, tag):
    """The whole orientation x translation squared-difference matrix, flat [O*T] float32.

    This is the body of RELION's diff2_coarse_2D and, entry for entry, of diff2_fine_2D as well:
    the fine kernel differs only in which entries it is asked for and in the constant it adds.
    """
    if _RESIDENT and _BACKEND == "ttnn":
        row = lambda mv: np.frombuffer(mv, dtype=np.float32)[None]  # noqa: E731
        pix = np.arange(image_size)
        yi = pix // imgX
        return _resident_d2(mdl_mv, np.frombuffer(eul_mv, dtype=np.float32).reshape(orientation_num, 9),
                            (pix % imgX).astype(np.float32), np.where(yi > maxR, yi - imgY, yi).astype(np.float32),
                            row(re_mv), row(im_mv), row(corr_mv), row(tx_mv)[0], row(ty_mv)[0],
                            np.zeros(translation_num, np.int64),
                            (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR2_padded, padding_factor),
                            shared=tag == "C").T.reshape(-1)
    mdl = t.from_numpy(np.frombuffer(mdl_mv, dtype=np.float32).reshape(-1, 2).copy())
    eul = t.from_numpy(np.frombuffer(eul_mv, dtype=np.float32)
                       .reshape(orientation_num, 9).copy())
    tx = t.from_numpy(np.frombuffer(tx_mv, dtype=np.float32).copy())
    ty = t.from_numpy(np.frombuffer(ty_mv, dtype=np.float32).copy())
    img_r = t.from_numpy(np.frombuffer(re_mv, dtype=np.float32).copy())
    img_i = t.from_numpy(np.frombuffer(im_mv, dtype=np.float32).copy())
    w = t.from_numpy(np.frombuffer(corr_mv, dtype=np.float32).copy()) * 0.5

    pix = t.arange(image_size, dtype=t.int64)
    x = (pix % imgX).to(t.float32)
    yi = pix // imgX
    y = t.where(yi > maxR, yi - imgY, yi).to(t.float32)

    # The shift stack. A phase shift preserves magnitude, so this is the only place the
    # translations enter and it does not depend on the orientation.
    ph = x.unsqueeze(0) * tx.unsqueeze(1) + y.unsqueeze(0) * ty.unsqueeze(1)
    s, c = t.sin(ph), t.cos(ph)
    sh_r = c * img_r - s * img_i
    sh_i = c * img_i + s * img_r

    acc = np.empty(orientation_num * translation_num, dtype=np.float32)
    device = _BACKEND == "ttnn"
    if device:
        # |ref - sh|^2_w = |ref|^2_w + |sh|^2_w - 2 ref.(w sh). The two norms are cheap and stay
        # on the host in float64; only the O x T cross term goes to the chip.
        shw = t.cat([sh_r * w, sh_i * w], 1)
        sh2 = ((sh_r.double() ** 2 + sh_i.double() ** 2) * w.double()).sum(-1)
    chunk = _DEV_CHUNK if device else _ORI_CHUNK
    for o0 in range(0, orientation_num, chunk):
        o1 = min(o0 + chunk, orientation_num)
        ref_r, ref_i = _project(t, mdl, x, y, eul[o0:o1], mdlX, mdlY, mdlZ,
                                mdlInitY, mdlInitZ, maxR2_padded, padding_factor)
        if device:
            ref2 = ((ref_r.double() ** 2 + ref_i.double() ** 2) * w.double()).sum(-1)
            cross = _device_cross(t, t.cat([ref_r, ref_i], 1), shw).double()
            d2 = ref2.unsqueeze(1) + sh2.unsqueeze(0) - 2.0 * cross
        else:
            dr = ref_r.unsqueeze(1) - sh_r.unsqueeze(0)
            di = ref_i.unsqueeze(1) - sh_i.unsqueeze(0)
            d2 = ((dr * dr + di * di) * w).sum(-1)
        acc[o0 * translation_num:o1 * translation_num] = d2.reshape(-1).float().numpy()

    if _DUMP and _dumped[0] < _DUMP_N:
        _dumped[0] += 1
        np.savez("%s.%s.%d.%d.npz" % (_DUMP, tag, os.getpid(), _dumped[0]),
                 mdl=mdl.numpy(), eul=eul.numpy(), tx=tx.numpy(), ty=ty.numpy(),
                 img_r=img_r.numpy(), img_i=img_i.numpy(), w=w.numpy(),
                 diff2=acc,
                 geom=np.array([mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
                                padding_factor, imgX, imgY, orientation_num,
                                translation_num, image_size], dtype=np.int64))
    if _TRACE:
        import hashlib
        eh = hashlib.sha256(np.frombuffer(eul_mv, dtype=np.float32).tobytes()).hexdigest()[:16]
        mh = hashlib.sha256(np.frombuffer(mdl_mv, dtype=np.float32).tobytes()).hexdigest()[:16]
        with open("%s.%d" % (_TRACE, os.getpid()), "a") as fh:
            fh.write("%s %d %d %d %s %s\n"
                     % (tag, orientation_num, translation_num, image_size, eh, mh))
    return acc


def _model_key(mdl_mv, geom=None):
    """Cheap, collision-resistant identity for the model buffer (multi-class & low-pass safe).

    Samples 512 evenly spaced floats across the whole buffer PLUS 512 contiguous floats starting at
    the Fourier DC origin (where low-pass filtered InitialModel/Class3D/Class2D references concentrate
    their energy). Takes ~10 us and distinguishes classes even under --ini_high 60.
    """
    a = np.frombuffer(mdl_mv, dtype=np.float32)
    n = len(a)
    stride = max(1, n // 512)
    if geom is not None and len(geom) >= 5:
        mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ = geom[:5]
        idx0 = 2 * ((((-mdlInitZ) * mdlY if mdlZ > 0 else 0) - mdlInitY) * mdlX)
        c0 = max(0, min(idx0, max(0, n - 512)))
        ztag = mdlZ
    else:
        c0 = max(0, (n // 2) - 256)
        ztag = -1
    return (n, ztag, a[::stride][:512].tobytes(), a[c0:c0 + 512].tobytes())


def _marshal(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, orientation_num):
    """The buffer traffic the device path does before any compute, and nothing else.

    The model is keyed, not copied: §2.1 of the design measured it byte-identical across every call
    in a process, so it uploads once per iteration and the per-call cost is the key.
    """
    return (_model_key(mdl_mv),
            np.frombuffer(eul_mv, dtype=np.float32).reshape(orientation_num, 9).copy(),
            np.frombuffer(tx_mv, dtype=np.float32).copy(),
            np.frombuffer(ty_mv, dtype=np.float32).copy(),
            np.frombuffer(re_mv, dtype=np.float32).copy(),
            np.frombuffer(im_mv, dtype=np.float32).copy(),
            np.frombuffer(corr_mv, dtype=np.float32).copy())


# TT_RELION_MIN_ORI=<n>: a coarse call that brings fewer than n orientations is declined, and so is the fine call
# that follows it on the same thread (RELION runs one particle per thread, coarse then fine). In a local search a
# particle brings a few hundred orientations of its own, a chip tile cannot be filled and RELION's own kernel is
# the faster one; the chips keep the global passes. 0 (the default) takes every call.
_MIN_ORI = int(os.environ.get("TT_RELION_MIN_ORI", "0"))


def _small(orientation_num=None):
    """True when this call stays with RELION's kernel. The coarse call decides, the fine call asks."""
    if not _MIN_ORI:
        return False
    if orientation_num is not None:
        _tl.small = orientation_num < _MIN_ORI
    if getattr(_tl, "small", False):
        _stats["declined_small"] = _stats.get("declined_small", 0) + 1
        return True
    return False


def diff2_coarse(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, out_mv,
                 mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
                 padding_factor, imgX, imgY,
                 orientation_num, translation_num, image_size):
    """runDiff2KernelCoarse, 3D reference and 2D data. Accumulates onto out_mv."""
    if _BACKEND in ("nullbase", "null"):
        if _BACKEND == "null":
            _marshal(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, orientation_num)
        _stats["declined"] += 1
        return False
    if _small(orientation_num):
        return False
    try:
        t0, c0 = time.time(), time.thread_time()    # bridge wall and CPU per call, summed over threads
        t = _torch()
        geom = (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY)
        out = np.frombuffer(out_mv, dtype=np.float32)
        if _BATCH > 1:              # [T, O], this thread's rows of the batch result; RELION's block is [O, T]
            acc = _collect(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, geom, orientation_num)
            _book("C_s", time.time() - t0)
            out = out.reshape(orientation_num, -1)
            out += acc.T
        else:
            acc = _dense_diff2(t, mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv,
                               *geom, orientation_num, translation_num, image_size, "C")
            _book("C_s", time.time() - t0)
            out += acc
        _book_cpu("C", c0)
        _stats["handled"] += 1
        return True
    except Exception as exc:                        # declining beats killing the refinement
        import traceback
        traceback.print_exc()
        print("tt_relion.relion: diff2_coarse declined: %r" % (exc,))
        _stats["declined"] += 1
        return False


# TT_RELION_CAND_WINDOW=<w>: the coarse pass hands RELION its candidates instead of the dense [O, T] block: the
# samples whose diff2 - log(pdf_orientation) - log(pdf_offset) lies within w of the particle's best. A sample
# outside the window weighs under exp(-w) of the best one, so with w = 40 it cannot reach RELION's significant
# set or move its sums at fp32. 0 (the default) declines, and RELION asks for the dense block.
_CAND_WINDOW = float(os.environ.get("TT_RELION_CAND_WINDOW", "0"))


def diff2_coarse_cand(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, lo_mv, lt_mv, idx_mv, val_mv,
                      mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
                      padding_factor, imgX, imgY,
                      orientation_num, translation_num, image_size):
    """The coarse pass in candidate form. lo [orientation_num] and lt [translation_num] are float32 -log priors
    (inf = excluded). Writes idx (uint64, orientation * translation_num + translation, ascending) and val (float32,
    diff2 + lo + lt minus the particle's best) for the samples within the window and returns (n, best), with best
    the float64 minimum of diff2 + lo + lt. Returns None when it declines (off, an unbatched backend, or more
    candidates than idx holds); RELION then runs the dense pass."""
    if _CAND_WINDOW <= 0 or _BATCH <= 1 or _BACKEND in ("nullbase", "null"):
        return None
    if _small(orientation_num):
        return None
    try:
        t0, c0 = time.time(), time.thread_time()
        geom = (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY)
        lo = np.frombuffer(lo_mv, dtype=np.float32)
        lt = np.frombuffer(lt_mv, dtype=np.float32)
        o, tr, dl, best = _collect(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, geom, orientation_num,
                                   prior=(lo, lt, _CAND_WINDOW))
        _book("C_s", time.time() - t0)
        idx = np.frombuffer(idx_mv, dtype=np.uint64)
        if len(o) > len(idx) or not np.isfinite(best):
            _book_cpu("C", c0)
            _stats["cand_declined"] = _stats.get("cand_declined", 0) + 1
            return None
        flat = o.astype(np.uint64) * np.uint64(translation_num) + tr.astype(np.uint64)
        k = np.argsort(flat, kind="stable")
        idx[:len(k)] = flat[k]
        np.frombuffer(val_mv, dtype=np.float32)[:len(k)] = dl[k]
        _book_cpu("C", c0)
        _stats["handled"] += 1
        _stats["cand"] = _stats.get("cand", 0) + len(k)
        _stats["cand_calls"] = c = _stats.get("cand_calls", 0) + 1
        if c % 1024 == 0:           # a run stopped from outside never prints the exit report
            print("tt_relion.relion: candidates pid %d calls %d declined %d mean %.1f of %d"
                  % (os.getpid(), c, _stats.get("cand_declined", 0), _stats["cand"] / c,
                     orientation_num * translation_num), flush=True)
        return len(k), float(best)
    except Exception as exc:                        # declining beats killing the refinement
        import traceback
        traceback.print_exc()
        print("tt_relion.relion: diff2_coarse_cand declined: %r" % (exc,))
        _stats["declined"] += 1
        return None


def diff2_fine(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv,
               rot_idx_mv, trans_idx_mv, out_mv,
               mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
               padding_factor, imgX, imgY, sum_init,
               orientation_num, translation_num, significant_num, image_size,
               job_num_count):
    """runDiff2KernelFine, 3D reference and 2D data. Accumulates onto out_mv.

    RELION's fine kernel is written as a list of jobs, each job one orientation and a run of at
    most D2F_CHUNK_REF3D consecutive translations, and it re-projects the reference once per job.
    The jobs tile [0, significant_num) exactly (makeJobsForDiff2Fine, acc_helper_functions_impl.h),
    so the job list is CUDA block geometry and carries no information the flat rot_idx/trans_idx
    pair does not. Projecting each distinct orientation once and reading the requested entries out
    of the orientation x requested-translation matrix is therefore the same answer with strictly
    less projection work.
    """
    if _SHAPE:
        rot_idx = np.frombuffer(rot_idx_mv, dtype=np.uint64)
        with open("%s.%d" % (_SHAPE, os.getpid()), "a") as fh:
            fh.write("F %d %d %d %d %d %d\n"
                     % (orientation_num, translation_num, significant_num, job_num_count,
                        image_size, len(np.unique(rot_idx))))
    if _BACKEND in ("nullbase", "null"):
        # Only has to cost what an entry-and-decline costs, so that the coarse arms differ in one term.
        _stats["fine_declined"] += 1
        return False
    if _small():
        return False
    try:
        t0, c0 = time.time(), time.thread_time()    # bridge wall and CPU per call, summed over threads
        t = _torch()
        geom = (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY)
        rot_idx = np.frombuffer(rot_idx_mv, dtype=np.uint64)
        # The fine pass asks for the children of the significant coarse samples: a handful of the oversampled
        # translations (8 of 148 at a global finer pass). Only those are scored, as in RELION's own kernel.
        trans, trans_idx = np.unique(np.frombuffer(trans_idx_mv, dtype=np.uint64), return_inverse=True)
        tx, ty = (np.frombuffer(mv, dtype=np.float32)[trans] for mv in (tx_mv, ty_mv))
        out = np.frombuffer(out_mv, dtype=np.float32)
        if _BATCH > 1:              # [T, O], this thread's rows of the batch result
            grid = _get_fine_grid(image_size, imgX, imgY) if _WAVG_FUSED and _OWN_DIRECT else None
            acc = _collect(mdl_mv, eul_mv, tx, ty, re_mv, im_mv, corr_mv, geom, orientation_num, shells=grid)
            if grid is not None:
                item, acc = acc, acc["out"]
                if item["rows"] is not None:
                    _keep_fine([item])
            _book("F_s", time.time() - t0)
            out += acc[trans_idx, rot_idx.astype(np.intp)] + np.float32(sum_init)
        else:
            acc = _dense_diff2(t, mdl_mv, eul_mv, tx, ty, re_mv, im_mv, corr_mv,
                               *geom, orientation_num, len(trans), image_size, "F")
            _book("F_s", time.time() - t0)
            out += acc[rot_idx * np.uint64(len(trans)) + trans_idx.astype(np.uint64)] + np.float32(sum_init)
        _book_cpu("F", c0)
        _stats["fine_handled"] += 1
        return True
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("tt_relion.relion: diff2_fine declined: %r" % (exc,))
        _stats["fine_declined"] += 1
        return False


# TT_RELION_WAVG=<n>: the wavg sums of iterations whose current image size is at least n run on a chip (1 = every
# iteration, unset or 0 = none). A request costs the chip ~0.4-0.5 ms per live orientation whatever the image, RELION's
# loops cost the host by the pixel: at size 258 (late local, 15 orientations a particle) the chip is 5x cheaper, at
# size 106 (global search, 190 orientations) 8x dearer (results/lsum/arm_w2.txt).
_WAVG = int(os.environ.get("TT_RELION_WAVG", "") or 0)


def wavg_shells(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, w_mv, ctf_mv, ires_mv, parts_mv, xa_mv, aa_mv,
                mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY,
                significant_weight, weight_norm, part_scale, refs_ctf, orientation_num, translation_num, image_size,
                shells):
    """RELION's wavg kernel (3D reference, 2D data) for one particle, on a chip (TT_RELION_WAVG). RELION keeps only
    the shell sums of the three per-pixel outputs, so that is what the chip returns (Resident.wavg_shells), and they
    are handed back in RELION's per-pixel arrays: a shell's sum sits on the shell's first pixel, the float32 rounding
    of it on the second, zero on the rest, so RELION's own fold over the pixels of a shell reads the float64 sum.
    False (RELION runs its kernel) when off, when no chip of the rank holds the model, or on any failure.
    With TT_RELION_WAVG_FUSED the sums come from the shell rows of the particle's fine pass and no chip is asked."""
    on, fused = (bool(n) and 2 * (shells - 1) >= n for n in (_WAVG, _WAVG_FUSED))
    if not (on or fused) or _BACKEND in ("nullbase", "null"):
        return False
    try:
        import hashlib
        t0, c0 = time.time(), time.thread_time()
        O, T, P = orientation_num, translation_num, image_size
        w = np.frombuffer(w_mv, dtype=np.float32).reshape(O, T)
        w = np.where(w >= np.float32(significant_weight), w, 0).astype(np.float64) / weight_norm
        o = np.flatnonzero(w.any(1))
        ires = np.frombuffer(ires_mv, dtype=np.int32)
        outs = [np.frombuffer(mv, dtype=np.float32) for mv in (parts_mv, xa_mv, aa_mv)]
        if not len(o):
            for a in outs:
                a[:] = 0
            return True
        if fused:
            _fine_grid.setdefault((P, imgX, imgY), (ires.copy(), shells))
        f32 = np.float32
        key = (P, shells, imgX, imgY, maxR, hash(ires.tobytes()))
        with _lock:
            grid = _wavg_grid.get(key)
        if grid is None:                                         # per pixel grid, not per particle: 0.8 ms of numpy
            p = np.arange(P)
            x, iy = p % imgX, p // imgX
            y = np.where((iy > maxR) & (iy >= imgY - maxR), iy - imgY, iy)
            pix = np.flatnonzero(ires > -1)
            first = np.full(shells, -1)
            first[ires[pix][::-1]] = pix[::-1]
            second = np.full(shells, -1)
            rest = pix[first[ires[pix]] != pix]
            second[ires[rest][::-1]] = rest[::-1]
            grid = (x.astype(f32), y.astype(f32), ires.astype(f32), first, second)
            with _lock:
                _wavg_grid[key] = grid
        x, y, iresf, first, second = grid
        g = np.frombuffer(ctf_mv, dtype=f32) if refs_ctf else np.full(P, part_scale, f32)
        eul = np.frombuffer(eul_mv, dtype=f32).reshape(O, 9)
        got = None
        if fused:
            with _lock:
                fine = _fine_kept.pop(eul.tobytes(), None)
            why = []
            got = fine and _wavg_fused(fine, w, g, ires, shells, np.frombuffer(re_mv, dtype=f32), np.frombuffer(im_mv, dtype=f32),
                                       np.frombuffer(tx_mv, dtype=f32), np.frombuffer(ty_mv, dtype=f32), why,
                                       ref0=_origin_voxel(mdl_mv, mdlX, mdlY, mdlInitY, mdlInitZ))
            k = "wavg_fused" if got is not None else "wavg_unfused_" + (why[0] if why else "nofine")
            _stats[k] = n = _stats.get(k, 0) + 1
            if n & (n - 1) == 0:
                print("tt_relion.relion: wavg pid %d %s" % (os.getpid(), {k: v for k, v in _stats.items() if k.startswith("wavg")}), flush=True)
        if got is None and not on:
            return False
        t = np.flatnonzero(w[o].any(0))
        mkey = hashlib.sha256(repr(_model_key(mdl_mv)).encode()).hexdigest()
        got = got if got is not None else _wavg_join((mkey, maxR2_padded) + key, x, y, iresf, shells,
                         (eul[o], np.frombuffer(re_mv, dtype=f32),
                          np.frombuffer(im_mv, dtype=f32), g, np.frombuffer(tx_mv, dtype=f32)[t],
                          np.frombuffer(ty_mv, dtype=f32)[t], w[o][:, t]))
        if got is None:
            _stats["wavg_declined"] = _stats.get("wavg_declined", 0) + 1
            return False
        for a, v in zip(outs, got):
            a[:] = 0
            has = first > -1
            assert not v[~has].any(), "a shell without a pixel has a sum"
            hi = v[has].astype(f32)
            a[first[has]] = hi
            two = second[has] > -1
            a[second[has][two]] = (v[has] - hi)[two].astype(f32)
        _book("W_s", time.time() - t0)
        _book_cpu("W", c0)
        _stats["wavg_handled"] = _stats.get("wavg_handled", 0) + 1
        return True
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("tt_relion.relion: wavg_shells declined: %r" % (exc,))
        _stats["wavg_declined"] = _stats.get("wavg_declined", 0) + 1
        return False


def _origin_voxel(mdl_mv, mdlX, mdlY, mdlInitY, mdlInitZ):
    """The reference at the Fourier origin: every projection's value at the pixel x = y = 0, whatever the
    orientation (the trilinear weights of the other seven voxels are 0 there)."""
    i = 2 * ((-mdlInitZ * mdlY - mdlInitY) * mdlX)
    v = np.frombuffer(mdl_mv, dtype=np.float32, count=2, offset=4 * i)
    return complex(float(v[0]), float(v[1]))


def _wavg_fused(fine, w, g, ires, shells, re, im, tx, ty, why=None, ref0=None):
    """A particle's wavg shell sums (parts, XA, AA), float64 [3, shells], from the shell rows of its own fine pass
    (fine: its _collect item), or None when that pass does not carry them.

    The fine pass scored X = Fimg / g with the weight c = Minvsigma2 g^2 / 2 per pixel, so a row is
    Minvsigma2 / 2 times RELION's wavg term |g ref - S_t Fimg|^2 summed over a shell, and Minvsigma2 is one number a
    shell. It carries them when: every weighted (orientation, translation) was scored there at the same translation;
    its image is this one over g; every pixel of a shell has c > 0 where |g| > 1e-8 and c = 0 where not (there the
    term is |Fimg|^2, added here); and c / g^2 is one number over a shell to 1e-5.

    The origin pixel is the exception to c > 0: RELION scores with Minvsigma2 = 0 there and puts the shell's value
    back for these sums (storeWeightedSums). Its term is the same for every orientation and translation, |g ref0 - Fimg|^2 with
    ref0 the model's origin voxel, and is added here."""
    from tt_cryo.refine.resident import Resident
    rows, c = fine["rows"], fine["w"].astype(np.float64)
    t = np.flatnonzero(w.any(0))
    where = {k: j for j, k in enumerate(zip(fine["tx"].tolist(), fine["ty"].tolist()))}
    at = [where.get(k) for k in zip(tx[t].tolist(), ty[t].tolist())]    # the fine pass's row of each weighted translation
    if None in at:
        why is None or why.append("trans")
        return None
    sh = ires > -1
    live = sh & (np.abs(g) > 1e-8)
    origin = bool(live[0] and c[0] == 0 and ref0 is not None)       # pixel 0 is x = y = 0
    if origin:
        live = live.copy()
        live[0] = False
    if (c[live] <= 0).any() or c[sh & ~live].any():
        why is None or why.append("ctf")
        return None
    gl, il = g[live].astype(np.float64), ires[live]
    if np.abs(fine["ir"][live] * gl - re[live]).max() > 1e-5 * np.abs(re[live]).max() or \
            np.abs(fine["ii"][live] * gl - im[live]).max() > 1e-5 * np.abs(im[live]).max():
        why is None or why.append("image")
        return None
    q = c[live] / (2 * gl * gl)                 # Minvsigma2 / 2 of the pixel's shell: what its row carries
    n = np.bincount(il, minlength=shells)
    half = np.where(n > 0, np.bincount(il, q, shells) / np.maximum(n, 1), 1)
    if (np.abs(q - half[il]) > 1e-5 * half[il]).any():
        why is None or why.append("minv")
        return None
    wf = np.zeros((w.shape[0], len(fine["tx"])))
    np.add.at(wf, (slice(None), at), w[:, t])
    x2 = re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2
    dead = sh & ~live
    parts, _, AA = Resident.wavg_rows(rows, wf, half, 0)
    if origin:
        dead[0] = False
        a0 = float(g[0]) * ref0
        parts[ires[0]] += abs(a0 - complex(float(re[0]), float(im[0]))) ** 2 * w.sum()
        AA[ires[0]] += abs(a0) ** 2 * w.sum()
    parts += np.bincount(ires[dead], x2[dead], shells) * w.sum()
    return parts, (AA + np.bincount(ires[sh], x2[sh], shells) * w.sum() - parts) / 2, AA


# TT_RELION_WAVG_FUSED=<n>: at image sizes of at least n the fine pass returns its sums by resolution shell as well
# (TT_RELION_OWN_DIRECT only) and the wavg sums are made from them on the host: no wavg request, no second projection.
# A particle whose fine pass does not carry them (_wavg_fused) goes the TT_RELION_WAVG way, or to RELION's kernel.
_WAVG_FUSED = int(os.environ.get("TT_RELION_WAVG_FUSED", "") or 0)
_SHELL_F32 = os.environ.get("TT_RELION_SHELL_F32", "1") not in ("", "0")
_native_wavg_fused = False  # set True by tt_bridge.cpp when it consumes (res, rows) natively
_native_wavg_fused_f32 = False  # set True by tt_bridge.cpp when it accepts float32 rows natively
_fine_grid = {}      # (image_size, imgX, imgY) -> (ires [P], shells), pre-populated or from first wavg call


def _get_fine_grid(P, imgX, imgY):
    """Return (ires [P], shells) matching RELION's 2D FFTW Mresol_fine, pre-populating on first fine batch
    so zero particles fall back to unfused chip wavg at the start of a new image size."""
    key = (P, imgX, imgY)
    g = _fine_grid.get(key)
    if g is not None:
        return g
    if _WAVG_FUSED > 0 and imgY > 0 and imgY % 2 == 0 and imgX == imgY // 2 + 1 and P == imgX * imgY and 2 * (imgX - 1) >= _WAVG_FUSED:
        iy = np.arange(imgY, dtype=np.int64)
        ip = np.where(iy < imgX, iy, iy - imgY)[:, None]
        jp = np.arange(imgX, dtype=np.int64)[None, :]
        r = np.floor(np.sqrt((ip * ip + jp * jp).astype(np.float64)) + 0.5).astype(np.int32)
        ires = np.where((r < imgX) & ~((jp == 0) & (ip < 0)), r, np.int32(-1)).reshape(P)
        g = _fine_grid.setdefault(key, (ires, imgX))
    return g
_fine_kept = {}      # a particle's orientation set (bytes) -> its fine pass's item, until its wavg takes it


def _keep_fine(items):
    """Keeps fine-pass items (eul, tx, ty, ir, ii, w, rows) for their particles' wavg, which finds them by orientations."""
    with _lock:
        for item in items:
            _fine_kept[item["eul"].tobytes()] = item
        while len(_fine_kept) > 1024:
            del _fine_kept[next(iter(_fine_kept))]
_wavg_grid = {}
_WAVG_BATCH = int(os.environ.get("TT_RELION_WAVG_BATCH", "32"))            # particles that close a chip wavg request
_WAVG_WAIT = float(os.environ.get("TT_RELION_WAVG_WAIT_MS", "100")) / 1e3   # or this long after its first particle
_wq = {}             # group (model, radius, pixel grid) -> the particles waiting for a request: [item, reply, event, error]
_wlead = set()       # the groups whose request is being gathered by a thread
_wcv = threading.Condition(threading.Lock())


def _wavg_join(group, x, y, ires, shells, item):
    """One particle's chip wavg, sent with the other particles of its group that arrive within _WAVG_WAIT (at most
    about _WAVG_BATCH): the first thread gathers and sends for all, the others wait for it. One request per
    particle drained the chip's staged replies 6,400 times an iteration and quadrupled the E step (lw1); a
    particle's sums do not depend on its company (every row is that particle's own). Returns float64 [3, shells],
    or None when the chip does not hold the model."""
    me = [item, None, threading.Event(), None]
    mine = None
    with _wcv:
        q = _wq.setdefault(group, [])
        q.append(me)
        if group not in _wlead:
            _wlead.add(group)
            end = time.time() + _WAVG_WAIT
            while len(q) < _WAVG_BATCH:
                left = end - time.time()
                if left <= 0:
                    break
                _wcv.wait(left)
            mine = q[:]
            del q[:]
            _wlead.discard(group)
        elif len(q) >= _WAVG_BATCH:
            _wcv.notify_all()
    if mine is None:
        me[2].wait()
    else:
        try:
            s = _server(own=True)
            try:
                got = s.wavg(group[0], group[1], x, y, ires, shells, [m[0] for m in mine])
            finally:
                _done(s)
            for k, m in enumerate(mine):
                m[1] = None if got is None else got[k]
            _stats["wavg_requests"] = _stats.get("wavg_requests", 0) + 1
        except Exception as exc:                                 # every waiter declines with the leader
            for m in mine:
                m[3] = exc
        finally:
            for m in mine:
                m[2].set()
    if me[3] is not None:
        raise me[3]
    return me[1]


def stats():
    return dict(_stats)


# ---- batch entry: one call per particle batch (the resident E-step's C++ call) ----

_lhscache = {}       # ref key -> the chip-layout split of that ref (_device_cross)
_refcache = {}       # (model key, euler hash) -> (ref_r, ref_i) for the shared coarse set


def _shared_refs(t, mdl_mv, eul, x, y, geom, keep=True):
    """Projections of the coarse orientation set, built once per iteration and reused by every batch.

    In a global pass every particle scores the same orientations against the same reference, so the
    projection is a property of the iteration, not of the particle.
    """
    import hashlib
    key = (_model_key(mdl_mv), hashlib.sha256(eul.numpy().tobytes()).digest(), x.shape[0])
    hit = _refcache.get(key) if keep else None      # a one-off set leaves the iteration's set in place
    if hit is None:
        mdl = t.from_numpy(np.frombuffer(mdl_mv, dtype=np.float32).reshape(-1, 2).copy())
        rr, ri = [], []
        for o0 in range(0, eul.shape[0], _DEV_CHUNK):
            a, b = _project(t, mdl, x, y, eul[o0:o0 + _DEV_CHUNK], *geom)
            rr.append(a), ri.append(b)
        ref_r, ref_i = t.cat(rr), t.cat(ri)
        a2 = (ref_r.double() ** 2 + ref_i.double() ** 2).T.contiguous()               # [P, O], |ref|^2
        hit = (ref_r, ref_i, a2, hashlib.sha256(repr(key).encode()).digest() if keep else None)
        if keep:
            _refcache.clear()                       # one iteration's set at a time
            _refcache[key] = hit
    return hit


def diff2_coarse_batch(mdl, eul, tx, ty, pn, img_r, img_i, corr,
                       mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
                       padding_factor, imgX, imgY, shared=True, prior=None, own=None, shells=None):
    """diff2 for N particles over one orientation set: float32 [R, O], one row per (particle, translation).

    prior = (lo [O], lt [R], window), -log of RELION's orientation and offset priors: the candidate form instead,
    (row, orientation, delta, best) for the samples within window of each particle's best (see _window).

    shared: the set is the iteration's (a global coarse pass), so its projections are kept for the next
    batch. A batch of particles with their own orientations passes the union of them and shared=False.

    own = [on_1 .. on_N] (resident chip op only): eul is the particles' own sets one after the other, and the result
    is the list of float32 [T_i, on_i] blocks, each particle scored on its own set alone. shells = (ires [P], S)
    with own: (blocks, rows), the sums by resolution shell as well (_Server.d2), rows None when they cannot be had.

    img_r/img_i/corr are [N, image_size]; tx, ty and pn are [R]: row r is particle pn[r] at its own offset
    (tx[r], ty[r]), so particles may bring different numbers of translations. eul is [O, 9]. The cross term is
    one product of [R, 2P] by [2P, O]; |ref|^2_w is one product of [N, P] by [P, O]; |shift|^2_w is a row
    norm. Entry for entry this equals N calls of diff2_coarse, which tests/test_batch.py checks.
    """
    image_size = img_r.shape[1]
    pn = np.asarray(pn, np.int64)
    rows_of = pn
    if _RESIDENT and _BACKEND == "ttnn":
        eul_np = np.ascontiguousarray(eul, dtype=np.float32).reshape(-1, 9)
        x_np, y_np, _ = _pixel_coords(image_size, imgX, imgY, maxR)
        args = (mdl, eul_np, x_np, y_np, img_r, img_i, corr, tx, ty, pn,
                (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR2_padded, padding_factor))
        if own is not None:
            return _resident_d2(*args, shared=False, prior=prior, own=own, shells=shells)
        got = _resident_d2(*args, shared=shared, prior=prior)
        if got is None:                         # more candidates than the segment holds: the dense matrix, cut here
            got = _window(_resident_d2(*args, shared=shared), prior[0], prior[1], pn, len(img_r), prior[2])
        return got
    t = _torch()
    eul = t.from_numpy(np.ascontiguousarray(eul, dtype=np.float32).reshape(-1, 9))
    pix = t.arange(image_size, dtype=t.int64)
    x = (pix % imgX).to(t.float32)
    yi = pix // imgX
    y = t.where(yi > maxR, yi - imgY, yi).to(t.float32)
    ref_r, ref_i, ref_a2, ref_key = _shared_refs(t, mdl, eul, x, y,
                                (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR2_padded, padding_factor), shared)
    pn = t.from_numpy(pn)
    w = t.from_numpy(np.asarray(corr, np.float32)) * 0.5                      # [N, P]
    ir, ii = t.from_numpy(np.asarray(img_r, np.float32))[pn], t.from_numpy(np.asarray(img_i, np.float32))[pn]
    ph = (x[None] * t.from_numpy(np.asarray(tx, np.float32))[:, None]
          + y[None] * t.from_numpy(np.asarray(ty, np.float32))[:, None])              # [R, P]
    s, c = t.sin(ph), t.cos(ph)
    sh_r = c * ir - s * ii
    sh_i = c * ii + s * ir
    wd = w.double()
    sh2 = ((sh_r.double() ** 2 + sh_i.double() ** 2) * wd[pn]).sum(-1)                # [R]
    ref2 = (wd @ ref_a2)[pn]                                                          # [R, O]
    shw = t.cat([sh_r * w[pn], sh_i * w[pn]], -1)                                     # [R, 2P]
    refc = t.cat([ref_r, ref_i], 1)                                                   # [O, 2P]
    if _BACKEND == "ttnn":
        cross = _device_cross(t, refc, shw, ref_key).double()                         # [O, R]
    else:
        cross = (refc.double() @ shw.double().T)
    d = (ref2 + sh2[:, None] - 2.0 * cross.T).float().numpy()
    return d if prior is None else _window(d, prior[0], prior[1], rows_of, len(img_r), prior[2])


def diff2_coarse_multi2d_batch(mdls, eul, cls_counts, tx, ty, pn, img_r, img_i, corr,
                               mdlX, mdlY, mdlInitY, maxR, maxR2_padded,
                               padding_factor, imgX, imgY, shared=True):
    """Batched multi-class 2D coarse diff2 for N particles across K 2D classes: float32 [R, sum(cls_counts)].

    mdls: sequence of K memoryviews/arrays, each float32 [mdlX * mdlY, 2].
    eul: float32 [O_total, 9] concatenated across classes; cls_counts: [O_0, ..., O_{K-1}].
    Entry for entry, columns for class k match diff2_coarse_batch on mdls[k].
    """
    t = _torch()
    image_size = img_r.shape[1]
    pn = np.asarray(pn, np.int64)
    eul_np = np.ascontiguousarray(eul, dtype=np.float32).reshape(-1, 9)
    counts = [int(c) for c in cls_counts]
    pix = np.arange(image_size, dtype=np.int64)
    x_np = (pix % imgX).astype(np.float32)
    yi = pix // imgX
    y_np = np.where(yi > maxR, yi - imgY, yi).astype(np.float32)
    if _RESIDENT and _BACKEND == "ttnn":
        return _resident_d2_multi2d(
            mdls, eul_np, counts, x_np, y_np, img_r, img_i, corr, tx, ty, pn,
            (mdlX, mdlY, mdlInitY, maxR2_padded, padding_factor), shared=shared,
        )
    from .fast_ops import project_2d_multi_host
    mdls_np = [np.frombuffer(m, dtype=np.float32).reshape(-1, 2) if isinstance(m, memoryview) else np.asarray(m, np.float32).reshape(-1, 2) for m in mdls]
    ref_r_np, ref_i_np = project_2d_multi_host(
        mdls_np, eul_np, counts, x_np, y_np, mdlX, mdlY, mdlInitY, maxR2_padded, padding_factor,
    )
    ref_r = t.from_numpy(ref_r_np)
    ref_i = t.from_numpy(ref_i_np)
    ref_a2 = (ref_r.double() ** 2 + ref_i.double() ** 2).T                            # [P, O_total]
    x = t.from_numpy(x_np)
    y = t.from_numpy(y_np)
    pn_t = t.from_numpy(pn)
    w = t.from_numpy(np.asarray(corr, np.float32)) * 0.5                              # [N, P]
    ir, ii = t.from_numpy(np.asarray(img_r, np.float32))[pn_t], t.from_numpy(np.asarray(img_i, np.float32))[pn_t]
    ph = (x[None] * t.from_numpy(np.asarray(tx, np.float32))[:, None]
          + y[None] * t.from_numpy(np.asarray(ty, np.float32))[:, None])              # [R, P]
    s, c = t.sin(ph), t.cos(ph)
    sh_r = c * ir - s * ii
    sh_i = c * ii + s * ir
    wd = w.double()
    sh2 = ((sh_r.double() ** 2 + sh_i.double() ** 2) * wd[pn_t]).sum(-1)              # [R]
    ref2 = (wd @ ref_a2)[pn_t]                                                        # [R, O_total]
    shw = t.cat([sh_r * w[pn_t], sh_i * w[pn_t]], -1)                                 # [R, 2P]
    refc = t.cat([ref_r, ref_i], 1)                                                   # [O_total, 2P]
    cross = refc.double() @ shw.double().T                                            # [O_total, R]
    return (ref2 + sh2[:, None] - 2.0 * cross.T).float().numpy()


# TT_RELION_BATCH=<n>: coarse and fine calls from RELION's --j threads on the same model and image size are
# grouped, up to n at a time, into one diff2_coarse_batch. Particles that share an orientation set (a global
# coarse pass) score it once; particles with their own sets (local searches, the fine pass) score the union and
# each takes its own block. A thread that finds no partner within TT_RELION_BATCH_WAIT_MS runs the batch it
# has, so a lone particle (the last of a rank's range) never stalls.
# TT_RELION_RESIDENT=1: on ttnn a call or batch goes to the chip as raw operands (tt_relion/resident.py) instead
# of host-built split products. Off until its chip parity is recorded.
_RESIDENT = os.environ.get("TT_RELION_RESIDENT", "") not in ("", "0")
_BATCH = int(os.environ.get("TT_RELION_BATCH", "0"))
_BATCH_WAIT = float(os.environ.get("TT_RELION_BATCH_WAIT_MS", "20")) / 1e3
# TT_RELION_BATCH_ROWS=<n>: also cut a batch once its particles bring n (particle, translation) rows. The chip
# scores rows in tiles of 512, so 512 (or a multiple) fills the tile whatever each particle's translation count is.
# A batch that would open another tile and leave it more than a quarter of the batch empty is trimmed to whole
# tiles: 14 particles of 37 rows are 518 rows, two tiles for the price of one particle; 13 go now, one waits.
# TT_RELION_OWN_ROWS=<n>: the rows cut for particles that bring their own orientation sets (the fine pass, local
# searches). Such a batch scores the union of its sets for every row, so its product grows with the square of the
# batch while a shared set grows linearly. Unset or 0: the same cut as TT_RELION_BATCH_ROWS.
_BATCH_ROWS = int(os.environ.get("TT_RELION_BATCH_ROWS", "0"))
_OWN_ROWS = int(os.environ.get("TT_RELION_OWN_ROWS", "0"))
_TILE_ROWS = 512


# TT_RELION_OWN_FORM=1: a batch of particles with their own orientation sets goes to the chip as one small product
# per particle instead (Resident.d2_own), each particle against its own set alone.
# TT_RELION_OWN_FORM=<n> (n >= 2): auto-gate d2_own when the union has >= n orientations, >= 2 particles, padded
# per-particle width On <= 1024 (well inside OCH=4096), and len(batch) * On <= 2 * sum(on) (keeps small-union fine
# passes on d2 and moves large-union local/final coarse passes to d2_own). Off (0) by default.
# With TT_RELION_OWN_DIRECT=1 d2_own is one program over the batch's orientations with nothing padded per particle,
# so any non-zero TT_RELION_OWN_FORM sends every batch of own sets there.
_OWN_FORM = int(os.environ.get("TT_RELION_OWN_FORM", "0") or "0")
_OWN_DIRECT = os.environ.get("TT_RELION_OWN_DIRECT", "") not in ("", "0")
_OWN_CAND = os.environ.get("TT_RELION_OWN_CAND", "1") not in ("", "0")


def _use_own(batch, same):
    if not _OWN_FORM or same or not _RESIDENT or _BACKEND != "ttnn":
        return False
    if max(b["tx"].size for b in batch) > 512:
        return False
    if _OWN_FORM == 1 or _OWN_DIRECT:
        return True
    if len(batch) < 2:
        return False
    ons = [len(b["eul"]) for b in batch]
    o_sum = sum(ons)
    if o_sum < _OWN_FORM:
        return False
    o_max = max(ons)
    on_pad = -(-o_max // 32) * 32
    on_pad = on_pad if on_pad <= 256 else -(-on_pad // 256) * 256
    return on_pad <= 1024 and len(batch) * on_pad <= 2 * o_sum


def _shared(batch):
    """True when the batch's particles brought one orientation set: the iteration's, whose projections the chip keeps.
    A lone particle shows that only once a second particle has brought its set, which no local search does. Where the
    direct form takes own sets, such a particle is scored on its own set like the rest of its pass and not through
    the digit product of a shared set (0.38 to 0.65 s a batch in the 32-chip job against ~0.05 s). Sets above 1,024
    orientations stay shared: one direct program has not run wider than a full batch of local sets."""
    eh = batch[0]["eh"]
    if len(batch) > 1 or len(batch[0]["eul"]) > 1024 or not (_OWN_DIRECT and _use_own(batch, False)):
        return all(b["eh"] == eh for b in batch)
    return any(e[2] == eh for e in _sets["kept"])


# TT_RELION_NICE=<n>: a RELION --j thread lowers its own priority by n once it has been through a batch. The device
# server is a process of its own, started before that, so it and its operand threads keep theirs and get a core
# when they ask: the chip waits on the server's host work, RELION's threads lose only the slices the server takes.
# 0 (the default): off.
_NICE = int(os.environ.get("TT_RELION_NICE", "0"))
# TT_RELION_SERVER_CPUS=<taskset list, "0-15">: the device servers run on these cores only. With RLX_RANK_CPUS (rank.sh)
# keeping RELION's threads off them, a server never queues behind ranks x --j threads for a core. Empty: no pinning.
_SERVER_CPUS = os.environ.get("TT_RELION_SERVER_CPUS", "")
_YIELD = float(os.environ.get("TT_RELION_YIELD_MS", "250")) / 1e3       # 0 = off
# TT_RELION_STAGE=1 (default): staged hand-over. A full batch does not wait for an idle chip: its leader writes it to
# a chip that still runs the batch before it (a second shared segment, the request in the server's pipe), so the
# server starts it the moment it has answered that one and no thread has to be woken in between. A batch that is not
# full still waits for an idle chip, so batches are no smaller than without it. Set 0 to turn off.
_STAGE = os.environ.get("TT_RELION_STAGE", "1") not in ("", "0")
# TT_RELION_STAGE_DUE=1: a batch that has waited out TT_RELION_BATCH_WAIT_MS is staged like a full one, so its leader
# stacks and writes it while the chip still runs the batch before it. Off: it waits for an idle chip, which then
# idles through the leader's work (33 ms a batch in the 8-chip arm y03_y250 against 69 ms of chip time).
_STAGE_DUE = os.environ.get("TT_RELION_STAGE_DUE", "") not in ("", "0")
_staging = [0]                      # leaders between a chip reserved and their batch sent to it
# Thread-seconds this rank's threads waited in the bridge, by where: stand (stood back for a leader), queue (queued
# until its batch was cut), chip (a leader with its batch collected, until a chip took it), wake (result in, thread
# not yet running). Printed with the batch line: what the threads did while a chip was idle.
_waits = {"stand": 0.0, "queue": 0.0, "chip": 0.0, "wake": 0.0}
# Chip-seconds this rank's chips stood idle, by why (_reserve): starve + lead + long, printed as idle_s.
_gaps = {"starve": 0.0, "lead": 0.0, "long": 0.0}
_calm = threading.Condition(threading.Lock())
# TT_RELION_PROFILE: one thread of the rank sleeps 5 ms at a time and books how much later than that it runs again,
# which is how long a thread that wants the interpreter lock (and a core) waits for it. Printed with the batch line
# as lock_ms = mean/max since the line before. All of a rank's --j threads share that one lock.
_lock_wait = [0.0, 0, 0.0]


def _lock_probe():
    while True:
        t = time.perf_counter()
        time.sleep(0.005)
        d = time.perf_counter() - t - 0.005
        _lock_wait[:] = [_lock_wait[0] + d, _lock_wait[1] + 1, max(_lock_wait[2], d)]


def _lock_ms():
    s, n, m = _lock_wait
    _lock_wait[:] = [0.0, 0, 0.0]
    return "%.2f/%.1f" % (1e3 * s / max(n, 1), 1e3 * m)


if os.environ.get("TT_RELION_PROFILE"):
    threading.Thread(target=_lock_probe, daemon=True).start()


def _stage(d):
    with _calm:
        _staging[0] += d
        if d < 0:
            _calm.notify_all()


def _staged():
    """This leader's batch is with the server, or failed: the threads that stood back go on."""
    t_res = _tl.__dict__.pop("t_res", None)
    if t_res is not None:
        with _cpu_lock:
            _gaps["lead"] += time.time() - t_res
    if _tl.__dict__.pop("staging", None):
        _stage(-1)


def _stand_back():
    """A thread whose Python work can wait (its result is in, or it brings a new particle) lets a leader that has a
    chip reserved send its batch first, for at most TT_RELION_YIELD_MS. The chip idles until that batch is out, and
    the leader needs the interpreter lock ~30 times for it: behind the ~57 threads of the batch that just came back
    it took ~150 ms for 15 ms of work (arm ch5)."""
    if _YIELD > 0 and _staging[0]:
        t0 = time.time()
        end = t0 + _YIELD
        with _calm:
            while _staging[0] > 0 and time.time() < end:
                _calm.wait(end - time.time())
            _waits["stand"] += time.time() - t0


_SWITCH_MS = float(os.environ.get("TT_RELION_SWITCH_MS", "0"))
if _SWITCH_MS > 0:          # how long a thread may keep the interpreter lock while another asks (CPython: 5 ms)
    sys.setswitchinterval(_SWITCH_MS / 1e3)


def _be_nice():
    if _NICE > 0 and _srv and not getattr(_tl, "niced", False):
        _tl.niced = True
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), _NICE)     # Linux: this thread alone
        except OSError:
            pass


def _take(q):
    """How many particles from the head of the queue make the next batch, and whether that batch is full."""
    n, rows, cum, full = 0, 0, [], False
    own = _OWN_ROWS and len(q) > 1 and q[0].get("eh") != q[1].get("eh")
    cap = _OWN_ROWS if own else _BATCH_ROWS
    for it in q[:_BATCH]:
        if n and cap and rows + it["tx"].size > cap:
            full = True
            break
        rows += it["tx"].size
        n += 1
        cum.append(rows)
    full = full or n >= _BATCH or bool(cap) and rows >= cap
    if cap and rows > _TILE_ROWS:
        whole = rows // _TILE_ROWS * _TILE_ROWS
        if rows < 0.75 * (whole + _TILE_ROWS):
            m = sum(1 for c in cum if c <= whole)
            if m:
                return m, full
    return n, full
_groups = {}
# Who wakes whom. A waiting particle sleeps on a condition of its own and is woken only for its result or to take the
# lead; only the leaders, one a group, sleep on _gcv, where each arrival wakes them. With one condition for all, every
# arrival woke every waiter (190 threads at --j 192) and the leader stacked its batch behind them: 42 ms instead of
# 1.2 ms for a 58-particle batch on an idle host, with the chip reserved and idle meanwhile.
_glock = threading.RLock()
_gcv = threading.Condition(_glock)
_cpu = {"C": 0.0, "F": 0.0, "W": 0.0}         # CPU seconds this rank's threads spent inside the bridge, by pass
_cpu_lock = threading.Lock()


def _book_cpu(k, c0):
    with _cpu_lock:
        _cpu[k] += time.thread_time() - c0


_sets = {"kept": [], "new": []}     # orientation sets (eul, lo, digest): the ones seen again, the ones seen once


def _bits(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def _orient(eul_mv, orientation_num, lo):
    """-> (eul [O, 9], lo [O] or None, digest of both), never written to after. Every particle of a global pass
    brings the same set and priors (723 KB at 20,091 orientations): a set equal bit for bit to one seen before gives
    that one's arrays and digest back instead of being copied and hashed again."""
    import hashlib
    eul = np.frombuffer(eul_mv, dtype=np.float32).reshape(orientation_num, 9)
    lo = None if lo is None else np.ascontiguousarray(lo, np.float32)
    for tier in ("kept", "new"):
        for ent in list(_sets[tier]):
            if _bits(ent[0], eul) and (ent[1] is None) == (lo is None) and (lo is None or _bits(ent[1], lo)):
                if tier == "new":           # seen twice: sets that come once (a fine pass's) cannot push it out
                    with _lock:
                        _sets["new"] = [e for e in _sets["new"] if e is not ent]
                        _sets["kept"] = ([ent] + [e for e in _sets["kept"] if e is not ent])[:4]
                return ent
    eul = eul.copy()
    lo = None if lo is None else np.array(lo, np.float32)
    ent = (eul, lo, hashlib.sha256(eul.tobytes() + (b"" if lo is None else lo.tobytes())).digest())
    with _lock:
        _sets["new"] = ([ent] + _sets["new"])[:8]
    return ent


def _batch_line():
    """The rank's batch line, at batches 1, 2, 4, ... and then every 50."""
    n = _stats["batches"]
    if n % 50 and n & (n - 1):
        return
    # rank_cpu_s is the whole rank process (RELION's own per-particle work + the bridge), bridge_cpu_s the part spent
    # in here; calls counts coarse and fine calls done so far. A chip waits for its next batch through lead_s - rt_s
    # (the leader stacking the batch and copying it to the server, copy_s of it) and share_s (handing the results
    # out); rt_s is the server's own time. lead_cpu_s is the leader thread's own CPU from the cut to the hand-out:
    # what is left of lead_s - rt_s + share_s after it is the leader waiting for the interpreter lock or for a core,
    # not working. wait_s = stand + queue + chip + wake (_waits), idle_s = starve + lead + long (_gaps).
    print(f"tt_relion: batches={_stats['batches']} particles="
          f"{_stats['batched']} mean={_stats['batched'] / _stats['batches']:.2f} "
          f"calls={_stats['handled']}+{_stats['fine_handled']} "
          f"rank_cpu_s={time.process_time():.1f} bridge_cpu_s={_cpu['C']:.1f}+{_cpu['F']:.1f} "
          f"lead_s={_stats['lead_s']:.1f} share_s={_stats['share_s']:.1f} "
          f"copy_s={sum(s_.c.get('copy_s', 0) for s_ in _srv):.1f} "
          f"lock_s={sum(s_.c.get('lock_s', 0) for s_ in _srv):.1f} "
          f"rt_s={sum(s_.c.get('rt_s', 0) for s_ in _srv):.1f} "
          f"lead_cpu_s={_stats['lead_cpu_s']:.1f} "
          f"wait_s={_waits['stand']:.1f}+{_waits['queue']:.1f}+{_waits['chip']:.1f}+{_waits['wake']:.1f} "
          f"idle_s={_gaps['starve']:.1f}+{_gaps['lead']:.1f}+{_gaps['long']:.1f} "
          f"lock_ms={_lock_ms()}",
          file=sys.stderr, flush=True)


def _collect(mdl_mv, eul_mv, tx_mv, ty_mv, re_mv, im_mv, corr_mv, geom, orientation_num, prior=None, shells=None):
    """Queue this particle with its group. One waiter at a time collects a batch; it hands the lead on when it
    cuts the batch, so batches run side by side on a rank's chips and the queue fills behind a busy chip.

    prior = (lo [O], lt [T], window): the candidate form. The particle then gets (orientation int32, translation
    int32, delta float32, best) for its samples within window of its best instead of its [T, O] rows.

    shells = (ires [P], S), the pixel grid's resolution shells: the particle gets its item back, "out" as above and
    "rows" float64 [O, T + 1, S], the same sums by shell (None when its batch could not have them)."""
    _stand_back()
    eul, lo, eh = _orient(eul_mv, orientation_num, None if prior is None else prior[0])
    key = (_model_key(mdl_mv, geom), geom, None if prior is None else float(prior[2]), shells is not None)
    lt = None if prior is None else np.array(prior[1], np.float32)
    item = {"eul": eul, "eh": eh, "lo": lo, "lt": lt,
            "tx": np.frombuffer(tx_mv, dtype=np.float32).copy(),
            "ty": np.frombuffer(ty_mv, dtype=np.float32).copy(),
            "ir": np.frombuffer(re_mv, dtype=np.float32).copy(),
            "ii": np.frombuffer(im_mv, dtype=np.float32).copy(),
            "w": np.frombuffer(corr_mv, dtype=np.float32).copy(), "out": None, "rows": None, "err": None, "cut": False,
            "cv": threading.Condition(_glock), "leads": False, "t_in": time.time()}
    with _glock:
        g = _groups.setdefault(key, {"q": [], "led": False})
        g["q"].append(item)
        if g["led"]:
            _gcv.notify_all()                       # its leader may have a full batch now
        while True:
            if item["out"] is not None or item["err"] is not None:
                if "t_out" in item:
                    _waits["wake"] += time.time() - item["t_out"]
                break
            if not g["led"] and not item["cut"]:
                g["led"] = item["leads"] = True
                deadline = time.time() + _BATCH_WAIT
                while not _take(g["q"])[1] and time.time() < deadline:
                    _gcv.wait(deadline - time.time())
                t_col = time.time()
                if _BACKEND == "ttnn" and _STAGE:   # until a chip is idle, or the batch is full and a chip can queue it
                    if _free is None:
                        _gcv.release()
                        try:
                            _done(_server())        # starts the rank's servers
                        finally:
                            _gcv.acquire()
                    s = _idle(_STAGE_DUE or _take(g["q"])[1])
                    waited, graces = False, 0
                    while s is None:
                        waited = True
                        _gcv.wait(0.05)
                        s = _idle(_STAGE_DUE or _take(g["q"])[1])
                        if (s is not None and waited and graces < 3 and not _take(g["q"])[1]
                                and len(g["q"]) < max(2, _BATCH // 4)):
                            graces += 1
                            grace = time.time() + min(_BATCH_WAIT, 0.025)
                            while not _take(g["q"])[1] and time.time() < grace:
                                _gcv.wait(grace - time.time())
                            s = _idle(_STAGE_DUE or _take(g["q"])[1])
                    _reserve(s)
                    _tl.reserved = s
                    if _YIELD > 0:
                        _tl.staging = True
                        _stage(1)
                elif _BACKEND == "ttnn":            # keep collecting until one of the rank's chips is idle
                    _gcv.release()
                    try:
                        _tl.reserved = _server()
                        if _YIELD > 0 and _RESIDENT:
                            _tl.staging = True
                            _stage(1)
                    finally:
                        _gcv.acquire()
                n = _take(g["q"])[0]
                batch = g["q"][:n]
                del g["q"][:n]
                t_cut = time.time()
                _waits["chip"] += t_cut - t_col
                for b in batch:
                    b["cut"] = True
                    _waits["queue"] += t_cut - b["t_in"]
                g["led"] = False                    # the next batch collects while this one runs:
                nxt = next((it for it in g["q"] if not it["leads"]), None)      # the first waiter takes the lead
                if nxt is not None:
                    nxt["cv"].notify()
                _gcv.release()
                try:
                    t_lead, c_lead = time.time(), time.thread_time()
                    same = _shared(batch)
                    st = lambda k: np.stack([b[k] for b in batch])  # noqa: E731
                    cat = lambda k: np.concatenate([b[k] for b in batch])  # noqa: E731
                    own = _use_own(batch, same)
                    cand = (prior is not None) and (same or (own and _OWN_CAND))
                    res = diff2_coarse_batch(mdl_mv, batch[0]["eul"] if same else cat("eul"), cat("tx"), cat("ty"),
                                             np.repeat(np.arange(len(batch)), [b["tx"].size for b in batch]),
                                             st("ir"), st("ii"), st("w"), *geom, shared=same,
                                             prior=(batch[0]["lo"] if same else cat("lo"), cat("lt"), prior[2]) if cand else None,
                                             own=[len(b["eul"]) for b in batch] if own else None,
                                             **({"shells": shells} if own and shells is not None else {}))
                    if own and shells is not None:
                        res, rows = res
                        for b, r in zip(batch, rows or ()):
                            b["rows"] = r
                    t_back = time.time()
                    r0 = o = 0
                    for i, b in enumerate(batch):
                        n_t, n_o = b["tx"].size, len(b["eul"])
                        if cand:                # rows come back in order: this particle's are one run
                            k0, k1 = np.searchsorted(res[0], [r0, r0 + n_t])
                            b["out"] = (res[1][k0:k1], res[0][k0:k1] - r0, res[2][k0:k1], float(res[3][i]))
                        else:
                            if own:
                                r = res[i]
                            else:
                                r = res[r0:r0 + n_t]
                                r = r if same else r[:, o:o + n_o]  # [T, O] view; its thread adds it in
                            if prior is not None:
                                w_ = _window(r, b["lo"], b["lt"], np.zeros(n_t, np.int64), 1, prior[2])
                                r = (w_[1], w_[0], w_[2], float(w_[3][0]))
                            b["out"] = r
                        r0, o = r0 + n_t, o + n_o
                    _stats["batches"] = _stats.get("batches", 0) + 1
                    _stats["batched"] = _stats.get("batched", 0) + len(batch)
                    _stats["lead_s"] = _stats.get("lead_s", 0.0) + t_back - t_lead
                    _stats["share_s"] = _stats.get("share_s", 0.0) + time.time() - t_back
                    _stats["lead_cpu_s"] = _stats.get("lead_cpu_s", 0.0) + time.thread_time() - c_lead
                    _batch_line()
                except Exception as exc:            # every particle of the batch declines
                    for b in batch:
                        b["err"] = exc
                finally:
                    _staged()                       # a net: the batch failed before it was sent
                    s = _tl.__dict__.pop("reserved", None)
                    if s is not None:               # the batch failed before it reached the chip
                        _done(s)
                    _gcv.acquire()
                    item["leads"] = False
                    t_out = time.time()
                    for b in batch:
                        if b is not item:
                            b["t_out"] = t_out
                            b["cv"].notify()
                    if not g["q"] and not g["led"] and _groups.get(key) is g:
                        del _groups[key]
            else:
                item["cv"].wait(1.0)                # woken for its result or to lead; the timeout is a net only
    _stand_back()
    _be_nice()
    if item["err"] is not None:
        raise item["err"]
    return item["out"] if shells is None else item


# TT_RELION_NATIVE (default 1): the hand-out runs in tt_bridge.cpp. RELION's --j threads queue their calls there and
# sleep on a native lock; a few threads of the bridge cut the batches, stack them and make one call a batch into
# native_batch, so a rank has a handful of threads in the interpreter instead of --j of them. With 72 threads a chip a
# Python leader held its reserved chip 61-65 ms a batch for 9.6 ms of work, the rest waiting to run again; on 8 chips
# the global iteration went from 10.4 to 8.2-8.7 chip-ms a particle with every particle's row unchanged
# (results/global2). Same batch rule (_take), same chip rule (_idle), same kernels. Off with the diagnostics that wrap
# the per-call entries, and with a bridge built before the hand-out (it never asks for native_config).
_NATIVE = os.environ.get("TT_RELION_NATIVE", "1") != "0"


def native_config():
    """-> (batch, wait_s, rows, own_rows, threads, min_ori, chips) for the bridge's hand-out, or None: the calls
    come through diff2_coarse / diff2_coarse_cand / diff2_fine one by one. chips: a batch waits for native_claim."""
    if (not _NATIVE or _BATCH <= 1 or _CHECK or _SHAPE or _DUMP or os.environ.get("TT_RELION_RECORD")
            or _BACKEND in ("nullbase", "null") or _BACKEND == "ttnn" and not (_STAGE and _RESIDENT)):
        return None
    chips = len(_srv) or len([c for c in os.environ.get("RLX_RANK_CHIPS", "").split(",") if c]) or 1
    return _BATCH, _BATCH_WAIT, _BATCH_ROWS, _OWN_ROWS, 2 * chips + 2, _MIN_ORI, int(_BACKEND == "ttnn")


def native_claim(full, peek):
    """A chip for this thread's next batch: idle, or for a full batch one with room behind the batch it runs.
    False: none now. peek: say so without booking it."""
    if _free is None:
        _done(_server())                # starts the rank's servers
    with _gcv:
        s = _idle(_STAGE_DUE or bool(full))
        if s is None or peek:
            return s is not None
        _reserve(s)
    _tl.reserved = s
    return True


def _use_own_counts(on, tn, same):
    """Fast equivalent of _use_own(batch, same) using on/tn int64 arrays directly (no per-particle dicts)."""
    if not _OWN_FORM or same or not _RESIDENT or _BACKEND != "ttnn":
        return False
    if int(tn.max()) > 512:
        return False
    if _OWN_FORM == 1 or _OWN_DIRECT:
        return True
    if len(tn) < 2:
        return False
    o_sum = int(on.sum())
    if o_sum < _OWN_FORM:
        return False
    o_max = int(on.max())
    on_pad = -(-o_max // 32) * 32
    on_pad = on_pad if on_pad <= 256 else -(-on_pad // 256) * 256
    return on_pad <= 1024 and len(tn) * on_pad <= 2 * o_sum


def native_batch(mdl_mv, geom, window, same, eul_mv, lo_mv, on_mv, tx_mv, ty_mv, lt_mv, tn_mv, ir_mv, ii_mv, w_mv,
                 fine, waits):
    """One batch the bridge cut and stacked. on [N] and tn [N]: orientations and translations each particle brought;
    eul and lo hold one set when the particles brought the same one bit for bit (same), else theirs one after the
    other. window None: -> the particles' float32 [tn_i, on_i] blocks. Else the candidate form over the batch's rows:
    (row int32 ascending, orientation int32, delta float32, best float64 [N]). The buffers are the bridge's and are
    reused: nothing here may keep a view of them. fine: how many of the particles are fine calls; waits: the
    threads' seconds so far in the queue, waiting for a chip and waking (_waits)."""
    t_lead, c_lead = time.time(), time.thread_time()
    try:
        f32 = lambda mv: np.frombuffer(mv, dtype=np.float32)  # noqa: E731
        on, tn = (np.frombuffer(mv, dtype=np.int64) for mv in (on_mv, tn_mv))
        n = len(tn)
        tx, ty = f32(tx_mv), f32(ty_mv)
        if same:
            eul, lo, eh = _orient(eul_mv, int(on[0]), None if window is None else f32(lo_mv))
            if n == 1 and int(on[0]) <= 1024 and _OWN_DIRECT and _use_own_counts(on, tn, False):
                same = any(e[2] == eh for e in _sets["kept"])
            else:
                same = True
        else:
            eul = f32(eul_mv).reshape(-1, 9)
            lo = None if window is None else f32(lo_mv)
        lt = None if window is None else f32(lt_mv)
        own = _use_own_counts(on, tn, same)
        cand = (window is not None) and (same or (own and _OWN_CAND))
        ir, ii, w = (f32(mv).reshape(n, -1) for mv in (ir_mv, ii_mv, w_mv))
        # a batch of fine calls on their own sets: the shell rows for the particles' wavg come with it (_wavg_fused)
        grid = _get_fine_grid(ir.shape[1], geom[8], geom[9]) if _WAVG_FUSED and _OWN_DIRECT and own and fine == n else None
        res = diff2_coarse_batch(mdl_mv, eul, tx, ty, np.repeat(np.arange(n, dtype=np.int64), tn), ir, ii, w, *geom,
                                 shared=same,
                                 prior=(lo, lt, window) if cand else None,
                                 own=on.tolist() if own else None, **({"shells": grid} if grid is not None else {}))
        native_rows = None
        if grid is not None:
            res, rows = res
            if _native_wavg_fused and rows is not None and not cand and window is None:
                native_rows = rows
            else:
                cuts_t = np.concatenate([[0], np.cumsum(tn)])
                cuts_o = np.concatenate([[0], np.cumsum(on)])
                _keep_fine([{"eul": (eul if same else eul[a:b]).copy(), "tx": tx[c:d].copy(), "ty": ty[c:d].copy(),
                             "ir": ir[i].copy(), "ii": ii[i].copy(), "w": w[i].copy(), "rows": r}
                            for i, (a, b, c, d, r) in enumerate(zip(cuts_o, cuts_o[1:], cuts_t, cuts_t[1:], rows or ()))])
        t_back = time.time()
        if not cand:
            if own and window is None:
                if not isinstance(res, list):
                    res = list(res)
            else:
                cuts_t = np.concatenate([[0], np.cumsum(tn)])
                cuts_o = np.concatenate([[0], np.cumsum(on)])
                if own:
                    res = list(res)
                elif same:
                    res = [res[a:b] for a, b in zip(cuts_t, cuts_t[1:])]
                else:
                    res = [res[a:b, c:d] for a, b, c, d in zip(cuts_t, cuts_t[1:], cuts_o, cuts_o[1:])]
                if window is not None:      # own sets: the window is cut per block here
                    ws = [_window(r, lo if len(on) == 1 else lo[c:d], lt[a:b], np.zeros(b - a, np.int64), 1, window)
                          for r, a, b, c, d in zip(res, cuts_t, cuts_t[1:], cuts_o, cuts_o[1:])]
                    res = (np.concatenate([w_[0] + np.int32(a) for w_, a in zip(ws, cuts_t)]),
                           np.concatenate([w_[1] for w_ in ws]), np.concatenate([w_[2] for w_ in ws]),
                           np.concatenate([w_[3] for w_ in ws]))
                else:
                    res = [np.asarray(r, np.float32) for r in res]
        if window is not None:
            res = (np.ascontiguousarray(res[0], np.int32), np.ascontiguousarray(res[1], np.int32),
                   np.ascontiguousarray(res[2], np.float32), np.ascontiguousarray(res[3], np.float64))
        with _cpu_lock:
            _stats["batches"] = _stats.get("batches", 0) + 1
            _stats["batched"] = _stats.get("batched", 0) + n
            _stats["handled"] += n - fine
            _stats["fine_handled"] += fine
            _stats["lead_s"] = _stats.get("lead_s", 0.0) + t_back - t_lead
            _stats["share_s"] = _stats.get("share_s", 0.0) + time.time() - t_back
            _stats["lead_cpu_s"] = _stats.get("lead_cpu_s", 0.0) + time.thread_time() - c_lead
            _waits["queue"], _waits["chip"], _waits["wake"] = waits
            _batch_line()
        return (res, native_rows) if native_rows is not None else res
    finally:
        _staged()                       # a net: the batch failed before it was sent
        s = _tl.__dict__.pop("reserved", None)
        if s is not None:               # the batch failed before it reached the chip
            _done(s)


def native_batch_multi2d(mdls_list, geom, eul_mv, cls_on_mv, tx_mv, ty_mv, tn_mv, ir_mv, ii_mv, w_mv, waits):
    """One multi-class 2D coarse batch cut and stacked by tt_bridge.cpp.

    mdls_list: list of K memoryviews, each float32 [mdlX * mdlY * 2].
    geom: (mdlX, mdlY, mdlInitY, maxR, maxR2_padded, pf, imgX, imgY).
    cls_on_mv: int64 [K], orientation count per class; eul_mv: float32 [sum(cls_on), 9].
    Returns a list of N contiguous float32 [tn_i, sum(cls_on)] arrays.
    """
    t_lead, c_lead = time.time(), time.thread_time()
    try:
        f32 = lambda mv: np.frombuffer(mv, dtype=np.float32)  # noqa: E731
        tn = np.frombuffer(tn_mv, dtype=np.int64)
        cls_on = np.frombuffer(cls_on_mv, dtype=np.int64)
        n = len(tn)
        cuts_t = np.concatenate([[0], np.cumsum(tn)])
        eul = f32(eul_mv).reshape(-1, 9).copy()
        tx, ty = f32(tx_mv), f32(ty_mv)
        ir, ii, w = (f32(mv).reshape(n, -1) for mv in (ir_mv, ii_mv, w_mv))
        res = diff2_coarse_multi2d_batch(
            mdls_list, eul, [int(v) for v in cls_on],
            tx, ty, np.repeat(np.arange(n), tn), ir, ii, w,
            *geom, shared=True,
        )
        t_back = time.time()
        blocks = [np.ascontiguousarray(res[a:b], np.float32) for a, b in zip(cuts_t, cuts_t[1:])]
        with _cpu_lock:
            _stats["batches"] = _stats.get("batches", 0) + 1
            _stats["batched"] = _stats.get("batched", 0) + n
            _stats["handled"] += n
            _stats["lead_s"] = _stats.get("lead_s", 0.0) + t_back - t_lead
            _stats["share_s"] = _stats.get("share_s", 0.0) + time.time() - t_back
            _stats["lead_cpu_s"] = _stats.get("lead_cpu_s", 0.0) + time.thread_time() - c_lead
            _waits["queue"], _waits["chip"], _waits["wake"] = waits
            _batch_line()
        return blocks
    finally:
        _staged()
        s = _tl.__dict__.pop("reserved", None)
        if s is not None:
            _done(s)


# TT_RELION_RECORD=<dir>: write the call stream for perf/rlx/bridge/replay.py (tt_relion/record.py).
if os.environ.get("TT_RELION_RECORD"):
    from . import record as _record
    diff2_coarse = _record.wrap("C", diff2_coarse, os.environ["TT_RELION_RECORD"])
    diff2_fine = _record.wrap("F", diff2_fine, os.environ["TT_RELION_RECORD"])
