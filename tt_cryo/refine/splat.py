"""Host side of the chip back-projection (kernels/splat_cube).

The volume lives on the chip as cubes of C^3 voxels (+1 halo on the upper faces), three exact integer sums a voxel.
A batch is a set of orientations and a set of images (fp32, rows y = -r..r of r + 1 pixels, two words a pixel). A
particle sends its shifted images A_t = (data gain) x image x phase_t (real, imag) once for each translation that
carries weight, and one image W = (data gain) x ctf (the weight, a zero word). An orientation is RELION's rotation
matrix, the particle's W and its terms (t, w_t): the cores form sum_t w_t A_t and (sum_t w_t) W themselves, so the
weighted image of an orientation is never built or sent. A pixel with W <= 0 adds nothing (zero it where RELION
drops the pixel). The cores also find each plane's pixels in their cubes, so the host sends HW words a half plane
and a unit normal a plane. At the end of an iteration the cores turn the sums into float64 and volume() lays the
cubes back into RELION's array.
"""
import ctypes
import os
import subprocess
import time
from pathlib import Path

import numpy as np

CUBE = 24
HW = 48                                                     # words of a half plane's header (reader.cpp)
TM = (HW - 21) // 2                                         # terms it holds; an orientation with more is sent as several planes


def planes(eul, pf, wpage, cnt, tpage, tw):
    """eul [O, 9] RELION's matrices (fp32), pf the padding factor, wpage [O] the first row of each orientation's W
    image, cnt [O] its number of terms, tpage / tw [sum cnt] each term's first image row and weight (<= 1)
    -> (hdr uint32 [2 P, HW], nrm uint32 [P, 3]), P >= O planes (the splat is linear in the terms, so an orientation
    with more than TM of them is several planes of the same matrix). Half plane 2 p is plane p where x' >= 0,
    2 p + 1 its mirror (x' > 0 after negation, values conjugated). hdr: a0[3], a1[3] = pf times the matrix's first
    two columns in Q40 (int64 as lo, hi), 1 / |a0[i]| as m 2^-e (the cores have no divide), the mirror flag, the W
    page, the number of terms + 256 s, then (page, weight in units of 2^-(31 + s)) a term; s <= 24 is the plane's own,
    so that its largest weight fills the word."""
    cnt = np.asarray(cnt, np.int64)
    pieces = -(-cnt // TM)
    o = np.repeat(np.arange(len(cnt)), pieces)              # the orientation of each plane
    first = np.repeat(np.cumsum(cnt) - cnt, pieces) + TM * (np.arange(len(o)) - np.repeat(np.cumsum(pieces) - pieces, pieces))
    T = np.minimum(TM, np.repeat(np.cumsum(cnt), pieces) - first)
    e = np.asarray(eul, np.float64).reshape(-1, 9)[o]
    a = np.rint(e[:, [0, 3, 6, 1, 4, 7]] * (pf * 2.0**40)).astype(np.int64)
    a = np.stack([a, -a], 1).reshape(-1, 6)
    hdr = np.zeros((len(a), HW), np.uint32)
    hdr[:, 0:12:2] = a & 0xffffffff
    hdr[:, 1:12:2] = (a >> 32) & 0xffffffff
    fr, ex = np.frexp(1.0 / np.maximum(1, np.abs(a[:, :3])))
    hdr[:, 12:15] = np.minimum(2.0**32 - 1, np.floor(fr * 2.0**32))
    hdr[:, 15:18] = 32 - ex
    hdr[1::2, 18] = 1
    hdr[:, 19] = np.repeat(np.asarray(wpage, np.int64)[o], 2)
    tpage, tw = np.asarray(tpage, np.int64), np.asarray(tw, np.float64)
    assert not len(tw) or tw.max() <= 1
    sh = np.clip(1 - np.frexp(np.maximum.reduceat(tw, first))[1], 0, 24) if len(first) else first
    hdr[:, 20] = np.repeat(T + 256 * sh, 2)
    for k in range(TM):
        has = T > k
        hdr[np.repeat(has, 2), 21 + 2 * k] = np.repeat(tpage[first[has] + k], 2)
        hdr[np.repeat(has, 2), 22 + 2 * k] = np.repeat(np.rint(tw[first[has] + k] * 2.0 ** (31 + sh[has])).astype(np.int64), 2)
    n = np.cross(e[:, [0, 3, 6]], e[:, [1, 4, 7]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return hdr, (np.rint(n * 2.0**30).astype(np.int64) & 0xffffffff).astype(np.uint32)


def nplanes(cnt):
    """Planes a batch with these term counts takes of a chip's capacity."""
    return int((-(-np.asarray(cnt, np.int64) // TM)).sum())


def cubes(r, pf=2, C=CUBE):
    """Origins (x, y, z) [n, 3] of every cube the half sphere x >= 0 of radius pf r touches."""
    nc = pf * r // C + 1
    g = np.array([(x, y, z) for x in range(nc) for y in range(-nc, nc) for z in range(-nc, nc)])
    near = np.where(g >= 0, g, -(g + 1)).astype(float)      # the corner nearest the origin, in cubes
    return g[(near**2).sum(1) <= (pf * r / C) ** 2] * C


def deal(org, ncores, C=CUBE):
    """Cubes to cores -> (table int32 [n, 4]: page, origin, grouped by core; per core its first entry and count; per
    core its cubes). Heaviest first to the lightest core, a cube's load taken as 1 / its distance from the origin
    (planes through the origin fill a shell of cubes evenly)."""
    org = np.asarray(org, np.int64)
    w = 1 / np.sqrt(((org / C + .5) ** 2).sum(1))
    mine, load = [[] for _ in range(ncores)], np.zeros(ncores)
    for j in np.argsort(-w, kind="stable"):
        k = int(np.argmin(load))
        load[k] += w[j]
        mine[k].append(int(j))
    flat = [j for m in mine for j in m]
    tab = np.concatenate([np.array(flat, np.int64)[:, None], org[flat]], 1).astype(np.int32)
    first = np.cumsum([0] + [len(m) for m in mine[:-1]])
    return tab, [(int(f), len(m)) for f, m in zip(first, mine)], mine


def volume(sums, org, shape, init, C=CUBE):
    """sums float64 [n, S^3 * 3] as the cores return them (voxel (z S + y) S + x of the cube at org[i]; real, imag,
    weight) -> [Z, Y, X, 3] in RELION's layout, voxel (x, y, z) at [z - init[0], y - init[1], x]. The halos are
    added to their neighbours here; what a cube holds beyond the array is zero (no pixel lands there)."""
    S = C + 1
    out = np.zeros((*shape, 3))
    for (x, y, z), c in zip(np.asarray(org), np.asarray(sums).reshape(-1, S, S, S, 3)):
        z0, y0 = int(z) - init[0], int(y) - init[1]
        a, b = (max(0, -z0), max(0, -y0)), (min(S, shape[0] - z0), min(S, shape[1] - y0), min(S, shape[2] - int(x)))
        if a[0] < b[0] and a[1] < b[1] and b[2] > 0:
            out[z0 + a[0]:z0 + b[0], y0 + a[1]:y0 + b[1], x:x + b[2]] += c[a[0]:b[0], a[1]:b[1], :b[2]]
    return out


def fields(O, K, n, r, bf16=False):
    """The 32-bit words of a "splat" request as (name, dtype, shape) in order: eul, the image of each orientation's
    W, its number of terms, each term's image and weight, then the n images."""
    rf = ("rows", np.uint32, (n, 2 * r + 1, r + 1)) if bf16 else ("rows", np.float32, (n, 2 * r + 1, r + 1, 2))
    return (("eul", np.float32, (O, 9)), ("wimg", np.int32, (O,)), ("cnt", np.int32, (O,)), ("timg", np.int32, (K,)),
            ("tw", np.float32, (K,)), rf)


def words(O, K, n, r, bf16=False):
    return sum(int(np.prod(shape)) for _, _, shape in fields(O, K, n, r, bf16=bf16))


def views(mem, O, K, n, r, bf16=False):
    """The request's arrays on its memory, in fields() order."""
    out, at = [], 0
    for _, dtype, shape in fields(O, K, n, r, bf16=bf16):
        out.append(np.ndarray(shape, dtype, mem, 4 * at))
        at += int(np.prod(shape))
    return out


def serve(vol, req, mem, make):
    """device_server's two ops on the request's shared memory `mem`. "splat", dims [O, K, n, r, pf, planes, images]
    (fields(); the last two are the chip's capacity): a batch into the resident volume. "splat_read", dims [Z, Y, X,
    init z, init y]: the volume as float64 [Z, Y, X, 3] into the segment, and the resident volume starts again from
    zero. vol is the Chip (or Host) so far; make(r, pf, planes, images) builds one on the first batch of a radius.
    Returns vol."""
    if req["op"] == "splat":
        O, K, n, r, pf, cap, icap = req["dims"]
        bf16 = bool(req.get("bf16"))
        if vol is None or (vol.r, vol.pf, getattr(vol, "bf16", False)) != (r, pf, bf16):
            if vol is not None and hasattr(vol, "close"):
                vol.close()
                vol = None
            vol = make(r, pf, cap, icap)
        vol.batch(*views(mem, O, K, n, r, bf16=bf16))
    elif req.get("compact"):
        hdr = np.ndarray((2,), np.int64, mem)
        if vol is None:
            hdr[:] = (0, 0)
        else:
            hdr[:] = (vol.C, len(vol.org))
            if req.get("bf16_read"):
                n_u16 = (vol.S**3 * 3 + 1) & ~1
                out = np.ndarray((len(vol.org), n_u16), np.uint16, mem, 16)
                if hasattr(vol, "read_cubes_bf16"):
                    out[:] = vol.read_cubes_bf16()
                else:
                    f32 = vol.read_cubes().astype(np.float32)
                    u32 = f32.view(np.uint32)
                    bf = ((u32 + np.uint32(0x7fff) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
                    out[:, :vol.S**3 * 3] = bf
                    if n_u16 > vol.S**3 * 3:
                        out[:, vol.S**3 * 3:] = 0
            elif req.get("f32"):
                out = np.ndarray((len(vol.org), vol.S**3 * 3), np.float32, mem, 16)
                if hasattr(vol, "read_cubes_f32"):
                    out[:] = vol.read_cubes_f32()
                else:
                    np.copyto(out, vol.read_cubes(), casting="unsafe")
            else:
                out = np.ndarray((len(vol.org), vol.S**3 * 3), np.float64, mem, 16)
                out[:] = vol.read_cubes()
    else:
        Z, Y, X, iz, iy = req["dims"]
        out = np.ndarray((Z, Y, X, 3), np.float64, mem)
        out[:] = 0 if vol is None else vol.read((Z, Y, X), (iz, iy))
    return vol


class Host:
    """The chip's two programs on the host, from the kernel's own source (kernels/splat_cube/host.cpp): batch() is a
    batch of orientations into the resident volume, read() the volume as float64. For tests and the float64 gate."""

    def __init__(self, r, pf=2, C=CUBE, build=None):
        src = Path(__file__).resolve().parent.parent / "primitives" / "kernels" / "splat_cube"
        out = Path(build or Path.home() / ".cache" / "tt-cryo" / "host")     # never beside the sources: kdir hashes that directory
        out.mkdir(parents=True, exist_ok=True)
        so = out / "splat_cube_host.so"
        if not so.exists() or so.stat().st_mtime < max((src / f).stat().st_mtime for f in ("host.cpp", "reader.cpp")):
            subprocess.run(["g++", "-O2", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(src / "host.cpp"), "-o", str(so)], check=True)
        self.lib = ctypes.CDLL(str(so))
        assert self.lib.splat_cube_hw() == HW
        self.r, self.pf, self.C, self.S = r, pf, C, C + 1
        self.org = cubes(r, pf, C)
        self.tab = np.ascontiguousarray(deal(self.org, 1, C)[0])
        self.sums = np.zeros((len(self.org), self.S**3 * 9), np.uint32)

    def batch(self, eul, wimg, cnt, timg, tw, rows):
        """eul [O, 9] fp32; wimg [O], cnt [O], timg / tw [sum cnt] as planes() takes them, in images; rows fp32
        [n, 2 r + 1, r + 1, 2] the images (y = -r..r)."""
        R, W = 2 * self.r + 1, self.r + 1
        hdr, nrm = planes(eul, self.pf, np.asarray(wimg, np.int64) * R, cnt, np.asarray(timg, np.int64) * R, tw)
        rows = np.ascontiguousarray(rows, np.float32)
        assert rows.shape[1:] == (R, W, 2)
        p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        hdr, nrm = np.ascontiguousarray(hdr), np.ascontiguousarray(nrm)
        self.lib.splat_cube_batch(p(self.sums), p(self.tab), ctypes.c_uint32(len(self.org)), p(hdr), p(nrm), ctypes.c_uint32(len(hdr)),
                                  p(rows), ctypes.c_uint32(W), ctypes.c_uint32(self.S), ctypes.c_int32(self.r))

    def read_cubes(self):
        """Compact cube sums float64 [n_cubes, S^3 * 3]; the resident sums are zero afterwards."""
        out = np.zeros(self.sums.size // 3, np.uint64)
        self.lib.splat_cube_flt(self.sums.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(out.size))
        self.sums[:] = 0
        return out.view(np.float64).reshape(len(self.org), -1)

    def read(self, shape, init):
        """The volume in RELION's layout (volume()); the resident sums are zero afterwards."""
        return volume(self.read_cubes(), self.org, shape, init, self.C)


class Chip:
    """The two programs on a chip (kernels/splat_cube/reader.cpp, MODE 2 and 3), the interface of Host. The volume
    stays in the chip's DRAM from batch to batch; a batch holds up to `planes` planes (nplanes()) and `images` images
    (fewer cost no rebuild)."""

    def __init__(self, dev, r, pf=2, C=CUBE, planes=2048, images=1024, procs=2, acc64=None, bf16=None):
        import ttnn
        from tt_cryo.primitives import core_split

        from ..primitives.kdir import kernel_dir
        t_init0 = time.perf_counter()
        self.ttnn, self.dev, self.r, self.pf, self.C, self.S, self.O, self.I = ttnn, dev, r, pf, C, C + 1, planes, images
        if acc64 is None:
            acc64 = os.environ.get("TT_RELION_SPLAT_ACC64", "0") == "1"
        self.acc64 = bool(acc64)
        if bf16 is None:
            bf16 = os.environ.get("TT_RELION_SPLAT_BF16", "0") not in ("", "0")
        self.bf16 = bool(bf16)
        self._vw = 6 if self.acc64 else 9                   # uint32 words per voxel (24 B vs 36 B)
        g = dev.compute_with_storage_grid_size()
        ncores, self.grid, cg1, cg2, _, _ = core_split.split_work_to_cores(g, g.x * g.y, 0)
        self.cores = [(x, y) for group in (cg1, cg2) for cr in group.ranges()
                      for x in range(cr.start.x, cr.end.x + 1) for y in range(cr.start.y, cr.end.y + 1)]
        assert len(self.cores) == ncores
        self.org = cubes(r, pf, C)
        self.procs = procs                                  # 2: both dataflow processors of a tile, a cube each
        tab, self.share, _ = deal(self.org, ncores * procs, C)
        self.tab = self._put(tab.reshape(1, -1))
        self.vol = ttnn.allocate_tensor_on_device(
            ttnn.Shape([len(self.org), self.S**3 * self._vw]),
            ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        self.out = None
        self.head, self.norm = self._put(np.zeros((2 * planes, HW), np.uint32)), self._put(np.zeros((1, planes * 3), np.uint32))
        self._hdr = np.zeros((2 * planes, HW), np.uint32)
        self._nrm = np.zeros((1, planes * 3), np.uint32)
        self._prev_h = 0
        self._prev_m = 0
        self._img = None
        self._prev_n = 0
        self.src = str(kernel_dir("splat_cube") / "reader.cpp")
        self.t = (0.0, 0.0)                                 # the last batch's upload and run seconds
        self._pred = {}                                     # (mode, r, pf) -> recent per-unit durations for SYNC_SLEEP
        self.slept_s = 0.0
        self.sync_spin_s = 0.0
        self.prep_s = 0.0
        self.put_s = 0.0
        self.enq_s = 0.0
        self.read_s = 0.0
        self.init_s = 0.0
        self._inflight = None
        self._async = os.environ.get("TT_RELION_SPLAT_ASYNC", "1") not in ("", "0")
        pbytes = 4 if self.bf16 else 8
        row = ((self.r + 1) * pbytes + 127) & ~63           # a source's row in L1 (reader.cpp SB); a plane reads TM + 1 at once
        ob = int(self.tab.shape[-1]) * 4

        def _cb(i, page):
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=page)
            return ttnn.CBDescriptor(total_size=page, core_ranges=self.grid, format_descriptors=[fmt])

        self._cbs = [_cb(3, self.O * 12), _cb(4, ob)]
        for p in range(self.procs):
            self._cbs += [_cb(5 * p, self.S**3 * self._vw * 4), _cb(5 * p + 1, 2 * (TM + 1) * row), _cb(5 * p + 2, 2 * HW * 4)]
        self._ob = ob
        self._base_acc = (
            list(ttnn.TensorAccessorArgs(self.vol).get_compile_time_args()),
            list(ttnn.TensorAccessorArgs(self.head).get_compile_time_args()),
            list(ttnn.TensorAccessorArgs(self.norm).get_compile_time_args()),
            list(ttnn.TensorAccessorArgs(self.tab).get_compile_time_args()),
        )
        self._sec_acc_cache = {}
        self._cfg_descs = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
        self._run(6, 0, self.head)
        self.init_s = time.perf_counter() - t_init0

    def flush(self):
        """Wait for any in-flight async splat batch on CQ-0 and release its temporary device buffers."""
        inf = getattr(self, "_inflight", None)
        if inf is None:
            return
        self._inflight = None
        ev, img_t, t0, nh = inf
        try:
            sync_sleep = float(os.environ.get("TT_RELION_SYNC_SLEEP", "0"))
            pred_key = (2, self.r, self.pf)
            per = max(int(nh), 1)
            slept = 0.0
            if sync_sleep > 0.0:
                p = self._pred.get(pred_key)
                if p:
                    q = float(os.environ.get("TT_RELION_SYNC_QUANTILE", "0"))
                    sp = sorted(p)
                    est = sp[min(len(sp) - 1, max(0, int(q * (len(sp) - 1))))] if q > 0.0 else sp[0]
                    d = t0 + sync_sleep * est * per - time.perf_counter()
                    if d > 0.0003:
                        d = min(d, 4.0)
                        time.sleep(d)
                        slept = d
                        self.slept_s += d
            t_sync = time.perf_counter()
            if ev is not None:
                self.ttnn.event_synchronize(ev)
            else:
                self.ttnn.synchronize_device(self.dev)
            t1 = time.perf_counter()
            self.sync_spin_s += t1 - t_sync
            dt = t1 - t0
            if sync_sleep > 0.0:
                p = self._pred.setdefault(pred_key, None)
                if p is None:
                    self._pred[pred_key] = []
                elif slept > 0.0 and (t1 - t_sync) < 0.0005:
                    if p:
                        p.append(min(p) * 0.98)
                        p[:] = p[-8:]
                elif dt < 10.0 and (not p or (dt / per) < 4.0 * max(p)):
                    p.append(dt / per)
                    p[:] = p[-8:]
        finally:
            if img_t is not None:
                try:
                    self.ttnn.deallocate(img_t)
                except Exception:
                    pass

    def close(self):
        """Explicitly release device DRAM buffers before re-creating a larger volume or closing the device."""
        self.flush()
        for attr in ("vol", "out", "tab", "head", "norm"):
            t = getattr(self, attr, None)
            if t is not None:
                try:
                    self.ttnn.deallocate(t)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _put(self, a):
        import torch
        ttnn = self.ttnn
        return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a).view(np.int32)), dtype=ttnn.int32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)

    def _enqueue(self, mode, nh, second):
        ttnn = self.ttnn
        io = [self.vol, second, self.head, self.norm, self.tab]
        ob = self._ob
        sec_key = (mode, tuple(int(d) for d in second.shape), second.dtype, second.layout)
        sec_acc = self._sec_acc_cache.get(sec_key)
        if sec_acc is None:
            sec_acc = list(ttnn.TensorAccessorArgs(second).get_compile_time_args())
            self._sec_acc_cache[sec_key] = sec_acc
        a0, a2, a3, a4 = self._base_acc
        args = a0 + sec_acc + a2 + a3 + a4
        common = [t.buffer_address() for t in io]

        def kernel(p):                                      # processor p takes shares p, p + procs, ... and buffers 5 p ..
            rt = ttnn.RuntimeArgs()
            for (x, y), (first, n) in zip(self.cores, self.share[p::self.procs]):
                rt[x][y] = [first, n, nh]
            return ttnn.KernelDescriptor(
                kernel_source=self.src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.grid,
                compile_time_args=args + [self.S, 8, mode, self.r, self.O * 12, ob, 5 * p, int(self.acc64), int(self.bf16)], runtime_args=rt,
                common_runtime_args=common,
                config=self._cfg_descs[p])

        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kernel(p) for p in range(self.procs)], semaphores=[], cbs=self._cbs))

    def _run(self, mode, nh, second):
        ttnn = self.ttnn
        t0 = time.perf_counter()
        self._enqueue(mode, nh, second)
        self.enq_s += time.perf_counter() - t0
        sync_sleep = float(os.environ.get("TT_RELION_SYNC_SLEEP", "0"))
        pred_key = (mode, self.r, self.pf)
        per = max(int(nh), 1) if mode == 2 else 1
        slept = 0.0
        if sync_sleep > 0.0:
            p = self._pred.get(pred_key)
            if p:
                q = float(os.environ.get("TT_RELION_SYNC_QUANTILE", "0"))
                sp = sorted(p)
                est = sp[min(len(sp) - 1, max(0, int(q * (len(sp) - 1))))] if q > 0.0 else sp[0]
                d = t0 + sync_sleep * est * per - time.perf_counter()
                if d > 0.0003:
                    d = min(d, 4.0)
                    time.sleep(d)
                    slept = d
                    self.slept_s += d
        t_sync = time.perf_counter()
        ttnn.synchronize_device(self.dev)
        t1 = time.perf_counter()
        self.sync_spin_s += t1 - t_sync
        dt = t1 - t0
        if sync_sleep > 0.0:
            p = self._pred.setdefault(pred_key, None)
            if p is None:
                self._pred[pred_key] = []
            elif slept > 0.0 and (t1 - t_sync) < 0.0005:
                if p:
                    p.append(min(p) * 0.98)
                    p[:] = p[-8:]
            elif dt < 10.0 and (not p or (dt / per) < 4.0 * max(p)):
                p.append(dt / per)
                p[:] = p[-8:]

    def batch(self, eul, wimg, cnt, timg, tw, rows):
        """Host.batch's arguments; nplanes(cnt) <= planes and len(rows) <= images."""
        from .fast_ops import splat_planes_fast
        n, R, W = len(rows), 2 * self.r + 1, self.r + 1
        bf16 = getattr(self, "bf16", False)
        assert n <= self.I and (np.shape(rows)[1:] == (R, W) if (bf16 and rows.dtype == np.uint32) else np.shape(rows)[1:] == (R, W, 2))
        t0 = time.perf_counter()
        hdr, nrm = self._hdr, self._nrm
        n_pl = splat_planes_fast(eul, self.pf, wimg, cnt, R, timg, tw, hdr, nrm)
        if n_pl is not None:
            nh_new, nm_new = 2 * n_pl, 3 * n_pl
        else:
            h, m = planes(eul, self.pf, np.asarray(wimg, np.int64) * R, cnt, np.asarray(timg, np.int64) * R, tw)
            assert len(m) <= self.O
            nh_new, nm_new = len(h), m.size
            hdr[:nh_new] = h
            nrm[0, :nm_new] = m.reshape(-1)
        if nh_new < self._prev_h:
            hdr[nh_new:self._prev_h] = 0
        self._prev_h = nh_new
        if nm_new < self._prev_m:
            nrm[0, nm_new:self._prev_m] = 0
        self._prev_m = nm_new
        if bf16:
            if rows.dtype == np.uint32 and rows.ndim == 3:
                img_u32 = np.ascontiguousarray(rows, np.uint32).reshape(n * R, W)
            else:
                from .fast_ops import pack_f32_to_bf16_u32
                img_u32 = pack_f32_to_bf16_u32(rows).reshape(n * R, W)
        else:
            img_u32 = np.ascontiguousarray(rows, np.float32).reshape(n * R, W * 2).view(np.uint32)
        t_prep = time.perf_counter()
        self.prep_s = getattr(self, "prep_s", 0.0) + (t_prep - t0)
        self.flush()
        t_put0 = time.perf_counter()
        old_head, old_norm = self.head, self.norm
        self.head, self.norm, img_t = self._put(hdr), self._put(nrm), self._put(img_u32)
        if old_head is not None:
            self.ttnn.deallocate(old_head)
        if old_norm is not None:
            self.ttnn.deallocate(old_norm)
        t1 = time.perf_counter()
        self.put_s = getattr(self, "put_s", 0.0) + (t1 - t_put0)
        if getattr(self, "_async", False):
            self._enqueue(2, nh_new, img_t)
            ev = self.ttnn.record_event(self.dev, 0)
            self.enq_s = getattr(self, "enq_s", 0.0) + (time.perf_counter() - t1)
            self._inflight = (ev, img_t, t1, nh_new)
        else:
            try:
                self._run(2, nh_new, img_t)
            finally:
                self.ttnn.deallocate(img_t)
        self.t = (t1 - t0, time.perf_counter() - t1)

    def words(self):
        """The integer sums as they are on the chip, uint32 [cubes, S^3 * 9] (Host.sums)."""
        self.flush()
        return np.ascontiguousarray(self.ttnn.to_torch(self.vol).numpy()).view(np.uint32).reshape(len(self.org), -1)

    def read_cubes(self):
        """Compact cube sums float64 [n_cubes, S^3 * 3]; the resident sums are zero afterwards."""
        self.flush()
        out = self.ttnn.allocate_tensor_on_device(
            self.ttnn.Shape([len(self.org), self.S**3 * 6]),
            self.ttnn.int32, self.ttnn.ROW_MAJOR_LAYOUT, self.dev, self.ttnn.DRAM_MEMORY_CONFIG,
        )
        try:
            self._run(3, 0, out)
            arr = self.ttnn.to_torch(out).numpy()
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            return arr.view(np.float64).reshape(len(self.org), -1)
        finally:
            self.ttnn.deallocate(out)

    def read_cubes_f32(self):
        """Compact cube sums float32 [n_cubes, S^3 * 3]; halves D2H vs float64; resident sums zero afterwards."""
        self.flush()
        out = self.ttnn.allocate_tensor_on_device(
            self.ttnn.Shape([len(self.org), self.S**3 * 3]),
            self.ttnn.int32, self.ttnn.ROW_MAJOR_LAYOUT, self.dev, self.ttnn.DRAM_MEMORY_CONFIG,
        )
        try:
            t_r0 = time.perf_counter()
            self._run(4, 0, out)
            arr = self.ttnn.to_torch(out).numpy()
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            self.read_s += time.perf_counter() - t_r0
            return arr.view(np.float32).reshape(len(self.org), -1)
        finally:
            self.ttnn.deallocate(out)

    def read_cubes_bf16(self):
        """Compact cube sums bfloat16 uint16 [n_cubes, (S^3 * 3 + 1) & ~1]; 2x smaller D2H than f32; resident sums zero afterwards."""
        self.flush()
        n_u32 = (self.S**3 * 3 + 1) // 2
        out = self.ttnn.allocate_tensor_on_device(
            self.ttnn.Shape([len(self.org), n_u32]),
            self.ttnn.int32, self.ttnn.ROW_MAJOR_LAYOUT, self.dev, self.ttnn.DRAM_MEMORY_CONFIG,
        )
        try:
            t_r0 = time.perf_counter()
            self._run(5, 0, out)
            arr = self.ttnn.to_torch(out).numpy()
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            self.read_s += time.perf_counter() - t_r0
            return arr.view(np.uint16).reshape(len(self.org), n_u32 * 2)
        finally:
            self.ttnn.deallocate(out)

    def read(self, shape, init):
        """The volume in RELION's layout (volume()); the resident sums are zero afterwards."""
        return volume(self.read_cubes(), self.org, shape, init, self.C)
