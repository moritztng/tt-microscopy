// splat_cube: RELION's trilinear back-projection splat on a core, in integers (the RISC-V cores have no FPU).
// A core owns one cube of C^3 voxels (+1 halo on the upper faces) in L1, three sums per voxel, 96 bits each
// (uint32 lo, mid, hi; two's complement). A pixel is 10 words: the voxel of its lower corner inside the cube
// ((z * S + y) * S + x, S = C + 1), the fractions fx, fy, fz in Q30, and real, imag, weight as int64 (lo, hi).
// Corner weights are rounded to Q31 as perf/rlx/late/splat_bench.cpp fix_add does; products and sums are exact.
// This is the timing and parity screen: core j loads row j of CUBE, adds NR pages of PP pixels from PIX and stores
// the cube. MODE 1 reads only the first page and adds it NR times (the adds without the NoC reads).
// MODE 2 is the splat itself: the volume is the cube tensor, a core walks its share of the cubes and for each one
// takes the batch's half planes that pass it (near), finds their pixels in the cube (row), reads those runs of the
// plane's image rows from PIX, sums them with the plane's weights (blend) and adds the result (place + pixel).
#include <cstdint>

namespace splat_cube {
// acc[0..2] += g * (int64)(vhi:vlo), g <= 2^31
inline void add96(uint32_t* acc, uint32_t g, uint32_t vlo, uint32_t vhi) {
    const uint64_t lo = (uint64_t)g * vlo;
    int64_t mid;
    if (vhi == 0) {
        mid = (int64_t)(lo >> 32);
    } else if (vhi == 0xffffffffu) {
        mid = (int64_t)(lo >> 32) - (int64_t)g;
    } else {
        mid = (int64_t)(uint64_t)g * (int32_t)vhi + (int64_t)(lo >> 32);
    }
    const uint32_t t0 = (uint32_t)lo, t1 = (uint32_t)mid, t2 = (uint32_t)(mid >> 32);
    const uint32_t a0 = acc[0] + t0;
    const uint32_t c0 = a0 < t0;
    const uint32_t s1 = acc[1] + t1;
    const uint32_t a1 = s1 + c0;
    const uint32_t c1 = (s1 < t1) | (a1 < c0);
    acc[0] = a0; acc[1] = a1; acc[2] += t2 + c1;
}

// one pixel into the cube at `v` (9 words a voxel), S voxels a side
inline void pixel(uint32_t* v, const uint32_t* p, uint32_t S) {
    const uint32_t one = 1u << 30, fx = p[1], fy = p[2], fz = p[3];
    const uint32_t fx0 = one - fx, fy0 = one - fy, fz0 = one - fz;
    const uint32_t r0 = p[4], r1 = p[5], i0 = p[6], i1 = p[7], w0 = p[8], w1 = p[9];
    uint32_t* q = v + 9 * p[0];
    const uint32_t stride_y = 9 * S, stride_z = 9 * S * S;
    for (uint32_t dz = 0; dz < 2; ++dz) {
        const uint64_t fzv = dz ? fz : fz0;
        uint32_t* qz = q + dz * stride_z;
        for (uint32_t dy = 0; dy < 2; ++dy) {
            const uint64_t zy = (fzv * (dy ? fy : fy0) + (1u << 28)) >> 29;   // Q31
            uint32_t* c = qz + dy * stride_y;
            const uint32_t g0 = (uint32_t)((zy * fx0 + (1u << 29)) >> 30);   // Q31
            if (g0) {
                add96(c, g0, r0, r1);
                add96(c + 3, g0, i0, i1);
                add96(c + 6, g0, w0, w1);
            }
            const uint32_t g1 = (uint32_t)((zy * fx + (1u << 29)) >> 30);    // Q31
            if (g1) {
                add96(c + 9, g1, r0, r1);
                add96(c + 12, g1, i0, i1);
                add96(c + 15, g1, w0, w1);
            }
        }
    }
}

// ---- the core finds its own pixels (perf/rlx/late/splat_raster_test.cpp, splat_plane_test.cpp) ----
// An orientation is a plane p' = a0 x + a1 y (x, y the image pixel, a the first two matrix columns times the
// padding, Q40) and its mirror -a (RELION negates a point with x' < 0). The cores have no 64-bit divide, so the
// host sends 1 / |a0[i]| ~ m 2^-e with m in [2^31, 2^32).
// ceil(N / a) clamped to [0, M + 1], for a > 0 and N < 2^50: one 32 x 32 product, then exact by multiplying back.
inline int32_t cut(int64_t N, int64_t a, uint32_t m, uint32_t e, int32_t M) {
    if (N <= 0) return 0;
    if (N > a * M) return M + 1;
    int64_t q = (int64_t)(((uint64_t)(uint32_t)(N >> 18) * m) >> (e - 18));
    while (a * q < N) ++q;
    while (q > 0 && a * (q - 1) >= N) --q;
    return (int32_t)q;
}

// The pixels x0..x1 of image row y (x in [0, M]) whose lower corner voxel lies in the cube [lo, lo + C)^3; false
// if none. a0, a1, m, e: the plane as above. strict: the mirror half, which takes x' > 0 only.
inline bool row(const int64_t* a0, const int64_t* a1, const uint32_t* m, const uint32_t* e, bool strict,
                const int32_t* lo, int32_t C, int32_t y, int32_t M, int32_t& x0, int32_t& x1) {
    x0 = 0; x1 = M;
    for (uint32_t i = 0; i < 3; ++i) {
        const int64_t b = a1[i] * y;
        int64_t L = ((int64_t)lo[i] << 40) - b, H = ((int64_t)(lo[i] + C) << 40) - 1 - b, a = a0[i];     // a x in [L, H]
        if (i == 0 && strict && lo[0] == 0) L = 1 - b;
        if (a == 0) {
            if (L > 0 || H < 0) return false;
            continue;
        }
        if (a < 0) { const int64_t t = L; L = -H; H = -t; a = -a; }
        const int32_t c0 = cut(L, a, m[i], e[i], M), c1 = cut(H + 1, a, m[i], e[i], M) - 1;
        if (c0 > x0) x0 = c0;
        if (c1 < x1) x1 = c1;
        if (x0 > x1) return false;
    }
    return true;
}

// Pixel x of row y as pixel() wants it: p[0] its lower corner voxel inside the cube at lo (S = C + 1 a side),
// p[1..3] the fractions, Q40 rounded to Q30 (a fraction of 2^30 puts the whole pixel on the upper voxel, in the halo).
inline void place(const int64_t* a0, const int64_t* a1, const int32_t* lo, uint32_t S, int32_t x, int32_t y, uint32_t* p) {
    uint32_t c[3];
    for (uint32_t i = 0; i < 3; ++i) {
        const int64_t X = a0[i] * x + a1[i] * y;
        c[i] = (uint32_t)((int32_t)(X >> 40) - lo[i]);
        p[1 + i] = (uint32_t)(((X & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
    }
    p[0] = (c[2] * S + c[1]) * S + c[0];
}

// An fp32 value (its bits) as an integer in units of 2^-24, rounded to nearest, ties away from zero; |v| < 2^39.
// The splat's sums are exact in these units, and the weighted images come from the host as fp32.
inline int64_t fix(uint32_t b) {
    const int32_t e = (int32_t)((b >> 23) & 0xff), s = (e ? e : 1) - 126;      // v = m 2^(s - 24)
    const int64_t m = (b & 0x7fffff) | (e ? 0x800000 : 0);
    const int64_t q = s >= 0 ? m << s : s < -25 ? 0 : (m + ((int64_t)1 << (-s - 1))) >> -s;
    return b >> 31 ? -q : q;
}

// A 96-bit sum (two's complement, units of 2^-55: values at 2^-24 times Q31 weights) as the bits of the nearest
// float64, ties to even. The volume goes back to the host in this form: 8 B a sum instead of 12, and the host only adds.
inline uint64_t flt(const uint32_t* acc) {
    uint32_t w0 = acc[0], w1 = acc[1], w2 = acc[2];
    const uint64_t sign = (uint64_t)(w2 >> 31) << 63;
    if (sign) {
        w0 = ~w0 + 1; w1 = ~w1 + (w0 == 0); w2 = ~w2 + (w0 == 0 && w1 == 0);
    }
    if (!(w0 | w1 | w2)) return 0;
    const int32_t p = w2 ? 95 - __builtin_clz(w2) : w1 ? 63 - __builtin_clz(w1) : 31 - __builtin_clz(w0);   // top bit
    const uint64_t lo = ((uint64_t)w1 << 32) | w0;
    uint64_t m;                                              // 53 bits, the top one at bit 52
    int32_t e = p - 55 + 1023;
    if (p <= 52) m = lo << (52 - p);
    else {
        const uint32_t sh = (uint32_t)p - 52;                // 1..43
        m = (lo >> sh) | ((uint64_t)w2 << (64 - sh));
        const uint64_t rem = lo & (((uint64_t)1 << sh) - 1), half = (uint64_t)1 << (sh - 1);
        if (rem > half || (rem == half && (m & 1))) ++m;
        if (m >> 53) { m >>= 1; ++e; }
    }
    return sign | ((uint64_t)e << 52) | (m & (((uint64_t)1 << 52) - 1));
}

// Same 96-bit sum (units of 2^-55) as the bits of the nearest IEEE-754 float32, ties to even.
// Exponent range for 0 <= p <= 95 is e = p + 72 in [72, 167], always normal in float32.
inline uint32_t flt32(const uint32_t* acc) {
    uint32_t w0 = acc[0], w1 = acc[1], w2 = acc[2];
    const uint32_t sign = (w2 >> 31) << 31;
    if (sign) {
        w0 = ~w0 + 1; w1 = ~w1 + (w0 == 0); w2 = ~w2 + (w0 == 0 && w1 == 0);
    }
    if (!(w0 | w1 | w2)) return 0;
    const int32_t p = w2 ? 95 - __builtin_clz(w2) : w1 ? 63 - __builtin_clz(w1) : 31 - __builtin_clz(w0);
    const uint64_t lo = ((uint64_t)w1 << 32) | w0;
    uint32_t m;
    int32_t e = p + 72;
    if (p <= 23) {
        m = (uint32_t)(lo << (23 - p));
    } else {
        const uint32_t sh = (uint32_t)(p - 23);
        if (sh < 64) {
            m = (uint32_t)(lo >> sh);
            if (sh > 40) m |= (uint32_t)((uint64_t)w2 << (64 - sh));
            const uint64_t rem = lo & (((uint64_t)1 << sh) - 1);
            const uint64_t half = (uint64_t)1 << (sh - 1);
            if (rem > half || (rem == half && (m & 1u))) ++m;
        } else {
            const uint32_t sh2 = sh - 64;
            m = w2 >> sh2;
            bool gt, eq;
            if (sh2 == 0) {
                const uint64_t half = (uint64_t)1 << 63;
                gt = lo > half;
                eq = lo == half;
            } else {
                const uint32_t rem_hi = w2 & ((1u << sh2) - 1u);
                const uint32_t half_hi = 1u << (sh2 - 1u);
                gt = (rem_hi > half_hi) || (rem_hi == half_hi && lo != 0);
                eq = (rem_hi == half_hi && lo == 0);
            }
            if (gt || (eq && (m & 1u))) ++m;
        }
        if (m >> 24) { m >>= 1; ++e; }
    }
    return sign | ((uint32_t)e << 23) | (m & 0x7fffffu);
}

// xm[|y|] = floor(sqrt(r^2 - y^2)): the last pixel of image row y inside the circle of radius r
inline void circle(int32_t r, int32_t* xm) {
    int32_t x = r;
    for (int32_t y = 0; y <= r; ++y) {
        while (x * x + y * y > r * r) --x;
        xm[y] = x;
    }
}

// Whether the plane with unit normal n (Q30) passes within the half diagonal of the cube at lo (C a side). A core
// asks this of every orientation of a batch for every cube, so it reads three words, not the plane's header.
inline bool near(const int32_t* n, const int32_t* lo, int32_t C) {
    int64_t d = 0;                                          // twice the distance of the centre, Q30
    for (uint32_t i = 0; i < 3; ++i) d += (int64_t)n[i] * (2 * lo[i] + C);
    if (d < 0) d = -d;
    return d <= ((int64_t)(7 * C / 4 + 3) << 30);           // sqrt(3) C < 7 C / 4
}

// The 96-bit sum acc (two's complement) over 2^sh, 31 <= sh <= 55, rounded to nearest, ties up; the result fits int64.
inline int64_t rnd(const uint32_t* acc, uint32_t sh) {
    const uint64_t lo = (uint64_t)acc[1] << 32 | acc[0], l2 = lo + ((uint64_t)1 << (sh - 1));
    return (int64_t)((l2 >> sh) | ((uint64_t)(int64_t)(int32_t)(acc[2] + (l2 < lo)) << (64 - sh)));
}

// One half plane into the cube at lo; returns the pixels added. h is HW words: a0[3], a1[3] (int64 as lo, hi),
// m[3], e[3], flags (bit 0: the mirror half, x' > 0 only and the values conjugated), the page of row -r of the
// particle's weight image W, T <= TM in the low byte with a shift s above it, then T terms (the page of row -r of
// a shifted image A_t, its weight w_t in units of 2^-(31 + s): the host picks s so that the plane's largest weight
// fills the word). An image is rows of pixels of two fp32 words (A: real, imag; W: the weight, unused). The plane's pixel is
// sum_t w_t A_t and (sum_t w_t) W, rounded to units of 2^-24; a pixel with W <= 0 adds nothing, as in RELION.
// Padding 2 (|a0| = |a1| = 2): only the image rows within the cube's half diagonal of its centre's own row are cut.
// run(page, x0, n, k) starts the read of n pixels of that row from x0 as source k and says where they will be;
// sync() waits for the sources asked for.
constexpr uint32_t HW = 48, TM = (HW - 21) / 2;
template <class Run, class Sync>
inline uint32_t plane(uint32_t* v, const uint32_t* h, const int32_t* lo, uint32_t S, int32_t r, const int32_t* xm, Run&& run, Sync&& sync) {
    int64_t a0[3], a1[3];
    for (uint32_t i = 0; i < 3; ++i) {
        a0[i] = (int64_t)(((uint64_t)h[2 * i + 1] << 32) | h[2 * i]);
        a1[i] = (int64_t)(((uint64_t)h[2 * i + 7] << 32) | h[2 * i + 6]);
    }
    const bool strict = h[18] & 1;
    const uint32_t T = h[20] & 0xff, sh = 31 + (h[20] >> 8);
    const int32_t C = (int32_t)S - 1;
    uint64_t wsum = 0;
    for (uint32_t k = 0; k < T; ++k) wsum += h[22 + 2 * k];
    const uint32_t wsum_lo = (uint32_t)wsum, wsum_hi = (uint32_t)(wsum >> 32);
    int64_t yc = 0;                                         // the row of twice the centre, Q43
    for (uint32_t i = 0; i < 3; ++i) yc += a1[i] * (2 * lo[i] + C);
    const int32_t ym = (int32_t)(yc >> 43), dy = 7 * C / 16 + 2;   // sqrt(3) C / 4 pixels
    uint32_t n = 0;
    for (int32_t y = ym - dy < -r ? -r : ym - dy, y1 = ym + dy + 1 > r ? r : ym + dy + 1; y <= y1; ++y) {
        int32_t x0, x1;
        if (!row(a0, a1, h + 12, h + 15, strict, lo, C, y, xm[y < 0 ? -y : y], x0, x1)) continue;
        const uint32_t len = (uint32_t)(x1 - x0 + 1), yr = (uint32_t)(y + r);
        const uint32_t* s[TM];
        for (uint32_t k = 0; k < T; ++k) s[k] = run(h[21 + 2 * k] + yr, (uint32_t)x0, len, k);
        const uint32_t* w = run(h[19] + yr, (uint32_t)x0, len, T);
        int64_t X0 = a0[0] * x0 + a1[0] * y;
        int64_t X1 = a0[1] * x0 + a1[1] * y;
        int64_t X2 = a0[2] * x0 + a1[2] * y;
        sync();
        for (uint32_t i = 0; i < len; ++i, X0 += a0[0], X1 += a0[1], X2 += a0[2]) {
            if ((int32_t)w[2 * i] <= 0) continue;           // fp32 bits: zero or negative
            uint32_t acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, p[10];
            for (uint32_t k = 0; k < T; ++k) {
                const uint32_t hk = h[22 + 2 * k];
                const int64_t re = fix(s[k][2 * i]), im = fix(s[k][2 * i + 1]);
                add96(acc, hk, (uint32_t)re, (uint32_t)(re >> 32));
                add96(acc + 3, hk, (uint32_t)im, (uint32_t)(im >> 32));
            }
            const int64_t fw = fix(w[2 * i]);
            const uint32_t fw_lo = (uint32_t)fw, fw_hi = (uint32_t)(fw >> 32);
            add96(acc + 6, wsum_lo, fw_lo, fw_hi);
            if (wsum_hi) {
                const uint64_t hi_lo = (uint64_t)wsum_hi * fw_lo;
                const int64_t hi_mid = (int64_t)(uint64_t)wsum_hi * (int32_t)fw_hi + (int64_t)(hi_lo >> 32);
                const uint32_t t1 = (uint32_t)hi_lo, t2 = (uint32_t)hi_mid;
                const uint32_t a1_ = acc[7] + t1;
                acc[7] = a1_;
                acc[8] += t2 + (a1_ < t1);
            }
            const int64_t f[3] = {rnd(acc, sh), strict ? -rnd(acc + 3, sh) : rnd(acc + 3, sh), rnd(acc + 6, sh)};
            const uint32_t c0 = (uint32_t)((int32_t)(X0 >> 40) - lo[0]);
            const uint32_t c1 = (uint32_t)((int32_t)(X1 >> 40) - lo[1]);
            const uint32_t c2 = (uint32_t)((int32_t)(X2 >> 40) - lo[2]);
            p[0] = (c2 * S + c1) * S + c0;
            p[1] = (uint32_t)(((X0 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
            p[2] = (uint32_t)(((X1 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
            p[3] = (uint32_t)(((X2 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
            for (uint32_t k = 0; k < 3; ++k) { p[4 + 2 * k] = (uint32_t)f[k]; p[5 + 2 * k] = (uint32_t)(f[k] >> 32); }
            pixel(v, p, S);
            ++n;
        }
    }
    return n;
}
// Helper for double-buffered image row reads on a single half-plane (a0, a1, strict).
// run(page, x0, n, k, slot) starts the read of n pixels of that row from x0 as source k in buffer slot (0 or 1);
// sync() waits for all pending reads.
template <bool BF16 = false, class RunSlot, class Sync>
inline uint32_t plane_half_db(uint32_t* v, const uint32_t* h, const int64_t* a0, const int64_t* a1, bool strict,
                              uint32_t T, uint32_t sh, uint32_t wsum_lo, uint32_t wsum_hi,
                              const int32_t* lo, uint32_t S, int32_t r, const int32_t* xm,
                              int32_t ym, int32_t dy, RunSlot&& run, Sync&& sync) {
    const int32_t C = (int32_t)S - 1;
    const int32_t y_lo = ym - dy < -r ? -r : ym - dy;
    const int32_t y_hi = ym + dy + 1 > r ? r : ym + dy + 1;
    if (y_lo > y_hi) return 0;

    auto find_row = [&](int32_t& y, int32_t& x0, int32_t& x1) -> bool {
        for (; y <= y_hi; ++y) {
            if (row(a0, a1, h + 12, h + 15, strict, lo, C, y, xm[y < 0 ? -y : y], x0, x1)) return true;
        }
        return false;
    };

    int32_t y_scan = y_lo, x0_c = 0, x1_c = 0;
    if (!find_row(y_scan, x0_c, x1_c)) return 0;
    int32_t y_c = y_scan++;
    uint32_t len_c = (uint32_t)(x1_c - x0_c + 1);
    uint32_t slot = 0;
    const uint32_t* s_c[TM];
    const uint32_t* w_c = nullptr;
    {
        const uint32_t yr = (uint32_t)(y_c + r);
        for (uint32_t k = 0; k < T; ++k) s_c[k] = run(h[21 + 2 * k] + yr, (uint32_t)x0_c, len_c, k, slot);
        w_c = run(h[19] + yr, (uint32_t)x0_c, len_c, T, slot);
    }

    uint32_t n = 0;
    for (;;) {
        sync();
        int32_t x0_n = 0, x1_n = 0, y_n = 0;
        uint32_t len_n = 0;
        const uint32_t* s_n[TM];
        const uint32_t* w_n = nullptr;
        const bool has_next = find_row(y_scan, x0_n, x1_n);
        if (has_next) {
            y_n = y_scan++;
            len_n = (uint32_t)(x1_n - x0_n + 1);
            const uint32_t nslot = slot ^ 1u;
            const uint32_t yr = (uint32_t)(y_n + r);
            for (uint32_t k = 0; k < T; ++k) s_n[k] = run(h[21 + 2 * k] + yr, (uint32_t)x0_n, len_n, k, nslot);
            w_n = run(h[19] + yr, (uint32_t)x0_n, len_n, T, nslot);
        }

        int64_t X0 = a0[0] * x0_c + a1[0] * y_c;
        int64_t X1 = a0[1] * x0_c + a1[1] * y_c;
        int64_t X2 = a0[2] * x0_c + a1[2] * y_c;
        if (T == 1) {
            const uint32_t hk = h[22];
            const uint32_t* s0 = s_c[0];
            for (uint32_t i = 0; i < len_c; ++i, X0 += a0[0], X1 += a0[1], X2 += a0[2]) {
                const uint32_t wb = BF16 ? (w_c[i] << 16) : w_c[2 * i];
                if ((int32_t)wb <= 0) continue;
                uint32_t acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, p[10];
                const uint32_t rb = BF16 ? (s0[i] << 16) : s0[2 * i];
                const uint32_t ib = BF16 ? (s0[i] & 0xffff0000u) : s0[2 * i + 1];
                const int64_t re = fix(rb), im = fix(ib);
                add96(acc, hk, (uint32_t)re, (uint32_t)(re >> 32));
                add96(acc + 3, hk, (uint32_t)im, (uint32_t)(im >> 32));
                const int64_t fw = fix(wb);
                add96(acc + 6, hk, (uint32_t)fw, (uint32_t)(fw >> 32));
                const int64_t f0 = rnd(acc, sh);
                const int64_t f1 = strict ? -rnd(acc + 3, sh) : rnd(acc + 3, sh);
                const int64_t f2 = rnd(acc + 6, sh);
                const uint32_t c0 = (uint32_t)((int32_t)(X0 >> 40) - lo[0]);
                const uint32_t c1 = (uint32_t)((int32_t)(X1 >> 40) - lo[1]);
                const uint32_t c2 = (uint32_t)((int32_t)(X2 >> 40) - lo[2]);
                p[0] = (c2 * S + c1) * S + c0;
                p[1] = (uint32_t)(((X0 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
                p[2] = (uint32_t)(((X1 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
                p[3] = (uint32_t)(((X2 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
                p[4] = (uint32_t)f0; p[5] = (uint32_t)(f0 >> 32);
                p[6] = (uint32_t)f1; p[7] = (uint32_t)(f1 >> 32);
                p[8] = (uint32_t)f2; p[9] = (uint32_t)(f2 >> 32);
                pixel(v, p, S);
                ++n;
            }
        } else {
            for (uint32_t i = 0; i < len_c; ++i, X0 += a0[0], X1 += a0[1], X2 += a0[2]) {
                const uint32_t wb = BF16 ? (w_c[i] << 16) : w_c[2 * i];
                if ((int32_t)wb <= 0) continue;
                uint32_t acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, p[10];
                for (uint32_t k = 0; k < T; ++k) {
                    const uint32_t hk = h[22 + 2 * k];
                    const uint32_t rb = BF16 ? (s_c[k][i] << 16) : s_c[k][2 * i];
                    const uint32_t ib = BF16 ? (s_c[k][i] & 0xffff0000u) : s_c[k][2 * i + 1];
                    const int64_t re = fix(rb), im = fix(ib);
                    add96(acc, hk, (uint32_t)re, (uint32_t)(re >> 32));
                    add96(acc + 3, hk, (uint32_t)im, (uint32_t)(im >> 32));
                }
                const int64_t fw = fix(wb);
                const uint32_t fw_lo = (uint32_t)fw, fw_hi = (uint32_t)(fw >> 32);
                add96(acc + 6, wsum_lo, fw_lo, fw_hi);
                if (wsum_hi) {
                    const uint64_t hi_lo = (uint64_t)wsum_hi * fw_lo;
                    const int64_t hi_mid = (int64_t)(uint64_t)wsum_hi * (int32_t)fw_hi + (int64_t)(hi_lo >> 32);
                    const uint32_t t1 = (uint32_t)hi_lo, t2 = (uint32_t)hi_mid;
                    const uint32_t a1_ = acc[7] + t1;
                    acc[7] = a1_;
                    acc[8] += t2 + (a1_ < t1);
                }
                const int64_t f0 = rnd(acc, sh);
                const int64_t f1 = strict ? -rnd(acc + 3, sh) : rnd(acc + 3, sh);
                const int64_t f2 = rnd(acc + 6, sh);
                const uint32_t c0 = (uint32_t)((int32_t)(X0 >> 40) - lo[0]);
                const uint32_t c1 = (uint32_t)((int32_t)(X1 >> 40) - lo[1]);
                const uint32_t c2 = (uint32_t)((int32_t)(X2 >> 40) - lo[2]);
                p[0] = (c2 * S + c1) * S + c0;
                p[1] = (uint32_t)(((X0 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
                p[2] = (uint32_t)(((X1 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
                p[3] = (uint32_t)(((X2 & ((1ll << 40) - 1)) + (1 << 9)) >> 10);
                p[4] = (uint32_t)f0; p[5] = (uint32_t)(f0 >> 32);
                p[6] = (uint32_t)f1; p[7] = (uint32_t)(f1 >> 32);
                p[8] = (uint32_t)f2; p[9] = (uint32_t)(f2 >> 32);
                pixel(v, p, S);
                ++n;
            }
        }
        if (!has_next) break;
        y_c = y_n; x0_c = x0_n; x1_c = x1_n; len_c = len_n;
        for (uint32_t k = 0; k < T; ++k) s_c[k] = s_n[k];
        w_c = w_n;
        slot ^= 1u;
    }
    return n;
}

// Fused orientation pair (half-plane 2*p and its mirror 2*p+1) from a single header h (2*p):
// halves DRAM header reads + barriers and culls the non-intersecting half-plane via xc projection.
template <bool BF16 = false, class RunSlot, class Sync>
inline uint32_t plane_pair_db(uint32_t* v, const uint32_t* h, bool do_mirror, const int32_t* lo, uint32_t S, int32_t r,
                              const int32_t* xm, RunSlot&& run, Sync&& sync) {
    int64_t a0[3], a1[3];
    for (uint32_t i = 0; i < 3; ++i) {
        a0[i] = (int64_t)(((uint64_t)h[2 * i + 1] << 32) | h[2 * i]);
        a1[i] = (int64_t)(((uint64_t)h[2 * i + 7] << 32) | h[2 * i + 6]);
    }
    const int32_t C = (int32_t)S - 1;
    const int32_t dy = 7 * C / 16 + 2;
    int64_t xc = 0, yc = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        const int64_t c2 = (int64_t)(2 * lo[i] + C);
        xc += a0[i] * c2;
        yc += a1[i] * c2;
    }
    const int32_t xm_p = (int32_t)(xc >> 43), ym_p = (int32_t)(yc >> 43);
    const int32_t xm_m = (int32_t)((-xc) >> 43), ym_m = (int32_t)((-yc) >> 43);
    const bool hit_p = (xm_p + dy + 2 >= 0) && (xm_p - dy - 2 <= r) && (ym_p + dy + 2 >= -r) && (ym_p - dy - 2 <= r);
    const bool hit_m = do_mirror && (xm_m + dy + 2 >= 0) && (xm_m - dy - 2 <= r) && (ym_m + dy + 2 >= -r) && (ym_m - dy - 2 <= r);
    if (!hit_p && !hit_m) return 0;

    const uint32_t T = h[20] & 0xff, sh = 31 + (h[20] >> 8);
    uint64_t wsum = 0;
    for (uint32_t k = 0; k < T; ++k) wsum += h[22 + 2 * k];
    const uint32_t wsum_lo = (uint32_t)wsum, wsum_hi = (uint32_t)(wsum >> 32);

    uint32_t n = 0;
    if (hit_p) {
        n += plane_half_db<BF16>(v, h, a0, a1, (h[18] & 1) != 0, T, sh, wsum_lo, wsum_hi, lo, S, r, xm, ym_p, dy, run, sync);
    }
    if (hit_m) {
        int64_t na0[3] = {-a0[0], -a0[1], -a0[2]};
        int64_t na1[3] = {-a1[0], -a1[1], -a1[2]};
        n += plane_half_db<BF16>(v, h, na0, na1, true, T, sh, wsum_lo, wsum_hi, lo, S, r, xm, ym_m, dy, run, sync);
    }
    return n;
}

// ---- Fast 64-bit accumulator path (ACC64=1): int64_t sums in units of 2^-32 (v in 2^-18, corner weight g in Q14) ----
// Eliminates 96-bit add96 + 64-bit corner-weight multiplies on RV32IM and shrinks L1/DRAM cubes by 33% (24 B vs 36 B/voxel).
inline int64_t fix18(uint32_t b) {
    const int32_t e = (int32_t)((b >> 23) & 0xff), s = (e ? e : 1) - 132;
    const uint32_t m = (b & 0x7fffff) | (e ? 0x800000 : 0);
    if (s <= 0) {
        const int32_t ns = -s;
        if (ns > 24) return 0;
        const uint32_t q = ns ? ((m + (1u << (ns - 1))) >> ns) : m;
        return (b >> 31) ? -(int64_t)(int32_t)q : (int64_t)(int32_t)q;
    }
    const int64_t q = (int64_t)m << s;
    return (b >> 31) ? -q : q;
}

inline int64_t mul_u17_i64(uint32_t g, int64_t v) {
    const int32_t lo = (int32_t)v;
    if ((int64_t)lo == v) return (int64_t)(int32_t)g * (int64_t)lo;
    return (int64_t)g * v;
}

inline int64_t fix18_bf16(uint32_t bf) {
    const int32_t e = (int32_t)((bf >> 7) & 0xffu);
    if (!e) return 0;
    const uint32_t m = (bf & 0x7fu) | 0x80u;
    const int32_t s = e - 116;
    if (s <= 0) {
        const int32_t ns = -s;
        if (ns > 8) return 0;
        const int32_t q = (int32_t)(ns ? ((m + (1u << (ns - 1))) >> ns) : m);
        return (bf & 0x8000u) ? -(int64_t)q : (int64_t)q;
    }
    if (s <= 23) {
        const int32_t q = (int32_t)(m << s);
        return (bf & 0x8000u) ? -(int64_t)q : (int64_t)q;
    }
    const int64_t q = (int64_t)m << s;
    return (bf & 0x8000u) ? -q : q;
}

inline int64_t mul_u17_bf16(uint32_t hk, uint32_t bf) {
    const int32_t e = (int32_t)((bf >> 7) & 0xffu);
    if (!e) return 0;
    const uint32_t m = (bf & 0x7fu) | 0x80u;
    const int32_t s = e - 116;
    if (s <= 0) {
        const int32_t ns = -s;
        if (ns > 8) return 0;
        const int32_t q = (int32_t)(ns ? ((m + (1u << (ns - 1))) >> ns) : m);
        const int32_t sv = (bf & 0x8000u) ? -q : q;
        return (int64_t)(int32_t)hk * (int64_t)sv;
    }
    if (s <= 23) {
        const int32_t q = (int32_t)(m << s);
        const int32_t sv = (bf & 0x8000u) ? -q : q;
        return (int64_t)(int32_t)hk * (int64_t)sv;
    }
    const int64_t q = (int64_t)m << s;
    return (int64_t)hk * ((bf & 0x8000u) ? -q : q);
}

inline void pixel64(int64_t* v, uint32_t idx, uint32_t fx, uint32_t fy, uint32_t fz,
                    int64_t r, int64_t im, int64_t w, uint32_t S) {
    const uint32_t one = 1u << 14;
    const uint32_t fx0 = one - fx, fy0 = one - fy, fz0 = one - fz;
    int64_t* q = v + 3 * idx;
    const uint32_t sy = 3 * S, sz = 3 * S * S;
    const uint32_t zy00 = (fz0 * fy0 + (1u << 13)) >> 14;
    const uint32_t zy01 = fz0 - zy00;
    const uint32_t zy10 = (fz * fy0 + (1u << 13)) >> 14;
    const uint32_t zy11 = fz - zy10;
    const int32_t r32 = (int32_t)r, i32 = (int32_t)im, w32 = (int32_t)w;
    const bool small = ((int64_t)r32 == r) & ((int64_t)i32 == im) & ((int64_t)w32 == w);
    if (small) {
        const auto add_pair = [&](int64_t* c, uint32_t zy) {
            const uint32_t g0 = (zy * fx0 + (1u << 13)) >> 14;
            const uint32_t g1 = zy - g0;
            if (g0) {
                const int64_t g0s = (int64_t)(int32_t)g0;
                c[0] += g0s * (int64_t)r32;
                c[1] += g0s * (int64_t)i32;
                c[2] += g0s * (int64_t)w32;
            }
            if (g1) {
                const int64_t g1s = (int64_t)(int32_t)g1;
                c[3] += g1s * (int64_t)r32;
                c[4] += g1s * (int64_t)i32;
                c[5] += g1s * (int64_t)w32;
            }
        };
        add_pair(q, zy00);
        add_pair(q + sy, zy01);
        add_pair(q + sz, zy10);
        add_pair(q + sz + sy, zy11);
    } else {
        const auto add_pair = [&](int64_t* c, uint32_t zy) {
            const uint32_t g0 = (zy * fx0 + (1u << 13)) >> 14;
            const uint32_t g1 = zy - g0;
            if (g0) {
                const int64_t g0s = (int64_t)g0;
                c[0] += g0s * r;
                c[1] += g0s * im;
                c[2] += g0s * w;
            }
            if (g1) {
                const int64_t g1s = (int64_t)g1;
                c[3] += g1s * r;
                c[4] += g1s * im;
                c[5] += g1s * w;
            }
        };
        add_pair(q, zy00);
        add_pair(q + sy, zy01);
        add_pair(q + sz, zy10);
        add_pair(q + sz + sy, zy11);
    }
}

inline uint64_t flt64_f64(int64_t x) {
    if (x == 0) return 0;
    const uint64_t sign = (x < 0) ? (1ull << 63) : 0;
    const uint64_t u = (x < 0) ? ((uint64_t)(-(x + 1)) + 1ull) : (uint64_t)x;
    const uint32_t hi = (uint32_t)(u >> 32), lo = (uint32_t)u;
    const int32_t p = hi ? (63 - __builtin_clz(hi)) : (31 - __builtin_clz(lo));
    int32_t e = p - 32 + 1023;
    uint64_t m;
    if (p <= 52) {
        m = u << (52 - p);
    } else {
        const uint32_t sh = (uint32_t)(p - 52);
        m = u >> sh;
        const uint64_t rem = u & (((uint64_t)1 << sh) - 1ull), half = (uint64_t)1 << (sh - 1);
        if (rem > half || (rem == half && (m & 1ull))) ++m;
        if (m >> 53) { m >>= 1; ++e; }
    }
    return sign | ((uint64_t)e << 52) | (m & (((uint64_t)1 << 52) - 1ull));
}

inline uint32_t flt64_f32(int64_t x) {
    if (x == 0) return 0;
    const uint32_t sign = (x < 0) ? (1u << 31) : 0;
    const uint64_t u = (x < 0) ? ((uint64_t)(-(x + 1)) + 1ull) : (uint64_t)x;
    const uint32_t hi = (uint32_t)(u >> 32), lo = (uint32_t)u;
    const int32_t p = hi ? (63 - __builtin_clz(hi)) : (31 - __builtin_clz(lo));
    int32_t e = p + 95;
    uint32_t m;
    if (p <= 23) {
        m = (uint32_t)(u << (23 - p));
    } else {
        const uint32_t sh = (uint32_t)(p - 23);
        m = (uint32_t)(u >> sh);
        const uint64_t rem = u & (((uint64_t)1 << sh) - 1ull), half = (uint64_t)1 << (sh - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        if (m >> 24) { m >>= 1; ++e; }
    }
    return sign | ((uint32_t)e << 23) | (m & 0x7fffffu);
}

template <bool BF16 = false, class RunSlot, class Sync>
inline uint32_t plane_half_db64(int64_t* v, const uint32_t* h, const int64_t* a0, const int64_t* a1, bool strict,
                                uint32_t T, uint32_t sh16, int64_t wsum16, const int32_t* lo, uint32_t S, int32_t r,
                                const int32_t* xm, int32_t ym, int32_t dy, RunSlot&& run, Sync&& sync) {
    const int32_t C = (int32_t)S - 1;
    const int32_t y_lo = ym - dy < -r ? -r : ym - dy;
    const int32_t y_hi = ym + dy + 1 > r ? r : ym + dy + 1;
    if (y_lo > y_hi) return 0;

    auto find_row = [&](int32_t& y, int32_t& x0, int32_t& x1) -> bool {
        for (; y <= y_hi; ++y) {
            if (row(a0, a1, h + 12, h + 15, strict, lo, C, y, xm[y < 0 ? -y : y], x0, x1)) return true;
        }
        return false;
    };

    int32_t y_scan = y_lo, x0_c = 0, x1_c = 0;
    if (!find_row(y_scan, x0_c, x1_c)) return 0;
    int32_t y_c = y_scan++;
    uint32_t len_c = (uint32_t)(x1_c - x0_c + 1);
    uint32_t slot = 0;
    const uint32_t* s_c[TM];
    const uint32_t* w_c = nullptr;
    {
        const uint32_t yr = (uint32_t)(y_c + r);
        for (uint32_t k = 0; k < T; ++k) s_c[k] = run(h[21 + 2 * k] + yr, (uint32_t)x0_c, len_c, k, slot);
        w_c = run(h[19] + yr, (uint32_t)x0_c, len_c, T, slot);
    }

    const int64_t half = (int64_t)1 << (sh16 - 1);
    uint32_t hk16[TM];
    for (uint32_t k = 0; k < T; ++k) hk16[k] = (h[22 + 2 * k] + (1u << 15)) >> 16;

    uint32_t n = 0;
    for (;;) {
        sync();
        int32_t x0_n = 0, x1_n = 0, y_n = 0;
        uint32_t len_n = 0;
        const uint32_t* s_n[TM];
        const uint32_t* w_n = nullptr;
        const bool has_next = find_row(y_scan, x0_n, x1_n);
        if (has_next) {
            y_n = y_scan++;
            len_n = (uint32_t)(x1_n - x0_n + 1);
            const uint32_t nslot = slot ^ 1u;
            const uint32_t yr = (uint32_t)(y_n + r);
            for (uint32_t k = 0; k < T; ++k) s_n[k] = run(h[21 + 2 * k] + yr, (uint32_t)x0_n, len_n, k, nslot);
            w_n = run(h[19] + yr, (uint32_t)x0_n, len_n, T, nslot);
        }

        int64_t X0 = a0[0] * x0_c + a1[0] * y_c;
        int64_t X1 = a0[1] * x0_c + a1[1] * y_c;
        int64_t X2 = a0[2] * x0_c + a1[2] * y_c;
        if (T == 1) {
            const uint32_t hk = hk16[0];
            const uint32_t* s0 = s_c[0];
            for (uint32_t i = 0; i < len_c; ++i, X0 += a0[0], X1 += a0[1], X2 += a0[2]) {
                int64_t f0, f1, f2;
                if constexpr (BF16) {
                    const uint32_t wbf = w_c[i] & 0xffffu;
                    if (wbf == 0 || (wbf & 0x8000u)) continue;
                    const uint32_t p = s0[i];
                    f0 = (mul_u17_bf16(hk, p & 0xffffu) + half) >> sh16;
                    f1 = (mul_u17_bf16(hk, p >> 16) + half) >> sh16;
                    f2 = (mul_u17_bf16(hk, wbf) + half) >> sh16;
                } else {
                    const uint32_t wb = w_c[2 * i];
                    if ((int32_t)wb <= 0) continue;
                    const uint32_t rb = s0[2 * i], ib = s0[2 * i + 1];
                    f0 = (mul_u17_i64(hk, fix18(rb)) + half) >> sh16;
                    f1 = (mul_u17_i64(hk, fix18(ib)) + half) >> sh16;
                    f2 = (mul_u17_i64(hk, fix18(wb)) + half) >> sh16;
                }
                if (strict) f1 = -f1;
                const uint32_t c0 = (uint32_t)((int32_t)(X0 >> 40) - lo[0]);
                const uint32_t c1 = (uint32_t)((int32_t)(X1 >> 40) - lo[1]);
                const uint32_t c2 = (uint32_t)((int32_t)(X2 >> 40) - lo[2]);
                const uint32_t idx = (c2 * S + c1) * S + c0;
                const uint32_t fx = (uint32_t)(((X0 & ((1ll << 40) - 1)) + (1ll << 25)) >> 26);
                const uint32_t fy = (uint32_t)(((X1 & ((1ll << 40) - 1)) + (1ll << 25)) >> 26);
                const uint32_t fz = (uint32_t)(((X2 & ((1ll << 40) - 1)) + (1ll << 25)) >> 26);
                pixel64(v, idx, fx, fy, fz, f0, f1, f2, S);
                ++n;
            }
        } else {
            for (uint32_t i = 0; i < len_c; ++i, X0 += a0[0], X1 += a0[1], X2 += a0[2]) {
                int64_t ar = 0, ai = 0, f2;
                if constexpr (BF16) {
                    const uint32_t wbf = w_c[i] & 0xffffu;
                    if (wbf == 0 || (wbf & 0x8000u)) continue;
                    for (uint32_t k = 0; k < T; ++k) {
                        const uint32_t hk = hk16[k];
                        const uint32_t p = s_c[k][i];
                        ar += mul_u17_bf16(hk, p & 0xffffu);
                        ai += mul_u17_bf16(hk, p >> 16);
                    }
                    f2 = (fix18_bf16(wbf) * wsum16 + half) >> sh16;
                } else {
                    const uint32_t wb = w_c[2 * i];
                    if ((int32_t)wb <= 0) continue;
                    for (uint32_t k = 0; k < T; ++k) {
                        const uint32_t hk = hk16[k];
                        const uint32_t rb = s_c[k][2 * i], ib = s_c[k][2 * i + 1];
                        ar += mul_u17_i64(hk, fix18(rb));
                        ai += mul_u17_i64(hk, fix18(ib));
                    }
                    f2 = (fix18(wb) * wsum16 + half) >> sh16;
                }
                const int64_t f0 = (ar + half) >> sh16;
                int64_t f1 = (ai + half) >> sh16;
                if (strict) f1 = -f1;
                const uint32_t c0 = (uint32_t)((int32_t)(X0 >> 40) - lo[0]);
                const uint32_t c1 = (uint32_t)((int32_t)(X1 >> 40) - lo[1]);
                const uint32_t c2 = (uint32_t)((int32_t)(X2 >> 40) - lo[2]);
                const uint32_t idx = (c2 * S + c1) * S + c0;
                const uint32_t fx = (uint32_t)(((X0 & ((1ll << 40) - 1)) + (1ll << 25)) >> 26);
                const uint32_t fy = (uint32_t)(((X1 & ((1ll << 40) - 1)) + (1ll << 25)) >> 26);
                const uint32_t fz = (uint32_t)(((X2 & ((1ll << 40) - 1)) + (1ll << 25)) >> 26);
                pixel64(v, idx, fx, fy, fz, f0, f1, f2, S);
                ++n;
            }
        }
        if (!has_next) break;
        y_c = y_n; x0_c = x0_n; x1_c = x1_n; len_c = len_n;
        for (uint32_t k = 0; k < T; ++k) s_c[k] = s_n[k];
        w_c = w_n;
        slot ^= 1u;
    }
    return n;
}

template <bool BF16 = false, class RunSlot, class Sync>
inline uint32_t plane_pair_db64(int64_t* v, const uint32_t* h, bool do_mirror, const int32_t* lo, uint32_t S, int32_t r,
                                const int32_t* xm, RunSlot&& run, Sync&& sync) {
    int64_t a0[3], a1[3];
    for (uint32_t i = 0; i < 3; ++i) {
        a0[i] = (int64_t)(((uint64_t)h[2 * i + 1] << 32) | h[2 * i]);
        a1[i] = (int64_t)(((uint64_t)h[2 * i + 7] << 32) | h[2 * i + 6]);
    }
    const int32_t C = (int32_t)S - 1;
    const int32_t dy = 7 * C / 16 + 2;
    int64_t xc = 0, yc = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        const int64_t c2 = (int64_t)(2 * lo[i] + C);
        xc += a0[i] * c2;
        yc += a1[i] * c2;
    }
    const int32_t xm_p = (int32_t)(xc >> 43), ym_p = (int32_t)(yc >> 43);
    const int32_t xm_m = (int32_t)((-xc) >> 43), ym_m = (int32_t)((-yc) >> 43);
    const bool hit_p = (xm_p + dy + 2 >= 0) && (xm_p - dy - 2 <= r) && (ym_p + dy + 2 >= -r) && (ym_p - dy - 2 <= r);
    const bool hit_m = do_mirror && (xm_m + dy + 2 >= 0) && (xm_m - dy - 2 <= r) && (ym_m + dy + 2 >= -r) && (ym_m - dy - 2 <= r);
    if (!hit_p && !hit_m) return 0;

    const uint32_t T = h[20] & 0xff, sh16 = 15 + (h[20] >> 8);
    uint64_t wsum = 0;
    for (uint32_t k = 0; k < T; ++k) wsum += h[22 + 2 * k];
    const int64_t wsum16 = (int64_t)((wsum + (1ull << 15)) >> 16);

    uint32_t n = 0;
    if (hit_p) {
        n += plane_half_db64<BF16>(v, h, a0, a1, (h[18] & 1) != 0, T, sh16, wsum16, lo, S, r, xm, ym_p, dy, run, sync);
    }
    if (hit_m) {
        int64_t na0[3] = {-a0[0], -a0[1], -a0[2]};
        int64_t na1[3] = {-a1[0], -a1[1], -a1[2]};
        n += plane_half_db64<BF16>(v, h, na0, na1, true, T, sh16, wsum16, lo, S, r, xm, ym_m, dy, run, sync);
    }
    return n;
}
}  // namespace splat_cube

#ifndef SPLAT_CUBE_HOST
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto c_args = TensorAccessorArgs<0>();
    constexpr auto p_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto n_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<n_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = o_args.next_compile_time_args_offset();
    constexpr uint32_t S = get_compile_time_arg_val(base + 0), PP = get_compile_time_arg_val(base + 1);
    constexpr uint32_t MODE = get_compile_time_arg_val(base + 2);
    constexpr int32_t R = get_compile_time_arg_val(base + 3);                           // MODE 2: the image is 2 R + 1 rows of R + 1 pixels
    constexpr uint32_t NB = get_compile_time_arg_val(base + 4), OB = get_compile_time_arg_val(base + 5);   // MODE 2: bytes of normals, of the deal
    // Q: this processor's first buffer. Both dataflow processors of a tile run this kernel, each on its own cube
    // (Q = 0 and 5) and its own share of the deal; the normals and the deal are one copy that both of them load.
    constexpr uint32_t Q = get_compile_time_arg_val(base + 6);
    constexpr uint32_t ACC64 = get_compile_time_arg_val(base + 7);
    constexpr uint32_t BF16 = get_compile_time_arg_val(base + 8);
    constexpr uint32_t PBYTES = BF16 ? 4u : 8u;
    constexpr uint32_t N_OUT = S * S * S * 3;
    constexpr uint32_t N_BF16_EVEN = (N_OUT + 1u) & ~1u;
    constexpr uint32_t CB = ACC64 ? (S * S * S * 24) : (S * S * S * 36), FB = MODE == 5 ? N_BF16_EVEN * 2 : MODE == 4 ? N_OUT * 4 : N_OUT * 8, PB = (MODE == 3 || MODE == 4 || MODE == 5) ? FB : MODE == 2 ? (R + 1) * PBYTES : PP * 40, CHUNK = 8192, cb_c = Q, cb_p = Q + 1, cb_h = Q + 2, cb_n = 3, cb_o = 4;
    const auto sc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), CB);
    const auto sp = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), PB);
    cb_reserve_back(cb_c, 1); cb_reserve_back(cb_p, 1);
    const uint32_t lc = get_write_ptr(cb_c), lp = get_write_ptr(cb_p);
    uint32_t* v = reinterpret_cast<uint32_t*>(lc);
    const uint32_t* px = reinterpret_cast<const uint32_t*>(lp);
    constexpr uint32_t SB = ((R + 1) * PBYTES + 127) & ~63u;                                 // MODE 2: a source's row in L1
    const auto load = [&](uint32_t c) {
        for (uint32_t o = 0; o < CB; o += CHUNK) noc_async_read(sc.get_noc_addr(c, o), lc + o, CB - o < CHUNK ? CB - o : CHUNK);
        noc_async_read_barrier();
    };
    const auto store = [&](uint32_t c) {
        for (uint32_t o = 0; o < CB; o += CHUNK) noc_async_write(lc + o, sc.get_noc_addr(c, o), CB - o < CHUNK ? CB - o : CHUNK);
        noc_async_write_barrier();
    };
    if (MODE == 3 || MODE == 4 || MODE == 5) {
        // The volume back to the host: this core's cubes of the deal, every sum as float64 bits (MODE 3),
        // float32 bits (MODE 4), or bfloat16 bits (MODE 5), cube page c of the second tensor. Halo voxels go
        // as they are; the host adds them to their neighbours. The cube is left zero afterwards.
        const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(4), OB);
        const uint32_t first = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
        cb_reserve_back(cb_o, 1);
        const uint32_t lo_ = get_write_ptr(cb_o);
        for (uint32_t o = 0; o < OB; o += CHUNK) noc_async_read(so.get_noc_addr(0, o), lo_ + o, OB - o < CHUNK ? OB - o : CHUNK);
        noc_async_read_barrier();
        const int32_t* deal = reinterpret_cast<const int32_t*>(lo_) + 4 * first;
        for (uint32_t i = 0; i < n; ++i, deal += 4) {
            const uint32_t c = (uint32_t)deal[0];
            load(c);
            if constexpr (ACC64) {
                int64_t* v64 = reinterpret_cast<int64_t*>(lc);
                if constexpr (MODE == 5) {
                    uint16_t* v16 = reinterpret_cast<uint16_t*>(lc);
                    for (uint32_t j = 0; j < N_OUT; ++j) {
                        const uint32_t f = splat_cube::flt64_f32(v64[j]);
                        v16[j] = (uint16_t)((f + 0x7fffu + ((f >> 16) & 1u)) >> 16);
                    }
                    if constexpr (N_BF16_EVEN > N_OUT) v16[N_OUT] = 0;
                } else if constexpr (MODE == 4) {
                    for (uint32_t j = 0; j < N_OUT; ++j) {
                        v[j] = splat_cube::flt64_f32(v64[j]);
                    }
                } else {
                    for (uint32_t j = 0; j < N_OUT; ++j) {
                        const uint64_t f = splat_cube::flt64_f64(v64[j]);
                        v[2 * j] = (uint32_t)f; v[2 * j + 1] = (uint32_t)(f >> 32);
                    }
                }
            } else {
                if constexpr (MODE == 5) {
                    uint16_t* v16 = reinterpret_cast<uint16_t*>(lc);
                    for (uint32_t j = 0; j < N_OUT; ++j) {
                        const uint32_t f = splat_cube::flt32(v + 3 * j);
                        v16[j] = (uint16_t)((f + 0x7fffu + ((f >> 16) & 1u)) >> 16);
                    }
                    if constexpr (N_BF16_EVEN > N_OUT) v16[N_OUT] = 0;
                } else if constexpr (MODE == 4) {
                    for (uint32_t j = 0; j < N_OUT; ++j) {   // in place: sum j shrinks from words 3 j.. to j
                        v[j] = splat_cube::flt32(v + 3 * j);
                    }
                } else {
                    for (uint32_t j = 0; j < N_OUT; ++j) {   // in place: sum j shrinks from words 3 j.. to 2 j..
                        const uint64_t f = splat_cube::flt(v + 3 * j);
                        v[2 * j] = (uint32_t)f; v[2 * j + 1] = (uint32_t)(f >> 32);
                    }
                }
            }
            for (uint32_t o = 0; o < FB; o += CHUNK) noc_async_write(lc + o, sp.get_noc_addr(c, o), FB - o < CHUNK ? FB - o : CHUNK);
            noc_async_write_barrier();
            for (uint32_t j = 0; j < CB / 4; ++j) v[j] = 0;
            store(c);
        }
        return;
    }
    if (MODE == 6) {
        // Fast on-device zeroing of the resident cube volume across all cores at DRAM bandwidth.
        const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(4), OB);
        const uint32_t first = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
        cb_reserve_back(cb_o, 1);
        const uint32_t lo_ = get_write_ptr(cb_o);
        for (uint32_t o = 0; o < OB; o += CHUNK) noc_async_read(so.get_noc_addr(0, o), lo_ + o, OB - o < CHUNK ? OB - o : CHUNK);
        noc_async_read_barrier();
        for (uint32_t j = 0; j < CB / 4; ++j) v[j] = 0;
        const int32_t* deal = reinterpret_cast<const int32_t*>(lo_) + 4 * first;
        for (uint32_t i = 0; i < n; ++i, deal += 4) {
            const uint32_t c = (uint32_t)deal[0];
            store(c);
        }
        return;
    }
    if (MODE == 2) {
        // The job's form. The volume is the cube tensor, a page a cube. The host deals the cubes (four words each:
        // page, origin) so that the cores get alike; this core takes n of them from `first` and adds the batch's nh
        // half planes to each (half planes 2 o, 2 o + 1 are orientation o).
        const auto sh = TensorAccessor(h_args, get_common_arg_val<uint32_t>(2), splat_cube::HW * 4);
        const auto sn = TensorAccessor(n_args, get_common_arg_val<uint32_t>(3), NB);
        const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(4), OB);
        const uint32_t first = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1), nh = get_arg_val<uint32_t>(2);
        cb_reserve_back(cb_h, 1); cb_reserve_back(cb_n, 1); cb_reserve_back(cb_o, 1);
        const uint32_t lh = get_write_ptr(cb_h), ln = get_write_ptr(cb_n), lo_ = get_write_ptr(cb_o);
        for (uint32_t o = 0; o < NB; o += CHUNK) noc_async_read(sn.get_noc_addr(0, o), ln + o, NB - o < CHUNK ? NB - o : CHUNK);
        for (uint32_t o = 0; o < OB; o += CHUNK) noc_async_read(so.get_noc_addr(0, o), lo_ + o, OB - o < CHUNK ? OB - o : CHUNK);
        noc_async_read_barrier();
        const int32_t* nrm = reinterpret_cast<const int32_t*>(ln);
        const int32_t* deal = reinterpret_cast<const int32_t*>(lo_) + 4 * first;
        int32_t xm[R + 1];
        splat_cube::circle(R, xm);
        constexpr uint32_t PSLOT = (splat_cube::TM + 1) * SB;
        constexpr uint32_t HBYTES = splat_cube::HW * 4;
        for (uint32_t i = 0; i < n; ++i, deal += 4) {
            const uint32_t c = (uint32_t)deal[0];
            const int32_t* lo = deal + 1;
            load(c);
            uint32_t cur_o = 0;
            while (cur_o < nh && !splat_cube::near(nrm + 3 * (cur_o >> 1), lo, S - 1)) cur_o += 2;
            uint32_t hbuf = 0;
            if (cur_o < nh) {
                noc_async_read_page(cur_o, sh, lh);
            }
            while (cur_o < nh) {
                noc_async_read_barrier();
                uint32_t next_o = cur_o + 2;
                while (next_o < nh && !splat_cube::near(nrm + 3 * (next_o >> 1), lo, S - 1)) next_o += 2;
                const uint32_t cur_lh = lh + hbuf * HBYTES;
                const uint32_t next_hbuf = hbuf ^ 1u;
                if (next_o < nh) {
                    noc_async_read_page(next_o, sh, lh + next_hbuf * HBYTES);
                }
                if constexpr (ACC64) {
                    splat_cube::plane_pair_db64<BF16 != 0>(
                        reinterpret_cast<int64_t*>(lc), reinterpret_cast<const uint32_t*>(cur_lh), (cur_o + 1 < nh), lo, S, R, xm,
                        [&](uint32_t page, uint32_t x0, uint32_t len, uint32_t k, uint32_t slot) {
                            const uint32_t off = x0 * PBYTES, al = off & ~63u, at = lp + slot * PSLOT + k * SB;
                            noc_async_read(sp.get_noc_addr(page, al), at, off - al + len * PBYTES);
                            return reinterpret_cast<const uint32_t*>(at) + (off - al) / 4;
                        },
                        [] { noc_async_read_barrier(); });
                } else {
                    splat_cube::plane_pair_db<BF16 != 0>(
                        v, reinterpret_cast<const uint32_t*>(cur_lh), (cur_o + 1 < nh), lo, S, R, xm,
                        [&](uint32_t page, uint32_t x0, uint32_t len, uint32_t k, uint32_t slot) {
                            const uint32_t off = x0 * PBYTES, al = off & ~63u, at = lp + slot * PSLOT + k * SB;
                            noc_async_read(sp.get_noc_addr(page, al), at, off - al + len * PBYTES);
                            return reinterpret_cast<const uint32_t*>(at) + (off - al) / 4;
                        },
                        [] { noc_async_read_barrier(); });
                }
                cur_o = next_o;
                hbuf = next_hbuf;
            }
            store(c);
        }
        return;
    }
    const uint32_t core = get_arg_val<uint32_t>(0), page0 = get_arg_val<uint32_t>(1), nr = get_arg_val<uint32_t>(2);
    load(core);
    for (uint32_t r = 0; r < nr; ++r) {
        if (r == 0 || MODE == 0) {
            noc_async_read_page(page0 + r, sp, lp);
            noc_async_read_barrier();
        }
        for (uint32_t i = 0; i < PP; ++i) splat_cube::pixel(v, px + 10 * i, S);
    }
    store(core);
}
#endif
