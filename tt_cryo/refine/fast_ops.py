"""Small compiled C helpers for bit-exact host array packing in resident.py.

Compiled once on demand into ~/.cache/tt-relion/ with an atomic rename so concurrent device
servers share one .so without racing. Falls back to pure numpy if no C compiler is available.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

_C_SRC = r"""
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

void direct_operands_c(const float * __restrict__ xr, const float * __restrict__ xi, const float * __restrict__ w,
                       const int32_t * __restrict__ pix, const int32_t * __restrict__ dst_flat,
                       float * __restrict__ out, int N, int P, int n_pix, int stride) {
    memset(out, 0, (size_t)N * (size_t)stride * sizeof(float));
    if (pix == NULL) {
        #pragma omp parallel for schedule(static) if(N >= 4 && (size_t)N * (size_t)n_pix >= 32768)
        for (int i = 0; i < N; i++) {
            const float * __restrict__ rx = xr + (size_t)i * P;
            const float * __restrict__ ix = xi + (size_t)i * P;
            const float * __restrict__ wx = w  + (size_t)i * P;
            float * __restrict__ o = out + (size_t)i * stride;
            int j = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
            const __m256i vstep = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            for (; j + 8 <= n_pix; j += 8) {
                __m512d gd = _mm512_sqrt_pd(_mm512_cvtps_pd(_mm256_loadu_ps(wx + j)));
                __m256 fg  = _mm512_cvtpd_ps(gd);
                __m256 fgr = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(_mm256_loadu_ps(rx + j))));
                __m256 fgi = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(_mm256_loadu_ps(ix + j))));
                __m256i vd = _mm256_loadu_si256((const __m256i *)(dst_flat + j));
                const int d0 = dst_flat[j];
                if (_mm256_cmpeq_epi32_mask(vd, _mm256_add_epi32(_mm256_set1_epi32(d0), vstep)) == 0xFF) {
                    _mm256_storeu_ps(o + d0,      fg);
                    _mm256_storeu_ps(o + d0 + 32, fgr);
                    _mm256_storeu_ps(o + d0 + 64, fgi);
                } else {
                    float tg[8], tgr[8], tgi[8];
                    _mm256_storeu_ps(tg, fg);
                    _mm256_storeu_ps(tgr, fgr);
                    _mm256_storeu_ps(tgi, fgi);
                    for (int k = 0; k < 8; k++) {
                        int d = dst_flat[j + k];
                        o[d]      = tg[k];
                        o[d + 32] = tgr[k];
                        o[d + 64] = tgi[k];
                    }
                }
            }
#elif defined(__AVX2__)
            for (; j + 4 <= n_pix; j += 4) {
                __m256d gd = _mm256_sqrt_pd(_mm256_cvtps_pd(_mm_loadu_ps(wx + j)));
                __m128 fg  = _mm256_cvtpd_ps(gd);
                __m128 fgr = _mm256_cvtpd_ps(_mm256_mul_pd(gd, _mm256_cvtps_pd(_mm_loadu_ps(rx + j))));
                __m128 fgi = _mm256_cvtpd_ps(_mm256_mul_pd(gd, _mm256_cvtps_pd(_mm_loadu_ps(ix + j))));
                float tg[4], tgr[4], tgi[4];
                _mm_storeu_ps(tg, fg);
                _mm_storeu_ps(tgr, fgr);
                _mm_storeu_ps(tgi, fgi);
                for (int k = 0; k < 4; k++) {
                    int d = dst_flat[j + k];
                    o[d]      = tg[k];
                    o[d + 32] = tgr[k];
                    o[d + 64] = tgi[k];
                }
            }
#endif
            for (; j < n_pix; j++) {
                double g = sqrt((double)wx[j]);
                int d = dst_flat[j];
                o[d]      = (float)g;
                o[d + 32] = (float)(g * (double)rx[j]);
                o[d + 64] = (float)(g * (double)ix[j]);
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(N >= 4 && (size_t)N * (size_t)n_pix >= 32768)
        for (int i = 0; i < N; i++) {
            const float * __restrict__ rx = xr + (size_t)i * P;
            const float * __restrict__ ix = xi + (size_t)i * P;
            const float * __restrict__ wx = w  + (size_t)i * P;
            float * __restrict__ o = out + (size_t)i * stride;
            int j = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
            const __m256i vstep = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            for (; j + 8 <= n_pix; j += 8) {
                __m256i vp = _mm256_loadu_si256((const __m256i *)(pix + j));
                const int p0 = pix[j];
                __m256 fw, fr, fi;
                if (_mm256_cmpeq_epi32_mask(vp, _mm256_add_epi32(_mm256_set1_epi32(p0), vstep)) == 0xFF) {
                    fw = _mm256_loadu_ps(wx + p0);
                    fr = _mm256_loadu_ps(rx + p0);
                    fi = _mm256_loadu_ps(ix + p0);
                } else {
                    if (j + 24 <= n_pix) {
                        int pf = pix[j + 16];
                        _mm_prefetch((const char *)(wx + pf), _MM_HINT_T0);
                        _mm_prefetch((const char *)(rx + pf), _MM_HINT_T0);
                        _mm_prefetch((const char *)(ix + pf), _MM_HINT_T0);
                    }
                    fw = _mm256_i32gather_ps(wx, vp, 4);
                    fr = _mm256_i32gather_ps(rx, vp, 4);
                    fi = _mm256_i32gather_ps(ix, vp, 4);
                }
                __m512d gd = _mm512_sqrt_pd(_mm512_cvtps_pd(fw));
                __m256 fg  = _mm512_cvtpd_ps(gd);
                __m256 fgr = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(fr)));
                __m256 fgi = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(fi)));
                __m256i vd = _mm256_loadu_si256((const __m256i *)(dst_flat + j));
                const int d0 = dst_flat[j];
                if (_mm256_cmpeq_epi32_mask(vd, _mm256_add_epi32(_mm256_set1_epi32(d0), vstep)) == 0xFF) {
                    _mm256_storeu_ps(o + d0,      fg);
                    _mm256_storeu_ps(o + d0 + 32, fgr);
                    _mm256_storeu_ps(o + d0 + 64, fgi);
                } else {
                    float tg[8], tgr[8], tgi[8];
                    _mm256_storeu_ps(tg, fg);
                    _mm256_storeu_ps(tgr, fgr);
                    _mm256_storeu_ps(tgi, fgi);
                    for (int k = 0; k < 8; k++) {
                        int d = dst_flat[j + k];
                        o[d]      = tg[k];
                        o[d + 32] = tgr[k];
                        o[d + 64] = tgi[k];
                    }
                }
            }
#elif defined(__AVX2__)
            for (; j + 4 <= n_pix; j += 4) {
                __m128i vp = _mm_loadu_si128((const __m128i *)(pix + j));
                __m128 fw = _mm_i32gather_ps(wx, vp, 4);
                __m128 fr = _mm_i32gather_ps(rx, vp, 4);
                __m128 fi = _mm_i32gather_ps(ix, vp, 4);
                __m256d gd = _mm256_sqrt_pd(_mm256_cvtps_pd(fw));
                __m128 fg  = _mm256_cvtpd_ps(gd);
                __m128 fgr = _mm256_cvtpd_ps(_mm256_mul_pd(gd, _mm256_cvtps_pd(fr)));
                __m128 fgi = _mm256_cvtpd_ps(_mm256_mul_pd(gd, _mm256_cvtps_pd(fi)));
                float tg[4], tgr[4], tgi[4];
                _mm_storeu_ps(tg, fg);
                _mm_storeu_ps(tgr, fgr);
                _mm_storeu_ps(tgi, fgi);
                for (int k = 0; k < 4; k++) {
                    int d = dst_flat[j + k];
                    o[d]      = tg[k];
                    o[d + 32] = tgr[k];
                    o[d + 64] = tgi[k];
                }
            }
#endif
            for (; j < n_pix; j++) {
                int p = pix[j];
                double g = sqrt((double)wx[p]);
                int d = dst_flat[j];
                o[d]      = (float)g;
                o[d + 32] = (float)(g * (double)rx[p]);
                o[d + 64] = (float)(g * (double)ix[p]);
            }
        }
    }
}

void direct_operands_rm_c(const float * __restrict__ xr, const float * __restrict__ xi, const float * __restrict__ w,
                          const int32_t * __restrict__ pix, const int32_t * __restrict__ dst_rm,
                          float * __restrict__ out, int N, int N_pad, int P, int n_pix, int NC, int prezeroed) {
    const size_t pstride = (size_t)NC * 3072;
    if (pix == NULL) {
        #pragma omp parallel for schedule(static) if(N >= 4 && (size_t)N * (size_t)P >= 32768)
        for (int i = 0; i < N; i++) {
            const float * __restrict__ rx = xr + (size_t)i * P;
            const float * __restrict__ ix = xi + (size_t)i * P;
            const float * __restrict__ wx = w  + (size_t)i * P;
            float * __restrict__ o = out + (size_t)i * pstride;
            for (int c = 0; c < NC; c++) {
                int j0 = c * 1024;
                int rem = P - j0;
                int cnt = rem > 1024 ? 1024 : (rem > 0 ? rem : 0);
                float * __restrict__ og  = o + (size_t)c * 3072;
                float * __restrict__ or_ = og + 1024;
                float * __restrict__ oi_ = og + 2048;
                int l = 0;
#if defined(__AVX512F__)
                for (; l + 8 <= cnt; l += 8) {
                    __m512d gd = _mm512_sqrt_pd(_mm512_cvtps_pd(_mm256_loadu_ps(wx + j0 + l)));
                    __m512d rd = _mm512_cvtps_pd(_mm256_loadu_ps(rx + j0 + l));
                    __m512d id = _mm512_cvtps_pd(_mm256_loadu_ps(ix + j0 + l));
                    _mm256_storeu_ps(og  + l, _mm512_cvtpd_ps(gd));
                    _mm256_storeu_ps(or_ + l, _mm512_cvtpd_ps(_mm512_mul_pd(gd, rd)));
                    _mm256_storeu_ps(oi_ + l, _mm512_cvtpd_ps(_mm512_mul_pd(gd, id)));
                }
#endif
                for (; l < cnt; l++) {
                    double g = sqrt((double)wx[j0 + l]);
                    og[l]  = (float)g;
                    or_[l] = (float)(g * (double)rx[j0 + l]);
                    oi_[l] = (float)(g * (double)ix[j0 + l]);
                }
                if (!prezeroed && cnt < 1024) {
                    size_t z = (size_t)(1024 - cnt) * sizeof(float);
                    memset(og  + cnt, 0, z);
                    memset(or_ + cnt, 0, z);
                    memset(oi_ + cnt, 0, z);
                }
            }
        }
        if (N_pad > N) {
            memset(out + (size_t)N * pstride, 0, (size_t)(N_pad - N) * pstride * sizeof(float));
        }
    } else {
        #pragma omp parallel for schedule(static) if(N >= 4 && (size_t)N * (size_t)n_pix >= 32768)
        for (int i = 0; i < N; i++) {
            const float * __restrict__ rx = xr + (size_t)i * P;
            const float * __restrict__ ix = xi + (size_t)i * P;
            const float * __restrict__ wx = w  + (size_t)i * P;
            float * __restrict__ o = out + (size_t)i * pstride;
            if (!prezeroed) {
                memset(o, 0, (size_t)pstride * sizeof(float));
            }
            int j = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
            const __m256i vstep = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            for (; j + 8 <= n_pix; j += 8) {
                __m256i vp = _mm256_loadu_si256((const __m256i *)(pix + j));
                const int p0 = pix[j];
                __m256 fw, fr, fi;
                if (_mm256_cmpeq_epi32_mask(vp, _mm256_add_epi32(_mm256_set1_epi32(p0), vstep)) == 0xFF) {
                    fw = _mm256_loadu_ps(wx + p0);
                    fr = _mm256_loadu_ps(rx + p0);
                    fi = _mm256_loadu_ps(ix + p0);
                } else {
                    fw = _mm256_i32gather_ps(wx, vp, 4);
                    fr = _mm256_i32gather_ps(rx, vp, 4);
                    fi = _mm256_i32gather_ps(ix, vp, 4);
                }
                __m512d gd = _mm512_sqrt_pd(_mm512_cvtps_pd(fw));
                __m256 fg = _mm512_cvtpd_ps(gd);
                __m256 fgr = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(fr)));
                __m256 fgi = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(fi)));
                __m256i vd = _mm256_loadu_si256((const __m256i *)(dst_rm + j));
                const int d0 = dst_rm[j];
                if (_mm256_cmpeq_epi32_mask(vd, _mm256_add_epi32(_mm256_set1_epi32(d0), vstep)) == 0xFF) {
                    _mm256_storeu_ps(o + d0,        fg);
                    _mm256_storeu_ps(o + d0 + 1024, fgr);
                    _mm256_storeu_ps(o + d0 + 2048, fgi);
                } else {
                    float tg[8], tgr[8], tgi[8];
                    _mm256_storeu_ps(tg, fg);
                    _mm256_storeu_ps(tgr, fgr);
                    _mm256_storeu_ps(tgi, fgi);
                    for (int k = 0; k < 8; k++) {
                        int d = dst_rm[j + k];
                        o[d]        = tg[k];
                        o[d + 1024] = tgr[k];
                        o[d + 2048] = tgi[k];
                    }
                }
            }
#elif defined(__AVX512F__)
            for (; j + 8 <= n_pix; j += 8) {
                __m256i vp = _mm256_loadu_si256((const __m256i *)(pix + j));
                __m256 fw = _mm256_i32gather_ps(wx, vp, 4);
                __m256 fr = _mm256_i32gather_ps(rx, vp, 4);
                __m256 fi = _mm256_i32gather_ps(ix, vp, 4);
                __m512d gd = _mm512_sqrt_pd(_mm512_cvtps_pd(fw));
                __m256 fg = _mm512_cvtpd_ps(gd);
                __m256 fgr = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(fr)));
                __m256 fgi = _mm512_cvtpd_ps(_mm512_mul_pd(gd, _mm512_cvtps_pd(fi)));
                int d0 = dst_rm[j];
                if (dst_rm[j + 7] == d0 + 7) {
                    _mm256_storeu_ps(o + d0,        fg);
                    _mm256_storeu_ps(o + d0 + 1024, fgr);
                    _mm256_storeu_ps(o + d0 + 2048, fgi);
                } else {
                    float tg[8], tgr[8], tgi[8];
                    _mm256_storeu_ps(tg, fg);
                    _mm256_storeu_ps(tgr, fgr);
                    _mm256_storeu_ps(tgi, fgi);
                    for (int k = 0; k < 8; k++) {
                        int d = dst_rm[j + k];
                        o[d]        = tg[k];
                        o[d + 1024] = tgr[k];
                        o[d + 2048] = tgi[k];
                    }
                }
            }
#endif
            for (; j < n_pix; j++) {
                int p = pix[j];
                double g = sqrt((double)wx[p]);
                int d = dst_rm[j];
                o[d]        = (float)g;
                o[d + 1024] = (float)(g * (double)rx[p]);
                o[d + 2048] = (float)(g * (double)ix[p]);
            }
        }
        if (N_pad > N) {
            memset(out + (size_t)N * pstride, 0, (size_t)(N_pad - N) * pstride * sizeof(float));
        }
    }
}

int unpack_shells_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                    const int64_t *nt, int n_img, int sp, int S, int s0,
                    double *v_out, float *d2_out, const int64_t *d2_off,
                    double *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const size_t sp2 = (size_t)sp * 2;
    if (n_part >= 4 && (!d2_out || d2_off != NULL) && (!rows_out || row_off != NULL)) {
        size_t o_base_stack[1024];
        size_t *o_base = (n_part <= 1024) ? o_base_stack : (size_t *)malloc((size_t)n_part * sizeof(size_t));
        size_t acc = 0;
        for (int i = 0; i < n_part; i++) {
            o_base[i] = acc;
            acc += (size_t)on[i];
        }
        int err = 0;
        #pragma omp parallel for schedule(static) reduction(|:err) if(n_part >= 4 && acc * (size_t)n_img * (size_t)S >= 262144)
        for (int i = 0; i < n_part; i++) {
            const int64_t oi = on[i];
            const int64_t nii = ni[i];
            const int64_t nti = nt ? nt[i] : 0;
            int64_t k_row = nii - s0;
            if (k_row > n_img) k_row = n_img;
            if (k_row < 0) k_row = 0;
            int64_t k_d2 = nti - s0;
            if (k_d2 > n_img) k_d2 = n_img;
            if (k_d2 < 0) k_d2 = 0;
            float *dp = d2_out ? d2_out + d2_off[i] : NULL;
            double *rp_part = rows_out ? rows_out + row_off[i] : NULL;
            size_t og = o_base[i];
            for (int64_t o = 0; o < oi; o++, og++) {
                double *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
                int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
                if (v_out != NULL) k_lim = n_img;
                for (int t = 0; t < k_lim; t++) {
                    const uint32_t *p32 = u32 + (og * (size_t)n_img + (size_t)t) * sp2;
                    if (p32[sp2 - 1] != 0) { err = 1; continue; }
                    const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                    const int need_row = (rp != NULL && t < k_row);
                    if (!need_val && !need_row) continue;
                    const uint64_t *p64 = (const uint64_t *)p32;
                    if (need_val) {
                        uint64_t tot = 0;
                        int s = 0;
#if defined(__AVX512F__)
                        __m512i vtot = _mm512_setzero_si512();
                        for (; s + 8 <= sp; s += 8) {
                            vtot = _mm512_add_epi64(vtot, _mm512_loadu_si512((const void *)(p64 + s)));
                        }
                        tot = (uint64_t)_mm512_reduce_add_epi64(vtot);
#endif
                        for (; s < sp; s++) tot += p64[s];
                        double val = (double)tot * scale;
                        if (v_out != NULL) v_out[og * (size_t)n_img + (size_t)t] = val;
                        if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                    }
                    if (need_row) {
                        int s = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                        const __m512d vscale = _mm512_set1_pd(scale);
                        for (; s + 8 <= S; s += 8) {
                            __m512i vu = _mm512_loadu_si512((const void *)(p64 + s));
                            _mm512_storeu_pd(rp + s, _mm512_mul_pd(_mm512_cvtepu64_pd(vu), vscale));
                        }
#endif
                        for (; s < S; s++) rp[s] = (double)p64[s] * scale;
                        rp += S;
                    }
                }
            }
        }
        if (o_base != o_base_stack) free(o_base);
        return err ? -1 : 0;
    }
    size_t o_global = 0;
    double *rp_seq = rows_out;
    float *dp_seq = d2_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        double *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : NULL) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            double *rp = rp_part ? rp_part + (o * nii + s0) * S : rp_seq;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp2;
                if (p32[sp2 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                const uint64_t *p64 = (const uint64_t *)p32;
                if (need_val) {
                    uint64_t tot = 0;
                    int s = 0;
#if defined(__AVX512F__)
                    __m512i vtot = _mm512_setzero_si512();
                    for (; s + 8 <= sp; s += 8) {
                        vtot = _mm512_add_epi64(vtot, _mm512_loadu_si512((const void *)(p64 + s)));
                    }
                    tot = (uint64_t)_mm512_reduce_add_epi64(vtot);
#endif
                    for (; s < sp; s++) tot += p64[s];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    int s = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                    const __m512d vscale = _mm512_set1_pd(scale);
                    for (; s + 8 <= S; s += 8) {
                        __m512i vu = _mm512_loadu_si512((const void *)(p64 + s));
                        _mm512_storeu_pd(rp + s, _mm512_mul_pd(_mm512_cvtepu64_pd(vu), vscale));
                    }
#endif
                    for (; s < S; s++) rp[s] = (double)p64[s] * scale;
                    rp += S;
                }
            }
            if (!rp_part && rp_seq) rp_seq = rp;
        }
        if (dp_seq != NULL && d2_off == NULL) dp_seq += (size_t)nti * (size_t)oi;
    }
    return 0;
}

int unpack_shells_f32_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                        const int64_t *nt, int n_img, int sp, int S, int s0,
                        double *v_out, float *d2_out, const int64_t *d2_off,
                        double *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const size_t sp1 = (size_t)sp;
    if (n_part >= 4 && (!d2_out || d2_off != NULL) && (!rows_out || row_off != NULL)) {
        size_t o_base_stack[1024];
        size_t *o_base = (n_part <= 1024) ? o_base_stack : (size_t *)malloc((size_t)n_part * sizeof(size_t));
        size_t acc = 0;
        for (int i = 0; i < n_part; i++) { o_base[i] = acc; acc += (size_t)on[i]; }
        int err = 0;
        #pragma omp parallel for schedule(static) reduction(|:err) if(n_part >= 4 && acc * (size_t)n_img * (size_t)S >= 262144)
        for (int i = 0; i < n_part; i++) {
            const int64_t oi = on[i];
            const int64_t nii = ni[i];
            const int64_t nti = nt ? nt[i] : 0;
            int64_t k_row = nii - s0;
            if (k_row > n_img) k_row = n_img;
            if (k_row < 0) k_row = 0;
            int64_t k_d2 = nti - s0;
            if (k_d2 > n_img) k_d2 = n_img;
            if (k_d2 < 0) k_d2 = 0;
            float *dp = d2_out ? (d2_out + d2_off[i]) : NULL;
            double *rp_part = rows_out ? (rows_out + row_off[i]) : NULL;
            size_t og = o_base[i];
            for (int64_t o = 0; o < oi; o++, og++) {
                double *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
                int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
                if (v_out != NULL) k_lim = n_img;
                for (int t = 0; t < k_lim; t++) {
                    const uint32_t *p32 = u32 + (og * (size_t)n_img + (size_t)t) * sp1;
                    if (p32[sp1 - 1] != 0) { err = 1; continue; }
                    const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                    const int need_row = (rp != NULL && t < k_row);
                    if (!need_val && !need_row) continue;
                    if (need_val) {
                        uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                        double val = (double)tot * scale;
                        if (v_out != NULL) v_out[og * (size_t)n_img + (size_t)t] = val;
                        if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                    }
                    if (need_row) {
                        const float *pf = (const float *)p32;
                        int s = 0;
#ifdef __AVX512F__
                        for (; s + 8 <= S; s += 8) {
                            _mm512_storeu_pd(rp + s, _mm512_cvtps_pd(_mm256_loadu_ps(pf + s)));
                        }
#elif defined(__AVX2__)
                        for (; s + 4 <= S; s += 4) {
                            _mm256_storeu_pd(rp + s, _mm256_cvtps_pd(_mm_loadu_ps(pf + s)));
                        }
#endif
                        for (; s < S; s++) rp[s] = (double)pf[s];
                        rp += S;
                    }
                }
            }
        }
        if (o_base != o_base_stack) free(o_base);
        return err ? -1 : 0;
    }
    size_t o_global = 0;
    float *dp_seq = d2_out;
    double *rp_seq = rows_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        double *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : NULL) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            double *rp = rp_part ? rp_part + (o * nii + s0) * S : rp_seq;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp1;
                if (p32[sp1 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                if (need_val) {
                    uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    const float *pf = (const float *)p32;
                    int s = 0;
#ifdef __AVX512F__
                    for (; s + 8 <= S; s += 8) {
                        _mm512_storeu_pd(rp + s, _mm512_cvtps_pd(_mm256_loadu_ps(pf + s)));
                    }
#elif defined(__AVX2__)
                    for (; s + 4 <= S; s += 4) {
                        _mm256_storeu_pd(rp + s, _mm256_cvtps_pd(_mm_loadu_ps(pf + s)));
                    }
#endif
                    for (; s < S; s++) rp[s] = (double)pf[s];
                    rp += S;
                }
            }
            if (!rp_part && rp_seq) rp_seq = rp;
        }
        if (dp_seq != NULL && d2_off == NULL) dp_seq += (size_t)nti * (size_t)oi;
    }
    return 0;
}

int unpack_fold_c(const uint32_t * __restrict__ u32, int n_part,
                  const int64_t * __restrict__ on, const int64_t * __restrict__ nt,
                  int NG, int T, int s0, float * __restrict__ d2_out,
                  const int64_t * __restrict__ d2_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const int64_t n_img = (int64_t)NG * (int64_t)T;
    size_t o_global = 0;
    float *dp_seq = d2_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nti = nt[i];
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float * __restrict__ dp = d2_off ? d2_out + d2_off[i] : dp_seq;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            const uint32_t * __restrict__ base = u32 + o_global * (size_t)NG * 64;
            for (int g = 0; g < NG; g++) {
                if (base[(size_t)g * 64 + 63] != 0) return -1;
            }
            int64_t t = 0;
            for (int g = 0; g < NG && t < k_d2; g++) {
                int64_t rem = k_d2 - t;
                int lt_lim = (rem < T) ? (int)rem : T;
                const uint64_t * __restrict__ p64 = (const uint64_t *)(base + (size_t)g * 64);
                int lt = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                const __m512d vscale = _mm512_set1_pd(scale);
                for (; lt + 8 <= lt_lim; lt += 8) {
                    __m512i vu = _mm512_loadu_si512((const __m512i *)(p64 + lt));
                    __m256 vf = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtepu64_pd(vu), vscale));
                    float tmp[8];
                    _mm256_storeu_ps(tmp, vf);
                    for (int k = 0; k < 8; k++) {
                        dp[(size_t)(s0 + t + lt + k) * (size_t)oi + (size_t)o] = tmp[k];
                    }
                }
#endif
                for (; lt < lt_lim; lt++) {
                    dp[(size_t)(s0 + t + lt) * (size_t)oi + (size_t)o] = (float)((double)p64[lt] * scale);
                }
                t += lt_lim;
            }
        }
        if (d2_off == NULL) dp_seq += (size_t)nti * (size_t)oi;
    }
    return 0;
}

int64_t cand_unpack_raw_c(const uint32_t *o, int stride, const int64_t *cnt,
                          int nslots, int64_t *idx_out, float *val_out) {
    int64_t pos = 0;
    for (int j = 0; j < nslots; j++) {
        int64_t c = cnt[j];
        if (c <= 0) continue;
        const uint32_t *row = o + (size_t)j * (size_t)stride;
        for (int64_t k = 0; k < c; k++) {
            idx_out[pos] = (int64_t)row[2 * k];
            uint32_t vb = row[2 * k + 1];
            float vf;
            memcpy(&vf, &vb, sizeof(float));
            val_out[pos] = vf;
            pos++;
        }
    }
    return pos;
}

static void merge_sort_od(int32_t *oo, float *dl, int64_t n, int32_t *tmp_o, float *tmp_d) {
    const int64_t RUN = 16;
    for (int64_t start = 0; start < n; start += RUN) {
        int64_t end = start + RUN < n ? start + RUN : n;
        for (int64_t i = start + 1; i < end; i++) {
            int32_t ko = oo[i];
            float kd = dl[i];
            int64_t j = i - 1;
            while (j >= start && oo[j] > ko) {
                oo[j + 1] = oo[j];
                dl[j + 1] = dl[j];
                j--;
            }
            oo[j + 1] = ko;
            dl[j + 1] = kd;
        }
    }
    for (int64_t width = RUN; width < n; width <<= 1) {
        for (int64_t left = 0; left < n; left += 2 * width) {
            int64_t mid = left + width;
            if (mid >= n) continue;
            int64_t right = left + 2 * width;
            if (right > n) right = n;
            if (oo[mid - 1] <= oo[mid]) continue;
            int64_t i = left, j = mid, k = 0;
            while (i < mid && j < right) {
                if (oo[i] <= oo[j]) {
                    tmp_o[k] = oo[i];
                    tmp_d[k] = dl[i];
                    i++;
                } else {
                    tmp_o[k] = oo[j];
                    tmp_d[k] = dl[j];
                    j++;
                }
                k++;
            }
            while (i < mid) {
                tmp_o[k] = oo[i];
                tmp_d[k] = dl[i];
                i++; k++;
            }
            while (j < right) {
                tmp_o[k] = oo[j];
                tmp_d[k] = dl[j];
                j++; k++;
            }
            memcpy(oo + left, tmp_o, (size_t)k * sizeof(int32_t));
            memcpy(dl + left, tmp_d, (size_t)k * sizeof(float));
        }
    }
}

int64_t window_cut_count_c(int n_chunks,
                           const int64_t *const *rr_ptrs,
                           const float *const *vv_ptrs,
                           const int64_t *lens,
                           const double * __restrict__ plt, const int64_t * __restrict__ pn,
                           int64_t R, int64_t N, double window,
                           double * __restrict__ best, int64_t * __restrict__ row_cnt) {
    for (int64_t p = 0; p < N; p++) best[p] = INFINITY;
    memset(row_cnt, 0, (size_t)R * sizeof(int64_t));
    float *rmin = (float *)malloc((size_t)(R > 0 ? R : 1) * sizeof(float));
    double *bp_row = (double *)malloc((size_t)(R > 0 ? R : 1) * sizeof(double));
    float *hi_f = (float *)malloc((size_t)(R > 0 ? R : 1) * sizeof(float));
    if (!rmin || !bp_row || !hi_f) {
        free(rmin); free(bp_row); free(hi_f);
        return -1;
    }
    for (int64_t r = 0; r < R; r++) rmin[r] = INFINITY;
    for (int c = 0; c < n_chunks; c++) {
        const int64_t * __restrict__ rr = rr_ptrs[c];
        const float * __restrict__ vv = vv_ptrs[c];
        int64_t len = lens[c];
        for (int64_t i = 0; i < len; i++) {
            int64_t r = rr[i];
            if ((uint64_t)r >= (uint64_t)R) { free(rmin); free(bp_row); free(hi_f); return -1; }
            float v = vv[i];
            if (v < rmin[r]) rmin[r] = v;
        }
    }
    for (int64_t r = 0; r < R; r++) {
        if (isfinite(rmin[r])) {
            double v = 2.0 * (double)rmin[r] + plt[r];
            int64_t p = pn[r];
            if (v < best[p]) best[p] = v;
        }
    }
    for (int64_t p = 0; p < N; p++) {
        if (!isfinite(best[p])) { free(rmin); free(bp_row); free(hi_f); return -2; }
    }
    for (int64_t r = 0; r < R; r++) {
        double bp = best[pn[r]];
        bp_row[r] = bp;
        double thr = 0.5 * (window + bp - plt[r]);
        hi_f[r] = nextafterf((float)thr, INFINITY);
    }
    int64_t total = 0;
    for (int c = 0; c < n_chunks; c++) {
        const int64_t * __restrict__ rr = rr_ptrs[c];
        const float * __restrict__ vv = vv_ptrs[c];
        int64_t len = lens[c];
        for (int64_t i = 0; i < len; i++) {
            int64_t r = rr[i];
            float vf = vv[i];
            if (vf <= hi_f[r]) {
                double dl = 2.0 * (double)vf + plt[r] - bp_row[r];
                if (dl < window) {
                    row_cnt[r]++;
                    total++;
                }
            }
        }
    }
    free(rmin);
    free(bp_row);
    free(hi_f);
    return total;
}


int64_t dense_window_cut_count_c(int n_chunks,
                                 const float *const *d_ptrs,
                                 const int64_t *o_pads,
                                 const int64_t *o_lens,
                                 const int64_t *dr,
                                 const double *plt,
                                 const int64_t *pn,
                                 int64_t R, int64_t N, double window,
                                 double *best, int64_t *row_cnt) {
    int64_t total_O = 0;
    for (int c = 0; c < n_chunks; c++) total_O += o_lens[c];
    int use_omp = (R >= 16 && R * total_O >= 65536);
    double *rmin = (double *)malloc((size_t)(R > 0 ? R : 1) * sizeof(double));
    if (!rmin) return -1;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < R; r++) {
        int64_t dr_r = dr[r];
        float mn = INFINITY;
        for (int c = 0; c < n_chunks; c++) {
            const float * __restrict__ row = d_ptrs[c] + dr_r * o_pads[c];
            int64_t O = o_lens[c];
            int64_t j = 0;
#if defined(__AVX512F__)
            __m512 vmin = _mm512_set1_ps(mn);
            for (; j + 16 <= O; j += 16) {
                vmin = _mm512_min_ps(_mm512_loadu_ps(row + j), vmin);
            }
            float tmp[16];
            _mm512_storeu_ps(tmp, vmin);
            for (int k = 0; k < 16; k++) {
                if (tmp[k] < mn) mn = tmp[k];
            }
#elif defined(__AVX2__)
            __m256 vmin = _mm256_set1_ps(mn);
            for (; j + 8 <= O; j += 8) {
                vmin = _mm256_min_ps(_mm256_loadu_ps(row + j), vmin);
            }
            float tmp[8];
            _mm256_storeu_ps(tmp, vmin);
            for (int k = 0; k < 8; k++) {
                if (tmp[k] < mn) mn = tmp[k];
            }
#endif
            for (; j < O; j++) {
                float v = row[j];
                if (v < mn) mn = v;
            }
        }
        rmin[r] = 2.0 * (double)mn + plt[r];
    }
    for (int64_t p = 0; p < N; p++) best[p] = INFINITY;
    for (int64_t r = 0; r < R; r++) {
        int64_t p = pn[r];
        if (rmin[r] < best[p]) best[p] = rmin[r];
    }
    for (int64_t p = 0; p < N; p++) {
        if (!isfinite(best[p])) { free(rmin); return -2; }
    }
    int64_t total = 0;
    #pragma omp parallel for schedule(static) reduction(+:total) if(use_omp)
    for (int64_t r = 0; r < R; r++) {
        double best_p = best[pn[r]];
        if (rmin[r] - best_p >= window) {
            row_cnt[r] = 0;
            continue;
        }
        int64_t dr_r = dr[r];
        double plt_r = plt[r];
        double thr = (best_p + window - plt_r) * 0.5;
        float thr_f = (float)thr;
        if (isfinite(thr_f)) {
            while (isfinite(thr_f) && ((2.0 * (double)thr_f + plt_r) - best_p) >= window) {
                thr_f = nextafterf(thr_f, -INFINITY);
            }
            for (;;) {
                float nxt = nextafterf(thr_f, INFINITY);
                if (!isfinite(nxt) || ((2.0 * (double)nxt + plt_r) - best_p) >= window) break;
                thr_f = nxt;
            }
        }
        int64_t cnt = 0;
        for (int c = 0; c < n_chunks; c++) {
            const float * __restrict__ row = d_ptrs[c] + dr_r * o_pads[c];
            int64_t O = o_lens[c];
            int64_t c_cnt = 0;
            int64_t j = 0;
#if defined(__AVX512F__)
            __m512 vthr = _mm512_set1_ps(thr_f);
            for (; j + 16 <= O; j += 16) {
                __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(row + j), vthr, _CMP_LE_OQ);
                c_cnt += __builtin_popcount((unsigned)m);
            }
#elif defined(__AVX2__)
            __m256 vthr = _mm256_set1_ps(thr_f);
            for (; j + 8 <= O; j += 8) {
                int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + j), vthr, _CMP_LE_OQ));
                c_cnt += __builtin_popcount((unsigned)m);
            }
#endif
            for (; j < O; j++) {
                c_cnt += (row[j] <= thr_f);
            }
            cnt += c_cnt;
        }
        row_cnt[r] = cnt;
        total += cnt;
    }
    free(rmin);
    return total;
}

int dense_window_cut_scatter_c(int n_chunks,
                               const float *const *d_ptrs,
                               const int64_t *o_pads,
                               const int64_t *o_offs,
                               const int64_t *o_lens,
                               const int64_t *dr,
                               const double *plt,
                               const int64_t *pn,
                               int64_t R, double window,
                               const double *best, const int64_t *row_cnt,
                               int32_t *out_rr, int32_t *out_oo, float *out_dl) {
    int64_t *off = (int64_t *)malloc((size_t)(R + 1) * sizeof(int64_t));
    if (!off) return -1;
    off[0] = 0;
    for (int64_t r = 0; r < R; r++) off[r + 1] = off[r] + row_cnt[r];
    int64_t total_out = off[R];
    int use_omp = (R >= 16 && total_out >= 32768);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < R; r++) {
        if (row_cnt[r] == 0) continue;
        int64_t dr_r = dr[r];
        double plt_r = plt[r];
        double best_p = best[pn[r]];
        double thr = (best_p + window - plt_r) * 0.5;
        float thr_f = (float)thr;
        if (isfinite(thr_f)) {
            while (isfinite(thr_f) && ((2.0 * (double)thr_f + plt_r) - best_p) >= window) {
                thr_f = nextafterf(thr_f, -INFINITY);
            }
            for (;;) {
                float nxt = nextafterf(thr_f, INFINITY);
                if (!isfinite(nxt) || ((2.0 * (double)nxt + plt_r) - best_p) >= window) break;
                thr_f = nxt;
            }
        }
        int64_t pos = off[r];
        int32_t r32 = (int32_t)r;
        for (int c = 0; c < n_chunks; c++) {
            const float * __restrict__ row = d_ptrs[c] + dr_r * o_pads[c];
            int64_t O = o_lens[c];
            int32_t o0 = (int32_t)o_offs[c];
            int64_t j = 0;
#if defined(__AVX512F__)
            __m512 vthr = _mm512_set1_ps(thr_f);
            for (; j + 16 <= O; j += 16) {
                unsigned m = (unsigned)_mm512_cmp_ps_mask(_mm512_loadu_ps(row + j), vthr, _CMP_LE_OQ);
                while (m) {
                    int bit = __builtin_ctz(m);
                    int64_t jj = j + bit;
                    out_rr[pos] = r32;
                    out_oo[pos] = o0 + (int32_t)jj;
                    out_dl[pos] = (float)((2.0 * (double)row[jj] + plt_r) - best_p);
                    pos++;
                    m &= m - 1;
                }
            }
#elif defined(__AVX2__)
            __m256 vthr = _mm256_set1_ps(thr_f);
            for (; j + 8 <= O; j += 8) {
                unsigned m = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + j), vthr, _CMP_LE_OQ));
                while (m) {
                    int bit = __builtin_ctz(m);
                    int64_t jj = j + bit;
                    out_rr[pos] = r32;
                    out_oo[pos] = o0 + (int32_t)jj;
                    out_dl[pos] = (float)((2.0 * (double)row[jj] + plt_r) - best_p);
                    pos++;
                    m &= m - 1;
                }
            }
#endif
            for (; j < O; j++) {
                float v = row[j];
                if (v <= thr_f) {
                    out_rr[pos] = r32;
                    out_oo[pos] = o0 + (int32_t)j;
                    out_dl[pos] = (float)((2.0 * (double)v + plt_r) - best_p);
                    pos++;
                }
            }
        }
    }
    free(off);
    return 0;
}

int window_cut_scatter_sort_c(int n_chunks,
                              const int64_t *const *rr_ptrs,
                              const int64_t *const *oo_ptrs,
                              const float *const *vv_ptrs,
                              const int64_t *lens,
                              const double * __restrict__ plt, const int64_t * __restrict__ pn,
                              int64_t R, double window,
                              const double * __restrict__ best, const int64_t * __restrict__ row_cnt,
                              int32_t * __restrict__ out_rr, int32_t * __restrict__ out_oo, float * __restrict__ out_dl) {
    int64_t *off = (int64_t *)malloc((size_t)(R + 1) * sizeof(int64_t));
    int64_t *cur = (int64_t *)malloc((size_t)(R > 0 ? R : 1) * sizeof(int64_t));
    uint8_t *sorted = (uint8_t *)malloc((size_t)(R > 0 ? R : 1));
    int32_t *last_o = (int32_t *)malloc((size_t)(R > 0 ? R : 1) * sizeof(int32_t));
    double *bp_row = (double *)malloc((size_t)(R > 0 ? R : 1) * sizeof(double));
    float *hi_f = (float *)malloc((size_t)(R > 0 ? R : 1) * sizeof(float));
    if (!off || !cur || !sorted || !last_o || !bp_row || !hi_f) {
        free(off); free(cur); free(sorted); free(last_o); free(bp_row); free(hi_f);
        return -1;
    }
    off[0] = 0;
    int64_t max_cnt = 0;
    for (int64_t r = 0; r < R; r++) {
        int64_t cnt = row_cnt[r];
        off[r + 1] = off[r] + cnt;
        cur[r] = off[r];
        sorted[r] = 1;
        last_o[r] = INT32_MIN;
        double bp = best[pn[r]];
        bp_row[r] = bp;
        hi_f[r] = nextafterf((float)(0.5 * (window + bp - plt[r])), INFINITY);
        if (cnt > max_cnt) max_cnt = cnt;
    }
    for (int c = 0; c < n_chunks; c++) {
        const int64_t * __restrict__ rr = rr_ptrs[c];
        const int64_t * __restrict__ oo = oo_ptrs[c];
        const float * __restrict__ vv = vv_ptrs[c];
        int64_t len = lens[c];
        for (int64_t i = 0; i < len; i++) {
            int64_t r = rr[i];
            float vf = vv[i];
            if (vf <= hi_f[r]) {
                double dl = 2.0 * (double)vf + plt[r] - bp_row[r];
                if (dl < window) {
                    int64_t pos = cur[r]++;
                    int32_t o32 = (int32_t)oo[i];
                    out_rr[pos] = (int32_t)r;
                    out_oo[pos] = o32;
                    out_dl[pos] = (float)dl;
                    if (o32 < last_o[r]) sorted[r] = 0;
                    last_o[r] = o32;
                }
            }
        }
    }
    if (max_cnt > 1) {
        int32_t *tmp_o = (int32_t *)malloc((size_t)max_cnt * sizeof(int32_t));
        float *tmp_d = (float *)malloc((size_t)max_cnt * sizeof(float));
        if (!tmp_o || !tmp_d) {
            free(tmp_o); free(tmp_d);
            free(off); free(cur); free(sorted); free(last_o); free(bp_row); free(hi_f);
            return -1;
        }
        for (int64_t r = 0; r < R; r++) {
            int64_t cnt = row_cnt[r];
            if (cnt > 1 && !sorted[r]) {
                merge_sort_od(out_oo + off[r], out_dl + off[r], cnt, tmp_o, tmp_d);
            }
        }
        free(tmp_o);
        free(tmp_d);
    }
    free(off);
    free(cur);
    free(sorted);
    free(last_o);
    free(bp_row);
    free(hi_f);
    return 0;
}

static inline int64_t _fast_div_idx(uint64_t u, uint64_t d, double inv_d) {
    if (u < 0x100000000ULL && d < 0x100000000ULL) {
        uint64_t q = (uint64_t)((double)(uint32_t)u * inv_d);
        if ((q + 1) * d <= u) q++;
        else if (q * d > u) q--;
        return (int64_t)q;
    }
    return (int64_t)(u / d);
}

int64_t window_cut_idx_count_c(int n_chunks,
                               const int64_t *const *idx_ptrs,
                               const float *const *vv_ptrs,
                               const int64_t *lens,
                               const int64_t *O_arr,
                               const int64_t * __restrict__ row_of, int64_t rows,
                               const double * __restrict__ plt, const int64_t * __restrict__ pn,
                               int64_t R, int64_t N, double window,
                               double * __restrict__ best, int64_t * __restrict__ row_cnt) {
    for (int64_t p = 0; p < N; p++) best[p] = INFINITY;
    memset(row_cnt, 0, (size_t)R * sizeof(int64_t));
    size_t n_rows = (size_t)(rows > 0 ? rows : 1);
    double *plt_dev = (double *)malloc(n_rows * sizeof(double));
    int64_t *pn_dev = (int64_t *)malloc(n_rows * sizeof(int64_t));
    double *bp_dev = (double *)malloc(n_rows * sizeof(double));
    int64_t *rc_dev = (int64_t *)calloc(n_rows, sizeof(int64_t));
    if (!plt_dev || !pn_dev || !bp_dev || !rc_dev) {
        free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev);
        return -1;
    }
    for (int64_t r_dev = 0; r_dev < rows; r_dev++) {
        int64_t r = row_of[r_dev];
        if (r >= 0 && r < R) {
            plt_dev[r_dev] = plt[r];
            pn_dev[r_dev] = pn[r];
        } else {
            plt_dev[r_dev] = 0.0;
            pn_dev[r_dev] = -1;
        }
    }
    for (int c = 0; c < n_chunks; c++) {
        const int64_t * __restrict__ idx = idx_ptrs[c];
        const float * __restrict__ vv = vv_ptrs[c];
        int64_t len = lens[c];
        uint64_t O_c = (uint64_t)O_arr[c];
        if (O_c == 0) continue;
        if ((O_c & (O_c - 1)) == 0) {
            int shift = __builtin_ctzll(O_c);
            for (int64_t i = 0; i < len; i++) {
                int64_t u_s = idx[i];
                if (u_s < 0) { free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev); return -1; }
                int64_t r_dev = (int64_t)((uint64_t)u_s >> shift);
                if (r_dev < 0 || r_dev >= rows) { free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev); return -1; }
                int64_t p = pn_dev[r_dev];
                if (p < 0) { free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev); return -1; }
                double v = 2.0 * (double)vv[i] + plt_dev[r_dev];
                if (v < best[p]) best[p] = v;
            }
        } else {
            double inv_O = 1.0 / (double)O_c;
            for (int64_t i = 0; i < len; i++) {
                int64_t u_s = idx[i];
                if (u_s < 0) { free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev); return -1; }
                int64_t r_dev = _fast_div_idx((uint64_t)u_s, O_c, inv_O);
                if (r_dev < 0 || r_dev >= rows) { free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev); return -1; }
                int64_t p = pn_dev[r_dev];
                if (p < 0) { free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev); return -1; }
                double v = 2.0 * (double)vv[i] + plt_dev[r_dev];
                if (v < best[p]) best[p] = v;
            }
        }
    }
    for (int64_t p = 0; p < N; p++) {
        if (!isfinite(best[p])) {
            free(plt_dev); free(pn_dev); free(bp_dev); free(rc_dev);
            return -2;
        }
    }
    for (int64_t r_dev = 0; r_dev < rows; r_dev++) {
        int64_t p = pn_dev[r_dev];
        bp_dev[r_dev] = (p >= 0) ? best[p] : 0.0;
    }
    int64_t total = 0;
    for (int c = 0; c < n_chunks; c++) {
        const int64_t * __restrict__ idx = idx_ptrs[c];
        const float * __restrict__ vv = vv_ptrs[c];
        int64_t len = lens[c];
        uint64_t O_c = (uint64_t)O_arr[c];
        if (O_c == 0) continue;
        if ((O_c & (O_c - 1)) == 0) {
            int shift = __builtin_ctzll(O_c);
            for (int64_t i = 0; i < len; i++) {
                int64_t r_dev = (int64_t)((uint64_t)idx[i] >> shift);
                double dl = 2.0 * (double)vv[i] + plt_dev[r_dev] - bp_dev[r_dev];
                if (dl < window) {
                    rc_dev[r_dev]++;
                    total++;
                }
            }
        } else {
            double inv_O = 1.0 / (double)O_c;
            for (int64_t i = 0; i < len; i++) {
                int64_t r_dev = _fast_div_idx((uint64_t)idx[i], O_c, inv_O);
                double dl = 2.0 * (double)vv[i] + plt_dev[r_dev] - bp_dev[r_dev];
                if (dl < window) {
                    rc_dev[r_dev]++;
                    total++;
                }
            }
        }
    }
    for (int64_t r_dev = 0; r_dev < rows; r_dev++) {
        if (rc_dev[r_dev] > 0) row_cnt[row_of[r_dev]] += rc_dev[r_dev];
    }
    free(plt_dev);
    free(pn_dev);
    free(bp_dev);
    free(rc_dev);
    return total;
}

int window_cut_idx_scatter_sort_c(int n_chunks,
                                  const int64_t *const *idx_ptrs,
                                  const float *const *vv_ptrs,
                                  const int64_t *lens,
                                  const int64_t *O_arr,
                                  const int64_t *o0_arr,
                                  const int64_t * __restrict__ row_of, int64_t rows,
                                  const double * __restrict__ plt, const int64_t * __restrict__ pn,
                                  int64_t R, double window,
                                  const double * __restrict__ best, const int64_t * __restrict__ row_cnt,
                                  int32_t * __restrict__ out_rr, int32_t * __restrict__ out_oo, float * __restrict__ out_dl) {
    size_t n_rows = (size_t)(rows > 0 ? rows : 1);
    int64_t *off = (int64_t *)malloc((size_t)(R + 1) * sizeof(int64_t));
    int64_t *cur = (int64_t *)malloc((size_t)(R > 0 ? R : 1) * sizeof(int64_t));
    uint8_t *sorted = (uint8_t *)malloc((size_t)(R > 0 ? R : 1));
    int32_t *last_o = (int32_t *)malloc((size_t)(R > 0 ? R : 1) * sizeof(int32_t));
    double *plt_dev = (double *)malloc(n_rows * sizeof(double));
    double *bp_dev = (double *)malloc(n_rows * sizeof(double));
    if (!off || !cur || !sorted || !last_o || !plt_dev || !bp_dev) {
        free(off); free(cur); free(sorted); free(last_o); free(plt_dev); free(bp_dev);
        return -1;
    }
    off[0] = 0;
    int64_t max_cnt = 0;
    for (int64_t r = 0; r < R; r++) {
        int64_t cnt = row_cnt[r];
        off[r + 1] = off[r] + cnt;
        cur[r] = off[r];
        sorted[r] = 1;
        last_o[r] = INT32_MIN;
        if (cnt > max_cnt) max_cnt = cnt;
    }
    for (int64_t r_dev = 0; r_dev < rows; r_dev++) {
        int64_t r = row_of[r_dev];
        if (r >= 0 && r < R) {
            plt_dev[r_dev] = plt[r];
            bp_dev[r_dev] = best[pn[r]];
        } else {
            plt_dev[r_dev] = 0.0;
            bp_dev[r_dev] = 0.0;
        }
    }
    for (int c = 0; c < n_chunks; c++) {
        const int64_t * __restrict__ idx = idx_ptrs[c];
        const float * __restrict__ vv = vv_ptrs[c];
        int64_t len = lens[c];
        uint64_t O_c = (uint64_t)O_arr[c];
        int64_t o0_c = o0_arr[c];
        if (O_c == 0) continue;
        if ((O_c & (O_c - 1)) == 0) {
            int shift = __builtin_ctzll(O_c);
            uint64_t mask = O_c - 1;
            for (int64_t i = 0; i < len; i++) {
                uint64_t u = (uint64_t)idx[i];
                int64_t r_dev = (int64_t)(u >> shift);
                double dl = 2.0 * (double)vv[i] + plt_dev[r_dev] - bp_dev[r_dev];
                if (dl < window) {
                    int64_t r = row_of[r_dev];
                    int64_t pos = cur[r]++;
                    int32_t o32 = (int32_t)((int64_t)(u & mask) + o0_c);
                    out_rr[pos] = (int32_t)r;
                    out_oo[pos] = o32;
                    out_dl[pos] = (float)dl;
                    if (o32 < last_o[r]) sorted[r] = 0;
                    last_o[r] = o32;
                }
            }
        } else {
            double inv_O = 1.0 / (double)O_c;
            for (int64_t i = 0; i < len; i++) {
                uint64_t u = (uint64_t)idx[i];
                int64_t r_dev = _fast_div_idx(u, O_c, inv_O);
                double dl = 2.0 * (double)vv[i] + plt_dev[r_dev] - bp_dev[r_dev];
                if (dl < window) {
                    int64_t r = row_of[r_dev];
                    int64_t pos = cur[r]++;
                    int32_t o32 = (int32_t)((int64_t)(u - (uint64_t)r_dev * O_c) + o0_c);
                    out_rr[pos] = (int32_t)r;
                    out_oo[pos] = o32;
                    out_dl[pos] = (float)dl;
                    if (o32 < last_o[r]) sorted[r] = 0;
                    last_o[r] = o32;
                }
            }
        }
    }
    if (max_cnt > 1) {
        int32_t *tmp_o = (int32_t *)malloc((size_t)max_cnt * sizeof(int32_t));
        float *tmp_d = (float *)malloc((size_t)max_cnt * sizeof(float));
        if (!tmp_o || !tmp_d) {
            free(tmp_o); free(tmp_d);
            free(off); free(cur); free(sorted); free(last_o); free(plt_dev); free(bp_dev);
            return -1;
        }
        for (int64_t r = 0; r < R; r++) {
            int64_t cnt = row_cnt[r];
            if (cnt > 1 && !sorted[r]) {
                merge_sort_od(out_oo + off[r], out_dl + off[r], cnt, tmp_o, tmp_d);
            }
        }
        free(tmp_o);
        free(tmp_d);
    }
    free(off);
    free(cur);
    free(sorted);
    free(last_o);
    free(plt_dev);
    free(bp_dev);
    return 0;
}

/*
 * Exact float32 2D bilinear projection for K classes (mdlZ == 0).
 * mdls: K * nvox * 2 float32 (contiguous [K, X*Y, 2])
 * eul:  O_tot * 9 float32
 * cls_counts: K int32
 * x, y: P float32
 * out_r, out_i: O_tot * P float32
 */
void project_2d_multi_c(
    const float * __restrict__ mdls,
    const float * __restrict__ eul,
    const int32_t * __restrict__ cls_counts,
    int K,
    const float * __restrict__ x,
    const float * __restrict__ y,
    int P,
    int X,
    int Y,
    int initY,
    int maxR2,
    float pf,
    float * __restrict__ out_r,
    float * __restrict__ out_i
) {
    const int64_t nvox = (int64_t)X * (int64_t)Y;
    const int64_t max_base = nvox > (int64_t)X + 2 ? (nvox - (int64_t)X - 2) : 0;

    int *cls_off = (int *)malloc((size_t)(K + 1) * sizeof(int));
    if (!cls_off) return;
    cls_off[0] = 0;
    for (int k = 0; k < K; k++) cls_off[k + 1] = cls_off[k] + cls_counts[k];

    /* Check if all non-empty classes share identical orientation matrices (common Class2D case). */
    int first_k = -1;
    int shared_eul = 1;
    for (int k = 0; k < K; k++) {
        if (cls_counts[k] <= 0) continue;
        if (first_k < 0) { first_k = k; continue; }
        if (cls_counts[k] != cls_counts[first_k] ||
            memcmp(eul + (size_t)cls_off[k] * 9, eul + (size_t)cls_off[first_k] * 9,
                   (size_t)cls_counts[k] * 9 * sizeof(float)) != 0) {
            shared_eul = 0;
            break;
        }
    }
    if (first_k < 0) {
        free(cls_off);
        return;
    }

    if (shared_eul) {
        const int cnt = cls_counts[first_k];
        const size_t np = (size_t)cnt * (size_t)P;
        int32_t *base_arr = (int32_t *)malloc(np * sizeof(int32_t));
        float *fx_arr = (float *)malloc(np * sizeof(float));
        float *fy_arr = (float *)malloc(np * sizeof(float));
        uint8_t *flags = (uint8_t *)malloc(np * sizeof(uint8_t)); /* bit0=inside, bit1=invers */
        if (base_arr && fx_arr && fy_arr && flags) {
            const float *ek = eul + (size_t)cls_off[first_k] * 9;
            #pragma omp parallel for schedule(static) if(cnt >= 8)
            for (int oi = 0; oi < cnt; oi++) {
                const float e0 = ek[oi * 9 + 0], e1 = ek[oi * 9 + 1];
                const float e3 = ek[oi * 9 + 3], e4 = ek[oi * 9 + 4];
                const size_t row = (size_t)oi * (size_t)P;
                for (int pi = 0; pi < P; pi++) {
                    const float xx = x[pi], yy = y[pi];
                    float xp = (e0 * xx + e1 * yy) * pf;
                    float yp = (e3 * xx + e4 * yy) * pf;
                    const int inside = ((int64_t)truncf(xp * xp + yp * yp) <= (int64_t)maxR2) ? 1 : 0;
                    const int invers = (xp < 0.0f) ? 1 : 0;
                    if (invers) { xp = -xp; yp = -yp; }
                    const float x0f = floorf(xp);
                    const float y0f = floorf(yp);
                    int64_t b = ((int64_t)y0f - (int64_t)initY) * (int64_t)X + (int64_t)x0f;
                    if (b < 0) b = 0;
                    else if (b > max_base) b = max_base;
                    base_arr[row + pi] = (int32_t)b;
                    fx_arr[row + pi] = xp - x0f;
                    fy_arr[row + pi] = yp - y0f;
                    flags[row + pi] = (uint8_t)(inside | (invers << 1));
                }
            }
            #pragma omp parallel for schedule(static) if(K >= 2)
            for (int k = 0; k < K; k++) {
                if (cls_counts[k] <= 0) continue;
                const float *mk = mdls + (size_t)k * (size_t)nvox * 2;
                float *orr = out_r + (size_t)cls_off[k] * (size_t)P;
                float *ori = out_i + (size_t)cls_off[k] * (size_t)P;
                for (size_t idx = 0; idx < np; idx++) {
                    const uint8_t fl = flags[idx];
                    if (!(fl & 1)) {
                        orr[idx] = 0.0f;
                        ori[idx] = 0.0f;
                        continue;
                    }
                    const int32_t b = base_arr[idx];
                    const float fx = fx_arr[idx];
                    const float fy = fy_arr[idx];
                    const int64_t i00 = (int64_t)b * 2;
                    const int64_t i01 = i00 + 2;
                    const int64_t i10 = i00 + (int64_t)X * 2;
                    const int64_t i11 = i10 + 2;
                    const float r00 = mk[i00],     im00 = mk[i00 + 1];
                    const float r01 = mk[i01],     im01 = mk[i01 + 1];
                    const float r10 = mk[i10],     im10 = mk[i10 + 1];
                    const float r11 = mk[i11],     im11 = mk[i11 + 1];
                    const float rx0 = r00 + (r01 - r00) * fx;
                    const float rx1 = r10 + (r11 - r10) * fx;
                    const float ix0 = im00 + (im01 - im00) * fx;
                    const float ix1 = im10 + (im11 - im10) * fx;
                    const float vr = rx0 + (rx1 - rx0) * fy;
                    const float vi = ix0 + (ix1 - ix0) * fy;
                    orr[idx] = vr;
                    ori[idx] = (fl & 2) ? -vi : vi;
                }
            }
            free(base_arr); free(fx_arr); free(fy_arr); free(flags);
            free(cls_off);
            return;
        }
        free(base_arr); free(fx_arr); free(fy_arr); free(flags);
    }

    /* General per-class orientation sets. */
    #pragma omp parallel for schedule(dynamic) if(K >= 2)
    for (int k = 0; k < K; k++) {
        const int cnt = cls_counts[k];
        if (cnt <= 0) continue;
        const float *ek = eul + (size_t)cls_off[k] * 9;
        const float *mk = mdls + (size_t)k * (size_t)nvox * 2;
        float *orr = out_r + (size_t)cls_off[k] * (size_t)P;
        float *ori = out_i + (size_t)cls_off[k] * (size_t)P;
        for (int oi = 0; oi < cnt; oi++) {
            const float e0 = ek[oi * 9 + 0], e1 = ek[oi * 9 + 1];
            const float e3 = ek[oi * 9 + 3], e4 = ek[oi * 9 + 4];
            const size_t row = (size_t)oi * (size_t)P;
            for (int pi = 0; pi < P; pi++) {
                const float xx = x[pi], yy = y[pi];
                float xp = (e0 * xx + e1 * yy) * pf;
                float yp = (e3 * xx + e4 * yy) * pf;
                if ((int64_t)truncf(xp * xp + yp * yp) > (int64_t)maxR2) {
                    orr[row + pi] = 0.0f;
                    ori[row + pi] = 0.0f;
                    continue;
                }
                const int invers = (xp < 0.0f) ? 1 : 0;
                if (invers) { xp = -xp; yp = -yp; }
                const float x0f = floorf(xp);
                const float y0f = floorf(yp);
                const float fx = xp - x0f;
                const float fy = yp - y0f;
                int64_t b = ((int64_t)y0f - (int64_t)initY) * (int64_t)X + (int64_t)x0f;
                if (b < 0) b = 0;
                else if (b > max_base) b = max_base;
                const int64_t i00 = b * 2;
                const int64_t i01 = i00 + 2;
                const int64_t i10 = i00 + (int64_t)X * 2;
                const int64_t i11 = i10 + 2;
                const float r00 = mk[i00],     im00 = mk[i00 + 1];
                const float r01 = mk[i01],     im01 = mk[i01 + 1];
                const float r10 = mk[i10],     im10 = mk[i10 + 1];
                const float r11 = mk[i11],     im11 = mk[i11 + 1];
                const float rx0 = r00 + (r01 - r00) * fx;
                const float rx1 = r10 + (r11 - r10) * fx;
                const float ix0 = im00 + (im01 - im00) * fx;
                const float ix1 = im10 + (im11 - im10) * fx;
                orr[row + pi] = rx0 + (rx1 - rx0) * fy;
                const float vi = ix0 + (ix1 - ix0) * fy;
                ori[row + pi] = invers ? -vi : vi;
            }
        }
    }
    free(cls_off);
}
void shift_operands_kchip_c(const float * __restrict__ xr, const float * __restrict__ xi,
                            const float * __restrict__ w,
                            const int64_t * __restrict__ sel, int n_sel, int P, int NC, int W, int nb,
                            const float * __restrict__ s_opt, const float * __restrict__ s2_opt,
                            float * __restrict__ U_out, float * __restrict__ V_out,
                            float * __restrict__ A2_out, float * __restrict__ M_out,
                            double * __restrict__ nx_out) {
    const size_t K = (size_t)NC * (size_t)(2 * W);
    #pragma omp parallel for schedule(static) if(n_sel >= 2 && (size_t)n_sel * (size_t)P >= 32768)
    for (int r = 0; r < n_sel; r++) {
        const int64_t im = sel[r];
        const float * __restrict__ rx = xr + (size_t)im * (size_t)P;
        const float * __restrict__ ix = xi + (size_t)im * (size_t)P;
        const float * __restrict__ wx = w  + (size_t)im * (size_t)P;
        float * __restrict__ u_row  = U_out  + (size_t)r * K;
        float * __restrict__ v_row  = V_out  + (size_t)r * K;
        float * __restrict__ a2_row = A2_out + (size_t)r * K;
        float * __restrict__ m_row  = M_out ? (M_out + (size_t)r * K) : NULL;
        double nx = 0.0;
        for (int c = 0; c < NC; c++) {
            const int p0 = c * W;
            int cnt = P - p0;
            if (cnt > W) cnt = W;
            if (cnt < 0) cnt = 0;
            const size_t cre = (size_t)c * (size_t)(2 * W);
            const size_t cim = cre + (size_t)W;
            const float * __restrict__ wxp = wx + p0;
            const float * __restrict__ rxp = rx + p0;
            const float * __restrict__ ixp = ix + p0;
            float * __restrict__ ure  = u_row  + cre;
            float * __restrict__ uim  = u_row  + cim;
            float * __restrict__ vre  = v_row  + cre;
            float * __restrict__ vim  = v_row  + cim;
            float * __restrict__ a2re = a2_row + cre;
            float * __restrict__ a2im = a2_row + cim;
            if (s_opt != NULL && s2_opt != NULL && m_row == NULL) {
                const float * __restrict__ s_re  = s_opt  + cre;
                const float * __restrict__ s_im  = s_opt  + cim;
                const float * __restrict__ s2_re = s2_opt + cre;
                const float * __restrict__ s2_im = s2_opt + cim;
                int l = 0;
#ifdef __AVX512F__
                __m512d vnx = _mm512_setzero_pd();
                const __m256 vneg = _mm256_set1_ps(-0.0f);
                for (; l + 8 <= cnt; l += 8) {
                    __m256 vw_f = _mm256_loadu_ps(wxp + l);
                    __m512d vwd = _mm512_cvtps_pd(vw_f);
                    __m512d vxr = _mm512_cvtps_pd(_mm256_loadu_ps(rxp + l));
                    __m512d vxi = _mm512_cvtps_pd(_mm256_loadu_ps(ixp + l));
                    __m512d sq = _mm512_fmadd_pd(vxr, vxr, _mm512_mul_pd(vxi, vxi));
                    vnx = _mm512_fmadd_pd(vwd, sq, vnx);
                    __m256 vwr = _mm512_cvtpd_ps(_mm512_mul_pd(vwd, vxr));
                    __m256 vwi = _mm512_cvtpd_ps(_mm512_mul_pd(vwd, vxi));
                    __m256 vsre = _mm256_loadu_ps(s_re + l);
                    __m256 vsim = _mm256_loadu_ps(s_im + l);
                    _mm256_storeu_ps(ure + l, _mm256_mul_ps(vwr, vsre));
                    _mm256_storeu_ps(uim + l, _mm256_mul_ps(vwi, vsim));
                    _mm256_storeu_ps(vre + l, _mm256_mul_ps(_mm256_xor_ps(vwi, vneg), vsre));
                    _mm256_storeu_ps(vim + l, _mm256_mul_ps(vwr, vsim));
                    _mm256_storeu_ps(a2re + l, _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2_re + l)));
                    _mm256_storeu_ps(a2im + l, _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2_im + l)));
                }
                nx += _mm512_reduce_add_pd(vnx);
#elif defined(__AVX2__)
                __m256d vnx = _mm256_setzero_pd();
                const __m128 vneg = _mm_set1_ps(-0.0f);
                for (; l + 4 <= cnt; l += 4) {
                    __m128 vw_f = _mm_loadu_ps(wxp + l);
                    __m256d vwd = _mm256_cvtps_pd(vw_f);
                    __m256d vxr = _mm256_cvtps_pd(_mm_loadu_ps(rxp + l));
                    __m256d vxi = _mm256_cvtps_pd(_mm_loadu_ps(ixp + l));
                    __m256d sq = _mm256_fmadd_pd(vxr, vxr, _mm256_mul_pd(vxi, vxi));
                    vnx = _mm256_fmadd_pd(vwd, sq, vnx);
                    __m128 vwr = _mm256_cvtpd_ps(_mm256_mul_pd(vwd, vxr));
                    __m128 vwi = _mm256_cvtpd_ps(_mm256_mul_pd(vwd, vxi));
                    __m128 vsre = _mm_loadu_ps(s_re + l);
                    __m128 vsim = _mm_loadu_ps(s_im + l);
                    _mm_storeu_ps(ure + l, _mm_mul_ps(vwr, vsre));
                    _mm_storeu_ps(uim + l, _mm_mul_ps(vwi, vsim));
                    _mm_storeu_ps(vre + l, _mm_mul_ps(_mm_xor_ps(vwi, vneg), vsre));
                    _mm_storeu_ps(vim + l, _mm_mul_ps(vwr, vsim));
                    _mm_storeu_ps(a2re + l, _mm_mul_ps(vw_f, _mm_loadu_ps(s2_re + l)));
                    _mm_storeu_ps(a2im + l, _mm_mul_ps(vw_f, _mm_loadu_ps(s2_im + l)));
                }
                double tmp_nx[4];
                _mm256_storeu_pd(tmp_nx, vnx);
                nx += (tmp_nx[0] + tmp_nx[1]) + (tmp_nx[2] + tmp_nx[3]);
#endif
                for (; l < cnt; l++) {
                    const double wd = (double)wxp[l];
                    const double xr_d = (double)rxp[l];
                    const double xi_d = (double)ixp[l];
                    nx += wd * (xr_d * xr_d + xi_d * xi_d);
                    const float wr = (float)(wd * xr_d);
                    const float wi = (float)(wd * xi_d);
                    const float wv = wxp[l];
                    ure[l]  = wr * s_re[l];
                    uim[l]  = wi * s_im[l];
                    vre[l]  = (-wi) * s_re[l];
                    vim[l]  = wr * s_im[l];
                    a2re[l] = wv * s2_re[l];
                    a2im[l] = wv * s2_im[l];
                }
            } else {
                const float * __restrict__ s_re  = s_opt  ? (s_opt  + cre) : NULL;
                const float * __restrict__ s_im  = s_opt  ? (s_opt  + cim) : NULL;
                const float * __restrict__ s2_re = s2_opt ? (s2_opt + cre) : NULL;
                const float * __restrict__ s2_im = s2_opt ? (s2_opt + cim) : NULL;
                float * __restrict__ mre = m_row ? (m_row + cre) : NULL;
                float * __restrict__ mim = m_row ? (m_row + cim) : NULL;
                int l = 0;
#ifdef __AVX512F__
                __m512d vnx = _mm512_setzero_pd();
                const __m256 vneg = _mm256_set1_ps(-0.0f);
                for (; l + 8 <= cnt; l += 8) {
                    __m256 vw_f = _mm256_loadu_ps(wxp + l);
                    __m512d vwd = _mm512_cvtps_pd(vw_f);
                    __m512d vxr = _mm512_cvtps_pd(_mm256_loadu_ps(rxp + l));
                    __m512d vxi = _mm512_cvtps_pd(_mm256_loadu_ps(ixp + l));
                    __m512d sq = _mm512_fmadd_pd(vxr, vxr, _mm512_mul_pd(vxi, vxi));
                    vnx = _mm512_fmadd_pd(vwd, sq, vnx);
                    __m512d vwrd = _mm512_mul_pd(vwd, vxr);
                    __m512d vwid = _mm512_mul_pd(vwd, vxi);
                    __m256 vwr = _mm512_cvtpd_ps(vwrd);
                    __m256 vwi = _mm512_cvtpd_ps(vwid);
                    __m256 vnwi = _mm256_xor_ps(vwi, vneg);
                    if (s_re != NULL) {
                        __m256 vsre = _mm256_loadu_ps(s_re + l);
                        __m256 vsim = _mm256_loadu_ps(s_im + l);
                        _mm256_storeu_ps(ure + l, _mm256_mul_ps(vwr, vsre));
                        _mm256_storeu_ps(uim + l, _mm256_mul_ps(vwi, vsim));
                        _mm256_storeu_ps(vre + l, _mm256_mul_ps(vnwi, vsre));
                        _mm256_storeu_ps(vim + l, _mm256_mul_ps(vwr, vsim));
                    } else {
                        _mm256_storeu_ps(ure + l, vwr);
                        _mm256_storeu_ps(uim + l, vwi);
                        _mm256_storeu_ps(vre + l, vnwi);
                        _mm256_storeu_ps(vim + l, vwr);
                    }
                    if (s2_re != NULL) {
                        _mm256_storeu_ps(a2re + l, _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2_re + l)));
                        _mm256_storeu_ps(a2im + l, _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2_im + l)));
                    } else {
                        _mm256_storeu_ps(a2re + l, vw_f);
                        _mm256_storeu_ps(a2im + l, vw_f);
                    }
                    if (mre != NULL) {
                        __m512d vwrf = _mm512_cvtps_pd(vwr);
                        __m512d vwif = _mm512_cvtps_pd(vwi);
                        __m256 vmv = _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_fmadd_pd(vwrf, vwrf, _mm512_mul_pd(vwif, vwif))));
                        _mm256_storeu_ps(mre + l, vmv);
                        _mm256_storeu_ps(mim + l, vmv);
                    }
                }
                nx += _mm512_reduce_add_pd(vnx);
#elif defined(__AVX2__)
                __m256d vnx = _mm256_setzero_pd();
                const __m128 vneg = _mm_set1_ps(-0.0f);
                for (; l + 4 <= cnt; l += 4) {
                    __m128 vw_f = _mm_loadu_ps(wxp + l);
                    __m256d vwd = _mm256_cvtps_pd(vw_f);
                    __m256d vxr = _mm256_cvtps_pd(_mm_loadu_ps(rxp + l));
                    __m256d vxi = _mm256_cvtps_pd(_mm_loadu_ps(ixp + l));
                    __m256d sq = _mm256_fmadd_pd(vxr, vxr, _mm256_mul_pd(vxi, vxi));
                    vnx = _mm256_fmadd_pd(vwd, sq, vnx);
                    __m256d vwrd = _mm256_mul_pd(vwd, vxr);
                    __m256d vwid = _mm256_mul_pd(vwd, vxi);
                    __m128 vwr = _mm256_cvtpd_ps(vwrd);
                    __m128 vwi = _mm256_cvtpd_ps(vwid);
                    __m128 vnwi = _mm_xor_ps(vwi, vneg);
                    if (s_re != NULL) {
                        __m128 vsre = _mm_loadu_ps(s_re + l);
                        __m128 vsim = _mm_loadu_ps(s_im + l);
                        _mm_storeu_ps(ure + l, _mm_mul_ps(vwr, vsre));
                        _mm_storeu_ps(uim + l, _mm_mul_ps(vwi, vsim));
                        _mm_storeu_ps(vre + l, _mm_mul_ps(vnwi, vsre));
                        _mm_storeu_ps(vim + l, _mm_mul_ps(vwr, vsim));
                    } else {
                        _mm_storeu_ps(ure + l, vwr);
                        _mm_storeu_ps(uim + l, vwi);
                        _mm_storeu_ps(vre + l, vnwi);
                        _mm_storeu_ps(vim + l, vwr);
                    }
                    if (s2_re != NULL) {
                        _mm_storeu_ps(a2re + l, _mm_mul_ps(vw_f, _mm_loadu_ps(s2_re + l)));
                        _mm_storeu_ps(a2im + l, _mm_mul_ps(vw_f, _mm_loadu_ps(s2_im + l)));
                    } else {
                        _mm_storeu_ps(a2re + l, vw_f);
                        _mm_storeu_ps(a2im + l, vw_f);
                    }
                    if (mre != NULL) {
                        __m256d vwrf = _mm256_cvtps_pd(vwr);
                        __m256d vwif = _mm256_cvtps_pd(vwi);
                        __m128 vmv = _mm256_cvtpd_ps(_mm256_sqrt_pd(_mm256_fmadd_pd(vwrf, vwrf, _mm256_mul_pd(vwif, vwif))));
                        _mm_storeu_ps(mre + l, vmv);
                        _mm_storeu_ps(mim + l, vmv);
                    }
                }
                double tmp_nx[4];
                _mm256_storeu_pd(tmp_nx, vnx);
                nx += (tmp_nx[0] + tmp_nx[1]) + (tmp_nx[2] + tmp_nx[3]);
#endif
                for (; l < cnt; l++) {
                    const double wd = (double)wxp[l];
                    const double xr_d = (double)rxp[l];
                    const double xi_d = (double)ixp[l];
                    nx += wd * (xr_d * xr_d + xi_d * xi_d);
                    const float wr = (float)(wd * xr_d);
                    const float wi = (float)(wd * xi_d);
                    const float wv = wxp[l];
                    if (s_re != NULL) {
                        ure[l] = wr * s_re[l];
                        uim[l] = wi * s_im[l];
                        vre[l] = (-wi) * s_re[l];
                        vim[l] = wr * s_im[l];
                    } else {
                        ure[l] = wr;
                        uim[l] = wi;
                        vre[l] = -wi;
                        vim[l] = wr;
                    }
                    if (s2_re != NULL) {
                        a2re[l] = wv * s2_re[l];
                        a2im[l] = wv * s2_im[l];
                    } else {
                        a2re[l] = wv;
                        a2im[l] = wv;
                    }
                    if (mre != NULL) {
                        const double wrf = (double)wr;
                        const double wif = (double)wi;
                        const float mv = (float)sqrt(wrf * wrf + wif * wif);
                        mre[l] = mv;
                        mim[l] = mv;
                    }
                }
            }
            if (cnt < W) {
                const size_t z = (size_t)(W - cnt) * sizeof(float);
                memset(ure  + cnt, 0, z);
                memset(uim  + cnt, 0, z);
                memset(vre  + cnt, 0, z);
                memset(vim  + cnt, 0, z);
                memset(a2re + cnt, 0, z);
                memset(a2im + cnt, 0, z);
                if (m_row != NULL) {
                    memset(m_row + cre + cnt, 0, z);
                    memset(m_row + cim + cnt, 0, z);
                }
            }
        }
        nx_out[r] = nx;
    }
    if (nb > n_sel) {
        const size_t tail = (size_t)(nb - n_sel) * K * sizeof(float);
        memset(U_out  + (size_t)n_sel * K, 0, tail);
        memset(V_out  + (size_t)n_sel * K, 0, tail);
        memset(A2_out + (size_t)n_sel * K, 0, tail);
    }
}

void nx_f64_c(const float * __restrict__ xr, const float * __restrict__ xi,
              const float * __restrict__ w, double * __restrict__ nx_out, int N, int P) {
    #pragma omp parallel for schedule(static) if(N >= 2 && (size_t)N * (size_t)P >= 32768)
    for (int i = 0; i < N; i++) {
        const float * __restrict__ rx = xr + (size_t)i * (size_t)P;
        const float * __restrict__ ix = xi + (size_t)i * (size_t)P;
        const float * __restrict__ wx = w  + (size_t)i * (size_t)P;
        double nx = 0.0;
        int p = 0;
#if defined(__AVX512F__)
        __m512d acc0 = _mm512_setzero_pd();
        __m512d acc1 = _mm512_setzero_pd();
        for (; p + 16 <= P; p += 16) {
            __m512d wd0  = _mm512_cvtps_pd(_mm256_loadu_ps(wx + p));
            __m512d xrd0 = _mm512_cvtps_pd(_mm256_loadu_ps(rx + p));
            __m512d xid0 = _mm512_cvtps_pd(_mm256_loadu_ps(ix + p));
            __m512d sq0  = _mm512_fmadd_pd(xrd0, xrd0, _mm512_mul_pd(xid0, xid0));
            acc0 = _mm512_fmadd_pd(wd0, sq0, acc0);

            __m512d wd1  = _mm512_cvtps_pd(_mm256_loadu_ps(wx + p + 8));
            __m512d xrd1 = _mm512_cvtps_pd(_mm256_loadu_ps(rx + p + 8));
            __m512d xid1 = _mm512_cvtps_pd(_mm256_loadu_ps(ix + p + 8));
            __m512d sq1  = _mm512_fmadd_pd(xrd1, xrd1, _mm512_mul_pd(xid1, xid1));
            acc1 = _mm512_fmadd_pd(wd1, sq1, acc1);
        }
        for (; p + 8 <= P; p += 8) {
            __m512d wd0  = _mm512_cvtps_pd(_mm256_loadu_ps(wx + p));
            __m512d xrd0 = _mm512_cvtps_pd(_mm256_loadu_ps(rx + p));
            __m512d xid0 = _mm512_cvtps_pd(_mm256_loadu_ps(ix + p));
            __m512d sq0  = _mm512_fmadd_pd(xrd0, xrd0, _mm512_mul_pd(xid0, xid0));
            acc0 = _mm512_fmadd_pd(wd0, sq0, acc0);
        }
        nx = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
#elif defined(__AVX2__) && defined(__FMA__)
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        for (; p + 8 <= P; p += 8) {
            __m256d wd0  = _mm256_cvtps_pd(_mm_loadu_ps(wx + p));
            __m256d xrd0 = _mm256_cvtps_pd(_mm_loadu_ps(rx + p));
            __m256d xid0 = _mm256_cvtps_pd(_mm_loadu_ps(ix + p));
            __m256d sq0  = _mm256_fmadd_pd(xrd0, xrd0, _mm256_mul_pd(xid0, xid0));
            acc0 = _mm256_fmadd_pd(wd0, sq0, acc0);

            __m256d wd1  = _mm256_cvtps_pd(_mm_loadu_ps(wx + p + 4));
            __m256d xrd1 = _mm256_cvtps_pd(_mm_loadu_ps(rx + p + 4));
            __m256d xid1 = _mm256_cvtps_pd(_mm_loadu_ps(ix + p + 4));
            __m256d sq1  = _mm256_fmadd_pd(xrd1, xrd1, _mm256_mul_pd(xid1, xid1));
            acc1 = _mm256_fmadd_pd(wd1, sq1, acc1);
        }
        double tmp[4];
        _mm256_storeu_pd(tmp, _mm256_add_pd(acc0, acc1));
        nx = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
        for (; p < P; p++) {
            const double wd = (double)wx[p];
            const double xrd = (double)rx[p];
            const double xid = (double)ix[p];
            nx += wd * (xrd * xrd + xid * xid);
        }
        nx_out[i] = nx;
    }
}

void shift_operands_reim_c(const float *xr, const float *xi, const float *w,
                           const int64_t *sel, int n_sel, int P, int NC, int W, int nb,
                           const float *s2_half_opt, int half_a2,
                           float *U_out, float *A2_out, float *M_out, double *nx_out) {
    const size_t KH = (size_t)NC * (size_t)W;
    const size_t K  = 2 * KH;
    const size_t A2_STRIDE = half_a2 ? KH : K;
    #pragma omp parallel for schedule(static) if(n_sel >= 2 && (size_t)n_sel * (size_t)P >= 32768)
    for (int r = 0; r < n_sel; r++) {
        const int64_t im = sel[r];
        const float *rx = xr + (size_t)im * (size_t)P;
        const float *ix = xi + (size_t)im * (size_t)P;
        const float *wx = w  + (size_t)im * (size_t)P;
        float *u_row  = U_out  + (size_t)r * K;
        float *a2_row = A2_out + (size_t)r * A2_STRIDE;
        float *m_row  = M_out ? (M_out + (size_t)r * K) : NULL;
        double nx = 0.0;
        for (int c = 0; c < NC; c++) {
            const int p0 = c * W;
            int cnt = P - p0;
            if (cnt > W) cnt = W;
            if (cnt < 0) cnt = 0;
            const size_t ch  = (size_t)c * (size_t)W;
            const size_t cre = (size_t)c * (size_t)(2 * W);
            const size_t cim = cre + (size_t)W;
            if (half_a2 && s2_half_opt != NULL && m_row == NULL) {
                const float *s2c = s2_half_opt + ch;
                const float *wxp = wx + p0;
                const float *rxp = rx + p0;
                const float *ixp = ix + p0;
                float *ure = u_row + cre;
                float *uim = u_row + cim;
                float *a2p = a2_row + ch;
                int l = 0;
#ifdef __AVX512F__
                __m512d vnx = _mm512_setzero_pd();
                for (; l + 8 <= cnt; l += 8) {
                    __m256 vw_f = _mm256_loadu_ps(wxp + l);
                    __m512d vwd = _mm512_cvtps_pd(vw_f);
                    __m512d vxr = _mm512_cvtps_pd(_mm256_loadu_ps(rxp + l));
                    __m512d vxi = _mm512_cvtps_pd(_mm256_loadu_ps(ixp + l));
                    __m512d sq = _mm512_add_pd(_mm512_mul_pd(vxr, vxr), _mm512_mul_pd(vxi, vxi));
                    vnx = _mm512_add_pd(vnx, _mm512_mul_pd(vwd, sq));
                    _mm256_storeu_ps(ure + l, _mm512_cvtpd_ps(_mm512_mul_pd(vwd, vxr)));
                    _mm256_storeu_ps(uim + l, _mm512_cvtpd_ps(_mm512_mul_pd(vwd, vxi)));
                    _mm256_storeu_ps(a2p + l, _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2c + l)));
                }
                nx += _mm512_reduce_add_pd(vnx);
#elif defined(__AVX2__)
                __m256d vnx = _mm256_setzero_pd();
                for (; l + 4 <= cnt; l += 4) {
                    __m128 vw_f = _mm_loadu_ps(wxp + l);
                    __m256d vwd = _mm256_cvtps_pd(vw_f);
                    __m256d vxr = _mm256_cvtps_pd(_mm_loadu_ps(rxp + l));
                    __m256d vxi = _mm256_cvtps_pd(_mm_loadu_ps(ixp + l));
                    __m256d sq = _mm256_add_pd(_mm256_mul_pd(vxr, vxr), _mm256_mul_pd(vxi, vxi));
                    vnx = _mm256_add_pd(vnx, _mm256_mul_pd(vwd, sq));
                    _mm_storeu_ps(ure + l, _mm256_cvtpd_ps(_mm256_mul_pd(vwd, vxr)));
                    _mm_storeu_ps(uim + l, _mm256_cvtpd_ps(_mm256_mul_pd(vwd, vxi)));
                    _mm_storeu_ps(a2p + l, _mm_mul_ps(vw_f, _mm_loadu_ps(s2c + l)));
                }
                double tmp_nx[4];
                _mm256_storeu_pd(tmp_nx, vnx);
                nx += (tmp_nx[0] + tmp_nx[1]) + (tmp_nx[2] + tmp_nx[3]);
#endif
                for (; l < cnt; l++) {
                    const double wd = (double)wxp[l];
                    const double xr_d = (double)rxp[l];
                    const double xi_d = (double)ixp[l];
                    nx += wd * (xr_d * xr_d + xi_d * xi_d);
                    ure[l] = (float)(wd * xr_d);
                    uim[l] = (float)(wd * xi_d);
                    a2p[l] = wxp[l] * s2c[l];
                }
            } else {
                const float *wxp = wx + p0;
                const float *rxp = rx + p0;
                const float *ixp = ix + p0;
                float *ure = u_row + cre;
                float *uim = u_row + cim;
                float *a2h = half_a2 ? (a2_row + ch) : NULL;
                float *a2r = half_a2 ? NULL : (a2_row + cre);
                float *a2i = half_a2 ? NULL : (a2_row + cim);
                float *mre = m_row ? (m_row + cre) : NULL;
                float *mim = m_row ? (m_row + cim) : NULL;
                const float *s2h = (half_a2 && s2_half_opt) ? (s2_half_opt + ch) : NULL;
                const float *s2r = (!half_a2 && s2_half_opt) ? (s2_half_opt + cre) : NULL;
                const float *s2i = (!half_a2 && s2_half_opt) ? (s2_half_opt + cim) : NULL;
                int l = 0;
#ifdef __AVX512F__
                __m512d vnx = _mm512_setzero_pd();
                for (; l + 8 <= cnt; l += 8) {
                    __m256 vw_f = _mm256_loadu_ps(wxp + l);
                    __m512d vwd = _mm512_cvtps_pd(vw_f);
                    __m512d vxr = _mm512_cvtps_pd(_mm256_loadu_ps(rxp + l));
                    __m512d vxi = _mm512_cvtps_pd(_mm256_loadu_ps(ixp + l));
                    __m512d sq = _mm512_add_pd(_mm512_mul_pd(vxr, vxr), _mm512_mul_pd(vxi, vxi));
                    vnx = _mm512_add_pd(vnx, _mm512_mul_pd(vwd, sq));
                    __m256 vwr = _mm512_cvtpd_ps(_mm512_mul_pd(vwd, vxr));
                    __m256 vwi = _mm512_cvtpd_ps(_mm512_mul_pd(vwd, vxi));
                    _mm256_storeu_ps(ure + l, vwr);
                    _mm256_storeu_ps(uim + l, vwi);
                    if (half_a2) {
                        __m256 va2 = s2h ? _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2h + l)) : vw_f;
                        _mm256_storeu_ps(a2h + l, va2);
                    } else {
                        __m256 va2r = s2r ? _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2r + l)) : vw_f;
                        __m256 va2i = s2i ? _mm256_mul_ps(vw_f, _mm256_loadu_ps(s2i + l)) : vw_f;
                        _mm256_storeu_ps(a2r + l, va2r);
                        _mm256_storeu_ps(a2i + l, va2i);
                    }
                    if (mre != NULL) {
                        __m512d wrd = _mm512_cvtps_pd(vwr);
                        __m512d wid = _mm512_cvtps_pd(vwi);
                        __m256 vmv = _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(wrd, wrd),
                                                                                  _mm512_mul_pd(wid, wid))));
                        _mm256_storeu_ps(mre + l, vmv);
                        _mm256_storeu_ps(mim + l, vmv);
                    }
                }
                nx += _mm512_reduce_add_pd(vnx);
#elif defined(__AVX2__)
                __m256d vnx = _mm256_setzero_pd();
                for (; l + 4 <= cnt; l += 4) {
                    __m128 vw_f = _mm_loadu_ps(wxp + l);
                    __m256d vwd = _mm256_cvtps_pd(vw_f);
                    __m256d vxr = _mm256_cvtps_pd(_mm_loadu_ps(rxp + l));
                    __m256d vxi = _mm256_cvtps_pd(_mm_loadu_ps(ixp + l));
                    __m256d sq = _mm256_add_pd(_mm256_mul_pd(vxr, vxr), _mm256_mul_pd(vxi, vxi));
                    vnx = _mm256_add_pd(vnx, _mm256_mul_pd(vwd, sq));
                    __m128 vwr = _mm256_cvtpd_ps(_mm256_mul_pd(vwd, vxr));
                    __m128 vwi = _mm256_cvtpd_ps(_mm256_mul_pd(vwd, vxi));
                    _mm_storeu_ps(ure + l, vwr);
                    _mm_storeu_ps(uim + l, vwi);
                    if (half_a2) {
                        __m128 va2 = s2h ? _mm_mul_ps(vw_f, _mm_loadu_ps(s2h + l)) : vw_f;
                        _mm_storeu_ps(a2h + l, va2);
                    } else {
                        __m128 va2r = s2r ? _mm_mul_ps(vw_f, _mm_loadu_ps(s2r + l)) : vw_f;
                        __m128 va2i = s2i ? _mm_mul_ps(vw_f, _mm_loadu_ps(s2i + l)) : vw_f;
                        _mm_storeu_ps(a2r + l, va2r);
                        _mm_storeu_ps(a2i + l, va2i);
                    }
                    if (mre != NULL) {
                        __m256d wrd = _mm256_cvtps_pd(vwr);
                        __m256d wid = _mm256_cvtps_pd(vwi);
                        __m128 vmv = _mm256_cvtpd_ps(_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(wrd, wrd),
                                                                                 _mm256_mul_pd(wid, wid))));
                        _mm_storeu_ps(mre + l, vmv);
                        _mm_storeu_ps(mim + l, vmv);
                    }
                }
                double tmp_nx[4];
                _mm256_storeu_pd(tmp_nx, vnx);
                nx += (tmp_nx[0] + tmp_nx[1]) + (tmp_nx[2] + tmp_nx[3]);
#endif
                for (; l < cnt; l++) {
                    const double wd = (double)wxp[l];
                    const double xr_d = (double)rxp[l];
                    const double xi_d = (double)ixp[l];
                    nx += wd * (xr_d * xr_d + xi_d * xi_d);
                    const float wr = (float)(wd * xr_d);
                    const float wi = (float)(wd * xi_d);
                    const float wv = wxp[l];
                    ure[l] = wr;
                    uim[l] = wi;
                    if (half_a2) {
                        a2h[l] = s2h ? (wv * s2h[l]) : wv;
                    } else {
                        a2r[l] = s2r ? (wv * s2r[l]) : wv;
                        a2i[l] = s2i ? (wv * s2i[l]) : wv;
                    }
                    if (mre != NULL) {
                        const float mv = hypotf(wr, wi);
                        mre[l] = mv;
                        mim[l] = mv;
                    }
                }
            }
            if (cnt < W) {
                const size_t z = (size_t)(W - cnt) * sizeof(float);
                memset(u_row + cre + cnt, 0, z);
                memset(u_row + cim + cnt, 0, z);
                if (half_a2) {
                    memset(a2_row + ch + cnt, 0, z);
                } else {
                    memset(a2_row + cre + cnt, 0, z);
                    memset(a2_row + cim + cnt, 0, z);
                }
                if (m_row != NULL) {
                    memset(m_row + cre + cnt, 0, z);
                    memset(m_row + cim + cnt, 0, z);
                }
            }
        }
        nx_out[r] = nx;
    }
    if (nb > n_sel) {
        memset(U_out  + (size_t)n_sel * K, 0, (size_t)(nb - n_sel) * K * sizeof(float));
        memset(A2_out + (size_t)n_sel * A2_STRIDE, 0, (size_t)(nb - n_sel) * A2_STRIDE * sizeof(float));
    }
}


int64_t own_window_cut_count_c(
    int64_t N,
    const void *const * __restrict__ blk_ptrs,
    const int64_t * __restrict__ on,
    const int64_t * __restrict__ nt,
    const double * __restrict__ lo,
    const double * __restrict__ lt,
    double window,
    double * __restrict__ best_out,
    int64_t * __restrict__ part_cnt_out
) {
    int64_t total = 0;
    int64_t e0 = 0, r0 = 0;
    double rmin_stack[512];
    double *rmin_heap = NULL;
    int64_t rmin_cap = 512;
    for (int64_t i = 0; i < N; i++) {
        const float * __restrict__ blk = (const float *)blk_ptrs[i];
        int64_t on_i = on[i];
        int64_t nt_i = nt[i];
        const double * __restrict__ lo_i = lo + e0;
        const double * __restrict__ lt_i = lt + r0;
        double *rmin = rmin_stack;
        if (nt_i > rmin_cap) {
            double *tmp = (double *)realloc(rmin_heap, (size_t)nt_i * sizeof(double));
            if (tmp != NULL) { rmin_heap = tmp; rmin_cap = nt_i; }
        }
        if (nt_i > 512 && rmin_heap != NULL) rmin = rmin_heap;
        const int use_rmin = (nt_i <= 512) || (rmin_heap != NULL);
        double best = INFINITY;
        for (int64_t r = 0; r < nt_i; r++) {
            double ltr = lt_i[r];
            const float * __restrict__ row = blk + r * on_i;
            double rb = INFINITY;
            int64_t o = 0;
#if defined(__AVX512F__)
            __m512d v_ltr = _mm512_set1_pd(ltr);
            __m512d v_rb = _mm512_set1_pd(INFINITY);
            for (; o + 8 <= on_i; o += 8) {
                __m512d v_r = _mm512_cvtps_pd(_mm256_loadu_ps(row + o));
                __m512d v_l = _mm512_loadu_pd(lo_i + o);
                __m512d v_e = _mm512_add_pd(_mm512_add_pd(v_r, v_l), v_ltr);
                v_rb = _mm512_min_pd(v_e, v_rb);
            }
            rb = _mm512_reduce_min_pd(v_rb);
#elif defined(__AVX2__)
            __m256d v_ltr = _mm256_set1_pd(ltr);
            __m256d v_rb = _mm256_set1_pd(INFINITY);
            for (; o + 4 <= on_i; o += 4) {
                __m256d v_r = _mm256_cvtps_pd(_mm_loadu_ps(row + o));
                __m256d v_l = _mm256_loadu_pd(lo_i + o);
                __m256d v_e = _mm256_add_pd(_mm256_add_pd(v_r, v_l), v_ltr);
                v_rb = _mm256_min_pd(v_e, v_rb);
            }
            double tmp_rb[4];
            _mm256_storeu_pd(tmp_rb, v_rb);
            for (int k = 0; k < 4; k++) {
                if (tmp_rb[k] < rb) rb = tmp_rb[k];
            }
#endif
            for (; o < on_i; o++) {
                double e = ((double)row[o] + lo_i[o]) + ltr;
                if (e < rb) rb = e;
            }
            if (use_rmin) rmin[r] = rb;
            if (rb < best) best = rb;
        }
        if (!isfinite(best)) {
            if (rmin_heap != NULL) free(rmin_heap);
            return -1;
        }
        best_out[i] = best;
        int64_t cnt = 0;
#if defined(__AVX512F__)
        const __m512d v_best = _mm512_set1_pd(best);
        const __m512d v_win = _mm512_set1_pd(window);
#elif defined(__AVX2__)
        const __m256d v_best = _mm256_set1_pd(best);
        const __m256d v_win = _mm256_set1_pd(window);
#endif
        for (int64_t r = 0; r < nt_i; r++) {
            if (use_rmin && !(rmin[r] - best < window)) continue;
            double ltr = lt_i[r];
            const float * __restrict__ row = blk + r * on_i;
            int64_t o = 0;
#if defined(__AVX512F__)
            __m512d v_ltr = _mm512_set1_pd(ltr);
            for (; o + 8 <= on_i; o += 8) {
                __m512d v_r = _mm512_cvtps_pd(_mm256_loadu_ps(row + o));
                __m512d v_l = _mm512_loadu_pd(lo_i + o);
                __m512d v_dl = _mm512_sub_pd(_mm512_add_pd(_mm512_add_pd(v_r, v_l), v_ltr), v_best);
                __mmask8 m = _mm512_cmp_pd_mask(v_dl, v_win, _CMP_LT_OQ);
                cnt += __builtin_popcount((unsigned)m);
            }
#elif defined(__AVX2__)
            __m256d v_ltr = _mm256_set1_pd(ltr);
            for (; o + 4 <= on_i; o += 4) {
                __m256d v_r = _mm256_cvtps_pd(_mm_loadu_ps(row + o));
                __m256d v_l = _mm256_loadu_pd(lo_i + o);
                __m256d v_dl = _mm256_sub_pd(_mm256_add_pd(_mm256_add_pd(v_r, v_l), v_ltr), v_best);
                int m = _mm256_movemask_pd(_mm256_cmp_pd(v_dl, v_win, _CMP_LT_OQ));
                cnt += __builtin_popcount((unsigned)m);
            }
#endif
            for (; o < on_i; o++) {
                double dl = (((double)row[o] + lo_i[o]) + ltr) - best;
                if (dl < window) cnt++;
            }
        }
        part_cnt_out[i] = cnt;
        total += cnt;
        e0 += on_i;
        r0 += nt_i;
    }
    if (rmin_heap != NULL) free(rmin_heap);
    return total;
}

int own_window_cut_scatter_c(
    int64_t N,
    const void *const * __restrict__ blk_ptrs,
    const int64_t * __restrict__ on,
    const int64_t * __restrict__ nt,
    const double * __restrict__ lo,
    const double * __restrict__ lt,
    double window,
    const double * __restrict__ best,
    const int64_t * __restrict__ part_off,
    int32_t * __restrict__ out_rr,
    int32_t * __restrict__ out_oo,
    float * __restrict__ out_dl
) {
    int64_t e0 = 0, r0 = 0;
#if defined(__AVX512F__)
    const __m512d v_win = _mm512_set1_pd(window);
#elif defined(__AVX2__)
    const __m256d v_win = _mm256_set1_pd(window);
#endif
    for (int64_t i = 0; i < N; i++) {
        const float * __restrict__ blk = (const float *)blk_ptrs[i];
        int64_t on_i = on[i];
        int64_t nt_i = nt[i];
        const double * __restrict__ lo_i = lo + e0;
        const double * __restrict__ lt_i = lt + r0;
        double b = best[i];
        int64_t k = part_off[i];
#if defined(__AVX512F__)
        const __m512d v_best = _mm512_set1_pd(b);
#elif defined(__AVX2__)
        const __m256d v_best = _mm256_set1_pd(b);
#endif
        for (int64_t r = 0; r < nt_i; r++) {
            double ltr = lt_i[r];
            int32_t gr = (int32_t)(r0 + r);
            const float * __restrict__ row = blk + r * on_i;
            int64_t o = 0;
#if defined(__AVX512F__)
            __m512d v_ltr = _mm512_set1_pd(ltr);
            for (; o + 8 <= on_i; o += 8) {
                __m512d v_r = _mm512_cvtps_pd(_mm256_loadu_ps(row + o));
                __m512d v_l = _mm512_loadu_pd(lo_i + o);
                __m512d v_dl = _mm512_sub_pd(_mm512_add_pd(_mm512_add_pd(v_r, v_l), v_ltr), v_best);
                unsigned m = (unsigned)_mm512_cmp_pd_mask(v_dl, v_win, _CMP_LT_OQ);
                if (m) {
                    float tmp[8];
                    _mm256_storeu_ps(tmp, _mm512_cvtpd_ps(v_dl));
                    while (m) {
                        int bit = __builtin_ctz(m);
                        m &= m - 1;
                        out_rr[k] = gr;
                        out_oo[k] = (int32_t)(o + bit);
                        out_dl[k] = tmp[bit];
                        k++;
                    }
                }
            }
#elif defined(__AVX2__)
            __m256d v_ltr = _mm256_set1_pd(ltr);
            for (; o + 4 <= on_i; o += 4) {
                __m256d v_r = _mm256_cvtps_pd(_mm_loadu_ps(row + o));
                __m256d v_l = _mm256_loadu_pd(lo_i + o);
                __m256d v_dl = _mm256_sub_pd(_mm256_add_pd(_mm256_add_pd(v_r, v_l), v_ltr), v_best);
                unsigned m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(v_dl, v_win, _CMP_LT_OQ));
                if (m) {
                    float tmp[4];
                    _mm_storeu_ps(tmp, _mm256_cvtpd_ps(v_dl));
                    while (m) {
                        int bit = __builtin_ctz(m);
                        m &= m - 1;
                        out_rr[k] = gr;
                        out_oo[k] = (int32_t)(o + bit);
                        out_dl[k] = tmp[bit];
                        k++;
                    }
                }
            }
#endif
            for (; o < on_i; o++) {
                double dl = (((double)row[o] + lo_i[o]) + ltr) - b;
                if (dl < window) {
                    out_rr[k] = gr;
                    out_oo[k] = (int32_t)o;
                    out_dl[k] = (float)dl;
                    k++;
                }
            }
        }
        e0 += on_i;
        r0 += nt_i;
    }
    return 0;
}

void copy_img3_c(const float * __restrict__ xr, const float * __restrict__ xi, const float * __restrict__ w,
                 float * __restrict__ out_xr, float * __restrict__ out_xi, float * __restrict__ out_w,
                 int64_t n, float corr_scale) {
    const int scale_one = (corr_scale == 1.0f);
    const size_t nbytes = (size_t)n * sizeof(float);
#pragma omp parallel sections num_threads(3) if(n >= 131072)
    {
#pragma omp section
        {
            memcpy(out_xr, xr, nbytes);
        }
#pragma omp section
        {
            memcpy(out_xi, xi, nbytes);
        }
#pragma omp section
        {
            if (scale_one) {
                memcpy(out_w, w, nbytes);
            } else {
                int64_t j = 0;
#if defined(__AVX512F__)
                const __m512 vscale = _mm512_set1_ps(corr_scale);
                for (; j + 16 <= n; j += 16) {
                    _mm512_storeu_ps(out_w + j, _mm512_mul_ps(_mm512_loadu_ps(w + j), vscale));
                }
#elif defined(__AVX2__)
                const __m256 vscale8 = _mm256_set1_ps(corr_scale);
                for (; j + 8 <= n; j += 8) {
                    _mm256_storeu_ps(out_w + j, _mm256_mul_ps(_mm256_loadu_ps(w + j), vscale8));
                }
#endif
                for (; j < n; j++) out_w[j] = w[j] * corr_scale;
            }
        }
    }
}

void gather_img3_c(const float * __restrict__ xr, const float * __restrict__ xi, const float * __restrict__ w,
                   const int32_t * __restrict__ keep, float * __restrict__ out_xr, float * __restrict__ out_xi,
                   float * __restrict__ out_w, int N, int src_P, int dst_P, float corr_scale) {
    const int scale_one = (corr_scale == 1.0f);
#if defined(__AVX512F__)
    const __m512 vscale = _mm512_set1_ps(corr_scale);
    const __m512i vstep16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#elif defined(__AVX2__)
    const __m256 vscale8 = _mm256_set1_ps(corr_scale);
#endif
#pragma omp parallel for schedule(static) num_threads(3) if(N >= 6 && (size_t)N * (size_t)dst_P >= 65536)
    for (int i = 0; i < N; i++) {
        const float * __restrict__ sr = xr + (size_t)i * src_P;
        const float * __restrict__ si = xi + (size_t)i * src_P;
        const float * __restrict__ sw = w  + (size_t)i * src_P;
        float * __restrict__ dr = out_xr + (size_t)i * dst_P;
        float * __restrict__ di = out_xi + (size_t)i * dst_P;
        float * __restrict__ dw = out_w  + (size_t)i * dst_P;
        int j = 0;
#if defined(__AVX512F__)
        for (; j + 16 <= dst_P; j += 16) {
            __m512i vk = _mm512_loadu_si512((const void *)(keep + j));
            const int k0 = keep[j];
            __m512 vr, vi, vw;
            if (_mm512_cmpeq_epi32_mask(vk, _mm512_add_epi32(_mm512_set1_epi32(k0), vstep16)) == 0xFFFFu) {
                vr = _mm512_loadu_ps(sr + k0);
                vi = _mm512_loadu_ps(si + k0);
                vw = _mm512_loadu_ps(sw + k0);
            } else {
                vr = _mm512_i32gather_ps(vk, sr, 4);
                vi = _mm512_i32gather_ps(vk, si, 4);
                vw = _mm512_i32gather_ps(vk, sw, 4);
            }
            if (!scale_one) {
                vw = _mm512_mul_ps(vw, vscale);
            }
            _mm512_storeu_ps(dr + j, vr);
            _mm512_storeu_ps(di + j, vi);
            _mm512_storeu_ps(dw + j, vw);
        }
#elif defined(__AVX2__)
        for (; j + 8 <= dst_P; j += 8) {
            __m256i vk = _mm256_loadu_si256((const __m256i *)(keep + j));
            __m256 vr = _mm256_i32gather_ps(sr, vk, 4);
            __m256 vi = _mm256_i32gather_ps(si, vk, 4);
            __m256 vw = _mm256_i32gather_ps(sw, vk, 4);
            if (!scale_one) {
                vw = _mm256_mul_ps(vw, vscale8);
            }
            _mm256_storeu_ps(dr + j, vr);
            _mm256_storeu_ps(di + j, vi);
            _mm256_storeu_ps(dw + j, vw);
        }
#endif
        if (scale_one) {
            for (; j < dst_P; j++) {
                int k = keep[j];
                dr[j] = sr[k];
                di[j] = si[k];
                dw[j] = sw[k];
            }
        } else {
            for (; j < dst_P; j++) {
                int k = keep[j];
                dr[j] = sr[k];
                di[j] = si[k];
                dw[j] = sw[k] * corr_scale;
            }
        }
    }
}

void direct_pages_par_c(const int64_t * __restrict__ ids, int n_ids,
                        const int64_t * __restrict__ r0,
                        const float * __restrict__ tx, const float * __restrict__ ty,
                        int s0, int n, int W, double xm, double ym, int zero,
                        float * __restrict__ par_f) {
    const int stride = 4 * W + 16;
    const double tp = 6.283185307179586476925286766559;
    float max_cx_f = 0.0f, max_cy_f = 0.0f;
#if defined(__AVX512F__)
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax_x = _mm512_setzero_ps();
    __m512 vmax_y = _mm512_setzero_ps();
#elif defined(__AVX2__)
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax_x = _mm256_setzero_ps();
    __m256 vmax_y = _mm256_setzero_ps();
#endif
    for (int j = 0; j < n_ids; j++) {
        const int64_t i = ids[j];
        const int64_t base = r0[i] + s0;
        int64_t k = r0[i + 1] - r0[i] - s0;
        if (k > W) k = W;
        if (k < 0) k = 0;
        const float * __restrict__ txp = tx + base;
        const float * __restrict__ typ = ty + base;
        int64_t t = 0;
#if defined(__AVX512F__)
        for (; t + 16 <= k; t += 16) {
            vmax_x = _mm512_max_ps(vmax_x, _mm512_and_ps(_mm512_loadu_ps(txp + t), vabs_mask));
            vmax_y = _mm512_max_ps(vmax_y, _mm512_and_ps(_mm512_loadu_ps(typ + t), vabs_mask));
        }
#elif defined(__AVX2__)
        for (; t + 8 <= k; t += 8) {
            vmax_x = _mm256_max_ps(vmax_x, _mm256_and_ps(_mm256_loadu_ps(txp + t), vabs_mask));
            vmax_y = _mm256_max_ps(vmax_y, _mm256_and_ps(_mm256_loadu_ps(typ + t), vabs_mask));
        }
#endif
        for (; t < k; t++) {
            const float ax = fabsf(txp[t]);
            const float ay = fabsf(typ[t]);
            if (ax > max_cx_f) max_cx_f = ax;
            if (ay > max_cy_f) max_cy_f = ay;
        }
    }
#if defined(__AVX512F__)
    {
        const float rx = _mm512_reduce_max_ps(vmax_x);
        const float ry = _mm512_reduce_max_ps(vmax_y);
        if (rx > max_cx_f) max_cx_f = rx;
        if (ry > max_cy_f) max_cy_f = ry;
    }
#elif defined(__AVX2__)
    {
        float bx[8], by[8];
        _mm256_storeu_ps(bx, vmax_x);
        _mm256_storeu_ps(by, vmax_y);
        for (int u = 0; u < 8; u++) {
            if (bx[u] > max_cx_f) max_cx_f = bx[u];
            if (by[u] > max_cy_f) max_cy_f = by[u];
        }
    }
#endif
    const double max_cx = (double)max_cx_f;
    const double max_cy = (double)max_cy_f;
    const double q = ldexp(1.0, 23 - (int)ceil(log2((max_cx * xm + max_cy * ym) / tp + 1.0)));
    const double inv_q = 1.0 / q; /* exact because q is a power of 2 */
    memset(par_f, 0, (size_t)n * (size_t)stride * sizeof(float));
    uint32_t *par_u = (uint32_t *)par_f;
    for (int j = 0; j < n; j++) {
        par_u[(size_t)j * (size_t)stride + (size_t)(4 * W)] = 0xFFFFFFFFu;
    }
#if defined(__AVX512F__)
    const __m512d vtp = _mm512_set1_pd(tp);
    const __m512d vq = _mm512_set1_pd(q);
    const __m512d vinv_q = _mm512_set1_pd(inv_q);
#elif defined(__AVX2__)
    const __m256d vtp = _mm256_set1_pd(tp);
    const __m256d vq = _mm256_set1_pd(q);
    const __m256d vinv_q = _mm256_set1_pd(inv_q);
#endif
    for (int j = 0; j < n_ids; j++) {
        const int64_t i = ids[j];
        const int64_t base = r0[i] + s0;
        const int64_t rem = r0[i + 1] - r0[i] - s0;
        int64_t k = rem;
        if (k > W) k = W;
        if (k < 0) k = 0;
        const float * __restrict__ txp = tx + base;
        const float * __restrict__ typ = ty + base;
        float * __restrict__ row = par_f + (size_t)j * (size_t)stride;
        int64_t t = 0;
#if defined(__AVX512F__)
        for (; t + 8 <= k; t += 8) {
            __m512d vx = _mm512_cvtps_pd(_mm256_loadu_ps(txp + t));
            __m512d vy = _mm512_cvtps_pd(_mm256_loadu_ps(typ + t));
            __m512d a = _mm512_mul_pd(_mm512_roundscale_pd(_mm512_mul_pd(_mm512_div_pd(vx, vtp), vq), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vinv_q);
            __m512d b = _mm512_mul_pd(_mm512_roundscale_pd(_mm512_mul_pd(_mm512_div_pd(vy, vtp), vq), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vinv_q);
            __m512d rx = _mm512_sub_pd(vx, _mm512_mul_pd(vtp, a));
            __m512d ry = _mm512_sub_pd(vy, _mm512_mul_pd(vtp, b));
            __m256 fa = _mm512_cvtpd_ps(a);
            __m256 fb = _mm512_cvtpd_ps(b);
            __m256 frx = _mm512_cvtpd_ps(rx);
            __m256 fry = _mm512_cvtpd_ps(ry);
            __m256 ab_lo = _mm256_unpacklo_ps(fa, fb);
            __m256 ab_hi = _mm256_unpackhi_ps(fa, fb);
            __m256 r_lo = _mm256_unpacklo_ps(frx, fry);
            __m256 r_hi = _mm256_unpackhi_ps(frx, fry);
            __m256 o0 = _mm256_shuffle_ps(ab_lo, r_lo, 0x44); /* t=0,1 in lo128; t=4,5 in hi128 */
            __m256 o1 = _mm256_shuffle_ps(ab_lo, r_lo, 0xEE); /* t=1,5 */
            __m256 o2 = _mm256_shuffle_ps(ab_hi, r_hi, 0x44); /* t=2,6 */
            __m256 o3 = _mm256_shuffle_ps(ab_hi, r_hi, 0xEE); /* t=3,7 */
            _mm256_storeu_ps(row + 4 * t + 0,  _mm256_permute2f128_ps(o0, o1, 0x20));
            _mm256_storeu_ps(row + 4 * t + 8,  _mm256_permute2f128_ps(o2, o3, 0x20));
            _mm256_storeu_ps(row + 4 * t + 16, _mm256_permute2f128_ps(o0, o1, 0x31));
            _mm256_storeu_ps(row + 4 * t + 24, _mm256_permute2f128_ps(o2, o3, 0x31));
        }
#elif defined(__AVX2__)
        for (; t + 4 <= k; t += 4) {
            __m256d vx = _mm256_cvtps_pd(_mm_loadu_ps(txp + t));
            __m256d vy = _mm256_cvtps_pd(_mm_loadu_ps(typ + t));
            __m256d a = _mm256_mul_pd(_mm256_round_pd(_mm256_mul_pd(_mm256_div_pd(vx, vtp), vq), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vinv_q);
            __m256d b = _mm256_mul_pd(_mm256_round_pd(_mm256_mul_pd(_mm256_div_pd(vy, vtp), vq), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vinv_q);
            __m256d rx = _mm256_sub_pd(vx, _mm256_mul_pd(vtp, a));
            __m256d ry = _mm256_sub_pd(vy, _mm256_mul_pd(vtp, b));
            __m128 fa = _mm256_cvtpd_ps(a);
            __m128 fb = _mm256_cvtpd_ps(b);
            __m128 frx = _mm256_cvtpd_ps(rx);
            __m128 fry = _mm256_cvtpd_ps(ry);
            __m128 ab_lo = _mm_unpacklo_ps(fa, fb);
            __m128 ab_hi = _mm_unpackhi_ps(fa, fb);
            __m128 r_lo = _mm_unpacklo_ps(frx, fry);
            __m128 r_hi = _mm_unpackhi_ps(frx, fry);
            _mm_storeu_ps(row + 4 * t + 0,  _mm_shuffle_ps(ab_lo, r_lo, 0x44));
            _mm_storeu_ps(row + 4 * t + 4,  _mm_shuffle_ps(ab_lo, r_lo, 0xEE));
            _mm_storeu_ps(row + 4 * t + 8,  _mm_shuffle_ps(ab_hi, r_hi, 0x44));
            _mm_storeu_ps(row + 4 * t + 12, _mm_shuffle_ps(ab_hi, r_hi, 0xEE));
        }
#endif
        for (; t < k; t++) {
            const double vx = (double)txp[t];
            const double vy = (double)typ[t];
            const double a = rint(vx / tp * q) * inv_q;
            const double b = rint(vy / tp * q) * inv_q;
            row[4 * t + 0] = (float)a;
            row[4 * t + 1] = (float)b;
            row[4 * t + 2] = (float)(vx - tp * a);
            row[4 * t + 3] = (float)(vy - tp * b);
        }
        if (zero && rem >= 0 && rem < W) {
            par_u[(size_t)j * (size_t)stride + (size_t)(4 * W)] = (uint32_t)rem;
        }
    }
}

void pack_rot_c(const float * __restrict__ eul, const int64_t * __restrict__ on_sel,
                int n_ids, float pf, int is_2d, float * __restrict__ rot) {
    size_t idx = 0;
#if defined(__AVX2__)
    const __m256 vpf = _mm256_set1_ps(pf);
    const __m256i vperm_2d = _mm256_setr_epi32(0, 1, 3, 4, 0, 0, 0, 0);
    const __m256i vperm_3d = _mm256_setr_epi32(0, 1, 3, 4, 6, 7, 0, 0);
#endif
    if (is_2d) {
        for (int p = 0; p < n_ids; p++) {
            const float fp = (float)p;
            const int64_t cnt = on_sel[p];
#if defined(__AVX2__)
            const __m256 vtail = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, fp, 0.0f);
            for (int64_t k = 0; k < cnt; k++, idx++) {
                __m256 ve = _mm256_loadu_ps(eul + idx * 9);
                __m256 vr = _mm256_mul_ps(_mm256_permutevar8x32_ps(ve, vperm_2d), vpf);
                _mm256_storeu_ps(rot + idx * 8, _mm256_blend_ps(vr, vtail, 0xF0));
            }
#else
            for (int64_t k = 0; k < cnt; k++, idx++) {
                const float *e = eul + idx * 9;
                float *r = rot + idx * 8;
                r[0] = e[0] * pf;
                r[1] = e[1] * pf;
                r[2] = e[3] * pf;
                r[3] = e[4] * pf;
                r[4] = 0.0f;
                r[5] = 0.0f;
                r[6] = fp;
                r[7] = 0.0f;
            }
#endif
        }
    } else {
        for (int p = 0; p < n_ids; p++) {
            const float fp = (float)p;
            const int64_t cnt = on_sel[p];
#if defined(__AVX2__)
            const __m256 vtail = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, fp, 0.0f);
            for (int64_t k = 0; k < cnt; k++, idx++) {
                __m256 ve = _mm256_loadu_ps(eul + idx * 9);
                __m256 vr = _mm256_mul_ps(_mm256_permutevar8x32_ps(ve, vperm_3d), vpf);
                _mm256_storeu_ps(rot + idx * 8, _mm256_blend_ps(vr, vtail, 0xC0));
            }
#else
            for (int64_t k = 0; k < cnt; k++, idx++) {
                const float *e = eul + idx * 9;
                float *r = rot + idx * 8;
                r[0] = e[0] * pf;
                r[1] = e[1] * pf;
                r[2] = e[3] * pf;
                r[3] = e[4] * pf;
                r[4] = e[6] * pf;
                r[5] = e[7] * pf;
                r[6] = fp;
                r[7] = 0.0f;
            }
#endif
        }
    }
}

void unpack_fused_d2_c(const float * __restrict__ src, int src_stride,
                       const int64_t * __restrict__ on_sel,
                       const int64_t * __restrict__ nt_sel,
                       const int64_t * __restrict__ d2_off_sel,
                       int n_ids, int s0, int max_k,
                       float * __restrict__ out_d2) {
    int64_t off_p = 0;
    for (int p = 0; p < n_ids; p++) {
        const int64_t on_i = on_sel[p];
        const int64_t nt_i = nt_sel[p];
        int64_t k = nt_i - (int64_t)s0;
        if (k > max_k) k = max_k;
        if (k > 0 && on_i > 0) {
            const float * __restrict__ sp = src + off_p * (int64_t)src_stride;
            float * __restrict__ dp = out_d2 + d2_off_sel[p] + (int64_t)s0 * on_i;
            int64_t o0 = 0;
#if defined(__AVX2__)
            for (; o0 + 8 <= on_i; o0 += 8) {
                int64_t t0 = 0;
                for (; t0 + 8 <= k; t0 += 8) {
                    const float *sbase = sp + o0 * (int64_t)src_stride + t0;
                    __m256 r0 = _mm256_loadu_ps(sbase + 0 * (int64_t)src_stride);
                    __m256 r1 = _mm256_loadu_ps(sbase + 1 * (int64_t)src_stride);
                    __m256 r2 = _mm256_loadu_ps(sbase + 2 * (int64_t)src_stride);
                    __m256 r3 = _mm256_loadu_ps(sbase + 3 * (int64_t)src_stride);
                    __m256 r4 = _mm256_loadu_ps(sbase + 4 * (int64_t)src_stride);
                    __m256 r5 = _mm256_loadu_ps(sbase + 5 * (int64_t)src_stride);
                    __m256 r6 = _mm256_loadu_ps(sbase + 6 * (int64_t)src_stride);
                    __m256 r7 = _mm256_loadu_ps(sbase + 7 * (int64_t)src_stride);
                    __m256 t_0 = _mm256_unpacklo_ps(r0, r1);
                    __m256 t_1 = _mm256_unpackhi_ps(r0, r1);
                    __m256 t_2 = _mm256_unpacklo_ps(r2, r3);
                    __m256 t_3 = _mm256_unpackhi_ps(r2, r3);
                    __m256 t_4 = _mm256_unpacklo_ps(r4, r5);
                    __m256 t_5 = _mm256_unpackhi_ps(r4, r5);
                    __m256 t_6 = _mm256_unpacklo_ps(r6, r7);
                    __m256 t_7 = _mm256_unpackhi_ps(r6, r7);
                    __m256 s_0 = _mm256_shuffle_ps(t_0, t_2, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 s_1 = _mm256_shuffle_ps(t_0, t_2, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256 s_2 = _mm256_shuffle_ps(t_1, t_3, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 s_3 = _mm256_shuffle_ps(t_1, t_3, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256 s_4 = _mm256_shuffle_ps(t_4, t_6, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 s_5 = _mm256_shuffle_ps(t_4, t_6, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256 s_6 = _mm256_shuffle_ps(t_5, t_7, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 s_7 = _mm256_shuffle_ps(t_5, t_7, _MM_SHUFFLE(3, 2, 3, 2));
                    float *dbase = dp + t0 * on_i + o0;
                    _mm256_storeu_ps(dbase + 0 * on_i, _mm256_permute2f128_ps(s_0, s_4, 0x20));
                    _mm256_storeu_ps(dbase + 1 * on_i, _mm256_permute2f128_ps(s_1, s_5, 0x20));
                    _mm256_storeu_ps(dbase + 2 * on_i, _mm256_permute2f128_ps(s_2, s_6, 0x20));
                    _mm256_storeu_ps(dbase + 3 * on_i, _mm256_permute2f128_ps(s_3, s_7, 0x20));
                    _mm256_storeu_ps(dbase + 4 * on_i, _mm256_permute2f128_ps(s_0, s_4, 0x31));
                    _mm256_storeu_ps(dbase + 5 * on_i, _mm256_permute2f128_ps(s_1, s_5, 0x31));
                    _mm256_storeu_ps(dbase + 6 * on_i, _mm256_permute2f128_ps(s_2, s_6, 0x31));
                    _mm256_storeu_ps(dbase + 7 * on_i, _mm256_permute2f128_ps(s_3, s_7, 0x31));
                }
                for (int64_t t = t0; t < k; t++) {
                    float *drow = dp + t * on_i + o0;
                    for (int64_t o = 0; o < 8; o++) {
                        drow[o] = sp[(o0 + o) * (int64_t)src_stride + t];
                    }
                }
            }
#endif
            for (; o0 < on_i; o0++) {
                const float *srow = sp + o0 * (int64_t)src_stride;
                for (int64_t t = 0; t < k; t++) {
                    dp[t * on_i + o0] = srow[t];
                }
            }
        }
        off_p += on_i;
    }
}

static inline int _splat_add_threads(int n_cubes) {
    if (n_cubes < 256) return 1;
    const char *env = getenv("TT_RELION_SPLAT_ADD_THREADS");
    int t = (env && *env) ? atoi(env) : 4;
    if (t < 1) t = 1;
    if (t > 16) t = 16;
    return t;
}

static int _splat_build_zbands(const int32_t *org, int n_cubes, int S,
                               int **band_off_out, int **band_idx_out) {
    const int C = S - 1;
    if (C <= 0 || n_cubes <= 0) return 0;
    int min_oz = org[2], max_oz = org[2];
    for (int i = 1; i < n_cubes; i++) {
        int oz = org[3 * i + 2];
        if (oz < min_oz) min_oz = oz;
        if (oz > max_oz) max_oz = oz;
    }
    int n_bands = (max_oz - min_oz) / C + 1;
    if (n_bands < 2) return 0;
    int *counts = (int *)calloc((size_t)(n_bands + 1), sizeof(int));
    int *idx = (int *)malloc((size_t)n_cubes * sizeof(int));
    if (!counts || !idx) {
        free(counts);
        free(idx);
        return 0;
    }
    for (int i = 0; i < n_cubes; i++) {
        int b = (org[3 * i + 2] - min_oz) / C;
        counts[b + 1]++;
    }
    for (int b = 0; b < n_bands; b++) counts[b + 1] += counts[b];
    int *cursor = (int *)malloc((size_t)n_bands * sizeof(int));
    if (!cursor) {
        free(counts);
        free(idx);
        return 0;
    }
    memcpy(cursor, counts, (size_t)n_bands * sizeof(int));
    for (int i = 0; i < n_cubes; i++) {
        int b = (org[3 * i + 2] - min_oz) / C;
        idx[cursor[b]++] = i;
    }
    free(cursor);
    *band_off_out = counts;
    *band_idx_out = idx;
    return n_bands;
}

static inline void _splat_add_one_f64_f64(double * __restrict__ out, const double * __restrict__ sums,
                                          const int32_t * __restrict__ org, int i,
                                          int Z, int Y, int X, int init_z, int init_y, int S,
                                          size_t stride_y, size_t stride_z,
                                          size_t cube_elems, size_t plane_elems, size_t row_elems) {
    const int ox = org[3 * i + 0];
    const int oy = org[3 * i + 1];
    const int oz = org[3 * i + 2];
    const int z0 = oz - init_z;
    const int y0 = oy - init_y;
    const int az = z0 < 0 ? -z0 : 0;
    const int ay = y0 < 0 ? -y0 : 0;
    const int bz = S < (Z - z0) ? S : (Z - z0);
    const int by = S < (Y - y0) ? S : (Y - y0);
    const int bx = S < (X - ox) ? S : (X - ox);
    if (az >= bz || ay >= by || bx <= 0) return;
    const double *c = sums + (size_t)i * cube_elems;
    const int n = bx * 3;
    for (int dz = az; dz < bz; dz++) {
        double *oz_ptr = out + (size_t)(z0 + dz) * stride_z;
        const double *cz_ptr = c + (size_t)dz * plane_elems;
        for (int dy = ay; dy < by; dy++) {
            double * __restrict__ oy_ptr = oz_ptr + (size_t)(y0 + dy) * stride_y + (size_t)ox * 3;
            const double * __restrict__ cy_ptr = cz_ptr + (size_t)dy * row_elems;
            int k = 0;
#if defined(__AVX512F__)
            for (; k + 8 <= n; k += 8) {
                _mm512_storeu_pd(oy_ptr + k, _mm512_add_pd(_mm512_loadu_pd(oy_ptr + k), _mm512_loadu_pd(cy_ptr + k)));
            }
#elif defined(__AVX2__)
            for (; k + 4 <= n; k += 4) {
                _mm256_storeu_pd(oy_ptr + k, _mm256_add_pd(_mm256_loadu_pd(oy_ptr + k), _mm256_loadu_pd(cy_ptr + k)));
            }
#endif
            for (; k < n; k++) oy_ptr[k] += cy_ptr[k];
        }
    }
}

void splat_add_cubes_c(double *out, const double *sums, const int32_t *org,
                       int n_cubes, int Z, int Y, int X,
                       int init_z, int init_y, int S) {
    const size_t stride_y = (size_t)X * 3;
    const size_t stride_z = (size_t)Y * stride_y;
    const size_t cube_elems = (size_t)S * (size_t)S * (size_t)S * 3;
    const size_t plane_elems = (size_t)S * (size_t)S * 3;
    const size_t row_elems = (size_t)S * 3;
    const int n_thr = _splat_add_threads(n_cubes);
    int *band_off = NULL, *band_idx = NULL;
    const int n_bands = (n_thr > 1) ? _splat_build_zbands(org, n_cubes, S, &band_off, &band_idx) : 0;
    if (n_bands >= 2) {
        for (int parity = 0; parity < 2; parity++) {
            const int n_p = (n_bands - parity + 1) / 2;
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_thr)
#endif
            for (int bi = 0; bi < n_p; bi++) {
                const int b = parity + 2 * bi;
                const int a = band_off[b], e = band_off[b + 1];
                for (int p = a; p < e; p++) {
                    _splat_add_one_f64_f64(out, sums, org, band_idx[p], Z, Y, X, init_z, init_y, S,
                                           stride_y, stride_z, cube_elems, plane_elems, row_elems);
                }
            }
        }
        free(band_off);
        free(band_idx);
        return;
    }
    for (int i = 0; i < n_cubes; i++) {
        _splat_add_one_f64_f64(out, sums, org, i, Z, Y, X, init_z, init_y, S,
                               stride_y, stride_z, cube_elems, plane_elems, row_elems);
    }
}

static inline void _splat_add_one_f32_f64(float * __restrict__ out, const double * __restrict__ sums,
                                          const int32_t * __restrict__ org, int i,
                                          int Z, int Y, int X, int init_z, int init_y, int S,
                                          size_t stride_y, size_t stride_z,
                                          size_t cube_elems, size_t plane_elems, size_t row_elems) {
    const int ox = org[3 * i + 0];
    const int oy = org[3 * i + 1];
    const int oz = org[3 * i + 2];
    const int z0 = oz - init_z;
    const int y0 = oy - init_y;
    const int az = z0 < 0 ? -z0 : 0;
    const int ay = y0 < 0 ? -y0 : 0;
    const int bz = S < (Z - z0) ? S : (Z - z0);
    const int by = S < (Y - y0) ? S : (Y - y0);
    const int bx = S < (X - ox) ? S : (X - ox);
    if (az >= bz || ay >= by || bx <= 0) return;
    const double *c = sums + (size_t)i * cube_elems;
    const int n = bx * 3;
    for (int dz = az; dz < bz; dz++) {
        float *oz_ptr = out + (size_t)(z0 + dz) * stride_z;
        const double *cz_ptr = c + (size_t)dz * plane_elems;
        for (int dy = ay; dy < by; dy++) {
            float * __restrict__ oy_ptr = oz_ptr + (size_t)(y0 + dy) * stride_y + (size_t)ox * 3;
            const double * __restrict__ cy_ptr = cz_ptr + (size_t)dy * row_elems;
            int k = 0;
#if defined(__AVX512F__)
            for (; k + 8 <= n; k += 8) {
                __m256 cv = _mm512_cvtpd_ps(_mm512_loadu_pd(cy_ptr + k));
                _mm256_storeu_ps(oy_ptr + k, _mm256_add_ps(_mm256_loadu_ps(oy_ptr + k), cv));
            }
#elif defined(__AVX2__)
            for (; k + 4 <= n; k += 4) {
                __m128 cv = _mm256_cvtpd_ps(_mm256_loadu_pd(cy_ptr + k));
                _mm_storeu_ps(oy_ptr + k, _mm_add_ps(_mm_loadu_ps(oy_ptr + k), cv));
            }
#endif
            for (; k < n; k++) oy_ptr[k] += (float)cy_ptr[k];
        }
    }
}

void splat_add_cubes_f32_c(float *out, const double *sums, const int32_t *org,
                           int n_cubes, int Z, int Y, int X,
                           int init_z, int init_y, int S) {
    const size_t stride_y = (size_t)X * 3;
    const size_t stride_z = (size_t)Y * stride_y;
    const size_t cube_elems = (size_t)S * (size_t)S * (size_t)S * 3;
    const size_t plane_elems = (size_t)S * (size_t)S * 3;
    const size_t row_elems = (size_t)S * 3;
    const int n_thr = _splat_add_threads(n_cubes);
    int *band_off = NULL, *band_idx = NULL;
    const int n_bands = (n_thr > 1) ? _splat_build_zbands(org, n_cubes, S, &band_off, &band_idx) : 0;
    if (n_bands >= 2) {
        for (int parity = 0; parity < 2; parity++) {
            const int n_p = (n_bands - parity + 1) / 2;
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_thr)
#endif
            for (int bi = 0; bi < n_p; bi++) {
                const int b = parity + 2 * bi;
                const int a = band_off[b], e = band_off[b + 1];
                for (int p = a; p < e; p++) {
                    _splat_add_one_f32_f64(out, sums, org, band_idx[p], Z, Y, X, init_z, init_y, S,
                                           stride_y, stride_z, cube_elems, plane_elems, row_elems);
                }
            }
        }
        free(band_off);
        free(band_idx);
        return;
    }
    for (int i = 0; i < n_cubes; i++) {
        _splat_add_one_f32_f64(out, sums, org, i, Z, Y, X, init_z, init_y, S,
                               stride_y, stride_z, cube_elems, plane_elems, row_elems);
    }
}

static inline void _splat_add_one_f32_f32(float * __restrict__ out, const float * __restrict__ sums,
                                          const int32_t * __restrict__ org, int i,
                                          int Z, int Y, int X, int init_z, int init_y, int S,
                                          size_t stride_y, size_t stride_z,
                                          size_t cube_elems, size_t plane_elems, size_t row_elems) {
    const int ox = org[3 * i + 0];
    const int oy = org[3 * i + 1];
    const int oz = org[3 * i + 2];
    const int z0 = oz - init_z;
    const int y0 = oy - init_y;
    const int az = z0 < 0 ? -z0 : 0;
    const int ay = y0 < 0 ? -y0 : 0;
    const int bz = S < (Z - z0) ? S : (Z - z0);
    const int by = S < (Y - y0) ? S : (Y - y0);
    const int bx = S < (X - ox) ? S : (X - ox);
    if (az >= bz || ay >= by || bx <= 0) return;
    const float *c = sums + (size_t)i * cube_elems;
    const int n = bx * 3;
    for (int dz = az; dz < bz; dz++) {
        float *oz_ptr = out + (size_t)(z0 + dz) * stride_z;
        const float *cz_ptr = c + (size_t)dz * plane_elems;
        for (int dy = ay; dy < by; dy++) {
            float * __restrict__ oy_ptr = oz_ptr + (size_t)(y0 + dy) * stride_y + (size_t)ox * 3;
            const float * __restrict__ cy_ptr = cz_ptr + (size_t)dy * row_elems;
            int k = 0;
#if defined(__AVX512F__)
            for (; k + 16 <= n; k += 16) {
                _mm512_storeu_ps(oy_ptr + k, _mm512_add_ps(_mm512_loadu_ps(oy_ptr + k), _mm512_loadu_ps(cy_ptr + k)));
            }
#endif
#if defined(__AVX2__)
            for (; k + 8 <= n; k += 8) {
                _mm256_storeu_ps(oy_ptr + k, _mm256_add_ps(_mm256_loadu_ps(oy_ptr + k), _mm256_loadu_ps(cy_ptr + k)));
            }
#endif
            for (; k < n; k++) oy_ptr[k] += cy_ptr[k];
        }
    }
}

void splat_add_cubes_f32_f32_c(float *out, const float *sums, const int32_t *org,
                               int n_cubes, int Z, int Y, int X,
                               int init_z, int init_y, int S) {
    const size_t stride_y = (size_t)X * 3;
    const size_t stride_z = (size_t)Y * stride_y;
    const size_t cube_elems = (size_t)S * (size_t)S * (size_t)S * 3;
    const size_t plane_elems = (size_t)S * (size_t)S * 3;
    const size_t row_elems = (size_t)S * 3;
    const int n_thr = _splat_add_threads(n_cubes);
    int *band_off = NULL, *band_idx = NULL;
    const int n_bands = (n_thr > 1) ? _splat_build_zbands(org, n_cubes, S, &band_off, &band_idx) : 0;
    if (n_bands >= 2) {
        for (int parity = 0; parity < 2; parity++) {
            const int n_p = (n_bands - parity + 1) / 2;
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_thr)
#endif
            for (int bi = 0; bi < n_p; bi++) {
                const int b = parity + 2 * bi;
                const int a = band_off[b], e = band_off[b + 1];
                for (int p = a; p < e; p++) {
                    _splat_add_one_f32_f32(out, sums, org, band_idx[p], Z, Y, X, init_z, init_y, S,
                                           stride_y, stride_z, cube_elems, plane_elems, row_elems);
                }
            }
        }
        free(band_off);
        free(band_idx);
        return;
    }
        for (int i = 0; i < n_cubes; i++) {
        _splat_add_one_f32_f32(out, sums, org, i, Z, Y, X, init_z, init_y, S,
                               stride_y, stride_z, cube_elems, plane_elems, row_elems);
    }
}

static inline void _splat_add_one_f32_bf16(float * __restrict__ out, const uint16_t * __restrict__ sums,
                                           const int32_t * __restrict__ org, int i,
                                           int Z, int Y, int X, int init_z, int init_y, int S,
                                           size_t stride_y, size_t stride_z,
                                           size_t cube_stride, size_t plane_elems, size_t row_elems) {
    const int ox = org[3 * i + 0];
    const int oy = org[3 * i + 1];
    const int oz = org[3 * i + 2];
    const int z0 = oz - init_z;
    const int y0 = oy - init_y;
    const int az = z0 < 0 ? -z0 : 0;
    const int ay = y0 < 0 ? -y0 : 0;
    const int bz = S < (Z - z0) ? S : (Z - z0);
    const int by = S < (Y - y0) ? S : (Y - y0);
    const int bx = S < (X - ox) ? S : (X - ox);
    if (az >= bz || ay >= by || bx <= 0) return;
    const uint16_t *c = sums + (size_t)i * cube_stride;
    const int n = bx * 3;
    for (int dz = az; dz < bz; dz++) {
        float *oz_ptr = out + (size_t)(z0 + dz) * stride_z;
        const uint16_t *cz_ptr = c + (size_t)dz * plane_elems;
        for (int dy = ay; dy < by; dy++) {
            float * __restrict__ oy_ptr = oz_ptr + (size_t)(y0 + dy) * stride_y + (size_t)ox * 3;
            const uint16_t * __restrict__ cy_ptr = cz_ptr + (size_t)dy * row_elems;
            int k = 0;
#if defined(__AVX512F__)
            for (; k + 16 <= n; k += 16) {
                __m256i h16 = _mm256_loadu_si256((const __m256i *)(cy_ptr + k));
                __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h16), 16);
                _mm512_storeu_ps(oy_ptr + k, _mm512_add_ps(_mm512_loadu_ps(oy_ptr + k), _mm512_castsi512_ps(u32)));
            }
#endif
#if defined(__AVX2__)
            for (; k + 8 <= n; k += 8) {
                __m128i h8 = _mm_loadu_si128((const __m128i *)(cy_ptr + k));
                __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16);
                _mm256_storeu_ps(oy_ptr + k, _mm256_add_ps(_mm256_loadu_ps(oy_ptr + k), _mm256_castsi256_ps(u32)));
            }
#endif
            for (; k < n; k++) {
                uint32_t u = (uint32_t)cy_ptr[k] << 16;
                float fv;
                memcpy(&fv, &u, sizeof(fv));
                oy_ptr[k] += fv;
            }
        }
    }
}

void splat_add_cubes_f32_bf16_c(float *out, const uint16_t *sums, const int32_t *org,
                                int n_cubes, int Z, int Y, int X,
                                int init_z, int init_y, int S) {
    const size_t stride_y = (size_t)X * 3;
    const size_t stride_z = (size_t)Y * stride_y;
    const size_t cube_elems = (size_t)S * (size_t)S * (size_t)S * 3;
    const size_t cube_stride = (cube_elems + 1u) & ~(size_t)1u;
    const size_t plane_elems = (size_t)S * (size_t)S * 3;
    const size_t row_elems = (size_t)S * 3;
    const int n_thr = _splat_add_threads(n_cubes);
    int *band_off = NULL, *band_idx = NULL;
    const int n_bands = (n_thr > 1) ? _splat_build_zbands(org, n_cubes, S, &band_off, &band_idx) : 0;
    if (n_bands >= 2) {
        for (int parity = 0; parity < 2; parity++) {
            const int n_p = (n_bands - parity + 1) / 2;
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_thr)
#endif
            for (int bi = 0; bi < n_p; bi++) {
                const int b = parity + 2 * bi;
                const int a = band_off[b], e = band_off[b + 1];
                for (int p = a; p < e; p++) {
                    _splat_add_one_f32_bf16(out, sums, org, band_idx[p], Z, Y, X, init_z, init_y, S,
                                            stride_y, stride_z, cube_stride, plane_elems, row_elems);
                }
            }
        }
        free(band_off);
        free(band_idx);
        return;
    }
    for (int i = 0; i < n_cubes; i++) {
        _splat_add_one_f32_bf16(out, sums, org, i, Z, Y, X, init_z, init_y, S,
                                stride_y, stride_z, cube_stride, plane_elems, row_elems);
    }
}

int unpack_shells_f32_f32_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                            const int64_t *nt, int n_img, int sp, int S, int s0,
                            double *v_out, float *d2_out, const int64_t *d2_off,
                            float *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const size_t sp1 = (size_t)sp;
    const size_t row_bytes = (size_t)S * sizeof(float);
    if (n_part >= 4 && (!d2_out || d2_off != NULL) && (!rows_out || row_off != NULL)) {
        size_t o_base_stack[1024];
        size_t *o_base = (n_part <= 1024) ? o_base_stack : (size_t *)malloc((size_t)n_part * sizeof(size_t));
        size_t acc = 0;
        for (int i = 0; i < n_part; i++) { o_base[i] = acc; acc += (size_t)on[i]; }
        int err = 0;
        #pragma omp parallel for schedule(static) reduction(|:err) if(n_part >= 4 && acc * (size_t)n_img * (size_t)S >= 262144)
        for (int i = 0; i < n_part; i++) {
            const int64_t oi = on[i];
            const int64_t nii = ni[i];
            const int64_t nti = nt ? nt[i] : 0;
            int64_t k_row = nii - s0;
            if (k_row > n_img) k_row = n_img;
            if (k_row < 0) k_row = 0;
            int64_t k_d2 = nti - s0;
            if (k_d2 > n_img) k_d2 = n_img;
            if (k_d2 < 0) k_d2 = 0;
            float *dp = d2_out ? (d2_out + d2_off[i]) : NULL;
            float *rp_part = rows_out ? (rows_out + row_off[i]) : NULL;
            size_t og = o_base[i];
            for (int64_t o = 0; o < oi; o++, og++) {
                float *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
                int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
                if (v_out != NULL) k_lim = n_img;
                for (int t = 0; t < k_lim; t++) {
                    const uint32_t *p32 = u32 + (og * (size_t)n_img + (size_t)t) * sp1;
                    if (p32[sp1 - 1] != 0) { err = 1; continue; }
                    const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                    const int need_row = (rp != NULL && t < k_row);
                    if (!need_val && !need_row) continue;
                    if (need_val) {
                        uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                        double val = (double)tot * scale;
                        if (v_out != NULL) v_out[og * (size_t)n_img + (size_t)t] = val;
                        if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                    }
                    if (need_row) {
                        memcpy(rp, p32, row_bytes);
                        rp += S;
                    }
                }
            }
        }
        if (o_base != o_base_stack) free(o_base);
        return err ? -1 : 0;
    }
    size_t o_global = 0;
    float *dp_seq = d2_out;
    float *rp_seq = rows_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        float *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : rp_seq) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            float *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp1;
                if (p32[sp1 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                if (need_val) {
                    uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    memcpy(rp, p32, row_bytes);
                    rp += S;
                }
            }
        }
        if (dp_seq && !d2_off) dp_seq += nti * oi;
        if (rp_seq && !row_off) rp_seq += oi * nii * S;
    }
    return 0;
}

static inline void bf16_to_f32_row(const uint16_t *src, float *dst, int S) {
    int j = 0;
#if defined(__AVX512F__)
    for (; j + 16 <= S; j += 16) {
        __m256i v16 = _mm256_loadu_si256((const __m256i *)(src + j));
        __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
        _mm512_storeu_si512((__m512i *)(dst + j), v32);
    }
#endif
    uint32_t *d32 = (uint32_t *)dst;
    for (; j < S; j++) d32[j] = ((uint32_t)src[j]) << 16;
}

int unpack_shells_bf16_f32_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                             const int64_t *nt, int n_img, int sp, int S, int s0,
                             double *v_out, float *d2_out, const int64_t *d2_off,
                             float *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;
    const size_t sp1 = (size_t)sp;
    if (n_part >= 4 && (!d2_out || d2_off != NULL) && (!rows_out || row_off != NULL)) {
        size_t o_base_stack[1024];
        size_t *o_base = (n_part <= 1024) ? o_base_stack : (size_t *)malloc((size_t)n_part * sizeof(size_t));
        size_t acc = 0;
        for (int i = 0; i < n_part; i++) { o_base[i] = acc; acc += (size_t)on[i]; }
        int err = 0;
        #pragma omp parallel for schedule(static) reduction(|:err) if(n_part >= 4 && acc * (size_t)n_img * (size_t)S >= 262144)
        for (int i = 0; i < n_part; i++) {
            const int64_t oi = on[i];
            const int64_t nii = ni[i];
            const int64_t nti = nt ? nt[i] : 0;
            int64_t k_row = nii - s0;
            if (k_row > n_img) k_row = n_img;
            if (k_row < 0) k_row = 0;
            int64_t k_d2 = nti - s0;
            if (k_d2 > n_img) k_d2 = n_img;
            if (k_d2 < 0) k_d2 = 0;
            float *dp = d2_out ? (d2_out + d2_off[i]) : NULL;
            float *rp_part = rows_out ? (rows_out + row_off[i]) : NULL;
            size_t og = o_base[i];
            for (int64_t o = 0; o < oi; o++, og++) {
                float *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
                int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
                if (v_out != NULL) k_lim = n_img;
                for (int t = 0; t < k_lim; t++) {
                    const uint32_t *p32 = u32 + (og * (size_t)n_img + (size_t)t) * sp1;
                    if (p32[sp1 - 1] != 0) { err = 1; continue; }
                    const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                    const int need_row = (rp != NULL && t < k_row);
                    if (!need_val && !need_row) continue;
                    if (need_val) {
                        uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                        double val = (double)tot * scale;
                        if (v_out != NULL) v_out[og * (size_t)n_img + (size_t)t] = val;
                        if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                    }
                    if (need_row) {
                        bf16_to_f32_row((const uint16_t *)p32, rp, S);
                        rp += S;
                    }
                }
            }
        }
        if (o_base != o_base_stack) free(o_base);
        return err ? -1 : 0;
    }
    size_t o_global = 0;
    float *dp_seq = d2_out;
    float *rp_seq = rows_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        float *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : rp_seq) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            float *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp1;
                if (p32[sp1 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                if (need_val) {
                    uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    bf16_to_f32_row((const uint16_t *)p32, rp, S);
                    rp += S;
                }
            }
        }
        if (dp_seq && !d2_off) dp_seq += nti * oi;
        if (rp_seq && !row_off) rp_seq += oi * nii * S;
    }
    return 0;
}

int unpack_shells_bf16_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                         const int64_t *nt, int n_img, int sp, int S, int s0,
                         double *v_out, float *d2_out, const int64_t *d2_off,
                         double *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;
    const size_t sp1 = (size_t)sp;
    size_t o_global = 0;
    float *dp_seq = d2_out;
    double *rp_seq = rows_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        double *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : rp_seq) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            double *rp = rp_part ? rp_part + (o * nii + s0) * S : NULL;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp1;
                if (p32[sp1 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                if (need_val) {
                    uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    const uint16_t *p16 = (const uint16_t *)p32;
                    for (int s = 0; s < S; s++) {
                        union { uint32_t u; float f; } cvt;
                        cvt.u = ((uint32_t)p16[s]) << 16;
                        rp[s] = (double)cvt.f;
                    }
                    rp += S;
                }
            }
        }
        if (dp_seq && !d2_off) dp_seq += nti * oi;
        if (rp_seq && !row_off) rp_seq += oi * nii * S;
    }
    return 0;
}

static inline double _rint_d(double x) {
#if defined(__SSE4_1__)
    return _mm_cvtsd_f64(_mm_round_sd(_mm_setzero_pd(), _mm_set_sd(x),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    return rint(x);
#endif
}

int splat_planes_c(const float * __restrict__ eul, int O, double pf,
                   const int32_t * __restrict__ wimg, const int32_t * __restrict__ cnt, int row_stride,
                   const int32_t * __restrict__ timg, const float * __restrict__ tw,
                   uint32_t * __restrict__ hdr_out, uint32_t * __restrict__ nrm_out, int max_planes) {
    const int HW = 48;
    const int TM = 13;
    const double q40 = pf * 1099511627776.0;  /* pf * 2^40 */
    const double p30 = 1073741824.0;          /* 2^30 */
    int p = 0;
    size_t term_off = 0;
    for (int i = 0; i < O; i++) {
        const int c = cnt[i];
        if (c <= 0) continue;
        const int pieces = (c + TM - 1) / TM;
        if (p + pieces > max_planes) return -2;
        const float *ei = eul + (size_t)i * 9;
        const double e0 = (double)ei[0], e1 = (double)ei[1];
        const double e3 = (double)ei[3], e4 = (double)ei[4];
        const double e6 = (double)ei[6], e7 = (double)ei[7];
        int64_t ap[6];
        ap[0] = (int64_t)_rint_d(e0 * q40);
        ap[1] = (int64_t)_rint_d(e3 * q40);
        ap[2] = (int64_t)_rint_d(e6 * q40);
        ap[3] = (int64_t)_rint_d(e1 * q40);
        ap[4] = (int64_t)_rint_d(e4 * q40);
        ap[5] = (int64_t)_rint_d(e7 * q40);
        uint32_t a_lo_p[6], a_hi_p[6], a_lo_n[6], a_hi_n[6];
        for (int j = 0; j < 6; j++) {
            uint64_t up = (uint64_t)ap[j];
            uint64_t un = (uint64_t)(-ap[j]);
            a_lo_p[j] = (uint32_t)(up & 0xffffffffULL);
            a_hi_p[j] = (uint32_t)((up >> 32) & 0xffffffffULL);
            a_lo_n[j] = (uint32_t)(un & 0xffffffffULL);
            a_hi_n[j] = (uint32_t)((un >> 32) & 0xffffffffULL);
        }
        uint32_t m_inv[3], e_inv[3];
        for (int j = 0; j < 3; j++) {
            int64_t av = ap[j] < 0 ? -ap[j] : ap[j];
            if (av < 1) av = 1;
            double inv = 1.0 / (double)av;
            uint64_t ibits;
            memcpy(&ibits, &inv, sizeof(ibits));
            int raw_exp = (int)((ibits >> 52) & 0x7FFu);
            m_inv[j] = (uint32_t)((0x0010000000000000ULL | (ibits & 0x000FFFFFFFFFFFFFULL)) >> 21);
            e_inv[j] = (uint32_t)(1054 - raw_exp);
        }
        const double cx = e3 * e7 - e6 * e4;
        const double cy = e6 * e1 - e0 * e7;
        const double cz = e0 * e4 - e3 * e1;
        const double norm = sqrt(cx * cx + cy * cy + cz * cz);
        const uint32_t n0 = (uint32_t)((int64_t)_rint_d((cx / norm) * p30) & 0xffffffffLL);
        const uint32_t n1 = (uint32_t)((int64_t)_rint_d((cy / norm) * p30) & 0xffffffffLL);
        const uint32_t n2 = (uint32_t)((int64_t)_rint_d((cz / norm) * p30) & 0xffffffffLL);
        const uint32_t wp = (uint32_t)((int64_t)wimg[i] * (int64_t)row_stride);
        for (int pc = 0; pc < pieces; pc++, p++) {
            const size_t t0 = term_off + (size_t)pc * (size_t)TM;
            int T = c - pc * TM;
            if (T > TM) T = TM;
            float max_tw_f = tw[t0];
            for (int k = 1; k < T; k++) {
                float v = tw[t0 + (size_t)k];
                if (v > max_tw_f) max_tw_f = v;
            }
            const double max_tw = (double)max_tw_f;
            if (max_tw > 1.0) return -1;
            int sh;
            if (max_tw <= 0.0) {
                sh = 1;
            } else {
                uint64_t mbits;
                memcpy(&mbits, &max_tw, sizeof(mbits));
                int sh_ex = (int)((mbits >> 52) & 0x7FFu) - 1022;
                sh = 1 - sh_ex;
                if (sh < 0) sh = 0;
                else if (sh > 24) sh = 24;
            }
            const uint64_t sbits = (uint64_t)(1054 + sh) << 52;
            double w_scale;
            memcpy(&w_scale, &sbits, sizeof(w_scale));
            uint32_t * __restrict__ h0 = hdr_out + (size_t)(2 * p) * (size_t)HW;
            uint32_t * __restrict__ h1 = h0 + HW;
            for (int j = 0; j < 6; j++) {
                h0[2 * j]     = a_lo_p[j];
                h0[2 * j + 1] = a_hi_p[j];
                h1[2 * j]     = a_lo_n[j];
                h1[2 * j + 1] = a_hi_n[j];
            }
            for (int j = 0; j < 3; j++) {
                h0[12 + j] = m_inv[j];
                h1[12 + j] = m_inv[j];
                h0[15 + j] = e_inv[j];
                h1[15 + j] = e_inv[j];
            }
            h0[18] = 0;
            h1[18] = 1;
            h0[19] = wp;
            h1[19] = wp;
            const uint32_t t_sh = (uint32_t)(T + 256 * sh);
            h0[20] = t_sh;
            h1[20] = t_sh;
            for (int k = 0; k < T; k++) {
                const uint32_t tp = (uint32_t)((int64_t)timg[t0 + (size_t)k] * (int64_t)row_stride);
                const uint32_t twq = (uint32_t)(int64_t)_rint_d((double)tw[t0 + (size_t)k] * w_scale);
                h0[21 + 2 * k] = tp;
                h1[21 + 2 * k] = tp;
                h0[22 + 2 * k] = twq;
                h1[22 + 2 * k] = twq;
            }
            const int zoff = 21 + 2 * T;
            memset(h0 + zoff, 0, (size_t)(HW - zoff) * sizeof(uint32_t));
            memset(h1 + zoff, 0, (size_t)(HW - zoff) * sizeof(uint32_t));
            uint32_t * __restrict__ nm = nrm_out + (size_t)p * 3;
            nm[0] = n0;
            nm[1] = n1;
            nm[2] = n2;
        }
        term_off += (size_t)c;
    }
    return p;
}

void pack_f32_to_bf16_u32_c(const float * __restrict__ src, uint32_t * __restrict__ dst, long n_pairs) {
    const uint32_t * __restrict__ us = (const uint32_t *)src;
    long i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; i + 16 <= n_pairs; i += 16) {
        __m512 lo = _mm512_loadu_ps(src + 2 * i);
        __m512 hi = _mm512_loadu_ps(src + 2 * i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512((__m512i *)(dst + i), (__m512i)bh);
    }
#elif defined(__AVX512F__)
    const __m512i v7fff = _mm512_set1_epi32(0x7fff);
    const __m512i vone = _mm512_set1_epi32(1);
    for (; i + 8 <= n_pairs; i += 8) {
        __m512i u = _mm512_loadu_si512((const __m512i *)(us + 2 * i));
        __m512i r = _mm512_add_epi32(u, _mm512_add_epi32(v7fff, _mm512_and_si512(_mm512_srli_epi32(u, 16), vone)));
        __m256i h = _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16));
        _mm256_storeu_si256((__m256i *)(dst + i), h);
    }
#endif
    for (; i < n_pairs; i++) {
        uint32_t u0 = us[2 * i], u1 = us[2 * i + 1];
        u0 += 0x7fffu + ((u0 >> 16) & 1u);
        u1 += 0x7fffu + ((u1 >> 16) & 1u);
        dst[i] = (u0 >> 16) | (u1 & 0xffff0000u);
    }
}


int core_split_weighted_rt_c(
    int gx, int gy, int O,
    const int32_t * __restrict__ p_ends, const int32_t * __restrict__ part_ni, int n_p,
    int full_ni, int max_runs, int c_proj,
    int T, int S, int NG, int GS, int TL,
    int32_t * __restrict__ out_rt)
{
    const int ncores = gx * gy;
    if (O < ncores || ncores <= 0 || n_p <= 0 || max_runs > 8) return 0;
    double w_tot = 0.0;
    int prev = 0;
    for (int i = 0; i < n_p; i++) {
        int c = p_ends[i] - prev;
        w_tot += (double)c * (double)(c_proj + part_ni[i]);
        prev = p_ends[i];
    }
    int pos = 0, p_idx = 0;
    double w_done = 0.0;
    for (int ci = 0; ci < ncores; ci++) {
        int32_t *row = out_rt + (size_t)ci * 24;
        int rem_cores = ncores - ci;
        int nr = 0;
        int runs[8], nis[8];
        int end = pos;
        if (rem_cores == 1) {
            end = O;
            int cur = pos;
            while (cur < end && p_idx < n_p) {
                int pe = p_ends[p_idx];
                if (pe <= cur) { p_idx++; continue; }
                int take = (end < pe ? end : pe) - cur;
                if (nr >= max_runs) return 0;
                runs[nr] = take;
                nis[nr] = part_ni[p_idx];
                nr++;
                cur += take;
                if (cur == pe) p_idx++;
            }
        } else {
            double target_w = (w_tot - w_done) / (double)rem_cores;
            int max_end = O - (rem_cores - 1);
            double cur_w = 0.0;
            while (end < max_end) {
                while (p_idx < n_p && p_ends[p_idx] <= end) p_idx++;
                double ow = (double)(c_proj + part_ni[p_idx]);
                if (cur_w > 0.0 && cur_w + ow * 0.5 > target_w) break;
                int pe = p_ends[p_idx];
                int avail = (max_end < pe ? max_end : pe) - end;
                double rem_w = target_w - cur_w;
                int k;
                if (cur_w == 0.0 && rem_w < 0.5 * ow) {
                    k = 1;
                } else {
                    k = (int)(rem_w / ow + 0.5);
                    if (k < 1) k = 1;
                    while (k < avail && cur_w + (double)k * ow + ow * 0.5 <= target_w) k++;
                    while (k > 1 && cur_w + (double)(k - 1) * ow + ow * 0.5 > target_w) k--;
                }
                if (k > avail) k = avail;
                if (nr >= max_runs) return 0;
                runs[nr] = k;
                nis[nr] = part_ni[p_idx];
                nr++;
                cur_w += (double)k * ow;
                end += k;
                if (end < max_end && end < pe) break;
            }
            if (end == pos) {
                while (p_idx < n_p && p_ends[p_idx] <= pos) p_idx++;
                cur_w = (double)(c_proj + part_ni[p_idx]);
                end = pos + 1;
                if (nr >= max_runs) return 0;
                runs[nr] = 1;
                nis[nr] = part_ni[p_idx];
                nr++;
            }
            w_done += cur_w;
        }
        row[0] = pos; row[1] = end - pos;
        row[2] = T; row[3] = S; row[4] = NG; row[5] = GS; row[6] = TL; row[7] = nr;
        for (int r = 0; r < nr; r++) { row[8 + r] = runs[r]; row[16 + r] = nis[r]; }
        for (int r = nr; r < 8; r++) { row[8 + r] = 0; row[16 + r] = full_ni; }
        pos = end;
    }
    return ncores;
}

int core_split_unweighted_rt_c(
    const int32_t * __restrict__ cs_first_per, int ncores,
    const int32_t * __restrict__ p_ends, const int32_t * __restrict__ part_ni, int n_p,
    int full_ni, int max_runs,
    int T, int S, int NG, int GS, int TL,
    int32_t * __restrict__ out_rt)
{
    if (ncores <= 0 || n_p <= 0 || max_runs > 8) return 0;
    int p_idx = 0;
    for (int ci = 0; ci < ncores; ci++) {
        int first = cs_first_per[2 * ci];
        int per = cs_first_per[2 * ci + 1];
        int32_t *row = out_rt + (size_t)ci * 24;
        int pos = first, end = first + per;
        while (p_idx > 0 && p_ends[p_idx - 1] > pos) p_idx--;
        while (p_idx < n_p && p_ends[p_idx] <= pos) p_idx++;
        int nr = 0;
        int i = p_idx;
        while (pos < end && i < n_p) {
            int pe = p_ends[i];
            int take = (end < pe ? end : pe) - pos;
            if (take > 0) {
                if (nr >= max_runs) return 0;
                row[8 + nr] = take;
                row[16 + nr] = part_ni ? part_ni[i] : full_ni;
                nr++;
                pos += take;
            }
            i++;
        }
        p_idx = (i > 0) ? (i - 1) : 0;
        row[0] = first; row[1] = per;
        row[2] = T; row[3] = S; row[4] = NG; row[5] = GS; row[6] = TL; row[7] = nr;
        for (int r = nr; r < 8; r++) { row[8 + r] = 0; row[16 + r] = full_ni; }
    }
    return ncores;
}

int any_nonzero_cols_f32_c(const float *a, int N, int P, const int32_t *cols, int n_cols) {
    for (int i = 0; i < N; i++) {
        const float *row = a + (size_t)i * (size_t)P;
        for (int j = 0; j < n_cols; j++) {
            if (row[cols[j]] != 0.0f) return 1;
        }
    }
    return 0;
}

"""

_LIB = None
_TRIED = False


def _load_lib():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("TT_RELION_FAST_OPS", "1") in ("0", ""):
        return None
    h = hashlib.sha256((_C_SRC + "|ffp-contract=off").encode()).hexdigest()[:12]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "tt-cryo")
    so = os.path.join(cache, f"fast_ops_{h}.so")
    try:
        if not os.path.exists(so):
            os.makedirs(cache, exist_ok=True)
            fd, tmp_c = tempfile.mkstemp(suffix=".c", dir=cache)
            tmp_so = tmp_c[:-2] + ".so"
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(_C_SRC)
                for _flags in (
                    ["-O3", "-march=native", "-ffp-contract=off", "-fopenmp"],
                    ["-O3", "-ffp-contract=off", "-fopenmp"],
                    ["-O3", "-ffp-contract=off"],
                    ["-O3"],
                ):
                    try:
                        subprocess.check_call(
                            ["cc"] + _flags + ["-shared", "-fPIC", tmp_c, "-lm", "-o", tmp_so],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        break
                    except subprocess.CalledProcessError:
                        if _flags == ["-O3"]:
                            raise
                os.replace(tmp_so, so)
            finally:
                for p in (tmp_c, tmp_so):
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
        lib = ctypes.CDLL(so)
        lib.direct_operands_c.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
        lib.direct_operands_c.restype = None
        lib.direct_operands_rm_c.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6
        lib.direct_operands_rm_c.restype = None
        lib.unpack_shells_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.unpack_shells_c.restype = ctypes.c_int
        lib.unpack_shells_f32_c.argtypes = lib.unpack_shells_c.argtypes
        lib.unpack_shells_f32_c.restype = ctypes.c_int
        lib.unpack_shells_f32_f32_c.argtypes = lib.unpack_shells_c.argtypes
        lib.unpack_shells_f32_f32_c.restype = ctypes.c_int
        lib.unpack_shells_bf16_f32_c.argtypes = lib.unpack_shells_c.argtypes
        lib.unpack_shells_bf16_f32_c.restype = ctypes.c_int
        lib.unpack_shells_bf16_c.argtypes = lib.unpack_shells_c.argtypes
        lib.unpack_shells_bf16_c.restype = ctypes.c_int
        lib.unpack_fold_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.unpack_fold_c.restype = ctypes.c_int
        lib.cand_unpack_raw_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.cand_unpack_raw_c.restype = ctypes.c_int64
        lib.window_cut_count_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.window_cut_count_c.restype = ctypes.c_int64
        lib.window_cut_scatter_sort_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.window_cut_scatter_sort_c.restype = ctypes.c_int
        lib.window_cut_idx_count_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.window_cut_idx_count_c.restype = ctypes.c_int64
        lib.window_cut_idx_scatter_sort_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.window_cut_idx_scatter_sort_c.restype = ctypes.c_int
        lib.dense_window_cut_count_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.dense_window_cut_count_c.restype = ctypes.c_int64
        lib.dense_window_cut_scatter_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.dense_window_cut_scatter_c.restype = ctypes.c_int
        lib.own_window_cut_count_c.argtypes = [
            ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.own_window_cut_count_c.restype = ctypes.c_int64
        lib.own_window_cut_scatter_c.argtypes = [
            ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.own_window_cut_scatter_c.restype = ctypes.c_int
        lib.project_2d_multi_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.project_2d_multi_c.restype = None
        lib.shift_operands_kchip_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.shift_operands_kchip_c.restype = None
        lib.nx_f64_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.nx_f64_c.restype = None
        lib.shift_operands_reim_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.shift_operands_reim_c.restype = None
        lib.splat_add_cubes_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.splat_add_cubes_c.restype = None
        lib.splat_add_cubes_f32_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.splat_add_cubes_f32_c.restype = None
        lib.copy_img3_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_float,
        ]
        lib.copy_img3_c.restype = None
        lib.gather_img3_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        lib.gather_img3_c.restype = None
        lib.direct_pages_par_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.direct_pages_par_c.restype = None
        lib.pack_rot_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.pack_rot_c.restype = None
        lib.unpack_fused_d2_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.unpack_fused_d2_c.restype = None
        _splat_add_args = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.splat_add_cubes_c.argtypes = _splat_add_args
        lib.splat_add_cubes_c.restype = None
        lib.splat_add_cubes_f32_c.argtypes = _splat_add_args
        lib.splat_add_cubes_f32_c.restype = None
        lib.splat_add_cubes_f32_f32_c.argtypes = _splat_add_args
        lib.splat_add_cubes_f32_f32_c.restype = None
        lib.splat_add_cubes_f32_bf16_c.argtypes = _splat_add_args
        lib.splat_add_cubes_f32_bf16_c.restype = None
        lib.splat_planes_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        lib.splat_planes_c.restype = ctypes.c_int
        lib.pack_f32_to_bf16_u32_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        lib.pack_f32_to_bf16_u32_c.restype = None
        lib.any_nonzero_cols_f32_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ]
        lib.any_nonzero_cols_f32_c.restype = ctypes.c_int
        lib.core_split_weighted_rt_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.core_split_weighted_rt_c.restype = ctypes.c_int
        lib.core_split_unweighted_rt_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.core_split_unweighted_rt_c.restype = ctypes.c_int
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


_r, _c = np.divmod(np.arange(1024).reshape(32, 32), 32)
_FACE = ((_r // 16) * 2 + _c // 16) * 256 + (_r % 16) * 16 + _c % 16
_INV_FACE = np.empty(1024, dtype=np.int32)
_INV_FACE[_FACE.ravel()] = np.arange(1024, dtype=np.int32)


def slot_to_dst_flat(slot: np.ndarray) -> np.ndarray:
    """Flat index in [NC, 32, 96] (channel 0) for each slot = ch*1024 + lane."""
    s = np.asarray(slot, dtype=np.int32)
    pos = _INV_FACE[s & 1023]
    return (((s >> 10) * 32 + (pos >> 5)) * 96 + (pos & 31)).astype(np.int32)


def direct_operands_fast(xr, xi, w, NC, dst_flat, pix=None):
    """Bit-exact [N, NC, 32, 96] fp32 (g, g*xr, g*xi) in tile face layout, or None if C helper unavailable."""
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    N, P = xr_c.shape
    out = np.empty((N, NC, 32, 96), dtype=np.float32)
    pix_ptr = None if pix is None else pix.ctypes.data
    lib.direct_operands_c(
        xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data,
        pix_ptr, dst_flat.ctypes.data, out.ctypes.data,
        N, P, len(dst_flat), NC * 32 * 96,
    )
    return out


def slot_to_dst_rm(slot: np.ndarray) -> np.ndarray:
    """Flat index in [NC, 3, 1024] (channel 0) for each slot = ch*1024 + lane (linear tile-face order)."""
    s = np.asarray(slot, dtype=np.int32)
    return ((s >> 10) * 3072 + (s & 1023)).astype(np.int32)


def direct_operands_rm_fast(xr, xi, w, NC, dst_rm=None, pix=None, n_pad=0, out=None, prezeroed=False):
    """Bit-exact [N_pad, NC, 3, 1024] fp32 (g, g*xr, g*xi) in linear tile-face order for ROW_MAJOR upload."""
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    N, P = xr_c.shape
    N_pad = max(N, int(n_pad))
    if out is None:
        out = np.empty((N_pad, NC, 3, 1024), dtype=np.float32)
        prezeroed = False
    pix_ptr = None if pix is None else pix.ctypes.data
    dst_ptr = None if dst_rm is None else dst_rm.ctypes.data
    n_pix = 0 if dst_rm is None else len(dst_rm)
    lib.direct_operands_rm_c(
        xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data,
        pix_ptr, dst_ptr, out.ctypes.data,
        N, N_pad, P, n_pix, NC, int(bool(prezeroed)),
    )
    return out


def pack_rot_fast(eul, on_sel, pf: float, is_2d: bool, rot_out) -> bool:
    """Pack [n_oi, 9] float32 Euler matrices + particle indices into [n_oi, 8] float32 rot_out in one pass."""
    lib = _load_lib()
    if lib is None:
        return False
    e_c = np.ascontiguousarray(eul, dtype=np.float32)
    on_c = np.ascontiguousarray(on_sel, dtype=np.int64)
    lib.pack_rot_c(
        e_c.ctypes.data, on_c.ctypes.data, int(len(on_c)),
        float(pf), int(bool(is_2d)), rot_out.ctypes.data,
    )
    return True


def unpack_shells_fast(u32, on, ni, n_img, sp, S, rows_out=None, nt=None, d2_out=None,
                       s0=0, d2_off=None, row_off=None, f32=False, bf16=False):
    """Unpack writer FOLD=2 (or FOLD=3 when f32=True, FOLD=5 when bf16=True) uint32 -> v [sum(on), n_img] (or True if d2_out filled).

    Supports multi-shot (s0 >= 0, per-particle d2_off / row_off) so direct shm writes work even when
    ni.max() > NG * T or len(sel) < N. Returns None if C helper unavailable.
    """
    lib = _load_lib()
    if lib is None:
        return None
    u_c = np.ascontiguousarray(u32, dtype=np.uint32)
    on_c = np.ascontiguousarray(on, dtype=np.int64)
    ni_c = np.ascontiguousarray(ni, dtype=np.int64)
    nt_c = None if nt is None else np.ascontiguousarray(nt, dtype=np.int64)
    do_c = None if d2_off is None else np.ascontiguousarray(d2_off, dtype=np.int64)
    ro_c = None if row_off is None else np.ascontiguousarray(row_off, dtype=np.int64)
    tot_o = int(on_c.sum())
    v = None if (d2_out is not None and nt_c is not None) else np.empty((tot_o, n_img), dtype=np.float64)
    v_ptr = 0 if v is None else v.ctypes.data
    d_ptr = 0 if (d2_out is None or nt_c is None) else d2_out.ctypes.data
    do_ptr = 0 if (do_c is None or d_ptr == 0) else do_c.ctypes.data
    nt_ptr = 0 if nt_c is None else nt_c.ctypes.data
    r_ptr = 0 if rows_out is None else rows_out.ctypes.data
    ro_ptr = 0 if (ro_c is None or r_ptr == 0) else ro_c.ctypes.data
    if bf16:
        fn = lib.unpack_shells_bf16_f32_c if (rows_out is not None and rows_out.dtype == np.float32) else lib.unpack_shells_bf16_c
    elif f32 and rows_out is not None and rows_out.dtype == np.float32:
        fn = lib.unpack_shells_f32_f32_c
    else:
        fn = lib.unpack_shells_f32_c if f32 else lib.unpack_shells_c
    rc = fn(
        u_c.ctypes.data, len(on_c), on_c.ctypes.data, ni_c.ctypes.data,
        nt_ptr, int(n_img), int(sp), int(S), int(s0),
        v_ptr, d_ptr, do_ptr, r_ptr, ro_ptr,
    )
    assert rc == 0, "a lane sum outside the range of the chip's fold"
    return True if v is None else v


def unpack_fold_fast(u32, on, nt, NG, T, d2_out, s0=0, d2_off=None):
    """Unpack writer FOLD=1 uint32 [sum(on), NG, 64] directly into transposed [nt_i, on_i] float32 d2_out."""
    lib = _load_lib()
    if lib is None:
        return False
    u_c = np.ascontiguousarray(u32, dtype=np.uint32)
    on_c = np.ascontiguousarray(on, dtype=np.int64)
    nt_c = np.ascontiguousarray(nt, dtype=np.int64)
    do_c = None if d2_off is None else np.ascontiguousarray(d2_off, dtype=np.int64)
    do_ptr = 0 if do_c is None else do_c.ctypes.data
    rc = lib.unpack_fold_c(
        u_c.ctypes.data, len(on_c), on_c.ctypes.data, nt_c.ctypes.data,
        int(NG), int(T), int(s0), d2_out.ctypes.data, do_ptr,
    )
    assert rc == 0, "a lane sum outside the range of the chip's fold"
    return True


def cand_unpack_raw_fast(o, cnt):
    """Unpack cand_compact OUT [nslots, stride] uint32 using cnt [nslots] int64 -> (idx int64, val float32)."""
    lib = _load_lib()
    if lib is None:
        return None
    o_c = np.ascontiguousarray(o.view(np.uint32))
    cnt_c = np.ascontiguousarray(cnt, dtype=np.int64)
    total = int(cnt_c.sum())
    idx = np.empty(total, dtype=np.int64)
    val = np.empty(total, dtype=np.float32)
    if total > 0:
        lib.cand_unpack_raw_c(
            o_c.ctypes.data, int(o_c.shape[1]), cnt_c.ctypes.data, int(len(cnt_c)),
            idx.ctypes.data, val.ctypes.data,
        )
    return idx, val


def window_cut_fast(rr_list, oo_list, vv_list, plt, pn, N, window):
    """Bit-exact C candidate window filter + (row, orientation) stable sort, or None if unavailable.

    Replaces single-threaded numpy concatenate + two global argsort passes in Resident._window_cut
    with streaming per-row bucket scatter and in-cache stable merge sort.
    """
    lib = _load_lib()
    if lib is None or not rr_list:
        return None
    n_chunks = len(rr_list)
    rr_c = [np.ascontiguousarray(a, dtype=np.int64) for a in rr_list]
    oo_c = [np.ascontiguousarray(a, dtype=np.int64) for a in oo_list]
    vv_c = [np.ascontiguousarray(a, dtype=np.float32) for a in vv_list]
    plt_c = np.ascontiguousarray(plt, dtype=np.float64)
    pn_c = np.ascontiguousarray(pn, dtype=np.int64)
    R = int(len(pn_c))
    rr_ptrs = np.array([a.ctypes.data for a in rr_c], dtype=np.uint64)
    oo_ptrs = np.array([a.ctypes.data for a in oo_c], dtype=np.uint64)
    vv_ptrs = np.array([a.ctypes.data for a in vv_c], dtype=np.uint64)
    lens = np.array([len(a) for a in rr_c], dtype=np.int64)
    best = np.empty(int(N), dtype=np.float64)
    row_cnt = np.empty(R, dtype=np.int64)
    total = int(lib.window_cut_count_c(
        n_chunks, rr_ptrs.ctypes.data, vv_ptrs.ctypes.data, lens.ctypes.data,
        plt_c.ctypes.data, pn_c.ctypes.data, R, int(N), float(window),
        best.ctypes.data, row_cnt.ctypes.data,
    ))
    if total == -1:
        raise AssertionError("negative or out-of-range row index in candidate window")
    if total == -2:
        raise AssertionError("a particle's window missed its own best sample")
    out_rr = np.empty(total, dtype=np.int32)
    out_oo = np.empty(total, dtype=np.int32)
    out_dl = np.empty(total, dtype=np.float32)
    if total > 0:
        rc = lib.window_cut_scatter_sort_c(
            n_chunks, rr_ptrs.ctypes.data, oo_ptrs.ctypes.data, vv_ptrs.ctypes.data,
            lens.ctypes.data, plt_c.ctypes.data, pn_c.ctypes.data, R, float(window),
            best.ctypes.data, row_cnt.ctypes.data,
            out_rr.ctypes.data, out_oo.ctypes.data, out_dl.ctypes.data,
        )
        if rc != 0:
            return None
    return out_rr, out_oo, out_dl, best


def window_cut_idx_fast(idx_list, vv_list, O_list, o0_list, row_of, rows, plt, pn, N, window):
    """Fused bit-exact C candidate window filter directly from flat cand_compact indices.

    Eliminates per-chunk np.divmod(idx, O), row_of[r_], and c_ + o0 allocations in Resident._candidates.
    """
    lib = _load_lib()
    if lib is None or not idx_list:
        return None
    n_chunks = len(idx_list)
    idx_c = [np.ascontiguousarray(a, dtype=np.int64) for a in idx_list]
    vv_c = [np.ascontiguousarray(a, dtype=np.float32) for a in vv_list]
    O_c = np.ascontiguousarray(O_list, dtype=np.int64)
    o0_c = np.ascontiguousarray(o0_list, dtype=np.int64)
    row_of_c = np.ascontiguousarray(row_of, dtype=np.int64)
    plt_c = np.ascontiguousarray(plt, dtype=np.float64)
    pn_c = np.ascontiguousarray(pn, dtype=np.int64)
    R = int(len(pn_c))
    idx_ptrs = np.array([a.ctypes.data for a in idx_c], dtype=np.uint64)
    vv_ptrs = np.array([a.ctypes.data for a in vv_c], dtype=np.uint64)
    lens = np.array([len(a) for a in idx_c], dtype=np.int64)
    best = np.empty(int(N), dtype=np.float64)
    row_cnt = np.empty(R, dtype=np.int64)
    total = int(lib.window_cut_idx_count_c(
        n_chunks, idx_ptrs.ctypes.data, vv_ptrs.ctypes.data, lens.ctypes.data,
        O_c.ctypes.data, row_of_c.ctypes.data, int(rows),
        plt_c.ctypes.data, pn_c.ctypes.data, R, int(N), float(window),
        best.ctypes.data, row_cnt.ctypes.data,
    ))
    if total == -1:
        raise AssertionError("negative or out-of-range row index in candidate window")
    if total == -2:
        raise AssertionError("a particle's window missed its own best sample")
    out_rr = np.empty(total, dtype=np.int32)
    out_oo = np.empty(total, dtype=np.int32)
    out_dl = np.empty(total, dtype=np.float32)
    if total > 0:
        rc = lib.window_cut_idx_scatter_sort_c(
            n_chunks, idx_ptrs.ctypes.data, vv_ptrs.ctypes.data, lens.ctypes.data,
            O_c.ctypes.data, o0_c.ctypes.data, row_of_c.ctypes.data, int(rows),
            plt_c.ctypes.data, pn_c.ctypes.data, R, float(window),
            best.ctypes.data, row_cnt.ctypes.data,
            out_rr.ctypes.data, out_oo.ctypes.data, out_dl.ctypes.data,
        )
        if rc != 0:
            return None
    return out_rr, out_oo, out_dl, best


def dense_window_cut_fast(chunks, dr, plt, pn, N, window):
    """OpenMP-parallel bit-exact candidate extraction directly from dense [rows, O_pad] float32 chunks.

    Eliminates numpy [dr, :O] slice copy, np.flatnonzero, np.divmod, and sorting because chunks
    are traversed in ascending orientation order. Returns (rr, oo, dl, best) or None.
    """
    lib = _load_lib()
    if lib is None or not chunks:
        return None
    dr_c = np.ascontiguousarray(dr, dtype=np.int64)
    plt_c = np.ascontiguousarray(plt, dtype=np.float64)
    pn_c = np.ascontiguousarray(pn, dtype=np.int64)
    R = len(dr_c)
    chunks_sorted = sorted(chunks, key=lambda item: item[1])
    nc = len(chunks_sorted)
    d_arrs = [np.ascontiguousarray(d, dtype=np.float32) for d, _, _ in chunks_sorted]
    d_ptrs = (ctypes.c_void_p * nc)(*[a.ctypes.data for a in d_arrs])
    o_pads = np.array([a.shape[1] for a in d_arrs], dtype=np.int64)
    o_offs = np.array([int(o0) for _, o0, _ in chunks_sorted], dtype=np.int64)
    o_lens = np.array([int(O) for _, _, O in chunks_sorted], dtype=np.int64)
    best = np.empty(N, dtype=np.float64)
    row_cnt = np.empty(R, dtype=np.int64)
    total = int(lib.dense_window_cut_count_c(
        nc, d_ptrs, o_pads.ctypes.data, o_lens.ctypes.data,
        dr_c.ctypes.data, plt_c.ctypes.data, pn_c.ctypes.data,
        R, int(N), float(window), best.ctypes.data, row_cnt.ctypes.data,
    ))
    if total < 0:
        return None
    out_rr = np.empty(total, dtype=np.int32)
    out_oo = np.empty(total, dtype=np.int32)
    out_dl = np.empty(total, dtype=np.float32)
    if total > 0:
        rc = lib.dense_window_cut_scatter_c(
            nc, d_ptrs, o_pads.ctypes.data, o_offs.ctypes.data, o_lens.ctypes.data,
            dr_c.ctypes.data, plt_c.ctypes.data, pn_c.ctypes.data,
            R, float(window), best.ctypes.data, row_cnt.ctypes.data,
            out_rr.ctypes.data, out_oo.ctypes.data, out_dl.ctypes.data,
        )
        if rc != 0:
            return None
    return out_rr, out_oo, out_dl, best


def own_window_cut_fast(blocks, lo, lt, on, nt, window):
    """Bit-exact candidate extraction from per-particle [nt_i, on_i] float32 d2_own blocks.

    Returns (rr int32, oo int32, dl float32, best float64) in row-major (r_global, o_local) order,
    matching _window per particle without allocating float64 [nt_i, on_i] intermediates.
    """
    lib = _load_lib()
    if lib is None or not blocks:
        return None
    N = len(blocks)
    blk_arrs = [np.ascontiguousarray(b, dtype=np.float32) for b in blocks]
    blk_ptrs = (ctypes.c_void_p * N)(*[a.ctypes.data for a in blk_arrs])
    on_c = np.ascontiguousarray(on, dtype=np.int64)
    nt_c = np.ascontiguousarray(nt, dtype=np.int64)
    lo_c = np.ascontiguousarray(lo, dtype=np.float64)
    lt_c = np.ascontiguousarray(lt, dtype=np.float64)
    best = np.empty(N, dtype=np.float64)
    part_cnt = np.empty(N, dtype=np.int64)
    total = int(lib.own_window_cut_count_c(
        N, blk_ptrs, on_c.ctypes.data, nt_c.ctypes.data,
        lo_c.ctypes.data, lt_c.ctypes.data, float(window),
        best.ctypes.data, part_cnt.ctypes.data,
    ))
    if total < 0:
        return None
    out_rr = np.empty(total, dtype=np.int32)
    out_oo = np.empty(total, dtype=np.int32)
    out_dl = np.empty(total, dtype=np.float32)
    if total > 0:
        part_off = np.empty(N, dtype=np.int64)
        part_off[0] = 0
        if N > 1:
            np.cumsum(part_cnt[:-1], out=part_off[1:])
        rc = lib.own_window_cut_scatter_c(
            N, blk_ptrs, on_c.ctypes.data, nt_c.ctypes.data,
            lo_c.ctypes.data, lt_c.ctypes.data, float(window),
            best.ctypes.data, part_off.ctypes.data,
            out_rr.ctypes.data, out_oo.ctypes.data, out_dl.ctypes.data,
        )
        if rc != 0:
            return None
    return out_rr, out_oo, out_dl, best


def project_2d_multi_host(mdls, eul, cls_counts, x, y, X, Y, initY, maxR2, pf):
    """Exact float32 2D bilinear projection for K classes (mdlZ == 0).

    mdls: [K, X*Y, 2] float32 array or sequence of K [X*Y, 2] float32 arrays.
    eul: [O_total, 9] float32, cls_counts: length-K int sequence summing to O_total.
    x, y: [P] float32 pixel coordinates.
    Returns (ref_r, ref_i) float32 [O_total, P], matching RELION AccProjectorKernel::project2Dmodel.
    """
    x = np.asarray(x, np.float32)
    y = np.asarray(y, np.float32)
    eul = np.asarray(eul, np.float32).reshape(-1, 9)
    counts = [int(c) for c in cls_counts]
    O_tot, P = sum(counts), x.size
    out_r = np.zeros((O_tot, P), np.float32)
    out_i = np.zeros((O_tot, P), np.float32)
    if O_tot == 0 or P == 0:
        return out_r, out_i
    lib = _load_lib()
    if lib is not None:
        m_arr = np.ascontiguousarray(mdls, dtype=np.float32)
        e_arr = np.ascontiguousarray(eul, dtype=np.float32)
        c_arr = np.ascontiguousarray(counts, dtype=np.int32)
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        y_arr = np.ascontiguousarray(y, dtype=np.float32)
        lib.project_2d_multi_c(
            m_arr.ctypes.data, e_arr.ctypes.data, c_arr.ctypes.data, len(counts),
            x_arr.ctypes.data, y_arr.ctypes.data, int(P),
            int(X), int(Y), int(initY), int(maxR2), float(pf),
            out_r.ctypes.data, out_i.ctypes.data,
        )
        return out_r, out_i
    pf32 = np.float32(pf)
    nvox = int(X) * int(Y)
    max_base = max(0, nvox - int(X) - 2)
    last_e = None
    last_c = None
    o = 0
    for k, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        ek = eul[o:o + cnt]
        if last_e is None or ek.shape != last_e.shape or not np.array_equal(ek, last_e):
            xp = (ek[:, 0:1] * x[None, :] + ek[:, 1:2] * y[None, :]) * pf32
            yp = (ek[:, 3:4] * x[None, :] + ek[:, 4:5] * y[None, :]) * pf32
            inside = np.trunc(xp * xp + yp * yp).astype(np.int64) <= int(maxR2)
            invers = xp < np.float32(0.0)
            xp = np.where(invers, -xp, xp)
            yp = np.where(invers, -yp, yp)
            x0 = np.floor(xp)
            y0 = np.floor(yp)
            fx = (xp - x0).astype(np.float32)[..., None]
            fy = (yp - y0).astype(np.float32)[..., None]
            base = (y0.astype(np.int64) - int(initY)) * int(X) + x0.astype(np.int64)
            base = np.clip(base, 0, max_base)
            last_e = ek
            last_c = (base, fx, fy, invers, inside)
        else:
            base, fx, fy, invers, inside = last_c
        m = np.asarray(mdls[k], np.float32).reshape(-1, 2)
        d00 = m[base]
        d01 = m[base + 1]
        d10 = m[base + int(X)]
        d11 = m[base + int(X) + 1]
        dx0 = d00 + (d01 - d00) * fx
        dx1 = d10 + (d11 - d10) * fx
        val = dx0 + (dx1 - dx0) * fy
        out_r[o:o + cnt] = np.where(inside, val[..., 0], np.float32(0.0))
        out_i[o:o + cnt] = np.where(inside, np.where(invers, -val[..., 1], val[..., 1]), np.float32(0.0))
        o += cnt
    return out_r, out_i



def shift_operands_kchip_fast(xr, xi, w, sel, NC: int, W: int, nb: int, need_m: bool = True, s=None, s2=None):
    """Fused OpenMP C builder for Resident._shift_operands(): returns (U, V, M_or_None, A2, nx) with
    U, V, A2 already zero-padded to [nb, NC*2*W] float32 and optionally pre-scaled by s / s2."""
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    sel_c = np.ascontiguousarray(sel, dtype=np.int64)
    n_sel = int(sel_c.shape[0])
    P = int(xr_c.shape[1])
    K = int(NC) * 2 * int(W)
    U_out = np.empty((int(nb), K), dtype=np.float32)
    V_out = np.empty((int(nb), K), dtype=np.float32)
    A2_out = np.empty((int(nb), K), dtype=np.float32)
    M_out = np.empty((n_sel, K), dtype=np.float32) if need_m else None
    nx_out = np.empty(n_sel, dtype=np.float64)
    s_c = np.ascontiguousarray(s, dtype=np.float32) if s is not None else None
    s2_c = np.ascontiguousarray(s2, dtype=np.float32) if s2 is not None else None
    lib.shift_operands_kchip_c(
        xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data,
        sel_c.ctypes.data, n_sel, P, int(NC), int(W), int(nb),
        s_c.ctypes.data if s_c is not None else 0,
        s2_c.ctypes.data if s2_c is not None else 0,
        U_out.ctypes.data, V_out.ctypes.data, A2_out.ctypes.data,
        M_out.ctypes.data if M_out is not None else 0,
        nx_out.ctypes.data,
    )
    return U_out, V_out, M_out, A2_out, nx_out


def nx_f64_fast(xr, xi, w):
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    N, P = int(xr_c.shape[0]), int(xr_c.shape[1])
    out = np.empty(N, dtype=np.float64)
    lib.nx_f64_c(xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data, out.ctypes.data, N, P)
    return out


def shift_operands_reim_fast(xr, xi, w, sel, NC: int, W: int, nb: int, need_m: bool = False,
                             s2=None, half_a2: bool = True):
    """Build ONLY unscaled U [nb, K] and (optionally half-K, pre-scaled) A2 [nb, K/2 or K] + nx in 1 OpenMP pass."""
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    sel_c = np.ascontiguousarray(sel, dtype=np.int64)
    n_sel = int(sel_c.shape[0])
    P = int(xr_c.shape[1])
    KH = int(NC) * int(W)
    K = 2 * KH
    U_out = np.empty((int(nb), K), dtype=np.float32)
    A2_out = np.empty((int(nb), KH if half_a2 else K), dtype=np.float32)
    M_out = np.empty((n_sel, K), dtype=np.float32) if need_m else None
    nx_out = np.empty(n_sel, dtype=np.float64)
    s2_c = np.ascontiguousarray(s2, dtype=np.float32) if s2 is not None else None
    lib.shift_operands_reim_c(
        xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data,
        sel_c.ctypes.data, n_sel, P, int(NC), int(W), int(nb),
        s2_c.ctypes.data if s2_c is not None else 0,
        1 if half_a2 else 0,
        U_out.ctypes.data, A2_out.ctypes.data,
        M_out.ctypes.data if M_out is not None else 0,
        nx_out.ctypes.data,
    )
    return U_out, M_out, A2_out, nx_out


def splat_add_cubes_fast(out, sums, org, shape, init, S: int):
    """Accumulate compact splat cubes float64 [n_cubes, S^3*3] into out float64 [Z, Y, X, 3]."""
    Z, Y, X = int(shape[0]), int(shape[1]), int(shape[2])
    iz, iy = int(init[0]), int(init[1])
    org_c = np.ascontiguousarray(org, dtype=np.int32)
    sums_c = np.ascontiguousarray(sums, dtype=np.float64)
    lib = _load_lib()
    if lib is not None and out.flags["C_CONTIGUOUS"]:
        if out.dtype == np.float64:
            lib.splat_add_cubes_c(
                out.ctypes.data, sums_c.ctypes.data, org_c.ctypes.data,
                int(org_c.shape[0]), Z, Y, X, iz, iy, int(S),
            )
            return out
        if out.dtype == np.float32:
            lib.splat_add_cubes_f32_c(
                out.ctypes.data, sums_c.ctypes.data, org_c.ctypes.data,
                int(org_c.shape[0]), Z, Y, X, iz, iy, int(S),
            )
            return out
    for (x, y, z), c in zip(org_c, sums_c.reshape(-1, S, S, S, 3)):
        z0, y0 = int(z) - iz, int(y) - iy
        a0, a1 = max(0, -z0), max(0, -y0)
        b0, b1, b2 = min(S, Z - z0), min(S, Y - y0), min(S, X - int(x))
        if a0 < b0 and a1 < b1 and b2 > 0:
            out[z0 + a0:z0 + b0, y0 + a1:y0 + b1, int(x):int(x) + b2] += c[a0:b0, a1:b1, :b2]
    return out


def copy_img3_fast(xr, xi, w, out_xr, out_xi, out_w, corr_scale: float = 1.0) -> bool:
    """Copy contiguous xr, xi, w [N, P] into out_* in parallel with fused corr_scale."""
    lib = _load_lib()
    if lib is None:
        return False
    if not (xr.flags["C_CONTIGUOUS"] and xi.flags["C_CONTIGUOUS"] and w.flags["C_CONTIGUOUS"]
            and xr.dtype == np.float32 and xi.dtype == np.float32 and w.dtype == np.float32
            and out_xr.flags["C_CONTIGUOUS"] and out_xi.flags["C_CONTIGUOUS"] and out_w.flags["C_CONTIGUOUS"]):
        return False
    lib.copy_img3_c(
        xr.ctypes.data, xi.ctypes.data, w.ctypes.data,
        out_xr.ctypes.data, out_xi.ctypes.data, out_w.ctypes.data,
        int(xr.size), float(corr_scale),
    )
    return True


def gather_img3_fast(xr, xi, w, keep_i32, out_xr, out_xi, out_w, corr_scale: float = 1.0) -> bool:
    """Gather xr, xi, w [N, src_P] along keep_i32 [dst_P] into out_* [N, dst_P] with fused corr_scale."""
    lib = _load_lib()
    if lib is None:
        return False
    if not (xr.flags["C_CONTIGUOUS"] and xi.flags["C_CONTIGUOUS"] and w.flags["C_CONTIGUOUS"]
            and xr.dtype == np.float32 and xi.dtype == np.float32 and w.dtype == np.float32
            and out_xr.flags["C_CONTIGUOUS"] and out_xi.flags["C_CONTIGUOUS"] and out_w.flags["C_CONTIGUOUS"]):
        return False
    N, src_P = int(xr.shape[0]), int(xr.shape[1])
    dst_P = int(keep_i32.shape[0])
    lib.gather_img3_c(
        xr.ctypes.data, xi.ctypes.data, w.ctypes.data,
        keep_i32.ctypes.data, out_xr.ctypes.data, out_xi.ctypes.data, out_w.ctypes.data,
        N, src_P, dst_P, float(corr_scale),
    )
    return True


def direct_pages_par_fast(ids, r0, tx, ty, s0: int, n: int, W: int, xm: float, ym: float, zero: bool, par_f_out):
    """Build direct_pages parameter buffer [n, 4*W+16] float32 in C without temporary numpy arrays."""
    lib = _load_lib()
    if lib is None or tx.dtype != np.float32 or ty.dtype != np.float32:
        return False
    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    r0_c = np.ascontiguousarray(r0, dtype=np.int64)
    tx_c = tx if tx.flags.c_contiguous else np.ascontiguousarray(tx, dtype=np.float32)
    ty_c = ty if ty.flags.c_contiguous else np.ascontiguousarray(ty, dtype=np.float32)
    lib.direct_pages_par_c(
        ids_c.ctypes.data, int(ids_c.shape[0]), r0_c.ctypes.data,
        tx_c.ctypes.data, ty_c.ctypes.data,
        int(s0), int(n), int(W), float(xm), float(ym), 1 if zero else 0,
        par_f_out.ctypes.data,
    )
    return True


def unpack_fused_d2_fast(arr, on_sel, nt_sel, d2_off_sel, s0: int, max_k: int, out_d2) -> bool:
    """Transpose [n_oi, >=max_k] float32 fused-fold d2 directly into flat out_d2 without copies."""
    lib = _load_lib()
    if lib is None or out_d2 is None or out_d2.dtype != np.float32 or not out_d2.flags["C_CONTIGUOUS"]:
        return False
    if arr.dtype != np.float32 or arr.ndim != 2 or arr.strides[1] != 4 or arr.strides[0] % 4 != 0:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim != 2:
            return False
    if arr.shape[1] < max_k:
        return False
    on_c = np.ascontiguousarray(on_sel, dtype=np.int64)
    nt_c = np.ascontiguousarray(nt_sel, dtype=np.int64)
    doff_c = np.ascontiguousarray(d2_off_sel, dtype=np.int64)
    lib.unpack_fused_d2_c(
        arr.ctypes.data, int(arr.strides[0] // 4),
        on_c.ctypes.data, nt_c.ctypes.data, doff_c.ctypes.data,
        int(on_c.shape[0]), int(s0), int(max_k),
        out_d2.ctypes.data,
    )
    return True


def splat_add_cubes_fast(out, sums, org, shape, init, S: int):
    """Accumulate compact splat cubes (uint16 bf16, float32, or float64) [n_cubes, ...] into out [Z, Y, X, 3]."""
    Z, Y, X = int(shape[0]), int(shape[1]), int(shape[2])
    iz, iy = int(init[0]), int(init[1])
    org_c = np.ascontiguousarray(org, dtype=np.int32)
    sums_dt = np.uint16 if sums.dtype == np.uint16 else (np.float32 if sums.dtype == np.float32 else np.float64)
    sums_c = sums if (sums.dtype == sums_dt and sums.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(sums, dtype=sums_dt)
    lib = _load_lib()
    if lib is not None and out.flags["C_CONTIGUOUS"]:
        if out.dtype == np.float32 and sums_c.dtype == np.uint16:
            lib.splat_add_cubes_f32_bf16_c(
                out.ctypes.data, sums_c.ctypes.data, org_c.ctypes.data,
                int(org_c.shape[0]), Z, Y, X, iz, iy, int(S),
            )
            return out
        if out.dtype == np.float64 and sums_c.dtype == np.float64:
            lib.splat_add_cubes_c(
                out.ctypes.data, sums_c.ctypes.data, org_c.ctypes.data,
                int(org_c.shape[0]), Z, Y, X, iz, iy, int(S),
            )
            return out
        if out.dtype == np.float32 and sums_c.dtype == np.float32:
            lib.splat_add_cubes_f32_f32_c(
                out.ctypes.data, sums_c.ctypes.data, org_c.ctypes.data,
                int(org_c.shape[0]), Z, Y, X, iz, iy, int(S),
            )
            return out
        if out.dtype == np.float32 and sums_c.dtype == np.float64:
            lib.splat_add_cubes_f32_c(
                out.ctypes.data, sums_c.ctypes.data, org_c.ctypes.data,
                int(org_c.shape[0]), Z, Y, X, iz, iy, int(S),
            )
            return out
    for (x, y, z), c in zip(org_c, sums_c.reshape(-1, S, S, S, 3)):
        z0, y0 = int(z) - iz, int(y) - iy
        a0, a1 = max(0, -z0), max(0, -y0)
        b0, b1, b2 = min(S, Z - z0), min(S, Y - y0), min(S, X - int(x))
        if a0 < b0 and a1 < b1 and b2 > 0:
            out[z0 + a0:z0 + b0, y0 + a1:y0 + b1, int(x):int(x) + b2] += c[a0:b0, a1:b1, :b2]
    return out


def splat_planes_fast(eul, pf, wimg, cnt, row_stride: int, timg, tw, hdr_out, nrm_out):
    """Build splat half-plane headers and unit normals directly into caller uint32 buffers.
    Returns number of planes P (>= 0), or None if C helper unavailable/incompatible."""
    lib = _load_lib()
    if lib is None or hdr_out is None or nrm_out is None:
        return None
    if (hdr_out.dtype != np.uint32 or nrm_out.dtype != np.uint32
            or not hdr_out.flags["C_CONTIGUOUS"] or not nrm_out.flags["C_CONTIGUOUS"]):
        return None
    e_c = np.ascontiguousarray(eul, dtype=np.float32).reshape(-1, 9)
    w_c = np.ascontiguousarray(wimg, dtype=np.int32).reshape(-1)
    c_c = np.ascontiguousarray(cnt, dtype=np.int32).reshape(-1)
    t_c = np.ascontiguousarray(timg, dtype=np.int32).reshape(-1)
    tw_c = np.ascontiguousarray(tw, dtype=np.float32).reshape(-1)
    max_planes = min(int(hdr_out.size // (2 * 48)), int(nrm_out.size // 3))
    p = lib.splat_planes_c(
        e_c.ctypes.data, int(e_c.shape[0]), float(pf),
        w_c.ctypes.data, c_c.ctypes.data, int(row_stride),
        t_c.ctypes.data, tw_c.ctypes.data,
        hdr_out.ctypes.data, nrm_out.ctypes.data, int(max_planes),
    )
    if p == -1:
        raise AssertionError("splat term weight > 1")
    if p == -2:
        raise AssertionError("splat planes exceed capacity")
    return int(p)


def any_nonzero_cols_fast(arr, cols_i32) -> bool:
    """Return True if any element in arr[:, cols_i32] is non-zero, without allocating a fancy-indexed copy."""
    if cols_i32.size == 0:
        return False
    lib = _load_lib()
    if lib is not None and arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]:
        c = cols_i32 if (cols_i32.dtype == np.int32 and cols_i32.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(cols_i32, dtype=np.int32)
        return bool(lib.any_nonzero_cols_f32_c(arr.ctypes.data, int(arr.shape[0]), int(arr.shape[1]), c.ctypes.data, int(c.size)))
    return bool(arr[:, cols_i32].any())



def pack_f32_to_bf16_u32(src, dst=None):
    """Pack float32 [..., 2] pairs into uint32 [...] (low16=bf16(x0), high16=bf16(x1))."""
    a = np.ascontiguousarray(src, dtype=np.float32)
    n_pairs = a.size // 2
    out_shape = a.shape[:-1]
    out = np.empty(out_shape, dtype=np.uint32) if dst is None else dst
    lib = _load_lib()
    if lib is not None and out.dtype == np.uint32 and out.flags["C_CONTIGUOUS"]:
        lib.pack_f32_to_bf16_u32_c(a.ctypes.data, out.ctypes.data, int(n_pairs))
        return out
    u = a.view(np.uint32).reshape(-1, 2)
    u0 = u[:, 0] + np.uint32(0x7fff) + ((u[:, 0] >> np.uint32(16)) & np.uint32(1))
    u1 = u[:, 1] + np.uint32(0x7fff) + ((u[:, 1] >> np.uint32(16)) & np.uint32(1))
    out.reshape(-1)[:] = (u0 >> np.uint32(16)) | (u1 & np.uint32(0xffff0000))
    return out


_CORE_SPLIT_RT_BUF = None


def core_split_weighted_rt_fast(gx: int, gy: int, O: int, p_ends_i32, part_ni_i32,
                                full_ni: int, max_runs: int, c_proj: int,
                                T: int, S: int, NG: int, GS: int, TL: int):
    """C fast path for _weighted_core_split -> int32 [ncores, 24] runtime args (or None if > max_runs)."""
    global _CORE_SPLIT_RT_BUF
    lib = _load_lib()
    if lib is None:
        return None
    ncores = gx * gy
    if O < ncores or ncores <= 0:
        return None
    if _CORE_SPLIT_RT_BUF is None or _CORE_SPLIT_RT_BUF.shape[0] < ncores:
        _CORE_SPLIT_RT_BUF = np.empty((max(ncores, 256), 24), dtype=np.int32)
    out = _CORE_SPLIT_RT_BUF[:ncores]
    rc = lib.core_split_weighted_rt_c(
        gx, gy, O,
        p_ends_i32.ctypes.data, part_ni_i32.ctypes.data, int(len(p_ends_i32)),
        full_ni, max_runs, c_proj,
        T, S, NG, GS, TL,
        out.ctypes.data,
    )
    return out if rc == ncores else None


def core_split_unweighted_rt_fast(cs_fp_i32, p_ends_i32, part_ni_i32,
                                  full_ni: int, max_runs: int,
                                  T: int, S: int, NG: int, GS: int, TL: int):
    """C fast path for unweighted _core_runs across all cores -> int32 [ncores, 24] runtime args (or None)."""
    global _CORE_SPLIT_RT_BUF
    lib = _load_lib()
    if lib is None:
        return None
    ncores = int(len(cs_fp_i32))
    if ncores <= 0:
        return None
    if _CORE_SPLIT_RT_BUF is None or _CORE_SPLIT_RT_BUF.shape[0] < ncores:
        _CORE_SPLIT_RT_BUF = np.empty((max(ncores, 256), 24), dtype=np.int32)
    out = _CORE_SPLIT_RT_BUF[:ncores]
    pni_ptr = 0 if part_ni_i32 is None else part_ni_i32.ctypes.data
    rc = lib.core_split_unweighted_rt_c(
        cs_fp_i32.ctypes.data, ncores,
        p_ends_i32.ctypes.data, pni_ptr, int(len(p_ends_i32)),
        full_ni, max_runs,
        T, S, NG, GS, TL,
        out.ctypes.data,
    )
    return out if rc == ncores else None
