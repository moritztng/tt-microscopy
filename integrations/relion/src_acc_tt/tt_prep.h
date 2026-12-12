/* tt_prep.h -- a particle's masked and unmasked transforms without per-particle setup.
 *
 * getFourierTransformsAndCtfs does, per particle and per iteration: scale by the norm correction, move by
 * the rounded old offset, transform (unmasked, for the reconstruction), soft-mask, transform again (masked,
 * for alignment), window both to the current size and sum the masked power per shell. RELION's accelerated
 * path spends most of that time around the work: it allocates and zeroes seven arrays per particle,
 * recomputes sqrt and cosf for every pixel of the mask twice, and copies each transform three times.
 *
 * This keeps all of the work and drops the setup. What depends only on the box, the mask radius and the
 * edge width (mask weight per pixel, shell of every Fourier pixel, the FFT plans) is made once per process;
 * the shifted image and the FFT buffers are per thread and kept across particles.
 *
 * The transform is the same single-precision FFTW, called as its two passes: every row real to complex,
 * then the columns, in blocks of 32. The unmasked transform is only ever read inside the current-size
 * window, so its column pass runs over the window's columns and no others. Every value RELION keeps is
 * computed; the columns it throws away right after the transform are not.
 *
 * The two transforms are most of what is left of the function, and an estimated plan for a 360 box is about
 * 1.6x slower than a measured one. A measured plan depends on timing, so two ranks or two runs would not
 * round alike if each measured its own. The plans are therefore measured once per box size and kept in a file
 * (~/.cache/tt-relion/fftw.<box>, or <TT_RELION_PREP_WISDOM>.<box>): the first process to need them measures,
 * about a second, and every rank and every later run plans from that file. The result then differs from
 * RELION's by float rounding in the FFT (about 1e-7 relative) and is graded against the float64 reference
 * like everything else. TT_RELION_PREP_WISDOM=0 keeps RELION's planner flag (FFTW_ESTIMATE): the passes are
 * then the ones its 2D plan runs and the output is the same bits (perf/rlx/prep/bench_prep.cpp prints the
 * difference: 0). A plan the file does not hold, from another FFTW build say, is estimated; delete the file
 * to have it measured again.
 *
 * Arithmetic outside the FFT is RELION's, operation for operation, in single precision where RELION is
 * single, with two exceptions that are sums: the background value under the mask and the shell sums are
 * accumulated in double here, where RELION accumulates float32 in 128 interleaved stripes.
 *
 * The shift drops what leaves the box and leaves zeros behind (cpu_translate2D). It is not circular, so a
 * Fourier phase ramp on one kept transform is not the same image and is not used.
 *
 * Covers 2D images with an even square box and --zero_mask. The caller falls back to RELION's code for
 * everything else. TT_RELION_PREP=0 switches it off (the N arm of an A/B).
 */
#ifndef TT_PREP_H_
#define TT_PREP_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace TTPrep
{

bool enabled();

struct Tables
{
	int n;                        // box edge
	float radius, edge;           // mask radius and width of its cosine edge, pixels
	std::vector<float> weight;    // n*n: 0 inside the mask, raised cosine across the edge, 1 outside
	double weight_sum;
	std::vector<int16_t> outer_l, inner_l, inner_r, outer_r;  // per-row w==1 / w==0 span boundaries
	std::vector<uint16_t> shell;  // n*(n/2+1): shell of each Fourier pixel, n/2+1 for the ones RELION skips
	enum { BLOCK = 32 };          // rows or columns per FFT call; a block starts on a 64-byte boundary
	void *rows[2];                // fftwf plans: BLOCK rows real to complex, and the n % BLOCK that remain
	void *columns[BLOCK + 1];     // columns[k]: k neighbouring columns, complex, in place
	int from_wisdom;              // how many of the plans are the measured ones of the plan file
};

// Built on first use, shared by all threads, never freed.
const Tables &tables(int n, float radius, float edge);

// Buffers owned by the calling thread, kept across particles.
struct Work
{
	float *shifted;               // n*n: the image after norm correction and shift
	float *real;                  // n*n: FFT input
	float *freq;                  // n*(n/2+1) complex: FFT output
};
Work &work(int n);

// freq = unnormalised transform of real, as fftwf_plan_dft_r2c_2d lays it out. Only the first `columns`
// columns are finished; the rest hold the row pass alone and must not be read.
void forward(const Tables &t, const float *real, float *freq, int columns);

// out = img * norm moved by (dx, dy) whole pixels, zero where nothing lands.
template <typename R>
inline void shift(const R *img, int n, float norm, int dx, int dy, float *out)
{
	if (dx >= n || dx <= -n || dy >= n || dy <= -n)
	{
		memset(out, 0, sizeof(float) * (size_t)n * n);
		return;
	}
	const int x0 = dx < 0 ? -dx : 0, x1 = dx > 0 ? n - dx : n;
	const int y0 = dy < 0 ? -dy : 0, y1 = dy > 0 ? n - dy : n;
	if (dy > 0)
		memset(out, 0, sizeof(float) * (size_t)dy * n);
	else if (dy < 0)
		memset(out + (size_t)(n + dy) * n, 0, sizeof(float) * (size_t)(-dy) * n);
	const int len = x1 - x0;
	for (int y = y0; y < y1; y++)
	{
		const R *s = img + (size_t)y * n;
		float *row = out + (size_t)(y + dy) * n;
		if (dx > 0)
			memset(row, 0, sizeof(float) * (size_t)dx);
		else if (dx < 0)
			memset(row + (n + dx), 0, sizeof(float) * (size_t)(-dx));
		float *d = row + dx;
		if (norm != 1.0f)
		{
			for (int x = x0; x < x1; x++) d[x] = (float)s[x] * norm;
		}
		else if (sizeof(R) == sizeof(float))
		{
			memcpy(d + x0, s + x0, sizeof(float) * (size_t)len);
		}
		else
		{
			for (int x = x0; x < x1; x++) d[x] = (float)s[x];
		}
	}
}

// The image with its quadrants swapped (RELION's centerFFT), as FFT input.
void center(const float *in, int n, float *out);

// The same after the soft mask: outside the mask the image is replaced by its own weighted mean there.
void mask_center(const Tables &t, const float *in, float *out);

// Fused shift + quadrant-swap center + background mean under the mask (one pass per row, L1-resident).
void shift_center_bg(const float *img, int n, float norm, int dx, int dy,
                     const Tables &t, float *shifted, float *centered, float &bg_out);
void shift_center_bg(const double *img, int n, float norm, int dx, int dy,
                     const Tables &t, float *shifted, float *centered, float &bg_out);

// Masked quadrant-swap using a precomputed background mean (from shift_center_bg).
void mask_center_with_bg(const Tables &t, const float *in, float bg, float *out);

// Vectorized float32 -> float64 low-frequency window extraction (Complex<double> layout: interleaved re/im).
void window_f64(const float *f, int n, int cur, float scale, double *out);

// Fast AVX-512 360x360 path: skips real-space quadrant swap (applies exact (-1)^(ky+kx) sign flip in
// Fourier space), uses row-span masking in-place on `shifted` (eliminating work.real), and runs a
// 16-wide AVX-512 mixed-radix 360x360 R2C 2D FFT fused with window_f64 and optional power accumulation.
bool has_fft360_avx512();
void shift_bg_nocenter(const float *img, int n, float norm, int dx, int dy,
                       const Tables &t, float *shifted, float &bg_out);
void shift_bg_nocenter(const double *img, int n, float norm, int dx, int dy,
                       const Tables &t, float *shifted, float &bg_out);
void mask_inplace_nocenter(const Tables &t, float bg, float *shifted);
double forward_360_window_f64_centered(const Tables &t, const float *real, int cur, float scale,
                                       double *out_f64, bool need_power, int power_first,
                                       double *spectrum_out, bool is_masked = false,
                                       float mask_bg = 0.0f);

// AVX-512/AVX2 FP64 in-place scaling and paired low-frequency window+scale extraction (used in do_store).
void scale_f64_inplace(double *data, size_t count, double scale);
void window_scale_f64_pair(const double *src_a, const double *src_b,
                           double *dst_a, double *dst_b,
                           int n, int cur, double scale);

// TT_RELION_RAW_SHM=<path>: lock-free shared-memory cache of raw n x n float32 particle images keyed by
// part_id only (100% hit rate after iteration 1, bit-exact to .mrcs, ~54.6 GB for 105k x 360^2).
bool raw_shm_enabled();
const float *raw_shm_get(long part_id, int n);
void raw_shm_put(long part_id, int n, const double *src);
void raw_shm_put(long part_id, int n, const float *src);

// The cur x (cur/2+1) low-frequency window of an n x (n/2+1) transform, times scale. C is RELION's Complex.
// Reads columns 0..cur/2 only.
template <typename C>
inline void window(const float *f, int n, int cur, float scale, C *out)
{
	const int ix = n / 2 + 1, ox = cur / 2 + 1;
	for (int i = 0; i < cur; i++)
	{
		const float *s = f + 2 * (size_t)(i < ox ? i : i - cur + n) * ix;
		C *d = out + (size_t)i * ox;
		for (int j = 0; j < ox; j++)
		{
			d[j].real = s[2 * j] * scale;
			d[j].imag = s[2 * j + 1] * scale;
		}
	}
}

// spectrum[s] = sum of |f * scale|^2 over shell s, for s in 0..n/2. Returns the sum over shells >= first.
double power(const Tables &t, const float *f, float scale, int first, double *spectrum);

// Per-particle lock-free cache of the unnormalised (normcorr_val == 1) masked power spectrum, keyed by
// (part_id, dx, dy, n, radius, edge). ~1.5 KB per particle (~78 MB/rank for 52k particles). On a hit
// when cur < n, the caller runs the masked FFT for cur/2+1 columns instead of n/2+1 and skips power().
// Controlled by TT_RELION_POWER_CACHE (default 1; set 0 to disable).
bool power_cache_lookup(long part_id, int dx, int dy, const Tables &t,
                        float normcorr_val, int first, double *spectrum_out, double &high_out);
void power_cache_store(long part_id, int dx, int dy, const Tables &t,
                       float normcorr_val, const double *spectrum_in);

// The CTF image of a plain optics group: no magnification matrix, no even Zernike offset, no dose weighting,
// no CTF padding. CTF::getFftwImage calls CTF::getCTF per pixel, which evaluates the phase, one sin and one
// exp through libm. Here the phase of a row is computed with the same double-precision expressions, then
// the sin of the whole row comes from glibc's vector library (4 doubles per call on AVX2, libm otherwise;
// accurate to a few ulp of a double, where the image is consumed in single precision), and the exp is
// skipped when the B factor is zero, where it is exactly 1. K1..K5, Axx, Axy, Ayy are CTF's own, read after
// CTF::initialise. xs, ys: box edge times pixel size. out: ydim x xdim, FFTW half-transform layout.
struct Ctf { double K1, K2, K3, K4, K5, Axx, Axy, Ayy, scale; };
void ctf(const Ctf &c, double xs, double ys, bool do_abs, bool only_flip_phases, bool intact_first_peak,
         bool damping, int ydim, int xdim, double *out);

// TT_RELION_RECORD_PREP=<dir>: what went into and came out of the first TT_RELION_RECORD_PREP_N (default 8)
// particles of this process, one file each, for perf/rlx/prep/check_prep.py (float64 reference). A file is
// a sequence of items: a text line "name dtype ydim xdim" followed by ydim*xdim raw values.
class Record
{
	FILE *f;
public:
	explicit Record(long part);
	~Record() { if (f) fclose(f); }
	Record(const Record &) = delete;
	explicit operator bool() const { return f; }
	void put(const char *name, double v) { put(name, "f8", &v, sizeof v, 1, 1); }
	void put(const char *name, const char *dtype, const void *data, size_t item, long ydim, long xdim);
};

// TT_RELION_PREP_CACHE=1: shared-memory (TT_RELION_PREP_CACHE_SHM) or per-rank in-RAM cache
// of unscaled (normcorr=1) full n x (n/2+1) Fnomask, Fimg, and power_img keyed by
// (part_id, dx, dy, n), independent of cur. Bounded by TT_RELION_PREP_CACHE_MB (default 20480 MB).
bool cache_enabled();
int cache_min_cur();
bool cache_can_store(long part_id, int n);
bool cache_lookup_img_f64(long part_id, int dx, int dy, int cur, int n, float normcorr,
                          double *fnomask_out, double *fimg_out,
                          double *power_out, double &highres_xi2_out);
void cache_store_img_f64_full(long part_id, int dx, int dy, int n,
                              const double *fnomask_full_f64,
                              const float *fouriers_full_f32, float scale,
                              const double *power_full_f64);
void cache_store_img_f64_both(long part_id, int dx, int dy, int n,
                              const double *fnomask_full_f64,
                              const double *fimg_full_f64,
                              const double *power_full_f64);
bool cache_lookup_ctf(long part_id, int ydim, int xdim, double *ctf_out);
void cache_store_ctf(long part_id, int ydim, int xdim, const double *ctf_in);

// Vectorized translation_2 (Complex<double> -> float re/im with optional CTF division) and
// translation_3 (paired Complex<double> -> float re/im deinterleave) helpers.
void trans2_pack(const double *fimg_reim, const double *ctf,
                 float *dst_re, float *dst_im, size_t n,
                 float inv_scale, bool do_ctf_div);
void trans2_pack_circle(const double *fimg_reim, const double *ctf,
                        float *dst_re, float *dst_im,
                        long cur_dim, long cur_x, long old_y, long old_x,
                        float inv_scale, bool do_ctf_div);
void trans3_deinterleave(const double *dm_reim, const double *dn_reim,
                         float *dst_re, float *dst_im,
                         float *dst_nre, float *dst_nim, size_t n);
void trans3_deinterleave_circle(const double *dm_reim, const double *dn_reim,
                                float *dst_re, float *dst_im,
                                float *dst_nre, float *dst_nim,
                                long cur_dim, long cur_x, long old_y, long old_x);

// Vectorized 2048-bucket histogram + argmax and bucket-collect helpers for
// convertAllSquaredDifferencesToWeights (tt_fast_sort).
void fast_sort_hist_f32(const float *uptr, size_t n,
                        uint32_t *cnt, double *bsum,
                        size_t &filtered_size, float &max_val, size_t &max_idx);
size_t fast_sort_collect_f32(const float *uptr, size_t n, uint32_t sb, float *out);

// Single-pass vectorized buildCorrImage helper (bit-exact to RELION's 3-pass loop).
void build_corr_img(float *corr, const double *minv, const double *ctf, size_t n,
                    bool do_cc, double sqrt_xi2, bool do_ctf, bool do_scale, float myscale);

// Vectorized post-backproject wdiff2s AA/XA + sigma2_noise/norm_correction reduction
// for storeWeightedSums (4-stripe L1 shell accumulation + AVX-512 prefix AA/XA).
void reduce_wdiff2s(size_t image_size, const int *mresol_p,
                    const double *dvp, size_t dvp_n,
                    const float *waa_p, const float *wxa_p, const float *wsum_p,
                    double inv_nr_images, bool do_scale,
                    double *sigma2_p,
                    double &out_aa, double &out_xa, double &out_norm);

}

#endif
