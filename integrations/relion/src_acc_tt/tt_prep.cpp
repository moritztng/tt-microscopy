#include "tt_prep.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fftw3.h>
#include <immintrin.h>
#include <tbb/spin_mutex.h>

// RELION's lock around the single-precision FFTW planner (src/acc/cpu/cpu_ml_optimiser.cpp). Every plan its
// accelerated path makes is made under it, and so are the ones here.
extern tbb::spin_mutex mkl_mutex;

namespace TTPrep
{

bool enabled()
{
	static const bool on = [] { const char *e = getenv("TT_RELION_PREP"); return !(e && e[0] == '0'); }();
	return on;
}

// The plans of forward(): BLOCK rows, the n % BLOCK rows that remain, and k columns for k up to BLOCK. A
// block of BLOCK rows or columns starts a multiple of 64 bytes into its buffer, so every call sees the
// alignment its plan was made for. With FFTW_WISDOM_ONLY a plan the wisdom lacks is estimated instead.
// Returns how many were not. Call under mkl_mutex.
static int plan(Tables &t, unsigned flags)
{
	int n = t.n, ix = n / 2 + 1, made = 0;
	const int B = Tables::BLOCK;
	float *r = fftwf_alloc_real((size_t)n * n);
	fftwf_complex *c = fftwf_alloc_complex((size_t)n * ix);
	for (int i = 0; i < 2; i++)
	{
		const int k = i ? n % B : (n >= B ? B : 0);
		t.rows[i] = k ? fftwf_plan_many_dft_r2c(1, &n, k, r, NULL, 1, n, c, NULL, 1, ix, flags) : NULL;
		if (!k)
			continue;
		if (!t.rows[i])
			t.rows[i] = fftwf_plan_many_dft_r2c(1, &n, k, r, NULL, 1, n, c, NULL, 1, ix, FFTW_ESTIMATE);
		else
			made++;
	}
	t.columns[0] = NULL;
	for (int k = 1; k <= B; k++)
	{
		t.columns[k] = fftwf_plan_many_dft(1, &n, k, c, NULL, ix, 1, c, NULL, ix, 1, FFTW_FORWARD, flags);
		if (!t.columns[k])
			t.columns[k] = fftwf_plan_many_dft(1, &n, k, c, NULL, ix, 1, c, NULL, ix, 1, FFTW_FORWARD, FFTW_ESTIMATE);
		else
			made++;
	}
	fftwf_free(r);
	fftwf_free(c);
	return made;
}

// Where the measured plans of an n box are kept: <TT_RELION_PREP_WISDOM>.<n>, under ~/.cache/tt-relion when
// the variable is not set. Empty for TT_RELION_PREP_WISDOM=0: estimated plans, RELION's own planner flag.
static std::string plan_file(int n)
{
	const char *e = getenv("TT_RELION_PREP_WISDOM"), *home = getenv("HOME");
	std::string prefix = e ? e : "";
	if (!e && home)
	{
		prefix = std::string(home) + "/.cache";
		mkdir(prefix.c_str(), 0777);
		prefix += "/tt-relion";
		mkdir(prefix.c_str(), 0777);
		prefix += "/fftw";
	}
	return prefix.empty() || prefix == "0" ? "" : prefix + "." + std::to_string(n);
}

// No file yet: measure the plans (FFTW_MEASURE, about a second) and publish them with link(), which fails when
// another process got there first. Either way this process then plans from the published file, so every rank
// and every later run has the same plans and rounds alike. Call under mkl_mutex.
static bool measure(int n, const std::string &file)
{
	std::string mine = file + ".XXXXXX";
	const int fd = mkstemp(&mine[0]);
	if (fd < 0)
		return false;
	close(fd);
	Tables t;
	t.n = n;
	fftwf_forget_wisdom();
	plan(t, FFTW_MEASURE);
	for (void *p : t.rows) if (p) fftwf_destroy_plan((fftwf_plan) p);
	for (void *p : t.columns) if (p) fftwf_destroy_plan((fftwf_plan) p);
	const bool first = fftwf_export_wisdom_to_filename(mine.c_str()) && link(mine.c_str(), file.c_str()) == 0;
	(void) first;   // losing the race is fine: the winner's file is read below
	unlink(mine.c_str());
	fftwf_forget_wisdom();
	return fftwf_import_wisdom_from_filename(file.c_str());
}

// The expressions of CpuKernels::softMaskBackgroundValue / cosineFilter and CpuKernels::powerClass,
// evaluated once per pixel instead of once per pixel per particle.
static std::unique_ptr<Tables> build(int n, float radius, float edge)
{
	std::unique_ptr<Tables> t(new Tables);
	t->n = n; t->radius = radius; t->edge = edge;
	const float radius_p = radius + edge;
	t->weight.resize((size_t)n * n);
	t->weight_sum = 0.;
	for (int i = 0; i < n * n; i++)
	{
		const int x = i % n - n / 2, y = i / n - n / 2;
		const float r = sqrtf(float(x * x + y * y));
		float w;
		if (r < radius) w = 0.f;
		else if (r > radius_p) w = 1.f;
		else w = 0.5 + 0.5 * cosf((radius_p - r) / edge * M_PI);
		t->weight[i] = w;
		t->weight_sum += w;
	}
	t->outer_l.resize(n);
	t->inner_l.resize(n);
	t->inner_r.resize(n);
	t->outer_r.resize(n);
	for (int y = 0; y < n; y++)
	{
		const float *wy = t->weight.data() + (size_t)y * n;
		int ol = 0;
		while (ol < n && wy[ol] == 1.0f) ol++;
		int or_ = n;
		while (or_ > ol && wy[or_ - 1] == 1.0f) or_--;
		int il = ol;
		while (il < or_ && wy[il] != 0.0f) il++;
		int ir = il;
		while (ir < or_ && wy[ir] == 0.0f) ir++;
		t->outer_l[y] = (int16_t)ol;
		t->inner_l[y] = (int16_t)il;
		t->inner_r[y] = (int16_t)ir;
		t->outer_r[y] = (int16_t)or_;
	}
	const int ix = n / 2 + 1;
	t->shell.resize((size_t)n * ix);
	for (int v = 0; v < n * ix; v++)
	{
		const int x = v % ix;
		int y = v / ix;
		y = y < ix ? y : y - n;
		const size_t s = (size_t)(sqrtf((float)(x * x + y * y)) + 0.5f);
		t->shell[v] = (s < (size_t)ix && !(x == 0 && y < 0)) ? s : ix;
	}
	const std::string file = plan_file(n);
	tbb::spin_mutex::scoped_lock lock(mkl_mutex);
	const bool have = !file.empty() && (fftwf_import_wisdom_from_filename(file.c_str()) || measure(n, file));
	t->from_wisdom = have ? plan(*t, FFTW_MEASURE | FFTW_WISDOM_ONLY) : (plan(*t, FFTW_ESTIMATE), 0);
	// The file is for these plans only: RELION's own keep planning as they did without it.
	if (have) fftwf_forget_wisdom();
	lock.release();
	if (!file.empty())
		fprintf(stderr, "TTPrep: box %d, %d of %d FFT plans from %s\n", n, t->from_wisdom, Tables::BLOCK + 2, file.c_str());
	return t;
}

const Tables &tables(int n, float radius, float edge)
{
	static thread_local const Tables *last = nullptr;
	if (last && last->n == n && last->radius == radius && last->edge == edge)
		return *last;
	static std::mutex m;
	static std::vector<std::unique_ptr<Tables>> all;
	std::lock_guard<std::mutex> lock(m);
	for (auto &t : all)
		if (t->n == n && t->radius == radius && t->edge == edge)
			return *(last = t.get());
	all.push_back(build(n, radius, edge));
	return *(last = all.back().get());
}

namespace
{
struct Buffers : Work
{
	int n;
	Buffers() : Work{nullptr, nullptr, nullptr}, n(0) {}
	~Buffers() { release(); }
	void release() { fftwf_free(shifted); fftwf_free(real); fftwf_free(freq); }
};
}

Work &work(int n)
{
	static thread_local Buffers b;
	if (b.n != n)
	{
		b.release();
		b.shifted = fftwf_alloc_real((size_t)n * n);
		b.real = fftwf_alloc_real((size_t)n * n);
		b.freq = (float*) fftwf_alloc_complex((size_t)n * (n / 2 + 1));
		b.n = n;
	}
	return b;
}

void forward(const Tables &t, const float *real, float *freq, int columns)
{
	const int n = t.n, ix = n / 2 + 1, B = Tables::BLOCK;
	fftwf_complex *c = (fftwf_complex*) freq;
	int y = 0;
	for (; y + B <= n; y += B)
		fftwf_execute_dft_r2c((fftwf_plan) t.rows[0], (float*) real + (size_t)y * n, c + (size_t)y * ix);
	if (y < n)
		fftwf_execute_dft_r2c((fftwf_plan) t.rows[1], (float*) real + (size_t)y * n, c + (size_t)y * ix);
	int x = 0;
	for (; x + B <= columns; x += B)
		fftwf_execute_dft((fftwf_plan) t.columns[B], c + x, c + x);
	if (x < columns)
		fftwf_execute_dft((fftwf_plan) t.columns[columns - x], c + x, c + x);
}

void center(const float *in, int n, float *out)
{
	const int h = n / 2;
	for (int y = 0; y < n; y++)
	{
		const float *s = in + (size_t)y * n;
		float *d = out + (size_t)((y + h) % n) * n;
		memcpy(d + h, s, sizeof(float) * h);
		memcpy(d, s + h, sizeof(float) * h);
	}
}

void mask_center(const Tables &t, const float *in, float *out)
{
	const int n = t.n, h = n / 2;
	const float *w = t.weight.data();
	double sum = 0.;
	#pragma omp simd reduction(+:sum)
	for (int i = 0; i < n * n; i++)
		sum += w[i] * in[i];
	const float bg = sum / t.weight_sum;
	for (int y = 0; y < n; y++)
	{
		const float *s = in + (size_t)y * n, *wy = w + (size_t)y * n;
		float *d = out + (size_t)((y + h) % n) * n;
		#pragma omp simd
		for (int x = 0; x < h; x++) d[x + h] = s[x] * (1.f - wy[x]) + bg * wy[x];
		#pragma omp simd
		for (int x = h; x < n; x++) d[x - h] = s[x] * (1.f - wy[x]) + bg * wy[x];
	}
}

namespace
{
__attribute__((target("avx512f")))
double dot_f32_to_f64_avx512(const float *a, const float *b, int n)
{
	__m512d acc = _mm512_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d va = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
		__m512d vb = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
		acc = _mm512_fmadd_pd(va, vb, acc);
	}
	double sum = _mm512_reduce_add_pd(acc);
	for (; i < n; i++) sum += (double)a[i] * (double)b[i];
	return sum;
}

__attribute__((target("avx2,fma")))
double dot_f32_to_f64_avx2(const float *a, const float *b, int n)
{
	__m256d acc = _mm256_setzero_pd();
	int i = 0;
	for (; i + 4 <= n; i += 4)
	{
		__m256d va = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
		__m256d vb = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
		acc = _mm256_fmadd_pd(va, vb, acc);
	}
	double tmp[4];
	_mm256_storeu_pd(tmp, acc);
	double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
	for (; i < n; i++) sum += (double)a[i] * (double)b[i];
	return sum;
}

static inline double dot_f32_to_f64(const float *a, const float *b, int n)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
	if (has_avx512) return dot_f32_to_f64_avx512(a, b, n);
	if (has_avx2) return dot_f32_to_f64_avx2(a, b, n);
	double sum = 0.0;
	for (int i = 0; i < n; i++) sum += (double)a[i] * (double)b[i];
	return sum;
}

__attribute__((target("avx512f")))
void mask_row_avx512(const float *s, const float *w, float bg, float *d, int n)
{
	const __m512 vbg = _mm512_set1_ps(bg);
	int x = 0;
	for (; x + 16 <= n; x += 16)
	{
		__m512 vs = _mm512_loadu_ps(s + x);
		__m512 vw = _mm512_loadu_ps(w + x);
		__m512 vr = _mm512_fmadd_ps(vw, _mm512_sub_ps(vbg, vs), vs);
		_mm512_storeu_ps(d + x, vr);
	}
	for (; x < n; x++) d[x] = s[x] + w[x] * (bg - s[x]);
}

__attribute__((target("avx2,fma")))
void mask_row_avx2(const float *s, const float *w, float bg, float *d, int n)
{
	const __m256 vbg = _mm256_set1_ps(bg);
	int x = 0;
	for (; x + 8 <= n; x += 8)
	{
		__m256 vs = _mm256_loadu_ps(s + x);
		__m256 vw = _mm256_loadu_ps(w + x);
		__m256 vr = _mm256_fmadd_ps(vw, _mm256_sub_ps(vbg, vs), vs);
		_mm256_storeu_ps(d + x, vr);
	}
	for (; x < n; x++) d[x] = s[x] + w[x] * (bg - s[x]);
}

template <typename R>
void shift_center_bg_impl(const R *img, int n, float norm, int dx, int dy,
                          const Tables &t, float *shifted, float *centered, float &bg_out)
{
	const int h = n / 2;
	if (dx >= n || dx <= -n || dy >= n || dy <= -n)
	{
		std::memset(shifted, 0, sizeof(float) * (size_t)n * n);
		std::memset(centered, 0, sizeof(float) * (size_t)n * n);
		bg_out = 0.0f;
		return;
	}
	const int x0 = dx < 0 ? -dx : 0, x1 = dx > 0 ? n - dx : n;
	const int y0 = dy < 0 ? -dy : 0, y1 = dy > 0 ? n - dy : n;
	const int dst_y0 = y0 + dy, dst_y1 = y1 + dy;
	for (int ry = 0; ry < dst_y0; ry++)
	{
		std::memset(shifted + (size_t)ry * n, 0, sizeof(float) * (size_t)n);
		std::memset(centered + (size_t)((ry + h) % n) * n, 0, sizeof(float) * (size_t)n);
	}
	for (int ry = dst_y1; ry < n; ry++)
	{
		std::memset(shifted + (size_t)ry * n, 0, sizeof(float) * (size_t)n);
		std::memset(centered + (size_t)((ry + h) % n) * n, 0, sizeof(float) * (size_t)n);
	}
	const float *w = t.weight.data();
	const int len = x1 - x0;
	double sum = 0.0;
	for (int y = y0; y < y1; y++)
	{
		const int ry = y + dy;
		const R *s = img + (size_t)y * n;
		float *sr = shifted + (size_t)ry * n;
		if (dx > 0)
			std::memset(sr, 0, sizeof(float) * (size_t)dx);
		else if (dx < 0)
			std::memset(sr + (n + dx), 0, sizeof(float) * (size_t)(-dx));
		float *d = sr + dx;
		if (norm != 1.0f)
		{
			#pragma omp simd
			for (int x = x0; x < x1; x++) d[x] = (float)s[x] * norm;
		}
		else if (sizeof(R) == sizeof(float))
		{
			std::memcpy(d + x0, s + x0, sizeof(float) * (size_t)len);
		}
		else
		{
			#pragma omp simd
			for (int x = x0; x < x1; x++) d[x] = (float)s[x];
		}
		// sr is hot in L1d (1.44 KB for n=360): quadrant-swap to centered and accumulate bg sum now.
		float *cr = centered + (size_t)((ry + h) % n) * n;
		std::memcpy(cr + h, sr, sizeof(float) * (size_t)h);
		std::memcpy(cr, sr + h, sizeof(float) * (size_t)h);
		sum += dot_f32_to_f64(w + (size_t)ry * n, sr, n);
	}
	bg_out = (float)(sum / t.weight_sum);
}
}

void shift_center_bg(const float *img, int n, float norm, int dx, int dy,
                     const Tables &t, float *shifted, float *centered, float &bg_out)
{
	shift_center_bg_impl(img, n, norm, dx, dy, t, shifted, centered, bg_out);
}

void shift_center_bg(const double *img, int n, float norm, int dx, int dy,
                     const Tables &t, float *shifted, float *centered, float &bg_out)
{
	shift_center_bg_impl(img, n, norm, dx, dy, t, shifted, centered, bg_out);
}

void mask_center_with_bg(const Tables &t, const float *in, float bg, float *out)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
	const int n = t.n, h = n / 2;
	const float *w = t.weight.data();
	for (int y = 0; y < n; y++)
	{
		const float *s = in + (size_t)y * n, *wy = w + (size_t)y * n;
		float *d = out + (size_t)((y + h) % n) * n;
		if (has_avx512)
		{
			mask_row_avx512(s, wy, bg, d + h, h);
			mask_row_avx512(s + h, wy + h, bg, d, h);
		}
		else if (has_avx2)
		{
			mask_row_avx2(s, wy, bg, d + h, h);
			mask_row_avx2(s + h, wy + h, bg, d, h);
		}
		else
		{
			#pragma omp simd
			for (int x = 0; x < h; x++) d[x + h] = s[x] + wy[x] * (bg - s[x]);
			#pragma omp simd
			for (int x = h; x < n; x++) d[x - h] = s[x] + wy[x] * (bg - s[x]);
		}
	}
}

__attribute__((target("avx512f")))
static void power_accum_avx512(const float *f, const uint16_t *shell, int nv, double *a)
{
	int v = 0;
	for (; v + 4 <= nv; v += 4)
	{
		__m512d vd = _mm512_cvtps_pd(_mm256_loadu_ps(f + 2 * v));
		__m512d sq = _mm512_mul_pd(vd, vd);
		alignas(64) double p[8];
		_mm512_store_pd(p, sq);
		a[shell[v + 0]] += p[0] + p[1];
		a[shell[v + 1]] += p[2] + p[3];
		a[shell[v + 2]] += p[4] + p[5];
		a[shell[v + 3]] += p[6] + p[7];
	}
	for (; v < nv; v++)
	{
		const double re = (double)f[2 * v], im = (double)f[2 * v + 1];
		a[shell[v]] += re * re + im * im;
	}
}

double power(const Tables &t, const float *f, float scale, int first, double *spectrum)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	const int ix = t.n / 2 + 1;
	const int nv = t.n * ix;
	const uint16_t *shell = t.shell.data();
	static thread_local std::vector<double> acc;
	acc.assign(ix + 1, 0.);
	double *a = acc.data();
	if (has_avx512)
	{
		power_accum_avx512(f, shell, nv, a);
	}
	else
	{
		int v = 0;
		for (; v + 4 <= nv; v += 4)
		{
			const float r0 = f[2 * v + 0], i0 = f[2 * v + 1];
			const float r1 = f[2 * v + 2], i1 = f[2 * v + 3];
			const float r2 = f[2 * v + 4], i2 = f[2 * v + 5];
			const float r3 = f[2 * v + 6], i3 = f[2 * v + 7];
			const double p0 = (double)r0 * (double)r0 + (double)i0 * (double)i0;
			const double p1 = (double)r1 * (double)r1 + (double)i1 * (double)i1;
			const double p2 = (double)r2 * (double)r2 + (double)i2 * (double)i2;
			const double p3 = (double)r3 * (double)r3 + (double)i3 * (double)i3;
			const uint16_t s0 = shell[v + 0], s1 = shell[v + 1], s2 = shell[v + 2], s3 = shell[v + 3];
			a[s0] += p0;
			a[s1] += p1;
			a[s2] += p2;
			a[s3] += p3;
		}
		for (; v < nv; v++)
		{
			const float re = f[2 * v], im = f[2 * v + 1];
			a[shell[v]] += (double)re * (double)re + (double)im * (double)im;
		}
	}
	const double s2 = (double)scale * (double)scale;
	double high = 0.;
	for (int s = 0; s < ix; s++)
	{
		const double ps = a[s] * s2;
		spectrum[s] = ps;
		if (s >= first) high += ps;
	}
	return high;
}

// glibc's vector math (libmvec, linked through -lm): sin and exp of 4 (AVX2) or 8 (AVX-512) doubles.
extern "C" {
__m256d _ZGVdN4v_sin(__m256d);
__m256d _ZGVdN4v_exp(__m256d);
__m512d _ZGVeN8v_sin(__m512d);
__m512d _ZGVeN8v_exp(__m512d);
}

__attribute__((target("avx512f,avx512dq")))
static void ctf_row_avx512(double c1_ax, double c1_2axy, double c1_ay, double K2, double K4,
                           double inv_xs, double Y2, double scale,
                           bool do_abs, bool only_flip_phases, bool intact_first_peak, bool decay,
                           int xdim, double * __restrict__ o)
{
	const __m512d v_inv_xs = _mm512_set1_pd(inv_xs);
	const __m512d v_Y2 = _mm512_set1_pd(Y2);
	const __m512d v_c1_ax = _mm512_set1_pd(c1_ax);
	const __m512d v_c1_2axy = _mm512_set1_pd(c1_2axy);
	const __m512d v_c1_ay = _mm512_set1_pd(c1_ay);
	const __m512d v_K2 = _mm512_set1_pd(K2);
	const __m512d v_K4 = _mm512_set1_pd(K4);
	const __m512d v_scale = _mm512_set1_pd(scale);
	const __m512d v_sign = _mm512_set1_pd(-0.0);
	const __m512d v_zero = _mm512_setzero_pd();
	const __m512d v_one = _mm512_set1_pd(1.0);
	const __m512d v_neg_one = _mm512_set1_pd(-1.0);
	const __m512d v_half_pi = _mm512_set1_pd(M_PI / 2.0);
	const __m512d v_1e8 = _mm512_set1_pd(1e-8);
	const __m512d v_neg_1e8 = _mm512_set1_pd(-1e-8);
	const __m512d v_step = _mm512_set1_pd(8.0);
	__m512d vj = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
	int j = 0;
	for (; j + 8 <= xdim; j += 8)
	{
		const __m512d vX = _mm512_mul_pd(vj, v_inv_xs);
		const __m512d vX2 = _mm512_mul_pd(vX, vX);
		const __m512d vu2 = _mm512_add_pd(vX2, v_Y2);
		const __m512d vphase = _mm512_add_pd(
			_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(v_c1_ax, vX2), _mm512_mul_pd(v_c1_2axy, vX)), v_c1_ay),
			_mm512_mul_pd(v_K2, _mm512_mul_pd(vu2, vu2)));
		__m512d vv = _mm512_xor_pd(_ZGVeN8v_sin(vphase), v_sign);
		if (intact_first_peak)
		{
			const __mmask8 m_peak = _mm512_cmp_pd_mask(_mm512_andnot_pd(v_sign, vphase), v_half_pi, _CMP_LT_OQ);
			vv = _mm512_mask_blend_pd(m_peak, vv, v_one);
		}
		if (decay)
			vv = _mm512_mul_pd(vv, _ZGVeN8v_exp(_mm512_mul_pd(v_K4, vu2)));
		if (do_abs)
			vv = _mm512_andnot_pd(v_sign, vv);
		else if (only_flip_phases)
		{
			const __mmask8 m_neg = _mm512_cmp_pd_mask(vv, v_zero, _CMP_LT_OQ);
			vv = _mm512_mask_blend_pd(m_neg, v_one, v_neg_one);
		}
		vv = _mm512_mul_pd(vv, v_scale);
		const __mmask8 m_small = _mm512_cmp_pd_mask(_mm512_andnot_pd(v_sign, vv), v_1e8, _CMP_LT_OQ);
		if (m_small)
		{
			const __mmask8 m_neg = _mm512_cmp_pd_mask(vv, v_zero, _CMP_LT_OQ);
			vv = _mm512_mask_blend_pd(m_small, vv, _mm512_mask_blend_pd(m_neg, v_1e8, v_neg_1e8));
		}
		_mm512_storeu_pd(o + j, vv);
		vj = _mm512_add_pd(vj, v_step);
	}
	for (; j < xdim; j++)
	{
		const double X = (double)j * inv_xs;
		const double X2 = X * X;
		const double u2 = X2 + Y2;
		const double phase = c1_ax * X2 + c1_2axy * X + c1_ay + K2 * (u2 * u2);
		double v = (intact_first_peak && fabs(phase) < M_PI / 2.) ? 1. : -sin(phase);
		if (decay) v *= exp(K4 * u2);
		if (do_abs) v = fabs(v);
		else if (only_flip_phases) v = (v < 0.) ? -1. : 1.;
		v *= scale;
		if (fabs(v) < 1e-8) v = (v >= 0 ? 1 : -1) * 1e-8;
		o[j] = v;
	}
}

__attribute__((target("avx2")))
static void ctf_row_avx2(double c1_ax, double c1_2axy, double c1_ay, double K2, double K4,
                         double inv_xs, double Y2, double scale,
                         bool do_abs, bool only_flip_phases, bool intact_first_peak, bool decay,
                         int xdim, double * __restrict__ o)
{
	const __m256d v_inv_xs = _mm256_set1_pd(inv_xs);
	const __m256d v_Y2 = _mm256_set1_pd(Y2);
	const __m256d v_c1_ax = _mm256_set1_pd(c1_ax);
	const __m256d v_c1_2axy = _mm256_set1_pd(c1_2axy);
	const __m256d v_c1_ay = _mm256_set1_pd(c1_ay);
	const __m256d v_K2 = _mm256_set1_pd(K2);
	const __m256d v_K4 = _mm256_set1_pd(K4);
	const __m256d v_scale = _mm256_set1_pd(scale);
	const __m256d v_sign = _mm256_set1_pd(-0.0);
	const __m256d v_zero = _mm256_setzero_pd();
	const __m256d v_one = _mm256_set1_pd(1.0);
	const __m256d v_neg_one = _mm256_set1_pd(-1.0);
	const __m256d v_half_pi = _mm256_set1_pd(M_PI / 2.0);
	const __m256d v_1e8 = _mm256_set1_pd(1e-8);
	const __m256d v_neg_1e8 = _mm256_set1_pd(-1e-8);
	const __m256d v_step = _mm256_set1_pd(4.0);
	__m256d vj = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
	int j = 0;
	for (; j + 4 <= xdim; j += 4)
	{
		const __m256d vX = _mm256_mul_pd(vj, v_inv_xs);
		const __m256d vX2 = _mm256_mul_pd(vX, vX);
		const __m256d vu2 = _mm256_add_pd(vX2, v_Y2);
		const __m256d vphase = _mm256_add_pd(
			_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(v_c1_ax, vX2), _mm256_mul_pd(v_c1_2axy, vX)), v_c1_ay),
			_mm256_mul_pd(v_K2, _mm256_mul_pd(vu2, vu2)));
		__m256d vv = _mm256_xor_pd(_ZGVdN4v_sin(vphase), v_sign);
		if (intact_first_peak)
		{
			const __m256d m_peak = _mm256_cmp_pd(_mm256_andnot_pd(v_sign, vphase), v_half_pi, _CMP_LT_OQ);
			vv = _mm256_blendv_pd(vv, v_one, m_peak);
		}
		if (decay)
			vv = _mm256_mul_pd(vv, _ZGVdN4v_exp(_mm256_mul_pd(v_K4, vu2)));
		if (do_abs)
			vv = _mm256_andnot_pd(v_sign, vv);
		else if (only_flip_phases)
		{
			const __m256d m_neg = _mm256_cmp_pd(vv, v_zero, _CMP_LT_OQ);
			vv = _mm256_blendv_pd(v_one, v_neg_one, m_neg);
		}
		vv = _mm256_mul_pd(vv, v_scale);
		const __m256d m_small = _mm256_cmp_pd(_mm256_andnot_pd(v_sign, vv), v_1e8, _CMP_LT_OQ);
		if (_mm256_movemask_pd(m_small))
		{
			const __m256d m_neg = _mm256_cmp_pd(vv, v_zero, _CMP_LT_OQ);
			vv = _mm256_blendv_pd(vv, _mm256_blendv_pd(v_1e8, v_neg_1e8, m_neg), m_small);
		}
		_mm256_storeu_pd(o + j, vv);
		vj = _mm256_add_pd(vj, v_step);
	}
	for (; j < xdim; j++)
	{
		const double X = (double)j * inv_xs;
		const double X2 = X * X;
		const double u2 = X2 + Y2;
		const double phase = c1_ax * X2 + c1_2axy * X + c1_ay + K2 * (u2 * u2);
		double v = (intact_first_peak && fabs(phase) < M_PI / 2.) ? 1. : -sin(phase);
		if (decay) v *= exp(K4 * u2);
		if (do_abs) v = fabs(v);
		else if (only_flip_phases) v = (v < 0.) ? -1. : 1.;
		v *= scale;
		if (fabs(v) < 1e-8) v = (v >= 0 ? 1 : -1) * 1e-8;
		o[j] = v;
	}
}

void ctf(const Ctf &c, double xs, double ys, bool do_abs, bool only_flip_phases, bool intact_first_peak,
         bool damping, int ydim, int xdim, double *out)
{
	static const bool avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
	static const bool avx2 = __builtin_cpu_supports("avx2");
	const bool decay = damping && c.K4 != 0.;   // exp(K4 * u2) is exactly 1 when K4 is 0
	const double inv_xs = 1.0 / xs;
	const double c1_ax = c.K1 * c.Axx;
	const double c1_2axy_base = 2.0 * c.K1 * c.Axy;
	const double c1_ay_base = c.K1 * c.Ayy;
	const double c_off = -c.K5 - c.K3;
	for (int i = 0; i < ydim; i++)
	{
		// FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D, and the body of CTF::getCTF up to its sin
		const double Y = (double)(i < xdim ? i : i - ydim) / ys;
		const double Y2 = Y * Y;
		const double c1_2axy = c1_2axy_base * Y;
		const double c1_ay = c1_ay_base * Y2 + c_off;
		double *o = out + (size_t)i * xdim;
		if (avx512)
			ctf_row_avx512(c1_ax, c1_2axy, c1_ay, c.K2, c.K4, inv_xs, Y2, c.scale,
			               do_abs, only_flip_phases, intact_first_peak, decay, xdim, o);
		else if (avx2)
			ctf_row_avx2(c1_ax, c1_2axy, c1_ay, c.K2, c.K4, inv_xs, Y2, c.scale,
			             do_abs, only_flip_phases, intact_first_peak, decay, xdim, o);
		else
		{
			for (int j = 0; j < xdim; j++)
			{
				const double X = (double)j * inv_xs;
				const double X2 = X * X;
				const double u2 = X2 + Y2;
				const double phase = c1_ax * X2 + c1_2axy * X + c1_ay + c.K2 * (u2 * u2);
				double v = (intact_first_peak && fabs(phase) < M_PI / 2.) ? 1. : -sin(phase);
				if (decay) v *= exp(c.K4 * u2);
				if (do_abs) v = fabs(v);
				else if (only_flip_phases) v = (v < 0.) ? -1. : 1.;
				v *= c.scale;
				if (fabs(v) < 1e-8) v = (v >= 0 ? 1 : -1) * 1e-8;
				o[j] = v;
			}
		}
	}
}

Record::Record(long part) : f(nullptr)
{
	static const char *dir = getenv("TT_RELION_RECORD_PREP");
	static std::atomic<int> left([] { const char *e = getenv("TT_RELION_RECORD_PREP_N"); return e ? atoi(e) : 8; }());
	if (dir && left.fetch_sub(1) > 0)
		f = fopen((std::string(dir) + "/prep." + std::to_string(getpid()) + "." + std::to_string(part) + ".bin").c_str(), "wb");
}

void Record::put(const char *name, const char *dtype, const void *data, size_t item, long ydim, long xdim)
{
	fprintf(f, "%s %s %ld %ld\n", name, dtype, ydim, xdim);
	fwrite(data, item, (size_t)ydim * xdim, f);
}

bool cache_enabled()
{
	static const bool on = [] { const char *e = getenv("TT_RELION_PREP_CACHE"); return e && e[0] != '0' && e[0] != '\0'; }();
	return on;
}

int cache_min_cur()
{
	static const int v = [] { const char *e = getenv("TT_RELION_PREP_CACHE_MIN_CUR"); return (e && e[0]) ? atoi(e) : 0; }();
	return v;
}

namespace
{
struct ImgCacheEntry
{
	int dx = 0, dy = 0, n = 0;
	std::vector<float> fnomask;
	std::vector<float> fimg;
	std::vector<double> power;
	size_t bytes() const
	{
		return fnomask.size() * sizeof(float) + fimg.size() * sizeof(float) + power.size() * sizeof(double) + sizeof(*this);
	}
};

struct CtfCacheEntry
{
	int ydim = 0, xdim = 0;
	std::vector<float> ctf;
	size_t bytes() const { return ctf.size() * sizeof(float) + sizeof(*this); }
};

constexpr size_t CACHE_SHARDS = 256;
struct ImgShard { std::mutex m; std::unordered_map<long, ImgCacheEntry> map; };
struct CtfShard { std::mutex m; std::unordered_map<long, CtfCacheEntry> map; };

ImgShard g_img_shards[CACHE_SHARDS];
CtfShard g_ctf_shards[CACHE_SHARDS];
std::atomic<size_t> g_cache_bytes{0};

size_t cache_limit_bytes()
{
	static const size_t lim = [] {
		const char *e = getenv("TT_RELION_PREP_CACHE_MB");
		size_t mb = e ? (size_t)strtoull(e, nullptr, 10) : 20480UL;
		return mb * 1024UL * 1024UL;
	}();
	return lim;
}

struct alignas(64) ShmSlotHdr
{
	std::atomic<uint64_t> img_seq;
	int32_t dx, dy, n;
	float fn_scale;
	float fi_scale;
	int32_t pad0;
	std::atomic<uint64_t> ctf_seq;
	int32_t ctf_ydim, ctf_xdim, pad1, pad2;
};

struct ShmCache
{
	char *base = nullptr;
	size_t total_bytes = 0;
	size_t slot_bytes = 0;
	size_t max_slots = 0;
	int n = 0;
	bool use_fp16 = true;
	size_t nf = 0;
	size_t np = 0;
	size_t nctf = 0;
	size_t off_fn = 0;
	size_t off_fi = 0;
	size_t off_pw = 0;
	size_t off_ctf = 0;

	char *slot_ptr(long part_id) const { return base + (size_t)part_id * slot_bytes; }
};

static inline uint16_t f32_to_f16_scalar(float x)
{
	uint32_t bits;
	std::memcpy(&bits, &x, sizeof(bits));
	const uint32_t sign = (bits >> 16) & 0x8000u;
	int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
	uint32_t mant = bits & 0x7fffffu;
	if (exp <= 0)
	{
		if (exp < -10) return (uint16_t)sign;
		mant = (mant | 0x800000u) >> (1 - exp);
		return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
	}
	if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
	return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float f16_to_f32_scalar(uint16_t h)
{
	const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	const uint32_t exp = (h >> 10) & 0x1fu;
	const uint32_t mant = h & 0x3ffu;
	uint32_t bits;
	if (exp == 0)
	{
		if (mant == 0) bits = sign;
		else
		{
			float v = std::ldexp((float)mant, -24);
			return sign ? -v : v;
		}
	}
	else if (exp == 31)
	{
		bits = sign | 0x7f800000u | (mant << 13);
	}
	else
	{
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	float out;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

__attribute__((target("avx512f,f16c")))
static void f64_to_f16_avx512(const double *src, uint16_t *dst, size_t n, double inv_scale)
{
	const __m512d vs = _mm512_set1_pd(inv_scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d d = _mm512_mul_pd(_mm512_loadu_pd(src + i), vs);
		__m256 f = _mm512_cvtpd_ps(d);
		__m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm_storeu_si128((__m128i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar((float)(src[i] * inv_scale));
}

__attribute__((target("avx2,f16c")))
static void f64_to_f16_avx2(const double *src, uint16_t *dst, size_t n, double inv_scale)
{
	const __m256d vs = _mm256_set1_pd(inv_scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m128 f0 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(src + i), vs));
		__m128 f1 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(src + i + 4), vs));
		__m256 f = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);
		__m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm_storeu_si128((__m128i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar((float)(src[i] * inv_scale));
}

__attribute__((target("avx512f,f16c")))
static void f32_to_f16_avx512(const float *src, uint16_t *dst, size_t n, float inv_scale)
{
	const __m512 vs = _mm512_set1_ps(inv_scale);
	size_t i = 0;
	for (; i + 16 <= n; i += 16)
	{
		__m512 f = _mm512_mul_ps(_mm512_loadu_ps(src + i), vs);
		__m256i h = _mm512_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm256_storeu_si256((__m256i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar(src[i] * inv_scale);
}

__attribute__((target("avx2,f16c")))
static void f32_to_f16_avx2(const float *src, uint16_t *dst, size_t n, float inv_scale)
{
	const __m256 vs = _mm256_set1_ps(inv_scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m256 f = _mm256_mul_ps(_mm256_loadu_ps(src + i), vs);
		__m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm_storeu_si128((__m128i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar(src[i] * inv_scale);
}

__attribute__((target("avx512f,f16c")))
static void f16_to_f64_avx512(const uint16_t *src, double *dst, size_t n, double mult)
{
	const __m512d vm = _mm512_set1_pd(mult);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m128i h = _mm_loadu_si128((const __m128i *)(src + i));
		__m256 f = _mm256_cvtph_ps(h);
		__m512d d = _mm512_mul_pd(_mm512_cvtps_pd(f), vm);
		_mm512_storeu_pd(dst + i, d);
	}
	for (; i < n; i++) dst[i] = (double)f16_to_f32_scalar(src[i]) * mult;
}

__attribute__((target("avx2,f16c")))
static void f16_to_f64_avx2(const uint16_t *src, double *dst, size_t n, double mult)
{
	const __m256d vm = _mm256_set1_pd(mult);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m128i h = _mm_loadu_si128((const __m128i *)(src + i));
		__m256 f = _mm256_cvtph_ps(h);
		__m256d d0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), vm);
		__m256d d1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)), vm);
		_mm256_storeu_pd(dst + i, d0);
		_mm256_storeu_pd(dst + i + 4, d1);
	}
	for (; i < n; i++) dst[i] = (double)f16_to_f32_scalar(src[i]) * mult;
}

__attribute__((target("avx512f")))
static void f32_to_f64_avx512(const float *src, double *dst, size_t n, double mult)
{
	const __m512d vm = _mm512_set1_pd(mult);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d d = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(src + i)), vm);
		_mm512_storeu_pd(dst + i, d);
	}
	for (; i < n; i++) dst[i] = (double)src[i] * mult;
}

__attribute__((target("avx2")))
static void f32_to_f64_avx2(const float *src, double *dst, size_t n, double mult)
{
	const __m256d vm = _mm256_set1_pd(mult);
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
	{
		__m256d d = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(src + i)), vm);
		_mm256_storeu_pd(dst + i, d);
	}
	for (; i < n; i++) dst[i] = (double)src[i] * mult;
}

__attribute__((target("avx512f")))
static void f32_to_f64_unscaled_avx512(const float * __restrict__ src, double * __restrict__ dst, size_t n)
{
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
		_mm512_storeu_pd(dst + i, _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
	for (; i < n; i++) dst[i] = (double)src[i];
}

__attribute__((target("avx2")))
static void f32_to_f64_unscaled_avx2(const float * __restrict__ src, double * __restrict__ dst, size_t n)
{
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
		_mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
	for (; i < n; i++) dst[i] = (double)src[i];
}

__attribute__((target("avx512f")))
static void f64_to_f32_avx512(const double * __restrict__ src, float * __restrict__ dst, size_t n)
{
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
		_mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_loadu_pd(src + i)));
	for (; i < n; i++) dst[i] = (float)src[i];
}

__attribute__((target("avx2")))
static void f64_to_f32_avx2(const double * __restrict__ src, float * __restrict__ dst, size_t n)
{
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
		_mm_storeu_ps(dst + i, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i)));
	for (; i < n; i++) dst[i] = (float)src[i];
}

__attribute__((target("avx512f")))
static void f32_scale_avx512(const float * __restrict__ src, float * __restrict__ dst, size_t n, float scale)
{
	const __m512 vs = _mm512_set1_ps(scale);
	size_t i = 0;
	for (; i + 16 <= n; i += 16)
		_mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vs));
	for (; i < n; i++) dst[i] = src[i] * scale;
}

__attribute__((target("avx2")))
static void f32_scale_avx2(const float * __restrict__ src, float * __restrict__ dst, size_t n, float scale)
{
	const __m256 vs = _mm256_set1_ps(scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
		_mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vs));
	for (; i < n; i++) dst[i] = src[i] * scale;
}

__attribute__((target("avx512f")))
static double max_abs_f64_avx512(const double *src, size_t n)
{
	__m512d v0 = _mm512_setzero_pd(), v1 = _mm512_setzero_pd();
	__m512d v2 = _mm512_setzero_pd(), v3 = _mm512_setzero_pd();
	size_t i = 0;
	for (; i + 32 <= n; i += 32)
	{
		v0 = _mm512_max_pd(_mm512_abs_pd(_mm512_loadu_pd(src + i)),      v0);
		v1 = _mm512_max_pd(_mm512_abs_pd(_mm512_loadu_pd(src + i + 8)),  v1);
		v2 = _mm512_max_pd(_mm512_abs_pd(_mm512_loadu_pd(src + i + 16)), v2);
		v3 = _mm512_max_pd(_mm512_abs_pd(_mm512_loadu_pd(src + i + 24)), v3);
	}
	v0 = _mm512_max_pd(_mm512_max_pd(v0, v1), _mm512_max_pd(v2, v3));
	for (; i + 8 <= n; i += 8)
		v0 = _mm512_max_pd(_mm512_abs_pd(_mm512_loadu_pd(src + i)), v0);
	double mx = _mm512_reduce_max_pd(v0);
	for (; i < n; i++)
	{
		const double a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	return mx;
}

__attribute__((target("avx2")))
static double max_abs_f64_avx2(const double *src, size_t n)
{
	const __m256d sign = _mm256_set1_pd(-0.0);
	__m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		v0 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(src + i)),     v0);
		v1 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(src + i + 4)), v1);
	}
	v0 = _mm256_max_pd(v0, v1);
	for (; i + 4 <= n; i += 4)
		v0 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(src + i)), v0);
	double tmp[4];
	_mm256_storeu_pd(tmp, v0);
	double mx = tmp[0];
	if (tmp[1] > mx) mx = tmp[1];
	if (tmp[2] > mx) mx = tmp[2];
	if (tmp[3] > mx) mx = tmp[3];
	for (; i < n; i++)
	{
		const double a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	return mx;
}

__attribute__((target("avx512f")))
static float max_abs_f32_avx512(const float *src, size_t n)
{
	__m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps();
	__m512 v2 = _mm512_setzero_ps(), v3 = _mm512_setzero_ps();
	size_t i = 0;
	for (; i + 64 <= n; i += 64)
	{
		v0 = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(src + i)),      v0);
		v1 = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(src + i + 16)), v1);
		v2 = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(src + i + 32)), v2);
		v3 = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(src + i + 48)), v3);
	}
	v0 = _mm512_max_ps(_mm512_max_ps(v0, v1), _mm512_max_ps(v2, v3));
	for (; i + 16 <= n; i += 16)
		v0 = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(src + i)), v0);
	float mx = _mm512_reduce_max_ps(v0);
	for (; i < n; i++)
	{
		const float a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	return mx;
}

__attribute__((target("avx2")))
static float max_abs_f32_avx2(const float *src, size_t n)
{
	const __m256 sign = _mm256_set1_ps(-0.0f);
	__m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
	size_t i = 0;
	for (; i + 16 <= n; i += 16)
	{
		v0 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(src + i)),     v0);
		v1 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(src + i + 8)), v1);
	}
	v0 = _mm256_max_ps(v0, v1);
	for (; i + 8 <= n; i += 8)
		v0 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(src + i)), v0);
	float tmp[8];
	_mm256_storeu_ps(tmp, v0);
	float mx = tmp[0];
	for (int k = 1; k < 8; k++) if (tmp[k] > mx) mx = tmp[k];
	for (; i < n; i++)
	{
		const float a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	return mx;
}

static void f64_to_f16_scaled(const double *src, uint16_t *dst, size_t n, float &scale_out)
{
	static const bool has_avx512_f16 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
	static const bool has_avx2_f16 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
	double mx = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const double a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	if (mx <= 0.0 || !std::isfinite(mx))
	{
		scale_out = 1.0f;
		std::memset(dst, 0, n * sizeof(uint16_t));
		return;
	}
	scale_out = (float)(mx / 32768.0);
	const double inv_scale = 32768.0 / mx;
	if (has_avx512_f16) f64_to_f16_avx512(src, dst, n, inv_scale);
	else if (has_avx2_f16) f64_to_f16_avx2(src, dst, n, inv_scale);
	else for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16_scalar((float)(src[i] * inv_scale));
}

static void f32_to_f16_scaled(const float *src, uint16_t *dst, size_t n, float post_scale, float &scale_out)
{
	static const bool has_avx512_f16 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
	static const bool has_avx2_f16 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
	float mx = 0.0f;
	for (size_t i = 0; i < n; i++)
	{
		const float a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	if (mx <= 0.0f || !std::isfinite(mx))
	{
		scale_out = 1.0f;
		std::memset(dst, 0, n * sizeof(uint16_t));
		return;
	}
	scale_out = (mx / 32768.0f) * post_scale;
	const float inv_scale = 32768.0f / mx;
	if (has_avx512_f16) f32_to_f16_avx512(src, dst, n, inv_scale);
	else if (has_avx2_f16) f32_to_f16_avx2(src, dst, n, inv_scale);
	else for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16_scalar(src[i] * inv_scale);
}

static void f16_to_f64_scaled(const uint16_t *src, double *dst, size_t n, double mult)
{
	static const bool has_avx512_f16 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
	static const bool has_avx2_f16 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
	if (has_avx512_f16) f16_to_f64_avx512(src, dst, n, mult);
	else if (has_avx2_f16) f16_to_f64_avx2(src, dst, n, mult);
	else for (size_t i = 0; i < n; i++) dst[i] = (double)f16_to_f32_scalar(src[i]) * mult;
}

static void f32_to_f64_scaled(const float *src, double *dst, size_t n, double mult)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) f32_to_f64_avx512(src, dst, n, mult);
	else if (has_avx2) f32_to_f64_avx2(src, dst, n, mult);
	else for (size_t i = 0; i < n; i++) dst[i] = (double)src[i] * mult;
}

static void f32_to_f64_fast(const float *src, double *dst, size_t n)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) f32_to_f64_unscaled_avx512(src, dst, n);
	else if (has_avx2) f32_to_f64_unscaled_avx2(src, dst, n);
	else for (size_t i = 0; i < n; i++) dst[i] = (double)src[i];
}

static void f64_to_f32_fast(const double *src, float *dst, size_t n)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) f64_to_f32_avx512(src, dst, n);
	else if (has_avx2) f64_to_f32_avx2(src, dst, n);
	else for (size_t i = 0; i < n; i++) dst[i] = (float)src[i];
}

static void f32_scale_fast(const float *src, float *dst, size_t n, float scale)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) f32_scale_avx512(src, dst, n, scale);
	else if (has_avx2) f32_scale_avx2(src, dst, n, scale);
	else for (size_t i = 0; i < n; i++) dst[i] = src[i] * scale;
}

static bool shm_use_fp16()
{
	static const bool on = [] {
		const char *e = getenv("TT_RELION_PREP_CACHE_FP16");
		return !(e && e[0] == '0');
	}();
	return on;
}

std::mutex g_shm_mu;
std::atomic<ShmCache *> g_shm_ptr{nullptr};
bool g_shm_attempted = false;

const char *shm_cache_path()
{
	static const char *p = [] {
		const char *e = getenv("TT_RELION_PREP_CACHE_SHM");
		return (e && e[0] != '\0') ? e : nullptr;
	}();
	return p;
}

ShmCache *get_shm_cache(int n)
{
	ShmCache *cur = g_shm_ptr.load(std::memory_order_acquire);
	if (cur) return cur;
	const char *path = shm_cache_path();
	if (!path || n <= 0) return nullptr;
	std::lock_guard<std::mutex> lk(g_shm_mu);
	cur = g_shm_ptr.load(std::memory_order_relaxed);
	if (cur) return cur;
	if (g_shm_attempted) return nullptr;
	g_shm_attempted = true;

	const bool use_fp16 = shm_use_fp16();
	const size_t elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);
	const size_t nf = 2UL * (size_t)n * (size_t)(n / 2 + 1);
	const size_t np = (size_t)(n / 2 + 1);
	const size_t nctf = 0UL; // CTFRead2D is <0.8% CPU; omit CTF from SHM to fit 100% of particles
	const size_t off_fn = sizeof(ShmSlotHdr);
	const size_t off_fi = off_fn + nf * elem_bytes;
	const size_t off_pw = (off_fi + nf * elem_bytes + 7UL) & ~7UL;
	const size_t off_ctf = 0UL;
	const size_t slot_bytes = (off_pw + np * sizeof(double) + 63UL) & ~63UL;
	const size_t max_slots = cache_limit_bytes() / slot_bytes;
	if (max_slots == 0) return nullptr;
	const size_t total_bytes = max_slots * slot_bytes;

	int fd = open(path, O_RDWR | O_CREAT, 0600);
	if (fd < 0) return nullptr;
	struct stat st;
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < total_bytes)
	{
		if (ftruncate(fd, (off_t)total_bytes) != 0) { close(fd); return nullptr; }
	}
	void *p = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (p == MAP_FAILED) return nullptr;

	ShmCache *sc = new ShmCache();
	sc->base = (char *)p;
	sc->total_bytes = total_bytes;
	sc->slot_bytes = slot_bytes;
	sc->max_slots = max_slots;
	sc->n = n;
	sc->use_fp16 = use_fp16;
	sc->nf = nf;
	sc->np = np;
	sc->nctf = nctf;
	sc->off_fn = off_fn;
	sc->off_fi = off_fi;
	sc->off_pw = off_pw;
	sc->off_ctf = off_ctf;
	g_shm_ptr.store(sc, std::memory_order_release);
	return sc;
}
}

bool cache_can_store(long part_id, int n)
{
	if (!cache_enabled()) return false;
	if (ShmCache *sc = get_shm_cache(n))
		return part_id >= 0 && (size_t)part_id < sc->max_slots && n == sc->n;
	return g_cache_bytes.load(std::memory_order_relaxed) < cache_limit_bytes();
}

bool cache_lookup_img_f64(long part_id, int dx, int dy, int cur, int n, float normcorr,
                          double *fnomask_out, double *fimg_out,
                          double *power_out, double &highres_xi2_out)
{
	if (ShmCache *sc = get_shm_cache(n))
	{
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n != sc->n) return false;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s1 = hdr->img_seq.load(std::memory_order_acquire);
		if (s1 == 0 || (s1 & 1UL)) return false;
		if (hdr->dx != dx || hdr->dy != dy || hdr->n != n) return false;
		if (!fnomask_out || !fimg_out)
		{
			std::atomic_thread_fence(std::memory_order_acquire);
			return hdr->img_seq.load(std::memory_order_relaxed) == s1;
		}
		const int ix = n / 2 + 1, ox = cur / 2 + 1;
		const double nc = (double)normcorr;
		if (sc->use_fp16)
		{
			const double fn_mult = (double)hdr->fn_scale * nc;
			const double fi_mult = (double)hdr->fi_scale * nc;
			const uint16_t *fn = reinterpret_cast<const uint16_t *>(sp + sc->off_fn);
			const uint16_t *fi = reinterpret_cast<const uint16_t *>(sp + sc->off_fi);
			if (cur == n)
			{
				const size_t total = 2UL * (size_t)n * (size_t)ix;
				f16_to_f64_scaled(fn, fnomask_out, total, fn_mult);
				f16_to_f64_scaled(fi, fimg_out, total, fi_mult);
			}
			else
			{
				for (int i = 0; i < cur; i++)
				{
					const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
					const size_t drow = 2UL * (size_t)i * (size_t)ox;
					const size_t cnt = 2UL * (size_t)ox;
					f16_to_f64_scaled(fn + srow, fnomask_out + drow, cnt, fn_mult);
					f16_to_f64_scaled(fi + srow, fimg_out + drow, cnt, fi_mult);
				}
			}
		}
		else
		{
			const float *fn = reinterpret_cast<const float *>(sp + sc->off_fn);
			const float *fi = reinterpret_cast<const float *>(sp + sc->off_fi);
			if (cur == n)
			{
				const size_t total = 2UL * (size_t)n * (size_t)ix;
				f32_to_f64_scaled(fn, fnomask_out, total, nc);
				f32_to_f64_scaled(fi, fimg_out, total, nc);
			}
			else
			{
				for (int i = 0; i < cur; i++)
				{
					const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
					const size_t drow = 2UL * (size_t)i * (size_t)ox;
					const size_t cnt = 2UL * (size_t)ox;
					f32_to_f64_scaled(fn + srow, fnomask_out + drow, cnt, nc);
					f32_to_f64_scaled(fi + srow, fimg_out + drow, cnt, nc);
				}
			}
		}
		if (cur < n && power_out)
		{
			const double nc2 = nc * nc;
			const int np = (int)sc->np;
			const double *pw = reinterpret_cast<const double *>(sp + sc->off_pw);
			#pragma omp simd
			for (int i = 0; i < np; i++) power_out[i] = pw[i] * nc2;
			double high = 0.0;
			const int first = cur / 2 + 1;
			for (int s = first; s < np; s++) high += pw[s];
			highres_xi2_out = high * nc2;
		}
		else
		{
			highres_xi2_out = 0.0;
		}
		std::atomic_thread_fence(std::memory_order_acquire);
		return hdr->img_seq.load(std::memory_order_relaxed) == s1;
	}
	auto &sh = g_img_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	if (it == sh.map.end()) return false;
	const auto &e = it->second;
	if (e.dx != dx || e.dy != dy || e.n != n) return false;
	if (!fnomask_out || !fimg_out) return true;
	const int ix = n / 2 + 1, ox = cur / 2 + 1;
	const double nc = (double)normcorr;
	const float *fn = e.fnomask.data(), *fi = e.fimg.data();
	if (cur == n)
	{
		const size_t total = 2UL * (size_t)n * (size_t)ix;
		f32_to_f64_scaled(fn, fnomask_out, total, nc);
		f32_to_f64_scaled(fi, fimg_out, total, nc);
	}
	else
	{
		for (int i = 0; i < cur; i++)
		{
			const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
			const size_t drow = 2UL * (size_t)i * (size_t)ox;
			const size_t cnt = 2UL * (size_t)ox;
			f32_to_f64_scaled(fn + srow, fnomask_out + drow, cnt, nc);
			f32_to_f64_scaled(fi + srow, fimg_out + drow, cnt, nc);
		}
	}
	if (cur < n && power_out)
	{
		const double nc2 = nc * nc;
		const int np = (int)e.power.size();
		const double *pw = e.power.data();
		#pragma omp simd
		for (int i = 0; i < np; i++) power_out[i] = pw[i] * nc2;
		double high = 0.0;
		const int first = cur / 2 + 1;
		for (int s = first; s < np; s++) high += pw[s];
		highres_xi2_out = high * nc2;
	}
	else
	{
		highres_xi2_out = 0.0;
	}
	return true;
}

void cache_store_img_f64_full(long part_id, int dx, int dy, int n,
                              const double *fnomask_full_f64,
                              const float *fouriers_full_f32, float scale,
                              const double *power_full_f64)
{
	if (ShmCache *sc = get_shm_cache(n))
	{
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n != sc->n) return;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s = hdr->img_seq.load(std::memory_order_relaxed);
		if (s & 1UL) return;
		if (!hdr->img_seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
		hdr->dx = dx; hdr->dy = dy; hdr->n = n;
		double *pw = reinterpret_cast<double *>(sp + sc->off_pw);
		const size_t nf = sc->nf;
		if (sc->use_fp16)
		{
			uint16_t *fn = reinterpret_cast<uint16_t *>(sp + sc->off_fn);
			uint16_t *fi = reinterpret_cast<uint16_t *>(sp + sc->off_fi);
			float fn_s = 1.0f, fi_s = 1.0f;
			f64_to_f16_scaled(fnomask_full_f64, fn, nf, fn_s);
			f32_to_f16_scaled(fouriers_full_f32, fi, nf, scale, fi_s);
			hdr->fn_scale = fn_s;
			hdr->fi_scale = fi_s;
		}
		else
		{
			float *fn = reinterpret_cast<float *>(sp + sc->off_fn);
			float *fi = reinterpret_cast<float *>(sp + sc->off_fi);
			hdr->fn_scale = 1.0f;
			hdr->fi_scale = 1.0f;
			f64_to_f32_fast(fnomask_full_f64, fn, nf);
			f32_scale_fast(fouriers_full_f32, fi, nf, scale);
		}
		std::memcpy(pw, power_full_f64, sc->np * sizeof(double));
		hdr->img_seq.store(s + 2UL, std::memory_order_release);
		return;
	}
	const size_t nf = 2UL * (size_t)n * (size_t)(n / 2 + 1);
	const size_t np = (size_t)(n / 2 + 1);
	const size_t need = 2UL * nf * sizeof(float) + np * sizeof(double) + sizeof(ImgCacheEntry);
	auto &sh = g_img_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	const size_t old_b = (it != sh.map.end()) ? it->second.bytes() : 0UL;
	if (need > old_b && g_cache_bytes.load(std::memory_order_relaxed) + (need - old_b) > cache_limit_bytes())
		return;
	auto &e = sh.map[part_id];
	e.dx = dx; e.dy = dy; e.n = n;
	e.fnomask.resize(nf);
	e.fimg.resize(nf);
	float *fn = e.fnomask.data(), *fi = e.fimg.data();
	f64_to_f32_fast(fnomask_full_f64, fn, nf);
	f32_scale_fast(fouriers_full_f32, fi, nf, scale);
	e.power.assign(power_full_f64, power_full_f64 + np);
	if (need >= old_b) g_cache_bytes.fetch_add(need - old_b, std::memory_order_relaxed);
	else g_cache_bytes.fetch_sub(old_b - need, std::memory_order_relaxed);
}

void cache_store_img_f64_both(long part_id, int dx, int dy, int n,
                              const double *fnomask_full_f64,
                              const double *fimg_full_f64,
                              const double *power_full_f64)
{
	if (ShmCache *sc = get_shm_cache(n))
	{
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n != sc->n) return;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s = hdr->img_seq.load(std::memory_order_relaxed);
		if (s & 1UL) return;
		if (!hdr->img_seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
		hdr->dx = dx; hdr->dy = dy; hdr->n = n;
		double *pw = reinterpret_cast<double *>(sp + sc->off_pw);
		const size_t nf = sc->nf;
		if (sc->use_fp16)
		{
			uint16_t *fn = reinterpret_cast<uint16_t *>(sp + sc->off_fn);
			uint16_t *fi = reinterpret_cast<uint16_t *>(sp + sc->off_fi);
			float fn_s = 1.0f, fi_s = 1.0f;
			f64_to_f16_scaled(fnomask_full_f64, fn, nf, fn_s);
			f64_to_f16_scaled(fimg_full_f64, fi, nf, fi_s);
			hdr->fn_scale = fn_s;
			hdr->fi_scale = fi_s;
		}
		else
		{
			float *fn = reinterpret_cast<float *>(sp + sc->off_fn);
			float *fi = reinterpret_cast<float *>(sp + sc->off_fi);
			hdr->fn_scale = 1.0f;
			hdr->fi_scale = 1.0f;
			#pragma omp simd
			for (size_t i = 0; i < nf; i++) fn[i] = (float)fnomask_full_f64[i];
			#pragma omp simd
			for (size_t i = 0; i < nf; i++) fi[i] = (float)fimg_full_f64[i];
		}
		std::memcpy(pw, power_full_f64, sc->np * sizeof(double));
		hdr->img_seq.store(s + 2UL, std::memory_order_release);
		return;
	}
	const size_t nf = 2UL * (size_t)n * (size_t)(n / 2 + 1);
	const size_t np = (size_t)(n / 2 + 1);
	const size_t need = 2UL * nf * sizeof(float) + np * sizeof(double) + sizeof(ImgCacheEntry);
	auto &sh = g_img_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	const size_t old_b = (it != sh.map.end()) ? it->second.bytes() : 0UL;
	if (need > old_b && g_cache_bytes.load(std::memory_order_relaxed) + (need - old_b) > cache_limit_bytes())
		return;
	auto &e = sh.map[part_id];
	e.dx = dx; e.dy = dy; e.n = n;
	e.fnomask.resize(nf);
	e.fimg.resize(nf);
	float *fn = e.fnomask.data(), *fi = e.fimg.data();
	#pragma omp simd
	for (size_t i = 0; i < nf; i++) fn[i] = (float)fnomask_full_f64[i];
	#pragma omp simd
	for (size_t i = 0; i < nf; i++) fi[i] = (float)fimg_full_f64[i];
	e.power.assign(power_full_f64, power_full_f64 + np);
	if (need >= old_b) g_cache_bytes.fetch_add(need - old_b, std::memory_order_relaxed);
	else g_cache_bytes.fetch_sub(old_b - need, std::memory_order_relaxed);
}

bool cache_lookup_ctf(long part_id, int ydim, int xdim, double *ctf_out)
{
	if (ShmCache *sc = g_shm_ptr.load(std::memory_order_acquire))
	{
		const size_t n = (size_t)ydim * (size_t)xdim;
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n > sc->nctf) return false;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s1 = hdr->ctf_seq.load(std::memory_order_acquire);
		if (s1 == 0 || (s1 & 1UL)) return false;
		if (hdr->ctf_ydim != ydim || hdr->ctf_xdim != xdim) return false;
		const float *src = reinterpret_cast<const float *>(sp + sc->off_ctf);
		f32_to_f64_fast(src, ctf_out, n);
		std::atomic_thread_fence(std::memory_order_acquire);
		return hdr->ctf_seq.load(std::memory_order_relaxed) == s1;
	}
	auto &sh = g_ctf_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	if (it == sh.map.end()) return false;
	const auto &e = it->second;
	if (e.ydim != ydim || e.xdim != xdim) return false;
	const size_t n = e.ctf.size();
	const float *src = e.ctf.data();
	f32_to_f64_fast(src, ctf_out, n);
	return true;
}

void cache_store_ctf(long part_id, int ydim, int xdim, const double *ctf_in)
{
	if (ShmCache *sc = g_shm_ptr.load(std::memory_order_acquire))
	{
		const size_t n = (size_t)ydim * (size_t)xdim;
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n > sc->nctf) return;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s = hdr->ctf_seq.load(std::memory_order_relaxed);
		if (s & 1UL) return;
		if (!hdr->ctf_seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
		hdr->ctf_ydim = ydim; hdr->ctf_xdim = xdim;
		float *dst = reinterpret_cast<float *>(sp + sc->off_ctf);
		f64_to_f32_fast(ctf_in, dst, n);
		hdr->ctf_seq.store(s + 2UL, std::memory_order_release);
		return;
	}
	const size_t n = (size_t)ydim * (size_t)xdim;
	const size_t need = n * sizeof(float) + sizeof(CtfCacheEntry);
	auto &sh = g_ctf_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	const size_t old_b = (it != sh.map.end()) ? it->second.bytes() : 0UL;
	if (need > old_b && g_cache_bytes.load(std::memory_order_relaxed) + (need - old_b) > cache_limit_bytes())
		return;
	auto &e = sh.map[part_id];
	e.ydim = ydim; e.xdim = xdim;
	e.ctf.resize(n);
	float *dst = e.ctf.data();
	f64_to_f32_fast(ctf_in, dst, n);
	if (need >= old_b) g_cache_bytes.fetch_add(need - old_b, std::memory_order_relaxed);
	else g_cache_bytes.fetch_sub(old_b - need, std::memory_order_relaxed);
}

namespace
{
__attribute__((target("avx512f")))
void trans2_pack_avx512(const double *fimg_reim, const double *ctf,
                        float *dst_re, float *dst_im, size_t n,
                        float inv_scale, bool do_ctf_div)
{
	const __m512i idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
	const __m512i idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
	const __m512d v_inv = _mm512_set1_pd((double)inv_scale);
	const __m512d v_eps = _mm512_set1_pd(1e-8);
	const __m512d v_sign = _mm512_set1_pd(-0.0);
	size_t i = 0;
	if (!do_ctf_div)
	{
		for (; i + 8 <= n; i += 8)
		{
			__m512d a = _mm512_loadu_pd(fimg_reim + 2 * i);
			__m512d b = _mm512_loadu_pd(fimg_reim + 2 * i + 8);
			__m512d re = _mm512_permutex2var_pd(a, idx_re, b);
			__m512d im = _mm512_permutex2var_pd(a, idx_im, b);
			_mm256_storeu_ps(dst_re + i, _mm512_cvtpd_ps(_mm512_mul_pd(re, v_inv)));
			_mm256_storeu_ps(dst_im + i, _mm512_cvtpd_ps(_mm512_mul_pd(im, v_inv)));
		}
	}
	else
	{
		for (; i + 8 <= n; i += 8)
		{
			__m512d a = _mm512_loadu_pd(fimg_reim + 2 * i);
			__m512d b = _mm512_loadu_pd(fimg_reim + 2 * i + 8);
			__m512d re = _mm512_permutex2var_pd(a, idx_re, b);
			__m512d im = _mm512_permutex2var_pd(a, idx_im, b);
			__m512d c = _mm512_loadu_pd(ctf + i);
			__m512d ac = _mm512_castsi512_pd(_mm512_andnot_si512(_mm512_castpd_si512(v_sign), _mm512_castpd_si512(c)));
			__mmask8 m = _mm512_cmp_pd_mask(ac, v_eps, _CMP_GT_OQ);
			__m512d pc = _mm512_mask_div_pd(v_inv, m, v_inv, c);
			pc = _mm512_cvtps_pd(_mm512_cvtpd_ps(pc));
			_mm256_storeu_ps(dst_re + i, _mm512_cvtpd_ps(_mm512_mul_pd(re, pc)));
			_mm256_storeu_ps(dst_im + i, _mm512_cvtpd_ps(_mm512_mul_pd(im, pc)));
		}
	}
	for (; i < n; i++)
	{
		float pc = inv_scale;
		if (do_ctf_div && std::fabs(ctf[i]) > 1e-8)
			pc = (float)((double)pc / ctf[i]);
		dst_re[i] = (float)(fimg_reim[2 * i] * (double)pc);
		dst_im[i] = (float)(fimg_reim[2 * i + 1] * (double)pc);
	}
}

__attribute__((target("avx2")))
void trans2_pack_avx2(const double *fimg_reim, const double *ctf,
                      float *dst_re, float *dst_im, size_t n,
                      float inv_scale, bool do_ctf_div)
{
	const __m256d v_inv = _mm256_set1_pd((double)inv_scale);
	const __m256d v_eps = _mm256_set1_pd(1e-8);
	const __m256d v_sign = _mm256_set1_pd(-0.0);
	size_t i = 0;
	if (!do_ctf_div)
	{
		for (; i + 4 <= n; i += 4)
		{
			__m256d a = _mm256_loadu_pd(fimg_reim + 2 * i);
			__m256d b = _mm256_loadu_pd(fimg_reim + 2 * i + 4);
			__m256d lo = _mm256_unpacklo_pd(a, b);
			__m256d hi = _mm256_unpackhi_pd(a, b);
			__m256d re = _mm256_permute4x64_pd(lo, 0xD8);
			__m256d im = _mm256_permute4x64_pd(hi, 0xD8);
			_mm_storeu_ps(dst_re + i, _mm256_cvtpd_ps(_mm256_mul_pd(re, v_inv)));
			_mm_storeu_ps(dst_im + i, _mm256_cvtpd_ps(_mm256_mul_pd(im, v_inv)));
		}
	}
	else
	{
		for (; i + 4 <= n; i += 4)
		{
			__m256d a = _mm256_loadu_pd(fimg_reim + 2 * i);
			__m256d b = _mm256_loadu_pd(fimg_reim + 2 * i + 4);
			__m256d lo = _mm256_unpacklo_pd(a, b);
			__m256d hi = _mm256_unpackhi_pd(a, b);
			__m256d re = _mm256_permute4x64_pd(lo, 0xD8);
			__m256d im = _mm256_permute4x64_pd(hi, 0xD8);
			__m256d c = _mm256_loadu_pd(ctf + i);
			__m256d ac = _mm256_andnot_pd(v_sign, c);
			__m256d m = _mm256_cmp_pd(ac, v_eps, _CMP_GT_OQ);
			__m256d div = _mm256_div_pd(v_inv, c);
			__m256d pc = _mm256_blendv_pd(v_inv, div, m);
			pc = _mm256_cvtps_pd(_mm256_cvtpd_ps(pc));
			_mm_storeu_ps(dst_re + i, _mm256_cvtpd_ps(_mm256_mul_pd(re, pc)));
			_mm_storeu_ps(dst_im + i, _mm256_cvtpd_ps(_mm256_mul_pd(im, pc)));
		}
	}
	for (; i < n; i++)
	{
		float pc = inv_scale;
		if (do_ctf_div && std::fabs(ctf[i]) > 1e-8)
			pc = (float)((double)pc / ctf[i]);
		dst_re[i] = (float)(fimg_reim[2 * i] * (double)pc);
		dst_im[i] = (float)(fimg_reim[2 * i + 1] * (double)pc);
	}
}

__attribute__((target("avx512f")))
void trans3_deinterleave_avx512(const double *dm_reim, const double *dn_reim,
                                float *dst_re, float *dst_im,
                                float *dst_nre, float *dst_nim, size_t n)
{
	const __m512i idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
	const __m512i idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d ma = _mm512_loadu_pd(dm_reim + 2 * i);
		__m512d mb = _mm512_loadu_pd(dm_reim + 2 * i + 8);
		_mm256_storeu_ps(dst_re + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(ma, idx_re, mb)));
		_mm256_storeu_ps(dst_im + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(ma, idx_im, mb)));
		__m512d na = _mm512_loadu_pd(dn_reim + 2 * i);
		__m512d nb = _mm512_loadu_pd(dn_reim + 2 * i + 8);
		_mm256_storeu_ps(dst_nre + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(na, idx_re, nb)));
		_mm256_storeu_ps(dst_nim + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(na, idx_im, nb)));
	}
	for (; i < n; i++)
	{
		dst_re[i] = (float)dm_reim[2 * i];
		dst_im[i] = (float)dm_reim[2 * i + 1];
		dst_nre[i] = (float)dn_reim[2 * i];
		dst_nim[i] = (float)dn_reim[2 * i + 1];
	}
}

__attribute__((target("avx2")))
void trans3_deinterleave_avx2(const double *dm_reim, const double *dn_reim,
                              float *dst_re, float *dst_im,
                              float *dst_nre, float *dst_nim, size_t n)
{
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
	{
		__m256d ma = _mm256_loadu_pd(dm_reim + 2 * i);
		__m256d mb = _mm256_loadu_pd(dm_reim + 2 * i + 4);
		_mm_storeu_ps(dst_re + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpacklo_pd(ma, mb), 0xD8)));
		_mm_storeu_ps(dst_im + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpackhi_pd(ma, mb), 0xD8)));
		__m256d na = _mm256_loadu_pd(dn_reim + 2 * i);
		__m256d nb = _mm256_loadu_pd(dn_reim + 2 * i + 4);
		_mm_storeu_ps(dst_nre + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpacklo_pd(na, nb), 0xD8)));
		_mm_storeu_ps(dst_nim + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpackhi_pd(na, nb), 0xD8)));
	}
	for (; i < n; i++)
	{
		dst_re[i] = (float)dm_reim[2 * i];
		dst_im[i] = (float)dm_reim[2 * i + 1];
		dst_nre[i] = (float)dn_reim[2 * i];
		dst_nim[i] = (float)dn_reim[2 * i + 1];
	}
}
}

void window_f64(const float *f, int n, int cur, float scale, double *out)
{
	const int ix = n / 2 + 1, ox = cur / 2 + 1;
	const double sc = (double)scale;
	if (cur == n)
	{
		f32_to_f64_scaled(f, out, 2UL * (size_t)n * (size_t)ix, sc);
		return;
	}
	const size_t cnt = 2UL * (size_t)ox;
	for (int i = 0; i < cur; i++)
	{
		const float *s = f + 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
		double *d = out + 2UL * (size_t)i * (size_t)ox;
		f32_to_f64_scaled(s, d, cnt, sc);
	}
}

namespace
{
struct alignas(64) RawShmSlotHdr
{
	std::atomic<uint64_t> seq;
	int32_t n;
	int32_t pad[13];
};

struct RawShmCache
{
	char *base = nullptr;
	size_t total_bytes = 0;
	size_t slot_bytes = 0;
	size_t max_slots = 0;
	int n = 0;

	char *slot_ptr(long part_id) const { return base + (size_t)part_id * slot_bytes; }
};

const char *raw_shm_path()
{
	static const char *p = [] {
		const char *e = getenv("TT_RELION_RAW_SHM");
		return (e && e[0] != '\0' && e[0] != '0') ? e : nullptr;
	}();
	return p;
}

size_t raw_shm_limit_bytes()
{
	static const size_t lim = [] {
		const char *e = getenv("TT_RELION_RAW_SHM_MB");
		size_t mb = e ? (size_t)strtoull(e, nullptr, 10) : 61440UL;
		return mb * 1024UL * 1024UL;
	}();
	return lim;
}

std::mutex g_raw_shm_mu;
std::atomic<RawShmCache *> g_raw_shm_ptr{nullptr};
bool g_raw_shm_attempted = false;

RawShmCache *get_raw_shm(int n)
{
	RawShmCache *cur = g_raw_shm_ptr.load(std::memory_order_acquire);
	if (cur) return cur;
	const char *path = raw_shm_path();
	if (!path || n <= 0) return nullptr;
	std::lock_guard<std::mutex> lk(g_raw_shm_mu);
	cur = g_raw_shm_ptr.load(std::memory_order_relaxed);
	if (cur) return cur;
	if (g_raw_shm_attempted) return nullptr;
	g_raw_shm_attempted = true;

	const size_t npix = (size_t)n * (size_t)n;
	const size_t slot_bytes = (sizeof(RawShmSlotHdr) + npix * sizeof(float) + 63UL) & ~63UL;
	const size_t max_slots = raw_shm_limit_bytes() / slot_bytes;
	if (max_slots == 0) return nullptr;
	const size_t total_bytes = max_slots * slot_bytes;

	int fd = open(path, O_RDWR | O_CREAT, 0600);
	if (fd < 0) return nullptr;
	struct stat st;
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < total_bytes)
	{
		if (ftruncate(fd, (off_t)total_bytes) != 0) { close(fd); return nullptr; }
	}
	void *p = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (p == MAP_FAILED) return nullptr;

	RawShmCache *rc = new RawShmCache();
	rc->base = (char *)p;
	rc->total_bytes = total_bytes;
	rc->slot_bytes = slot_bytes;
	rc->max_slots = max_slots;
	rc->n = n;
	g_raw_shm_ptr.store(rc, std::memory_order_release);
	return rc;
}
}

bool raw_shm_enabled()
{
	return raw_shm_path() != nullptr;
}

const float *raw_shm_get(long part_id, int n)
{
	RawShmCache *rc = get_raw_shm(n);
	if (!rc || part_id < 0 || (size_t)part_id >= rc->max_slots || n != rc->n)
		return nullptr;
	char *sp = rc->slot_ptr(part_id);
	auto *hdr = reinterpret_cast<RawShmSlotHdr *>(sp);
	if (hdr->seq.load(std::memory_order_acquire) != 2UL || hdr->n != n)
		return nullptr;
	return reinterpret_cast<const float *>(sp + sizeof(RawShmSlotHdr));
}

void raw_shm_put(long part_id, int n, const double *src)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	RawShmCache *rc = get_raw_shm(n);
	if (!rc || part_id < 0 || (size_t)part_id >= rc->max_slots || n != rc->n)
		return;
	char *sp = rc->slot_ptr(part_id);
	auto *hdr = reinterpret_cast<RawShmSlotHdr *>(sp);
	uint64_t expected = 0UL;
	if (!hdr->seq.compare_exchange_strong(expected, 1UL, std::memory_order_acquire))
		return;
	float *dst = reinterpret_cast<float *>(sp + sizeof(RawShmSlotHdr));
	const size_t npix = (size_t)n * (size_t)n;
	if (has_avx512) f64_to_f32_avx512(src, dst, npix);
	else if (has_avx2) f64_to_f32_avx2(src, dst, npix);
	else for (size_t i = 0; i < npix; i++) dst[i] = (float)src[i];
	hdr->n = n;
	hdr->seq.store(2UL, std::memory_order_release);
}

void raw_shm_put(long part_id, int n, const float *src)
{
	RawShmCache *rc = get_raw_shm(n);
	if (!rc || part_id < 0 || (size_t)part_id >= rc->max_slots || n != rc->n)
		return;
	char *sp = rc->slot_ptr(part_id);
	auto *hdr = reinterpret_cast<RawShmSlotHdr *>(sp);
	uint64_t expected = 0UL;
	if (!hdr->seq.compare_exchange_strong(expected, 1UL, std::memory_order_acquire))
		return;
	float *dst = reinterpret_cast<float *>(sp + sizeof(RawShmSlotHdr));
	std::memcpy(dst, src, (size_t)n * (size_t)n * sizeof(float));
	hdr->n = n;
	hdr->seq.store(2UL, std::memory_order_release);
}

void trans2_pack(const double *fimg_reim, const double *ctf,
                 float *dst_re, float *dst_im, size_t n,
                 float inv_scale, bool do_ctf_div)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) trans2_pack_avx512(fimg_reim, ctf, dst_re, dst_im, n, inv_scale, do_ctf_div);
	else if (has_avx2) trans2_pack_avx2(fimg_reim, ctf, dst_re, dst_im, n, inv_scale, do_ctf_div);
	else
	{
		for (size_t i = 0; i < n; i++)
		{
			float pc = inv_scale;
			if (do_ctf_div && std::fabs(ctf[i]) > 1e-8)
				pc = (float)((double)pc / ctf[i]);
			dst_re[i] = (float)(fimg_reim[2 * i] * (double)pc);
			dst_im[i] = (float)(fimg_reim[2 * i + 1] * (double)pc);
		}
	}
}

void trans2_pack_circle(const double *fimg_reim, const double *ctf,
                        float *dst_re, float *dst_im,
                        long cur_dim, long cur_x, long old_y, long old_x,
                        float inv_scale, bool do_ctf_div)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	const long R = cur_dim / 2;
	const long R2 = R * R;
	for (long y = 0; y < cur_dim; y++)
	{
		const long dy = (y <= R) ? y : (cur_dim - y);
		const long rem = R2 - dy * dy;
		long xlim = (rem >= 0) ? ((long)std::sqrt((double)rem) + 2) : 0;
		if (xlim > cur_x) xlim = cur_x;
		const long sy = (y < R) ? y : (y - cur_dim + old_y);
		const double *rm = fimg_reim + 2L * sy * old_x;
		const long base = y * cur_x;
		const double *rc = do_ctf_div ? (ctf + base) : nullptr;
		if (has_avx512) trans2_pack_avx512(rm, rc, dst_re + base, dst_im + base, (size_t)xlim, inv_scale, do_ctf_div);
		else if (has_avx2) trans2_pack_avx2(rm, rc, dst_re + base, dst_im + base, (size_t)xlim, inv_scale, do_ctf_div);
		else
		{
			for (long i = 0; i < xlim; i++)
			{
				float pc = inv_scale;
				if (do_ctf_div && std::fabs(rc[i]) > 1e-8)
					pc = (float)((double)pc / rc[i]);
				dst_re[base + i] = (float)(rm[2 * i] * (double)pc);
				dst_im[base + i] = (float)(rm[2 * i + 1] * (double)pc);
			}
		}
	}
}

#if defined(__x86_64__) && defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f")
static void fast_sort_hist_f32_avx512(
	const float *uptr, size_t n,
	uint32_t *cnt, double *bsum,
	size_t &filtered_size, float &max_val, size_t &max_idx)
{
	const __m512 vzero = _mm512_setzero_ps();
	max_val = uptr[0];
	max_idx = 0;
	__m512 vmax = _mm512_set1_ps(max_val);
	size_t fsz = 0;
	const size_t n16 = n & ~(size_t)15;
	size_t i = 0;
	for (; i < n16; i += 16)
	{
		__m512 vv = _mm512_loadu_ps(uptr + i);
		__mmask16 m_pos = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ);
		__mmask16 m_gt = _mm512_cmp_ps_mask(vv, vmax, _CMP_GT_OQ);
		if (__builtin_expect(m_gt != 0, 0))
		{
			uint32_t mg = (uint32_t)m_gt;
			while (mg)
			{
				int lane = __builtin_ctz(mg);
				mg &= mg - 1;
				float v = uptr[i + (size_t)lane];
				if (v > max_val) { max_val = v; max_idx = i + (size_t)lane; }
			}
			vmax = _mm512_set1_ps(max_val);
		}
		if (m_pos)
		{
			uint32_t mp = (uint32_t)m_pos;
			fsz += (size_t)__builtin_popcount(mp);
			while (mp)
			{
				int lane = __builtin_ctz(mp);
				mp &= mp - 1;
				float v = uptr[i + (size_t)lane];
				uint32_t bits;
				std::memcpy(&bits, &v, 4);
				uint32_t b = bits >> 20;
				cnt[b]++;
				bsum[b] += (double)v;
			}
		}
	}
	for (; i < n; ++i)
	{
		float v = uptr[i];
		if (v > max_val) { max_val = v; max_idx = i; }
		if (v > 0.0f)
		{
			uint32_t bits;
			std::memcpy(&bits, &v, 4);
			uint32_t b = bits >> 20;
			cnt[b]++;
			bsum[b] += (double)v;
			fsz++;
		}
	}
	filtered_size = fsz;
}

static size_t fast_sort_collect_f32_avx512(
	const float *uptr, size_t n, uint32_t sb, float *out)
{
	const __m512i vsb = _mm512_set1_epi32((int)sb);
	const __m512 vzero = _mm512_setzero_ps();
	const size_t n16 = n & ~(size_t)15;
	size_t k = 0;
	if (sb > 0)
	{
		for (size_t i = 0; i < n16; i += 16)
		{
			__m512i vi = _mm512_loadu_si512((const __m512i *)(uptr + i));
			__mmask16 m = _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(vi, 20), vsb);
			if (__builtin_expect(m != 0, 0))
			{
				_mm512_mask_compressstoreu_ps(out + k, m, _mm512_castsi512_ps(vi));
				k += (size_t)__builtin_popcount((uint32_t)m);
			}
		}
	}
	else
	{
		for (size_t i = 0; i < n16; i += 16)
		{
			__m512 vv = _mm512_loadu_ps(uptr + i);
			__m512i vi = _mm512_castps_si512(vv);
			__mmask16 m = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ)
			            & _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(vi, 20), vsb);
			if (__builtin_expect(m != 0, 0))
			{
				_mm512_mask_compressstoreu_ps(out + k, m, vv);
				k += (size_t)__builtin_popcount((uint32_t)m);
			}
		}
	}
	for (size_t i = n16; i < n; ++i)
	{
		float v = uptr[i];
		if (v > 0.0f)
		{
			uint32_t bits;
			std::memcpy(&bits, &v, 4);
			if ((bits >> 20) == sb) out[k++] = v;
		}
	}
	return k;
}
#pragma GCC pop_options
#endif

void fast_sort_hist_f32(const float *uptr, size_t n,
                        uint32_t *cnt, double *bsum,
                        size_t &filtered_size, float &max_val, size_t &max_idx)
{
	if (n == 0) { filtered_size = 0; max_val = 0.0f; max_idx = 0; return; }
#if defined(__x86_64__) && defined(__GNUC__)
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	if (has_avx512)
	{
		fast_sort_hist_f32_avx512(uptr, n, cnt, bsum, filtered_size, max_val, max_idx);
		return;
	}
#endif
	size_t fsz = 0;
	max_val = uptr[0];
	max_idx = 0;
	for (size_t i = 0; i < n; ++i)
	{
		float v = uptr[i];
		if (v > max_val) { max_val = v; max_idx = i; }
		if (v > 0.0f)
		{
			uint32_t bits;
			std::memcpy(&bits, &v, 4);
			uint32_t b = bits >> 20;
			cnt[b]++;
			bsum[b] += (double)v;
			fsz++;
		}
	}
	filtered_size = fsz;
}

size_t fast_sort_collect_f32(const float *uptr, size_t n, uint32_t sb, float *out)
{
#if defined(__x86_64__) && defined(__GNUC__)
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	if (has_avx512)
		return fast_sort_collect_f32_avx512(uptr, n, sb, out);
#endif
	size_t k = 0;
	for (size_t i = 0; i < n; ++i)
	{
		float v = uptr[i];
		if (v > 0.0f)
		{
			uint32_t bits;
			std::memcpy(&bits, &v, 4);
			if ((bits >> 20) == sb) out[k++] = v;
		}
	}
	return k;
}

void trans3_deinterleave(const double *dm_reim, const double *dn_reim,
                         float *dst_re, float *dst_im,
                         float *dst_nre, float *dst_nim, size_t n)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) trans3_deinterleave_avx512(dm_reim, dn_reim, dst_re, dst_im, dst_nre, dst_nim, n);
	else if (has_avx2) trans3_deinterleave_avx2(dm_reim, dn_reim, dst_re, dst_im, dst_nre, dst_nim, n);
	else
	{
		for (size_t i = 0; i < n; i++)
		{
			dst_re[i] = (float)dm_reim[2 * i];
			dst_im[i] = (float)dm_reim[2 * i + 1];
			dst_nre[i] = (float)dn_reim[2 * i];
			dst_nim[i] = (float)dn_reim[2 * i + 1];
		}
	}
}

void trans3_deinterleave_circle(const double *dm_reim, const double *dn_reim,
                                float *dst_re, float *dst_im,
                                float *dst_nre, float *dst_nim,
                                long cur_dim, long cur_x, long old_y, long old_x)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	const long R = cur_dim / 2;
	const long R2 = R * R;
	for (long y = 0; y < cur_dim; y++)
	{
		const long dy = (y <= R) ? y : (cur_dim - y);
		const long rem = R2 - dy * dy;
		long xlim = (rem >= 0) ? ((long)std::sqrt((double)rem) + 2) : 0;
		if (xlim > cur_x) xlim = cur_x;
		const long sy = (y < R) ? y : (y - cur_dim + old_y);
		const double *rm = dm_reim + 2L * sy * old_x;
		const double *rn = dn_reim + 2L * sy * old_x;
		const long base = y * cur_x;
		if (has_avx512) trans3_deinterleave_avx512(rm, rn, dst_re + base, dst_im + base, dst_nre + base, dst_nim + base, (size_t)xlim);
		else if (has_avx2) trans3_deinterleave_avx2(rm, rn, dst_re + base, dst_im + base, dst_nre + base, dst_nim + base, (size_t)xlim);
		else
		{
			for (long i = 0; i < xlim; i++)
			{
				dst_re[base + i] = (float)rm[2 * i];
				dst_im[base + i] = (float)rm[2 * i + 1];
				dst_nre[base + i] = (float)rn[2 * i];
				dst_nim[base + i] = (float)rn[2 * i + 1];
			}
		}
	}
}

namespace
{
struct alignas(64) PowerSlotHdr
{
	std::atomic<uint64_t> seq;
	int32_t dx;
	int32_t dy;
	int32_t n;
	uint32_t rad_bits;
	uint32_t edge_bits;
	uint32_t pad[9];
};

struct PowerChunk
{
	int n = 0;
	int ix = 0;
	size_t stride = 0;
	std::vector<char> buf;

	explicit PowerChunk(int box_n)
	{
		n = box_n;
		ix = box_n / 2 + 1;
		stride = (sizeof(PowerSlotHdr) + (size_t)ix * sizeof(double) + 63UL) & ~63UL;
		buf.assign(1024UL * stride, 0);
	}

	char *slot(size_t idx) { return buf.data() + idx * stride; }
};

constexpr size_t POWER_CHUNK_SHIFT = 10;
constexpr size_t POWER_CHUNK_MASK = (1UL << POWER_CHUNK_SHIFT) - 1UL;
constexpr size_t POWER_MAX_CHUNKS = 2048; // up to 2,097,152 particles

std::atomic<PowerChunk *> g_power_chunks[POWER_MAX_CHUNKS];
std::mutex g_power_chunk_mu;

bool power_cache_enabled()
{
	static const bool on = [] {
		const char *e = getenv("TT_RELION_POWER_CACHE");
		return !(e && e[0] == '0' && e[1] == '\0');
	}();
	return on;
}

inline uint32_t f32_bits(float v)
{
	uint32_t u = 0;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

PowerChunk *get_power_chunk(size_t ci, int n, bool create)
{
	if (ci >= POWER_MAX_CHUNKS || n <= 0) return nullptr;
	PowerChunk *c = g_power_chunks[ci].load(std::memory_order_acquire);
	if (c || !create) return c;
	std::lock_guard<std::mutex> lk(g_power_chunk_mu);
	c = g_power_chunks[ci].load(std::memory_order_relaxed);
	if (!c)
	{
		c = new PowerChunk(n);
		g_power_chunks[ci].store(c, std::memory_order_release);
	}
	return c;
}
}

bool power_cache_lookup(long part_id, int dx, int dy, const Tables &t,
                        float normcorr_val, int first, double *spectrum_out, double &high_out)
{
	if (!power_cache_enabled() || part_id < 0 || !spectrum_out) return false;
	const size_t ci = (size_t)part_id >> POWER_CHUNK_SHIFT;
	const size_t si = (size_t)part_id & POWER_CHUNK_MASK;
	PowerChunk *c = get_power_chunk(ci, t.n, false);
	if (!c || c->n != t.n) return false;
	char *sp = c->slot(si);
	auto *hdr = reinterpret_cast<PowerSlotHdr *>(sp);
	const uint64_t s1 = hdr->seq.load(std::memory_order_acquire);
	if (s1 == 0UL || (s1 & 1UL)) return false;
	const uint32_t rb = f32_bits(t.radius), eb = f32_bits(t.edge);
	if (hdr->dx != dx || hdr->dy != dy || hdr->n != t.n || hdr->rad_bits != rb || hdr->edge_bits != eb)
		return false;
	const int ix = c->ix;
	const double *src = reinterpret_cast<const double *>(sp + sizeof(PowerSlotHdr));
	const double nc = (double)normcorr_val;
	const double nc2 = nc * nc;
	double high = 0.0;
	for (int s = 0; s < ix; s++)
	{
		const double ps = src[s] * nc2;
		spectrum_out[s] = ps;
		if (s >= first) high += ps;
	}
	std::atomic_thread_fence(std::memory_order_acquire);
	const uint64_t s2 = hdr->seq.load(std::memory_order_relaxed);
	if (s1 != s2) return false;
	high_out = high;
	return true;
}

void power_cache_store(long part_id, int dx, int dy, const Tables &t,
                       float normcorr_val, const double *spectrum_in)
{
	if (!power_cache_enabled() || part_id < 0 || !spectrum_in || normcorr_val == 0.0f) return;
	const size_t ci = (size_t)part_id >> POWER_CHUNK_SHIFT;
	const size_t si = (size_t)part_id & POWER_CHUNK_MASK;
	PowerChunk *c = get_power_chunk(ci, t.n, true);
	if (!c || c->n != t.n) return;
	char *sp = c->slot(si);
	auto *hdr = reinterpret_cast<PowerSlotHdr *>(sp);
	uint64_t s = hdr->seq.load(std::memory_order_relaxed);
	if (s & 1UL) return;
	if (!hdr->seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
	hdr->dx = dx;
	hdr->dy = dy;
	hdr->n = t.n;
	hdr->rad_bits = f32_bits(t.radius);
	hdr->edge_bits = f32_bits(t.edge);
	const int ix = c->ix;
	double *dst = reinterpret_cast<double *>(sp + sizeof(PowerSlotHdr));
	const double nc = (double)normcorr_val;
	const double inv_nc2 = 1.0 / (nc * nc);
	for (int i = 0; i < ix; i++) dst[i] = spectrum_in[i] * inv_nc2;
	hdr->seq.store(s + 2UL, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// Fast AVX-512 360x360 R2C 2D FFT + zero-center span-masked shift/mask path
// ---------------------------------------------------------------------------
namespace
{
struct Fft360Tables
{
	float w180_5_re[4][4], w180_5_im[4][4];
	float w180_3a_re[2][20], w180_3a_im[2][20];
	float w180_3b_re[2][60], w180_3b_im[2][60];
	float wr2c_re[91], wr2c_im[91];
	float w360_5_re[4][8], w360_5_im[4][8];
	float w360_3a_re[2][40], w360_3a_im[2][40];
	float w360_3b_re[2][120], w360_3b_im[2][120];

	Fft360Tables()
	{
		static constexpr double PI = 3.141592653589793238462643383279502884;
		for (int j = 1; j <= 4; j++)
			for (int k = 0; k < 4; k++) { double a = -2.0 * PI * j * k / 20.0; w180_5_re[j - 1][k] = (float)std::cos(a); w180_5_im[j - 1][k] = (float)std::sin(a); }
		for (int j = 1; j <= 2; j++)
			for (int k = 0; k < 20; k++) { double a = -2.0 * PI * j * k / 60.0; w180_3a_re[j - 1][k] = (float)std::cos(a); w180_3a_im[j - 1][k] = (float)std::sin(a); }
		for (int j = 1; j <= 2; j++)
			for (int k = 0; k < 60; k++) { double a = -2.0 * PI * j * k / 180.0; w180_3b_re[j - 1][k] = (float)std::cos(a); w180_3b_im[j - 1][k] = (float)std::sin(a); }
		for (int k = 0; k <= 90; k++) { double a = -2.0 * PI * k / 360.0; wr2c_re[k] = (float)std::cos(a); wr2c_im[k] = (float)std::sin(a); }
		for (int j = 1; j <= 4; j++)
			for (int k = 0; k < 8; k++) { double a = -2.0 * PI * j * k / 40.0; w360_5_re[j - 1][k] = (float)std::cos(a); w360_5_im[j - 1][k] = (float)std::sin(a); }
		for (int j = 1; j <= 2; j++)
			for (int k = 0; k < 40; k++) { double a = -2.0 * PI * j * k / 120.0; w360_3a_re[j - 1][k] = (float)std::cos(a); w360_3a_im[j - 1][k] = (float)std::sin(a); }
		for (int j = 1; j <= 2; j++)
			for (int k = 0; k < 120; k++) { double a = -2.0 * PI * j * k / 360.0; w360_3b_re[j - 1][k] = (float)std::cos(a); w360_3b_im[j - 1][k] = (float)std::sin(a); }
	}
};

static const Fft360Tables g_fft360_tab;

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline double sum_f32_to_f64_avx512(const float *a, int n)
{
	__m512d acc = _mm512_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8)
		acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_loadu_ps(a + i)));
	double s = _mm512_reduce_add_pd(acc);
	for (; i < n; i++) s += (double)a[i];
	return s;
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void fill_f32_avx512(float *dst, int n, float val)
{
	__m512 v = _mm512_set1_ps(val);
	int i = 0;
	for (; i + 16 <= n; i += 16) _mm512_storeu_ps(dst + i, v);
	for (; i < n; i++) dst[i] = val;
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void mask_span_inplace_avx512(float *s, const float *w, float bg, int n)
{
	const __m512 vbg = _mm512_set1_ps(bg);
	int i = 0;
	for (; i + 16 <= n; i += 16)
	{
		__m512 vs = _mm512_loadu_ps(s + i);
		__m512 vw = _mm512_loadu_ps(w + i);
		_mm512_storeu_ps(s + i, _mm512_fmadd_ps(vw, _mm512_sub_ps(vbg, vs), vs));
	}
	for (; i < n; i++) s[i] = s[i] + w[i] * (bg - s[i]);
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void fft_cmul(__m512 ar, __m512 ai, float wr, float wi, __m512 &or_, __m512 &oi)
{
	__m512 vwr = _mm512_set1_ps(wr), vwi = _mm512_set1_ps(wi);
	or_ = _mm512_fmsub_ps(ar, vwr, _mm512_mul_ps(ai, vwi));
	oi  = _mm512_fmadd_ps(ar, vwi, _mm512_mul_ps(ai, vwr));
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void fft_bfly3(
	__m512 x0r, __m512 x0i, __m512 x1r, __m512 x1i, __m512 x2r, __m512 x2i,
	__m512 &y0r, __m512 &y0i, __m512 &y1r, __m512 &y1i, __m512 &y2r, __m512 &y2i)
{
	const __m512 c1 = _mm512_set1_ps(-0.5f);
	const __m512 s1 = _mm512_set1_ps(-0.86602540378443864676f);
	__m512 t1r = _mm512_add_ps(x1r, x2r), t1i = _mm512_add_ps(x1i, x2i);
	__m512 t2r = _mm512_sub_ps(x1r, x2r), t2i = _mm512_sub_ps(x1i, x2i);
	y0r = _mm512_add_ps(x0r, t1r); y0i = _mm512_add_ps(x0i, t1i);
	__m512 m1r = _mm512_fmadd_ps(c1, t1r, x0r), m1i = _mm512_fmadd_ps(c1, t1i, x0i);
	__m512 m2r = _mm512_mul_ps(s1, t2i), m2i = _mm512_mul_ps(s1, t2r);
	y1r = _mm512_sub_ps(m1r, m2r); y1i = _mm512_add_ps(m1i, m2i);
	y2r = _mm512_add_ps(m1r, m2r); y2i = _mm512_sub_ps(m1i, m2i);
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void fft_bfly5(
	__m512 x0r, __m512 x0i, __m512 x1r, __m512 x1i, __m512 x2r, __m512 x2i,
	__m512 x3r, __m512 x3i, __m512 x4r, __m512 x4i,
	__m512 &y0r, __m512 &y0i, __m512 &y1r, __m512 &y1i, __m512 &y2r, __m512 &y2i,
	__m512 &y3r, __m512 &y3i, __m512 &y4r, __m512 &y4i)
{
	const __m512 c1 = _mm512_set1_ps(0.30901699437494742410f);
	const __m512 c2 = _mm512_set1_ps(-0.80901699437494742410f);
	const __m512 s1 = _mm512_set1_ps(-0.95105651629515357212f);
	const __m512 s2 = _mm512_set1_ps(-0.58778525229247312917f);
	__m512 a1r = _mm512_add_ps(x1r, x4r), a1i = _mm512_add_ps(x1i, x4i);
	__m512 b1r = _mm512_sub_ps(x1r, x4r), b1i = _mm512_sub_ps(x1i, x4i);
	__m512 a2r = _mm512_add_ps(x2r, x3r), a2i = _mm512_add_ps(x2i, x3i);
	__m512 b2r = _mm512_sub_ps(x2r, x3r), b2i = _mm512_sub_ps(x2i, x3i);
	y0r = _mm512_add_ps(x0r, _mm512_add_ps(a1r, a2r));
	y0i = _mm512_add_ps(x0i, _mm512_add_ps(a1i, a2i));
	__m512 r1r = _mm512_fmadd_ps(c2, a2r, _mm512_fmadd_ps(c1, a1r, x0r));
	__m512 r1i = _mm512_fmadd_ps(c2, a2i, _mm512_fmadd_ps(c1, a1i, x0i));
	__m512 r2r = _mm512_fmadd_ps(c1, a2r, _mm512_fmadd_ps(c2, a1r, x0r));
	__m512 r2i = _mm512_fmadd_ps(c1, a2i, _mm512_fmadd_ps(c2, a1i, x0i));
	__m512 i1r = _mm512_fmadd_ps(s2, b2i, _mm512_mul_ps(s1, b1i));
	__m512 i1i = _mm512_fmadd_ps(s2, b2r, _mm512_mul_ps(s1, b1r));
	__m512 i2r = _mm512_fnmadd_ps(s1, b2i, _mm512_mul_ps(s2, b1i));
	__m512 i2i = _mm512_fnmadd_ps(s1, b2r, _mm512_mul_ps(s2, b1r));
	y1r = _mm512_sub_ps(r1r, i1r); y1i = _mm512_add_ps(r1i, i1i);
	y4r = _mm512_add_ps(r1r, i1r); y4i = _mm512_sub_ps(r1i, i1i);
	y2r = _mm512_sub_ps(r2r, i2r); y2i = _mm512_add_ps(r2i, i2i);
	y3r = _mm512_add_ps(r2r, i2r); y3i = _mm512_sub_ps(r2i, i2i);
}

template <bool FULL>
__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void transpose_16x16_vecs_avx512(const __m512 *src, float *dst, int dst_stride, int ny, int rem = 16)
{
	__m512 r[16], t[16];
	for (int i = 0; i < 16; i++) r[i] = (FULL || i < rem) ? src[i] : _mm512_setzero_ps();
	for (int i = 0; i < 16; i += 2)
	{
		t[i]     = _mm512_unpacklo_ps(r[i], r[i + 1]);
		t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
	}
	for (int i = 0; i < 16; i += 4)
	{
		r[i]     = _mm512_shuffle_ps(t[i],     t[i + 2], 0x44);
		r[i + 1] = _mm512_shuffle_ps(t[i],     t[i + 2], 0xEE);
		r[i + 2] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0x44);
		r[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
	}
	for (int i = 0; i < 16; i += 8)
		for (int j = 0; j < 4; j++)
		{
			t[i + j]     = _mm512_shuffle_f32x4(r[i + j], r[i + 4 + j], 0x88);
			t[i + 4 + j] = _mm512_shuffle_f32x4(r[i + j], r[i + 4 + j], 0xDD);
		}
	for (int j = 0; j < 4; j++)
	{
		r[j]      = _mm512_shuffle_f32x4(t[j],     t[8 + j],  0x88);
		r[4 + j]  = _mm512_shuffle_f32x4(t[4 + j], t[12 + j], 0x88);
		r[8 + j]  = _mm512_shuffle_f32x4(t[j],     t[8 + j],  0xDD);
		r[12 + j] = _mm512_shuffle_f32x4(t[4 + j], t[12 + j], 0xDD);
	}
	if (FULL)
	{
		for (int i = 0; i < 16; i++) _mm512_storeu_ps(dst + i * dst_stride, r[i]);
	}
	else
	{
		const __mmask16 m = (rem >= 16) ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1u);
		for (int i = 0; i < ny; i++) _mm512_mask_storeu_ps(dst + i * dst_stride, m, r[i]);
	}
}

template <bool FULL>
__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void transpose_16x16_to_ar_ai_avx512(const float *src, int src_stride, __m512 *ar_dst, __m512 *ai_dst, int ny = 16)
{
	__m512 r[16], t[16];
	for (int i = 0; i < 16; i++)
		r[i] = (FULL || i < ny) ? _mm512_loadu_ps(src + i * src_stride) : _mm512_setzero_ps();
	for (int i = 0; i < 16; i += 2)
	{
		t[i]     = _mm512_unpacklo_ps(r[i], r[i + 1]);
		t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
	}
	for (int i = 0; i < 16; i += 4)
	{
		r[i]     = _mm512_shuffle_ps(t[i],     t[i + 2], 0x44);
		r[i + 1] = _mm512_shuffle_ps(t[i],     t[i + 2], 0xEE);
		r[i + 2] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0x44);
		r[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
	}
	for (int i = 0; i < 16; i += 8)
		for (int j = 0; j < 4; j++)
		{
			t[i + j]     = _mm512_shuffle_f32x4(r[i + j], r[i + 4 + j], 0x88);
			t[i + 4 + j] = _mm512_shuffle_f32x4(r[i + j], r[i + 4 + j], 0xDD);
		}
	for (int j = 0; j < 4; j++)
	{
		__m512 c0 = _mm512_shuffle_f32x4(t[j],     t[8 + j],  0x88);
		__m512 c1 = _mm512_shuffle_f32x4(t[4 + j], t[12 + j], 0x88);
		__m512 c2 = _mm512_shuffle_f32x4(t[j],     t[8 + j],  0xDD);
		__m512 c3 = _mm512_shuffle_f32x4(t[4 + j], t[12 + j], 0xDD);
		if ((j & 1) == 0)
		{
			ar_dst[j >> 1]       = c0;
			ar_dst[(4 + j) >> 1] = c1;
			ar_dst[(8 + j) >> 1] = c2;
			ar_dst[(12 + j) >> 1] = c3;
		}
		else
		{
			ai_dst[j >> 1]       = c0;
			ai_dst[(4 + j) >> 1] = c1;
			ai_dst[(8 + j) >> 1] = c2;
			ai_dst[(12 + j) >> 1] = c3;
		}
	}
}

template <bool FULL>
__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void transpose_16x8_to_ar_ai_avx512(const float *src, int src_stride, __m512 *ar_dst, __m512 *ai_dst, int ny = 16)
{
	const __mmask16 m8 = (__mmask16)0x00FF;
	__m512 r[16], t[16];
	for (int i = 0; i < 16; i++)
		r[i] = (FULL || i < ny) ? _mm512_maskz_loadu_ps(m8, src + i * src_stride) : _mm512_setzero_ps();
	for (int i = 0; i < 16; i += 2)
	{
		t[i]     = _mm512_unpacklo_ps(r[i], r[i + 1]);
		t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
	}
	for (int i = 0; i < 16; i += 4)
	{
		r[i]     = _mm512_shuffle_ps(t[i],     t[i + 2], 0x44);
		r[i + 1] = _mm512_shuffle_ps(t[i],     t[i + 2], 0xEE);
		r[i + 2] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0x44);
		r[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
	}
	for (int i = 0; i < 16; i += 8)
		for (int j = 0; j < 4; j++)
		{
			t[i + j]     = _mm512_shuffle_f32x4(r[i + j], r[i + 4 + j], 0x88);
			t[i + 4 + j] = _mm512_shuffle_f32x4(r[i + j], r[i + 4 + j], 0xDD);
		}
	for (int j = 0; j < 4; j++)
	{
		__m512 c0 = _mm512_shuffle_f32x4(t[j],     t[8 + j],  0x88);
		__m512 c1 = _mm512_shuffle_f32x4(t[4 + j], t[12 + j], 0x88);
		if ((j & 1) == 0)
		{
			ar_dst[j >> 1]       = c0;
			ar_dst[(4 + j) >> 1] = c1;
		}
		else
		{
			ai_dst[j >> 1]       = c0;
			ai_dst[(4 + j) >> 1] = c1;
		}
	}
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static void fft180_16_avx512(__m512 *ar, __m512 *ai, __m512 *br, __m512 *bi)
{
	for (int l = 0; l < 45; l++)
	{
		__m512 x0r = ar[l], x0i = ai[l], x1r = ar[l + 45], x1i = ai[l + 45];
		__m512 x2r = ar[l + 90], x2i = ai[l + 90], x3r = ar[l + 135], x3i = ai[l + 135];
		__m512 t0r = _mm512_add_ps(x0r, x2r), t0i = _mm512_add_ps(x0i, x2i);
		__m512 t1r = _mm512_sub_ps(x0r, x2r), t1i = _mm512_sub_ps(x0i, x2i);
		__m512 t2r = _mm512_add_ps(x1r, x3r), t2i = _mm512_add_ps(x1i, x3i);
		__m512 t3r = _mm512_sub_ps(x1r, x3r), t3i = _mm512_sub_ps(x1i, x3i);
		int o = 4 * l;
		br[o + 0] = _mm512_add_ps(t0r, t2r); bi[o + 0] = _mm512_add_ps(t0i, t2i);
		br[o + 2] = _mm512_sub_ps(t0r, t2r); bi[o + 2] = _mm512_sub_ps(t0i, t2i);
		br[o + 1] = _mm512_add_ps(t1r, t3i); bi[o + 1] = _mm512_sub_ps(t1i, t3r);
		br[o + 3] = _mm512_sub_ps(t1r, t3i); bi[o + 3] = _mm512_add_ps(t1i, t3r);
	}
	for (int l = 0; l < 9; l++)
		for (int k = 0; k < 4; k++)
		{
			int i0 = k + 4 * l;
			__m512 x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i;
			fft_cmul(br[i0 + 36],  bi[i0 + 36],  g_fft360_tab.w180_5_re[0][k], g_fft360_tab.w180_5_im[0][k], x1r, x1i);
			fft_cmul(br[i0 + 72],  bi[i0 + 72],  g_fft360_tab.w180_5_re[1][k], g_fft360_tab.w180_5_im[1][k], x2r, x2i);
			fft_cmul(br[i0 + 108], bi[i0 + 108], g_fft360_tab.w180_5_re[2][k], g_fft360_tab.w180_5_im[2][k], x3r, x3i);
			fft_cmul(br[i0 + 144], bi[i0 + 144], g_fft360_tab.w180_5_re[3][k], g_fft360_tab.w180_5_im[3][k], x4r, x4i);
			int o = k + 20 * l;
			fft_bfly5(br[i0], bi[i0], x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i,
			          ar[o], ai[o], ar[o + 4], ai[o + 4], ar[o + 8], ai[o + 8], ar[o + 12], ai[o + 12], ar[o + 16], ai[o + 16]);
		}
	// Fused Stage 3 + Stage 4 (in-place 9-point block per k, eliminates br/bi L2 round-trip)
	for (int k = 0; k < 20; k++)
	{
		const float w0r = g_fft360_tab.w180_3a_re[0][k], w0i = g_fft360_tab.w180_3a_im[0][k];
		const float w1r = g_fft360_tab.w180_3a_re[1][k], w1i = g_fft360_tab.w180_3a_im[1][k];
		__m512 b00r, b00i, b10r, b10i, b20r, b20i;
		__m512 b01r, b01i, b11r, b11i, b21r, b21i;
		__m512 b02r, b02i, b12r, b12i, b22r, b22i;
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(ar[k + 60],  ai[k + 60],  w0r, w0i, x1r, x1i);
			fft_cmul(ar[k + 120], ai[k + 120], w1r, w1i, x2r, x2i);
			fft_bfly3(ar[k], ai[k], x1r, x1i, x2r, x2i, b00r, b00i, b10r, b10i, b20r, b20i);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(ar[k + 80],  ai[k + 80],  w0r, w0i, x1r, x1i);
			fft_cmul(ar[k + 140], ai[k + 140], w1r, w1i, x2r, x2i);
			fft_bfly3(ar[k + 20], ai[k + 20], x1r, x1i, x2r, x2i, b01r, b01i, b11r, b11i, b21r, b21i);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(ar[k + 100], ai[k + 100], w0r, w0i, x1r, x1i);
			fft_cmul(ar[k + 160], ai[k + 160], w1r, w1i, x2r, x2i);
			fft_bfly3(ar[k + 40], ai[k + 40], x1r, x1i, x2r, x2i, b02r, b02i, b12r, b12i, b22r, b22i);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(b01r, b01i, g_fft360_tab.w180_3b_re[0][k], g_fft360_tab.w180_3b_im[0][k], x1r, x1i);
			fft_cmul(b02r, b02i, g_fft360_tab.w180_3b_re[1][k], g_fft360_tab.w180_3b_im[1][k], x2r, x2i);
			fft_bfly3(b00r, b00i, x1r, x1i, x2r, x2i, ar[k], ai[k], ar[k + 60], ai[k + 60], ar[k + 120], ai[k + 120]);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(b11r, b11i, g_fft360_tab.w180_3b_re[0][k + 20], g_fft360_tab.w180_3b_im[0][k + 20], x1r, x1i);
			fft_cmul(b12r, b12i, g_fft360_tab.w180_3b_re[1][k + 20], g_fft360_tab.w180_3b_im[1][k + 20], x2r, x2i);
			fft_bfly3(b10r, b10i, x1r, x1i, x2r, x2i, ar[k + 20], ai[k + 20], ar[k + 80], ai[k + 80], ar[k + 140], ai[k + 140]);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(b21r, b21i, g_fft360_tab.w180_3b_re[0][k + 40], g_fft360_tab.w180_3b_im[0][k + 40], x1r, x1i);
			fft_cmul(b22r, b22i, g_fft360_tab.w180_3b_re[1][k + 40], g_fft360_tab.w180_3b_im[1][k + 40], x2r, x2i);
			fft_bfly3(b20r, b20i, x1r, x1i, x2r, x2i, ar[k + 40], ai[k + 40], ar[k + 100], ai[k + 100], ar[k + 160], ai[k + 160]);
		}
	}
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void store_16_complex_f64_signed(__m512 vr, __m512 vi, __m512d vsc_lo, __m512d vsc_hi, double *dst);

template <bool DIRECT_OUT, bool WRITE_AR>
__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static void fft360_16_from_freq_avx512(
	const float *__restrict__ freq_re, const float *__restrict__ freq_im,
	int stride, int x0, bool is_masked, int y_lo, int y_hi, __m512 outer_re,
	__m512 *ar, __m512 *ai, __m512 *br, __m512 *bi,
	int cur, int ox, double *out_f64, __m512d vsc_even, __m512d vsc_odd)
{
	const __m512 invsq2 = _mm512_set1_ps(0.70710678118654752440f);
	const __m512 zero = _mm512_setzero_ps();
	const float *re_base = freq_re + x0;
	const float *im_base = freq_im + x0;
#define TT_LOAD_Y(y, vr, vi) do { \
		const int _y = (y); \
		if (is_masked && (_y < y_lo || _y >= y_hi)) { (vr) = outer_re; (vi) = zero; } \
		else { (vr) = _mm512_load_ps(re_base + (size_t)_y * stride); (vi) = _mm512_load_ps(im_base + (size_t)_y * stride); } \
	} while (0)
	for (int l = 0; l < 45; l++)
	{
		__m512 x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
		__m512 x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
		TT_LOAD_Y(l,       x0r, x0i);
		TT_LOAD_Y(l + 45,  x1r, x1i);
		TT_LOAD_Y(l + 90,  x2r, x2i);
		TT_LOAD_Y(l + 135, x3r, x3i);
		TT_LOAD_Y(l + 180, x4r, x4i);
		TT_LOAD_Y(l + 225, x5r, x5i);
		TT_LOAD_Y(l + 270, x6r, x6i);
		TT_LOAD_Y(l + 315, x7r, x7i);
#undef TT_LOAD_Y
		__m512 a0r = _mm512_add_ps(x0r, x4r), a0i = _mm512_add_ps(x0i, x4i);
		__m512 a1r = _mm512_sub_ps(x0r, x4r), a1i = _mm512_sub_ps(x0i, x4i);
		__m512 a2r = _mm512_add_ps(x2r, x6r), a2i = _mm512_add_ps(x2i, x6i);
		__m512 a3r = _mm512_sub_ps(x2r, x6r), a3i = _mm512_sub_ps(x2i, x6i);
		__m512 e0r = _mm512_add_ps(a0r, a2r), e0i = _mm512_add_ps(a0i, a2i);
		__m512 e2r = _mm512_sub_ps(a0r, a2r), e2i = _mm512_sub_ps(a0i, a2i);
		__m512 e1r = _mm512_add_ps(a1r, a3i), e1i = _mm512_sub_ps(a1i, a3r);
		__m512 e3r = _mm512_sub_ps(a1r, a3i), e3i = _mm512_add_ps(a1i, a3r);
		__m512 b0r = _mm512_add_ps(x1r, x5r), b0i = _mm512_add_ps(x1i, x5i);
		__m512 b1r = _mm512_sub_ps(x1r, x5r), b1i = _mm512_sub_ps(x1i, x5i);
		__m512 b2r = _mm512_add_ps(x3r, x7r), b2i = _mm512_add_ps(x3i, x7i);
		__m512 b3r = _mm512_sub_ps(x3r, x7r), b3i = _mm512_sub_ps(x3i, x7i);
		__m512 o0r = _mm512_add_ps(b0r, b2r), o0i = _mm512_add_ps(b0i, b2i);
		__m512 o2r = _mm512_sub_ps(b0r, b2r), o2i = _mm512_sub_ps(b0i, b2i);
		__m512 o1r = _mm512_add_ps(b1r, b3i), o1i = _mm512_sub_ps(b1i, b3r);
		__m512 o3r = _mm512_sub_ps(b1r, b3i), o3i = _mm512_add_ps(b1i, b3r);
		__m512 t1r = _mm512_mul_ps(invsq2, _mm512_add_ps(o1r, o1i));
		__m512 t1i = _mm512_mul_ps(invsq2, _mm512_sub_ps(o1i, o1r));
		__m512 t2r = o2i, t2i = _mm512_sub_ps(zero, o2r);
		__m512 t3r = _mm512_mul_ps(invsq2, _mm512_sub_ps(o3i, o3r));
		__m512 t3i = _mm512_mul_ps(invsq2, _mm512_sub_ps(zero, _mm512_add_ps(o3r, o3i)));
		int o = 8 * l;
		br[o + 0] = _mm512_add_ps(e0r, o0r); bi[o + 0] = _mm512_add_ps(e0i, o0i);
		br[o + 4] = _mm512_sub_ps(e0r, o0r); bi[o + 4] = _mm512_sub_ps(e0i, o0i);
		br[o + 1] = _mm512_add_ps(e1r, t1r); bi[o + 1] = _mm512_add_ps(e1i, t1i);
		br[o + 5] = _mm512_sub_ps(e1r, t1r); bi[o + 5] = _mm512_sub_ps(e1i, t1i);
		br[o + 2] = _mm512_add_ps(e2r, t2r); bi[o + 2] = _mm512_add_ps(e2i, t2i);
		br[o + 6] = _mm512_sub_ps(e2r, t2r); bi[o + 6] = _mm512_sub_ps(e2i, t2i);
		br[o + 3] = _mm512_add_ps(e3r, t3r); bi[o + 3] = _mm512_add_ps(e3i, t3i);
		br[o + 7] = _mm512_sub_ps(e3r, t3r); bi[o + 7] = _mm512_sub_ps(e3i, t3i);
	}
	for (int l = 0; l < 9; l++)
		for (int k = 0; k < 8; k++)
		{
			int i0 = k + 8 * l;
			__m512 x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i;
			fft_cmul(br[i0 + 72],  bi[i0 + 72],  g_fft360_tab.w360_5_re[0][k], g_fft360_tab.w360_5_im[0][k], x1r, x1i);
			fft_cmul(br[i0 + 144], bi[i0 + 144], g_fft360_tab.w360_5_re[1][k], g_fft360_tab.w360_5_im[1][k], x2r, x2i);
			fft_cmul(br[i0 + 216], bi[i0 + 216], g_fft360_tab.w360_5_re[2][k], g_fft360_tab.w360_5_im[2][k], x3r, x3i);
			fft_cmul(br[i0 + 288], bi[i0 + 288], g_fft360_tab.w360_5_re[3][k], g_fft360_tab.w360_5_im[3][k], x4r, x4i);
			int o = k + 40 * l;
			fft_bfly5(br[i0], bi[i0], x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i,
			          ar[o], ai[o], ar[o + 8], ai[o + 8], ar[o + 16], ai[o + 16], ar[o + 24], ai[o + 24], ar[o + 32], ai[o + 32]);
		}
	// Fused Stage 3 + Stage 4 (in-place 9-point block per k, eliminates br/bi L2 round-trip)
	for (int k = 0; k < 40; k++)
	{
		const float w0r = g_fft360_tab.w360_3a_re[0][k], w0i = g_fft360_tab.w360_3a_im[0][k];
		const float w1r = g_fft360_tab.w360_3a_re[1][k], w1i = g_fft360_tab.w360_3a_im[1][k];
		__m512 b00r, b00i, b10r, b10i, b20r, b20i;
		__m512 b01r, b01i, b11r, b11i, b21r, b21i;
		__m512 b02r, b02i, b12r, b12i, b22r, b22i;
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(ar[k + 120], ai[k + 120], w0r, w0i, x1r, x1i);
			fft_cmul(ar[k + 240], ai[k + 240], w1r, w1i, x2r, x2i);
			fft_bfly3(ar[k], ai[k], x1r, x1i, x2r, x2i, b00r, b00i, b10r, b10i, b20r, b20i);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(ar[k + 160], ai[k + 160], w0r, w0i, x1r, x1i);
			fft_cmul(ar[k + 280], ai[k + 280], w1r, w1i, x2r, x2i);
			fft_bfly3(ar[k + 40], ai[k + 40], x1r, x1i, x2r, x2i, b01r, b01i, b11r, b11i, b21r, b21i);
		}
		{
			__m512 x1r, x1i, x2r, x2i;
			fft_cmul(ar[k + 200], ai[k + 200], w0r, w0i, x1r, x1i);
			fft_cmul(ar[k + 320], ai[k + 320], w1r, w1i, x2r, x2i);
			fft_bfly3(ar[k + 80], ai[k + 80], x1r, x1i, x2r, x2i, b02r, b02i, b12r, b12i, b22r, b22i);
		}
		auto emit = [&](int y, __m512 vr, __m512 vi) {
			if constexpr (WRITE_AR) { ar[y] = vr; ai[y] = vi; }
			if constexpr (DIRECT_OUT) {
				if (y < ox) {
					const __m512d vsc = (y & 1) ? vsc_odd : vsc_even;
					store_16_complex_f64_signed(vr, vi, vsc, vsc, out_f64 + 2UL * ((size_t)y * ox + x0));
				} else if (y >= 360 - cur + ox) {
					const int i = y - 360 + cur;
					const __m512d vsc = (i & 1) ? vsc_odd : vsc_even;
					store_16_complex_f64_signed(vr, vi, vsc, vsc, out_f64 + 2UL * ((size_t)i * ox + x0));
				}
			}
		};
		{
			__m512 x1r, x1i, x2r, x2i, y0r, y0i, y1r, y1i, y2r, y2i;
			fft_cmul(b01r, b01i, g_fft360_tab.w360_3b_re[0][k], g_fft360_tab.w360_3b_im[0][k], x1r, x1i);
			fft_cmul(b02r, b02i, g_fft360_tab.w360_3b_re[1][k], g_fft360_tab.w360_3b_im[1][k], x2r, x2i);
			fft_bfly3(b00r, b00i, x1r, x1i, x2r, x2i, y0r, y0i, y1r, y1i, y2r, y2i);
			emit(k, y0r, y0i); emit(k + 120, y1r, y1i); emit(k + 240, y2r, y2i);
		}
		{
			__m512 x1r, x1i, x2r, x2i, y0r, y0i, y1r, y1i, y2r, y2i;
			fft_cmul(b11r, b11i, g_fft360_tab.w360_3b_re[0][k + 40], g_fft360_tab.w360_3b_im[0][k + 40], x1r, x1i);
			fft_cmul(b12r, b12i, g_fft360_tab.w360_3b_re[1][k + 40], g_fft360_tab.w360_3b_im[1][k + 40], x2r, x2i);
			fft_bfly3(b10r, b10i, x1r, x1i, x2r, x2i, y0r, y0i, y1r, y1i, y2r, y2i);
			emit(k + 40, y0r, y0i); emit(k + 160, y1r, y1i); emit(k + 280, y2r, y2i);
		}
		{
			__m512 x1r, x1i, x2r, x2i, y0r, y0i, y1r, y1i, y2r, y2i;
			fft_cmul(b21r, b21i, g_fft360_tab.w360_3b_re[0][k + 80], g_fft360_tab.w360_3b_im[0][k + 80], x1r, x1i);
			fft_cmul(b22r, b22i, g_fft360_tab.w360_3b_re[1][k + 80], g_fft360_tab.w360_3b_im[1][k + 80], x2r, x2i);
			fft_bfly3(b20r, b20i, x1r, x1i, x2r, x2i, y0r, y0i, y1r, y1i, y2r, y2i);
			emit(k + 80, y0r, y0i); emit(k + 200, y1r, y1i); emit(k + 320, y2r, y2i);
		}
	}
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void store_16_complex_f64_signed(__m512 vr, __m512 vi, __m512d vsc_lo, __m512d vsc_hi, double *dst)
{
	const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
	const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
	// Low 8 complex numbers
	__m512d r0 = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(vr)), vsc_lo);
	__m512d i0 = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(vi)), vsc_lo);
	_mm512_storeu_pd(dst + 0,  _mm512_permutex2var_pd(r0, idx_lo, i0));
	_mm512_storeu_pd(dst + 8,  _mm512_permutex2var_pd(r0, idx_hi, i0));
	// High 8 complex numbers
	__m512d r1 = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(vr, 1)), vsc_hi);
	__m512d i1 = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(vi, 1)), vsc_hi);
	_mm512_storeu_pd(dst + 16, _mm512_permutex2var_pd(r1, idx_lo, i1));
	_mm512_storeu_pd(dst + 24, _mm512_permutex2var_pd(r1, idx_hi, i1));
}

template <typename R>
__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static void shift_bg_nocenter_avx512(const R * __restrict__ img, int n, float norm, int dx, int dy,
                                     const Tables &t, float * __restrict__ shifted, float &bg_out)
{
	if (dx >= n || dx <= -n || dy >= n || dy <= -n)
	{
		std::memset(shifted, 0, sizeof(float) * (size_t)n * n);
		bg_out = 0.0f;
		return;
	}
	const int x0 = dx < 0 ? -dx : 0, x1 = dx > 0 ? n - dx : n;
	const int y0 = dy < 0 ? -dy : 0, y1 = dy > 0 ? n - dy : n;
	const int dst_y0 = y0 + dy, dst_y1 = y1 + dy;
	if (dst_y0 > 0) std::memset(shifted, 0, sizeof(float) * (size_t)dst_y0 * n);
	if (dst_y1 < n) std::memset(shifted + (size_t)dst_y1 * n, 0, sizeof(float) * (size_t)(n - dst_y1) * n);
	const float *w = t.weight.data();
	const int16_t *ol = t.outer_l.data(), *il = t.inner_l.data(), *ir = t.inner_r.data(), *or_ = t.outer_r.data();
	const int len = x1 - x0;
	const __m512 vnorm = _mm512_set1_ps(norm);
	double sum = 0.0;
	for (int y = y0; y < y1; y++)
	{
		const int ry = y + dy;
		const R *s = img + (size_t)y * n;
		float *sr = shifted + (size_t)ry * n;
		if (dx > 0) std::memset(sr, 0, sizeof(float) * (size_t)dx);
		else if (dx < 0) std::memset(sr + (n + dx), 0, sizeof(float) * (size_t)(-dx));
		float *d = sr + dx;
		if (sizeof(R) == sizeof(float))
		{
			const float *sf = reinterpret_cast<const float *>(s);
			if (norm != 1.0f)
			{
				int x = x0;
				for (; x + 16 <= x1; x += 16)
					_mm512_storeu_ps(d + x, _mm512_mul_ps(_mm512_loadu_ps(sf + x), vnorm));
				for (; x < x1; x++) d[x] = sf[x] * norm;
			}
			else
				std::memcpy(d + x0, sf + x0, sizeof(float) * (size_t)len);
		}
		else
		{
			const double *sd = reinterpret_cast<const double *>(s);
			const __m256 vnorm256 = _mm256_set1_ps(norm);
			int x = x0;
			if (norm != 1.0f)
			{
				for (; x + 8 <= x1; x += 8)
					_mm256_storeu_ps(d + x, _mm256_mul_ps(_mm512_cvtpd_ps(_mm512_loadu_pd(sd + x)), vnorm256));
				for (; x < x1; x++) d[x] = (float)sd[x] * norm;
			}
			else
			{
				for (; x + 8 <= x1; x += 8)
					_mm256_storeu_ps(d + x, _mm512_cvtpd_ps(_mm512_loadu_pd(sd + x)));
				for (; x < x1; x++) d[x] = (float)sd[x];
			}
		}
		const int a = ol[ry], b = il[ry], c = ir[ry], e = or_[ry];
		const float *wy = w + (size_t)ry * n;
		if (a > 0) sum += sum_f32_to_f64_avx512(sr, a);
		if (b > a) sum += dot_f32_to_f64_avx512(wy + a, sr + a, b - a);
		if (e > c) sum += dot_f32_to_f64_avx512(wy + c, sr + c, e - c);
		if (n > e) sum += sum_f32_to_f64_avx512(sr + e, n - e);
	}
	bg_out = (float)(sum / t.weight_sum);
}

template <typename R>
static void shift_bg_nocenter_impl(const R *img, int n, float norm, int dx, int dy,
                                   const Tables &t, float *shifted, float &bg_out)
{
	if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma"))
	{
		shift_bg_nocenter_avx512(img, n, norm, dx, dy, t, shifted, bg_out);
		return;
	}
	if (dx >= n || dx <= -n || dy >= n || dy <= -n)
	{
		std::memset(shifted, 0, sizeof(float) * (size_t)n * n);
		bg_out = 0.0f;
		return;
	}
	const int x0 = dx < 0 ? -dx : 0, x1 = dx > 0 ? n - dx : n;
	const int y0 = dy < 0 ? -dy : 0, y1 = dy > 0 ? n - dy : n;
	const int dst_y0 = y0 + dy, dst_y1 = y1 + dy;
	if (dst_y0 > 0) std::memset(shifted, 0, sizeof(float) * (size_t)dst_y0 * n);
	if (dst_y1 < n) std::memset(shifted + (size_t)dst_y1 * n, 0, sizeof(float) * (size_t)(n - dst_y1) * n);
	const float *w = t.weight.data();
	const int len = x1 - x0;
	double sum = 0.0;
	for (int y = y0; y < y1; y++)
	{
		const int ry = y + dy;
		const R *s = img + (size_t)y * n;
		float *sr = shifted + (size_t)ry * n;
		if (dx > 0) std::memset(sr, 0, sizeof(float) * (size_t)dx);
		else if (dx < 0) std::memset(sr + (n + dx), 0, sizeof(float) * (size_t)(-dx));
		float *d = sr + dx;
		if (norm != 1.0f)
		{
			#pragma omp simd
			for (int x = x0; x < x1; x++) d[x] = (float)s[x] * norm;
		}
		else if (sizeof(R) == sizeof(float))
			std::memcpy(d + x0, s + x0, sizeof(float) * (size_t)len);
		else
		{
			#pragma omp simd
			for (int x = x0; x < x1; x++) d[x] = (float)s[x];
		}
		sum += dot_f32_to_f64(w + (size_t)ry * n, sr, n);
	}
	bg_out = (float)(sum / t.weight_sum);
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static double forward_360_window_f64_centered_avx512(
	const Tables &t, const float *real, int cur, float scale,
	double *out_f64, bool need_power, int power_first, double *spectrum_out,
	bool is_masked, float mask_bg)
{
	static constexpr int N = 360, IX = 181, STRIDE = 192;
	const int ox = cur / 2 + 1;
	const int cols = need_power ? IX : ox;
	const double sc = (double)scale;
	// Thread-local SOA frequency buffer (360 x 192 x 4B x 2 = 553 KB, 64B aligned)
	struct Buf360 {
		alignas(64) float freq_re[N * STRIDE];
		alignas(64) float freq_im[N * STRIDE];
	};
	static thread_local Buf360 buf;
	float *freq_re = buf.freq_re, *freq_im = buf.freq_im;

	alignas(64) __m512 ar[N], ai[N], br[N], bi[N];
	const __m512 half = _mm512_set1_ps(0.5f);
	const __m512 vzero_ps = _mm512_setzero_ps();

	int y_lo = 0, y_hi = N;
	const float dc = (float)N * mask_bg;
	if (is_masked)
	{
		while (y_lo < N && t.outer_l[y_lo] == N) y_lo++;
		while (y_hi > y_lo && t.outer_l[y_hi - 1] == N) y_hi--;
	}

	// 1. Row R2C FFTs in blocks of 16 rows
	for (int y0 = y_lo; y0 < y_hi; y0 += 16)
	{
		const int ny = (y0 + 16 <= y_hi) ? 16 : (y_hi - y0);
		if (ny == 16)
		{
			for (int x = 0; x + 16 <= N; x += 16)
				transpose_16x16_to_ar_ai_avx512<true>(real + y0 * N + x, N, ar + (x >> 1), ai + (x >> 1));
			transpose_16x8_to_ar_ai_avx512<true>(real + y0 * N + 352, N, ar + 176, ai + 176);
		}
		else
		{
			for (int x = 0; x + 16 <= N; x += 16)
				transpose_16x16_to_ar_ai_avx512<false>(real + y0 * N + x, N, ar + (x >> 1), ai + (x >> 1), ny);
			transpose_16x8_to_ar_ai_avx512<false>(real + y0 * N + 352, N, ar + 176, ai + 176, ny);
		}
		fft180_16_avx512(ar, ai, br, bi);
		br[0] = _mm512_add_ps(ar[0], ai[0]);
		bi[0] = vzero_ps;
		if (cols > 180)
		{
			br[180] = _mm512_sub_ps(ar[0], ai[0]);
			bi[180] = vzero_ps;
		}
		if (cols > 90)
		{
			br[90] = ar[90];
			bi[90] = _mm512_sub_ps(vzero_ps, ai[90]);
		}
		const int kmax = (cols < 90) ? cols : 90;
		for (int k = 1; k < kmax; k++)
		{
			__m512 z1r = ar[k], z1i = ai[k], z2r = ar[180 - k], z2i = ai[180 - k];
			__m512 er = _mm512_mul_ps(half, _mm512_add_ps(z1r, z2r));
			__m512 ei = _mm512_mul_ps(half, _mm512_sub_ps(z1i, z2i));
			__m512 or_ = _mm512_mul_ps(half, _mm512_add_ps(z1i, z2i));
			__m512 oi = _mm512_mul_ps(half, _mm512_sub_ps(z2r, z1r));
			__m512 tr, ti;
			fft_cmul(or_, oi, g_fft360_tab.wr2c_re[k], g_fft360_tab.wr2c_im[k], tr, ti);
			br[k] = _mm512_add_ps(er, tr);
			bi[k] = _mm512_add_ps(ei, ti);
			if (180 - k < cols)
			{
				br[180 - k] = _mm512_sub_ps(er, tr);
				bi[180 - k] = _mm512_sub_ps(ti, ei);
			}
		}
		int x = 0;
		if (ny == 16)
		{
			for (; x + 16 <= cols; x += 16)
			{
				transpose_16x16_vecs_avx512<true>(br + x, freq_re + y0 * STRIDE + x, STRIDE, 16);
				transpose_16x16_vecs_avx512<true>(bi + x, freq_im + y0 * STRIDE + x, STRIDE, 16);
			}
			if (x < cols)
			{
				const int rem = cols - x;
				transpose_16x16_vecs_avx512<false>(br + x, freq_re + y0 * STRIDE + x, STRIDE, 16, rem);
				transpose_16x16_vecs_avx512<false>(bi + x, freq_im + y0 * STRIDE + x, STRIDE, 16, rem);
			}
		}
		else
		{
			for (; x + 16 <= cols; x += 16)
			{
				transpose_16x16_vecs_avx512<false>(br + x, freq_re + y0 * STRIDE + x, STRIDE, ny, 16);
				transpose_16x16_vecs_avx512<false>(bi + x, freq_im + y0 * STRIDE + x, STRIDE, ny, 16);
			}
			if (x < cols)
			{
				const int rem = cols - x;
				transpose_16x16_vecs_avx512<false>(br + x, freq_re + y0 * STRIDE + x, STRIDE, ny, rem);
				transpose_16x16_vecs_avx512<false>(bi + x, freq_im + y0 * STRIDE + x, STRIDE, ny, rem);
			}
		}
	}

	// 2. Column C2C FFTs in blocks of 16 columns, fused with (-1)^(i+j)*scale window_f64 + optional power
	double pacc0[IX + 1], pacc1[IX + 1], pacc2[IX + 1], pacc3[IX + 1];
	if (need_power)
	{
		std::memset(pacc0, 0, sizeof(pacc0));
		std::memset(pacc1, 0, sizeof(pacc1));
		std::memset(pacc2, 0, sizeof(pacc2));
		std::memset(pacc3, 0, sizeof(pacc3));
	}
	const uint16_t *shell = t.shell.data();
	const __m512d vsc_even = _mm512_setr_pd( sc, -sc,  sc, -sc,  sc, -sc,  sc, -sc);
	const __m512d vsc_odd  = _mm512_setr_pd(-sc,  sc, -sc,  sc, -sc,  sc, -sc,  sc);

	const __m512 vzero = _mm512_setzero_ps();
	const __m512 vdc0 = _mm512_maskz_mov_ps((__mmask16)1, _mm512_set1_ps(dc));
	for (int x0 = 0; x0 < cols; x0 += 16)
	{
		const __m512 outer_re = (x0 == 0) ? vdc0 : vzero;
		const bool full_out = (x0 + 16 <= ox);
		if (full_out && !need_power)
			fft360_16_from_freq_avx512<true, false>(freq_re, freq_im, STRIDE, x0, is_masked, y_lo, y_hi, outer_re, ar, ai, br, bi, cur, ox, out_f64, vsc_even, vsc_odd);
		else if (full_out)
			fft360_16_from_freq_avx512<true, true>(freq_re, freq_im, STRIDE, x0, is_masked, y_lo, y_hi, outer_re, ar, ai, br, bi, cur, ox, out_f64, vsc_even, vsc_odd);
		else
			fft360_16_from_freq_avx512<false, true>(freq_re, freq_im, STRIDE, x0, is_masked, y_lo, y_hi, outer_re, ar, ai, br, bi, cur, ox, out_f64, vsc_even, vsc_odd);

		if (x0 < ox && !full_out)
		{
			const int nx = ox - x0;
			alignas(64) float rb[16], ib[16];
			for (int i = 0; i < cur; i++)
			{
				const int sy = (i < ox) ? i : (i - cur + N);
				_mm512_store_ps(rb, ar[sy]);
				_mm512_store_ps(ib, ai[sy]);
				double *dst = out_f64 + 2UL * ((size_t)i * ox + x0);
				for (int j = 0; j < nx; j++)
				{
					const double s = ((i + x0 + j) & 1) ? -sc : sc;
					dst[2 * j + 0] = (double)rb[j] * s;
					dst[2 * j + 1] = (double)ib[j] * s;
				}
			}
		}

		if (need_power)
		{
			const int nx = (x0 + 16 <= IX) ? 16 : (IX - x0);
			if (nx == 16)
			{
				alignas(64) double pb[16];
				for (int y = 0; y < N; y++)
				{
					__m512d r0 = _mm512_cvtps_pd(_mm512_castps512_ps256(ar[y]));
					__m512d i0 = _mm512_cvtps_pd(_mm512_castps512_ps256(ai[y]));
					__m512d p0 = _mm512_add_pd(_mm512_mul_pd(r0, r0), _mm512_mul_pd(i0, i0));
					__m512d r1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(ar[y], 1));
					__m512d i1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(ai[y], 1));
					__m512d p1 = _mm512_add_pd(_mm512_mul_pd(r1, r1), _mm512_mul_pd(i1, i1));
					_mm512_store_pd(pb, p0);
					_mm512_store_pd(pb + 8, p1);
					const uint16_t *sh = shell + y * IX + x0;
					for (int j = 0; j < 16; j += 4)
					{
						pacc0[sh[j + 0]] += pb[j + 0];
						pacc1[sh[j + 1]] += pb[j + 1];
						pacc2[sh[j + 2]] += pb[j + 2];
						pacc3[sh[j + 3]] += pb[j + 3];
					}
				}
			}
			else
			{
				alignas(64) float rb[16], ib[16];
				for (int y = 0; y < N; y++)
				{
					_mm512_store_ps(rb, ar[y]);
					_mm512_store_ps(ib, ai[y]);
					const uint16_t *sh = shell + y * IX + x0;
					for (int j = 0; j < nx; j++)
					{
						const double re = (double)rb[j], im = (double)ib[j];
						pacc0[sh[j]] += re * re + im * im;
					}
				}
			}
		}
	}

	if (!need_power) return 0.0;
	const double s2 = sc * sc;
	double high = 0.0;
	for (int s = 0; s < IX; s++)
	{
		const double ps = ((pacc0[s] + pacc1[s]) + (pacc2[s] + pacc3[s])) * s2;
		spectrum_out[s] = ps;
		if (s >= power_first) high += ps;
	}
	return high;
}
}

bool has_fft360_avx512()
{
	static const bool ok = [] {
		const char *e = getenv("TT_RELION_PREP_FFT360");
		if (e && e[0] == '0') return false;
		return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma");
	}();
	return ok;
}

void shift_bg_nocenter(const float *img, int n, float norm, int dx, int dy,
                       const Tables &t, float *shifted, float &bg_out)
{
	shift_bg_nocenter_impl(img, n, norm, dx, dy, t, shifted, bg_out);
}

void shift_bg_nocenter(const double *img, int n, float norm, int dx, int dy,
                       const Tables &t, float *shifted, float &bg_out)
{
	shift_bg_nocenter_impl(img, n, norm, dx, dy, t, shifted, bg_out);
}

__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static void mask_inplace_nocenter_avx512(const Tables &t, float bg, float * __restrict__ shifted)
{
	const int n = t.n;
	const float *w = t.weight.data();
	const int16_t *ol = t.outer_l.data(), *il = t.inner_l.data(), *ir = t.inner_r.data(), *or_ = t.outer_r.data();
	for (int y = 0; y < n; y++)
	{
		float *sr = shifted + (size_t)y * n;
		const float *wy = w + (size_t)y * n;
		const int a = ol[y], b = il[y], c = ir[y], e = or_[y];
		if (a > 0) fill_f32_avx512(sr, a, bg);
		if (b > a) mask_span_inplace_avx512(sr + a, wy + a, bg, b - a);
		if (e > c) mask_span_inplace_avx512(sr + c, wy + c, bg, e - c);
		if (n > e) fill_f32_avx512(sr + e, n - e, bg);
	}
}

void mask_inplace_nocenter(const Tables &t, float bg, float *shifted)
{
	if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma"))
	{
		mask_inplace_nocenter_avx512(t, bg, shifted);
		return;
	}
	const int n = t.n;
	const float *w = t.weight.data();
	for (int y = 0; y < n; y++)
	{
		float *sr = shifted + (size_t)y * n;
		const float *wy = w + (size_t)y * n;
		for (int x = 0; x < n; x++) sr[x] = sr[x] + wy[x] * (bg - sr[x]);
	}
}

double forward_360_window_f64_centered(const Tables &t, const float *real, int cur, float scale,
                                       double *out_f64, bool need_power, int power_first,
                                       double *spectrum_out, bool is_masked, float mask_bg)
{
	return forward_360_window_f64_centered_avx512(t, real, cur, scale, out_f64, need_power, power_first, spectrum_out, is_masked, mask_bg);
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx512f")))
static void build_corr_img_avx512(
	float * __restrict__ corr, const double * __restrict__ minv, const double * __restrict__ ctf, size_t n,
	bool do_cc, double sqrt_xi2, bool do_ctf, bool do_scale, float myscale)
{
	const float cc_f = do_cc ? (float)(1.0 / (sqrt_xi2 * sqrt_xi2)) : 0.0f;
	const float sc2 = myscale * myscale;
	const __m512d v_cc_d = _mm512_set1_pd((double)cc_f);
	const __m256 v_cc_f = _mm256_set1_ps(cc_f);
	const __m256 v_sc2 = _mm256_set1_ps(sc2);
	size_t i = 0;
	if (do_ctf)
	{
		if (!do_cc)
		{
			if (do_scale)
			{
				for (; i + 8 <= n; i += 8)
				{
					__m256 vf = _mm512_cvtpd_ps(_mm512_loadu_pd(minv + i));
					__m512d vd = _mm512_cvtps_pd(vf);
					__m512d cd = _mm512_loadu_pd(ctf + i);
					__m256 r = _mm512_cvtpd_ps(_mm512_mul_pd(vd, _mm512_mul_pd(cd, cd)));
					_mm256_storeu_ps(corr + i, _mm256_mul_ps(r, v_sc2));
				}
			}
			else
			{
				for (; i + 8 <= n; i += 8)
				{
					__m256 vf = _mm512_cvtpd_ps(_mm512_loadu_pd(minv + i));
					__m512d vd = _mm512_cvtps_pd(vf);
					__m512d cd = _mm512_loadu_pd(ctf + i);
					_mm256_storeu_ps(corr + i, _mm512_cvtpd_ps(_mm512_mul_pd(vd, _mm512_mul_pd(cd, cd))));
				}
			}
		}
		else
		{
			if (do_scale)
			{
				for (; i + 8 <= n; i += 8)
				{
					__m512d cd = _mm512_loadu_pd(ctf + i);
					__m256 r = _mm512_cvtpd_ps(_mm512_mul_pd(v_cc_d, _mm512_mul_pd(cd, cd)));
					_mm256_storeu_ps(corr + i, _mm256_mul_ps(r, v_sc2));
				}
			}
			else
			{
				for (; i + 8 <= n; i += 8)
				{
					__m512d cd = _mm512_loadu_pd(ctf + i);
					_mm256_storeu_ps(corr + i, _mm512_cvtpd_ps(_mm512_mul_pd(v_cc_d, _mm512_mul_pd(cd, cd))));
				}
			}
		}
	}
	else
	{
		if (!do_cc)
		{
			if (do_scale)
			{
				for (; i + 8 <= n; i += 8)
					_mm256_storeu_ps(corr + i, _mm256_mul_ps(_mm512_cvtpd_ps(_mm512_loadu_pd(minv + i)), v_sc2));
			}
			else
			{
				for (; i + 8 <= n; i += 8)
					_mm256_storeu_ps(corr + i, _mm512_cvtpd_ps(_mm512_loadu_pd(minv + i)));
			}
		}
		else
		{
			const __m256 v_out = do_scale ? _mm256_mul_ps(v_cc_f, v_sc2) : v_cc_f;
			for (; i + 8 <= n; i += 8)
				_mm256_storeu_ps(corr + i, v_out);
		}
	}
	for (; i < n; i++)
	{
		float v = do_cc ? cc_f : (float)minv[i];
		if (do_ctf) v = (float)((double)v * (ctf[i] * ctf[i]));
		if (do_scale) v *= sc2;
		corr[i] = v;
	}
}
#endif

void build_corr_img(float *corr, const double *minv, const double *ctf, size_t n,
                    bool do_cc, double sqrt_xi2, bool do_ctf, bool do_scale, float myscale)
{
#if defined(__x86_64__) && defined(__GNUC__)
	if (__builtin_cpu_supports("avx512f"))
	{
		build_corr_img_avx512(corr, minv, ctf, n, do_cc, sqrt_xi2, do_ctf, do_scale, myscale);
		return;
	}
#endif
	const float cc_f = do_cc ? (float)(1.0 / (sqrt_xi2 * sqrt_xi2)) : 0.0f;
	const float sc2 = myscale * myscale;
	for (size_t i = 0; i < n; i++)
	{
		float v = do_cc ? cc_f : (float)minv[i];
		if (do_ctf) v = (float)((double)v * (ctf[i] * ctf[i]));
		if (do_scale) v *= sc2;
		corr[i] = v;
	}
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx512f")))
static void reduce_wdiff2s_prefix_avx512(
	size_t image_size, const int * __restrict__ mresol_p,
	int max_r, size_t dvp_n,
	const float * __restrict__ waa_p, const float * __restrict__ wxa_p,
	const float * __restrict__ wsum_p,
	double inv_nr_images, double * __restrict__ sigma2_p,
	double &out_aa, double &out_xa, double &out_norm)
{
	const size_t nsh = dvp_n + 1;
	double s0[512], s1[512], s2[512], s3[512];
	std::memset(s0, 0, nsh * sizeof(double));
	std::memset(s1, 0, nsh * sizeof(double));
	std::memset(s2, 0, nsh * sizeof(double));
	std::memset(s3, 0, nsh * sizeof(double));

	const __m512i vmax = _mm512_set1_epi32(max_r);
	__m512d vaa0 = _mm512_setzero_pd(), vaa1 = _mm512_setzero_pd();
	__m512d vxa0 = _mm512_setzero_pd(), vxa1 = _mm512_setzero_pd();
	size_t j = 0;
	for (; j + 16 <= image_size; j += 16)
	{
		const __m512i vr = _mm512_loadu_si512((const void *)(mresol_p + j));
		const __mmask16 km = _mm512_cmp_epu32_mask(vr, vmax, _MM_CMPINT_LE);
		if (km)
		{
			const __mmask8 k0 = (__mmask8)(km & 0xFF);
			const __mmask8 k1 = (__mmask8)(km >> 8);
			vaa0 = _mm512_mask_add_pd(vaa0, k0, vaa0, _mm512_cvtps_pd(_mm256_loadu_ps(waa_p + j)));
			vaa1 = _mm512_mask_add_pd(vaa1, k1, vaa1, _mm512_cvtps_pd(_mm256_loadu_ps(waa_p + j + 8)));
			vxa0 = _mm512_mask_add_pd(vxa0, k0, vxa0, _mm512_cvtps_pd(_mm256_loadu_ps(wxa_p + j)));
			vxa1 = _mm512_mask_add_pd(vxa1, k1, vxa1, _mm512_cvtps_pd(_mm256_loadu_ps(wxa_p + j + 8)));
		}
		for (int k = 0; k < 16; k += 4)
		{
			s0[mresol_p[j + k + 0] + 1] += (double)wsum_p[j + k + 0];
			s1[mresol_p[j + k + 1] + 1] += (double)wsum_p[j + k + 1];
			s2[mresol_p[j + k + 2] + 1] += (double)wsum_p[j + k + 2];
			s3[mresol_p[j + k + 3] + 1] += (double)wsum_p[j + k + 3];
		}
	}
	double acc_aa = _mm512_reduce_add_pd(_mm512_add_pd(vaa0, vaa1));
	double acc_xa = _mm512_reduce_add_pd(_mm512_add_pd(vxa0, vxa1));
	for (; j < image_size; j++)
	{
		const int r = mresol_p[j];
		if ((unsigned)r <= (unsigned)max_r)
		{
			acc_aa += (double)waa_p[j];
			acc_xa += (double)wxa_p[j];
		}
		s0[r + 1] += (double)wsum_p[j];
	}
	out_aa += acc_aa;
	out_xa += acc_xa;
	double acc_norm = 0.0;
	for (size_t i = 0; i < dvp_n; i++)
	{
		const double v = ((s0[i + 1] + s1[i + 1]) + (s2[i + 1] + s3[i + 1])) * inv_nr_images;
		sigma2_p[i] += v;
		acc_norm += v;
	}
	out_norm += acc_norm;
}
#endif

void reduce_wdiff2s(size_t image_size, const int * __restrict__ mresol_p,
                    const double * __restrict__ dvp, size_t dvp_n,
                    const float * __restrict__ waa_p, const float * __restrict__ wxa_p,
                    const float * __restrict__ wsum_p,
                    double inv_nr_images, bool do_scale,
                    double * __restrict__ sigma2_p,
                    double &out_aa, double &out_xa, double &out_norm)
{
	const size_t nsh = dvp_n + 1;
	if (do_scale && dvp != nullptr && nsh <= 512)
	{
		int max_r = -1;
		bool is_prefix = true;
		for (size_t i = 0; i < dvp_n; i++)
		{
			if (dvp[i] > 3.0)
			{
				if (max_r + 1 == (int)i) max_r = (int)i;
				else { is_prefix = false; break; }
			}
		}
#if defined(__x86_64__) && defined(__GNUC__)
		if (is_prefix && max_r >= 0 && __builtin_cpu_supports("avx512f"))
		{
			reduce_wdiff2s_prefix_avx512(
				image_size, mresol_p, max_r, dvp_n,
				waa_p, wxa_p, wsum_p, inv_nr_images, sigma2_p,
				out_aa, out_xa, out_norm);
			return;
		}
#endif
		double s0[512], s1[512], s2[512], s3[512], dmask[512];
		std::memset(s0, 0, nsh * sizeof(double));
		std::memset(s1, 0, nsh * sizeof(double));
		std::memset(s2, 0, nsh * sizeof(double));
		std::memset(s3, 0, nsh * sizeof(double));
		dmask[0] = 0.0;
		for (size_t i = 0; i < dvp_n; i++) dmask[i + 1] = (dvp[i] > 3.0) ? 1.0 : 0.0;
		double aa0 = 0., aa1 = 0., aa2 = 0., aa3 = 0.;
		double xa0 = 0., xa1 = 0., xa2 = 0., xa3 = 0.;
		size_t j = 0;
		for (; j + 4 <= image_size; j += 4)
		{
			const int r0 = mresol_p[j + 0] + 1;
			const int r1 = mresol_p[j + 1] + 1;
			const int r2 = mresol_p[j + 2] + 1;
			const int r3 = mresol_p[j + 3] + 1;
			const double m0 = dmask[r0], m1 = dmask[r1], m2 = dmask[r2], m3 = dmask[r3];
			aa0 += (double)waa_p[j + 0] * m0; aa1 += (double)waa_p[j + 1] * m1;
			aa2 += (double)waa_p[j + 2] * m2; aa3 += (double)waa_p[j + 3] * m3;
			xa0 += (double)wxa_p[j + 0] * m0; xa1 += (double)wxa_p[j + 1] * m1;
			xa2 += (double)wxa_p[j + 2] * m2; xa3 += (double)wxa_p[j + 3] * m3;
			s0[r0] += (double)wsum_p[j + 0]; s1[r1] += (double)wsum_p[j + 1];
			s2[r2] += (double)wsum_p[j + 2]; s3[r3] += (double)wsum_p[j + 3];
		}
		for (; j < image_size; j++)
		{
			const int r = mresol_p[j] + 1;
			const double m = dmask[r];
			aa0 += (double)waa_p[j] * m;
			xa0 += (double)wxa_p[j] * m;
			s0[r] += (double)wsum_p[j];
		}
		out_aa += (aa0 + aa1) + (aa2 + aa3);
		out_xa += (xa0 + xa1) + (xa2 + xa3);
		double acc_norm = 0.0;
		for (size_t i = 0; i < dvp_n; i++)
		{
			const double v = ((s0[i + 1] + s1[i + 1]) + (s2[i + 1] + s3[i + 1])) * inv_nr_images;
			sigma2_p[i] += v;
			acc_norm += v;
		}
		out_norm += acc_norm;
		return;
	}
	if (!do_scale && nsh <= 512)
	{
		double s0[512], s1[512], s2[512], s3[512];
		std::memset(s0, 0, nsh * sizeof(double));
		std::memset(s1, 0, nsh * sizeof(double));
		std::memset(s2, 0, nsh * sizeof(double));
		std::memset(s3, 0, nsh * sizeof(double));
		size_t j = 0;
		for (; j + 4 <= image_size; j += 4)
		{
			s0[mresol_p[j + 0] + 1] += (double)wsum_p[j + 0];
			s1[mresol_p[j + 1] + 1] += (double)wsum_p[j + 1];
			s2[mresol_p[j + 2] + 1] += (double)wsum_p[j + 2];
			s3[mresol_p[j + 3] + 1] += (double)wsum_p[j + 3];
		}
		for (; j < image_size; j++)
			s0[mresol_p[j] + 1] += (double)wsum_p[j];
		double acc_norm = 0.0;
		for (size_t i = 0; i < dvp_n; i++)
		{
			const double v = ((s0[i + 1] + s1[i + 1]) + (s2[i + 1] + s3[i + 1])) * inv_nr_images;
			sigma2_p[i] += v;
			acc_norm += v;
		}
		out_norm += acc_norm;
		return;
	}
	double acc_aa = 0., acc_xa = 0., acc_norm = 0.;
	for (size_t j = 0; j < image_size; j++)
	{
		const int ires = mresol_p[j];
		if (ires > -1)
		{
			if (do_scale && dvp[ires] > 3.0)
			{
				acc_aa += (double)waa_p[j];
				acc_xa += (double)wxa_p[j];
			}
			const double v = (double)wsum_p[j] * inv_nr_images;
			sigma2_p[ires] += v;
			acc_norm += v;
		}
	}
	if (do_scale)
	{
		out_aa += acc_aa;
		out_xa += acc_xa;
	}
	out_norm += acc_norm;
}

#if defined(__x86_64__)
__attribute__((target("avx512f")))
static void scale_f64_inplace_avx512(double * __restrict__ data, size_t count, double scale)
{
	const __m512d vs = _mm512_set1_pd(scale);
	size_t i = 0;
	for (; i + 16 <= count; i += 16)
	{
		_mm512_storeu_pd(data + i,     _mm512_mul_pd(_mm512_loadu_pd(data + i),     vs));
		_mm512_storeu_pd(data + i + 8, _mm512_mul_pd(_mm512_loadu_pd(data + i + 8), vs));
	}
	for (; i + 8 <= count; i += 8)
		_mm512_storeu_pd(data + i, _mm512_mul_pd(_mm512_loadu_pd(data + i), vs));
	if (i < count)
	{
		const __mmask8 m = (uint8_t)((1u << (count - i)) - 1u);
		_mm512_mask_storeu_pd(data + i, m, _mm512_mul_pd(_mm512_maskz_loadu_pd(m, data + i), vs));
	}
}

__attribute__((target("avx512f")))
static void scale_f64_copy_avx512(const double * __restrict__ src, double * __restrict__ dst, size_t count, double scale)
{
	const __m512d vs = _mm512_set1_pd(scale);
	size_t i = 0;
	for (; i + 16 <= count; i += 16)
	{
		_mm512_storeu_pd(dst + i,     _mm512_mul_pd(_mm512_loadu_pd(src + i),     vs));
		_mm512_storeu_pd(dst + i + 8, _mm512_mul_pd(_mm512_loadu_pd(src + i + 8), vs));
	}
	for (; i + 8 <= count; i += 8)
		_mm512_storeu_pd(dst + i, _mm512_mul_pd(_mm512_loadu_pd(src + i), vs));
	if (i < count)
	{
		const __mmask8 m = (uint8_t)((1u << (count - i)) - 1u);
		_mm512_mask_storeu_pd(dst + i, m, _mm512_mul_pd(_mm512_maskz_loadu_pd(m, src + i), vs));
	}
}

__attribute__((target("avx2")))
static void scale_f64_inplace_avx2(double * __restrict__ data, size_t count, double scale)
{
	const __m256d vs = _mm256_set1_pd(scale);
	size_t i = 0;
	for (; i + 4 <= count; i += 4)
		_mm256_storeu_pd(data + i, _mm256_mul_pd(_mm256_loadu_pd(data + i), vs));
	for (; i < count; i++) data[i] *= scale;
}

__attribute__((target("avx2")))
static void scale_f64_copy_avx2(const double * __restrict__ src, double * __restrict__ dst, size_t count, double scale)
{
	const __m256d vs = _mm256_set1_pd(scale);
	size_t i = 0;
	for (; i + 4 <= count; i += 4)
		_mm256_storeu_pd(dst + i, _mm256_mul_pd(_mm256_loadu_pd(src + i), vs));
	for (; i < count; i++) dst[i] = src[i] * scale;
}
#endif

void scale_f64_inplace(double *data, size_t count, double scale)
{
	if (scale == 1.0 || count == 0) return;
#if defined(__x86_64__)
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) { scale_f64_inplace_avx512(data, count, scale); return; }
	if (has_avx2) { scale_f64_inplace_avx2(data, count, scale); return; }
#endif
	for (size_t i = 0; i < count; i++) data[i] *= scale;
}

void window_scale_f64_pair(const double *src_a, const double *src_b,
                           double *dst_a, double *dst_b,
                           int n, int cur, double scale)
{
	const int ix = n / 2 + 1, ox = cur / 2 + 1;
	const size_t cnt = 2UL * (size_t)ox;
	if (cur == n)
	{
		const size_t total = (size_t)n * cnt;
		if (scale == 1.0)
		{
			if (dst_a != src_a) std::memcpy(dst_a, src_a, total * sizeof(double));
			if (dst_b != src_b) std::memcpy(dst_b, src_b, total * sizeof(double));
			return;
		}
#if defined(__x86_64__)
		static const bool has_avx512 = __builtin_cpu_supports("avx512f");
		static const bool has_avx2 = __builtin_cpu_supports("avx2");
		if (has_avx512)
		{
			scale_f64_copy_avx512(src_a, dst_a, total, scale);
			scale_f64_copy_avx512(src_b, dst_b, total, scale);
			return;
		}
		if (has_avx2)
		{
			scale_f64_copy_avx2(src_a, dst_a, total, scale);
			scale_f64_copy_avx2(src_b, dst_b, total, scale);
			return;
		}
#endif
		for (size_t j = 0; j < total; j++) { dst_a[j] = src_a[j] * scale; dst_b[j] = src_b[j] * scale; }
		return;
	}
#if defined(__x86_64__)
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
#endif
	for (int i = 0; i < cur; i++)
	{
		const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
		const size_t drow = (size_t)i * cnt;
		if (scale == 1.0)
		{
			std::memcpy(dst_a + drow, src_a + srow, cnt * sizeof(double));
			std::memcpy(dst_b + drow, src_b + srow, cnt * sizeof(double));
		}
		else
		{
#if defined(__x86_64__)
			if (has_avx512)
			{
				scale_f64_copy_avx512(src_a + srow, dst_a + drow, cnt, scale);
				scale_f64_copy_avx512(src_b + srow, dst_b + drow, cnt, scale);
				continue;
			}
			if (has_avx2)
			{
				scale_f64_copy_avx2(src_a + srow, dst_a + drow, cnt, scale);
				scale_f64_copy_avx2(src_b + srow, dst_b + drow, cnt, scale);
				continue;
			}
#endif
			for (size_t j = 0; j < cnt; j++)
			{
				dst_a[drow + j] = src_a[srow + j] * scale;
				dst_b[drow + j] = src_b[srow + j] * scale;
			}
		}
	}
}

}
