// SPDX-License-Identifier: GPL-2.0-only

#ifdef _TT_ENABLED

#include "src/acc/tt/tt_bridge.h"

#include <Python.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

// One interpreter per process. RELION runs one MPI rank per card, so one interpreter per card.
//
// Only initialisation is mutexed. The call itself is not: PyGILState_Ensure already serialises the
// Python bytecode, and the tensor work underneath releases the GIL, so RELION's TBB worker threads
// overlap inside the heavy part. An earlier version held a std::mutex across the whole call, which
// serialised the threads a second time and independently of the GIL.

namespace
{
	std::mutex g_init_mutex;
	bool g_tried  = false;                  // init attempted, guarded by g_init_mutex
	std::atomic<bool> g_usable{false};      // read on every call, so atomic
	std::once_flag g_prewarm_once;
	std::thread g_prewarm_thread;
	std::atomic<bool> g_shutdown_done{false};
	std::atomic<long> g_nr_threads{0};
	std::atomic<bool> g_fine_usable{false}; // separate: a fine-side bug must not silently switch
	                                        // the coarse arm back to CPU mid-refinement
	PyObject *g_diff2 = nullptr;            // set once under g_init_mutex, read-only after
	PyObject *g_diff2f = nullptr;
	std::atomic<PyObject*> g_cand{nullptr}; // diff2_coarse_cand, null when the window is off or the entry is absent
	std::atomic<long> g_cand_handled{0};
	std::atomic<long> g_cand_declined{0};
	std::atomic<long> g_cand_n{0};
	std::atomic<long> g_handled{0};
	std::atomic<long> g_declined{0};
	std::atomic<long> g_fine_handled{0};
	std::atomic<long> g_fine_declined{0};

	bool g_check = false;                   // TT_RELION_CHECK, read once at init
	long   g_res_flushed = 0;               // g_res_n at the last flush, guarded by g_res_mutex

	// TT_RELION_CHECK only. diff2Fine stashes its own answer here and declines; diff2FineCheck
	// grades it against RELION's once RELION's kernel has run. Thread-local because RELION calls
	// the kernel from every one of its --j worker threads.
	thread_local std::vector<float> t_ours;
	thread_local bool t_ours_valid = false;

	std::mutex g_res_mutex;
	double g_res_max = 0.0;                 // max |ours - relion| / |relion|
	long   g_res_n = 0;
	long   g_res_exact = 0;                 // entries that came out bit-identical anyway
	long   g_res_bucket[10] = {0};          // count by floor(-log10(relative residual))

	void reportResidualLocked()
	{
		std::fprintf(stderr, "TTBridge: fine residual n=%ld bit_identical=%ld max_rel=%.3e\n",
		             g_res_n, g_res_exact, g_res_max);
		std::fprintf(stderr, "TTBridge: fine residual by -log10(rel):");
		for (int k = 0; k < 10; k++) std::fprintf(stderr, " %d:%ld", k, g_res_bucket[k]);
		std::fprintf(stderr, "\n");
		std::fflush(stderr);
	}

	// Import tt_cryo.refine.relion first, falling back to tt_relion.relion. GIL held.
	PyObject *importRelionModule()
	{
		PyObject *mod = PyImport_ImportModule("tt_cryo.refine.relion");
		if (mod != nullptr)
			return mod;
		PyErr_Clear();
		return PyImport_ImportModule("tt_relion.relion");
	}

	// Returns true when the Python entry points are ready to call.
	bool ensureReady()
	{
		if (g_usable.load(std::memory_order_acquire))
			return true;
		std::lock_guard<std::mutex> lock(g_init_mutex);
		if (g_tried)
			return g_usable.load(std::memory_order_acquire);
		g_tried = true;

		const char *chk = std::getenv("TT_RELION_CHECK");
		g_check = (chk != nullptr && chk[0] != '\0' && !(chk[0] == '0' && chk[1] == '\0'));

		if (!Py_IsInitialized())
		{
			Py_InitializeEx(0);          // 0: do not install signal handlers, RELION owns them
			if (!Py_IsInitialized())
			{
				std::fprintf(stderr, "TTBridge: Py_InitializeEx failed, falling back to CPU\n");
				return false;
			}
			PyEval_SaveThread();         // drop the GIL the main thread now holds
		}

		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *mod = importRelionModule();
		if (mod == nullptr)
		{
			std::fprintf(stderr, "TTBridge: cannot import tt_cryo.refine.relion or tt_relion.relion "
			                     "(is PYTHONPATH set to the tt-cryo checkout?)\n");
			PyErr_Print();
			PyGILState_Release(gil);
			return false;
		}
		PyObject *fn = PyObject_GetAttrString(mod, "diff2_coarse");
		PyObject *fnf = PyObject_GetAttrString(mod, "diff2_fine");
		PyErr_Clear();                   // missing fine entry point is not an error
		const char *win = std::getenv("TT_RELION_CAND_WINDOW");
		PyObject *fnc = (win != nullptr && std::atof(win) > 0.) ? PyObject_GetAttrString(mod, "diff2_coarse_cand") : nullptr;
		PyErr_Clear();                   // nor is a missing candidate entry point
		Py_DECREF(mod);
		if (fn == nullptr || !PyCallable_Check(fn))
		{
			std::fprintf(stderr, "TTBridge: diff2_coarse missing from relion module\n");
			PyErr_Print();
			Py_XDECREF(fn);
			Py_XDECREF(fnf);
			Py_XDECREF(fnc);
			PyGILState_Release(gil);
			return false;
		}
		if (fnc != nullptr && !PyCallable_Check(fnc))
		{
			Py_DECREF(fnc);
			fnc = nullptr;
		}
		PyGILState_Release(gil);
		g_diff2 = fn;
		g_cand.store(fnc, std::memory_order_release);
		g_usable.store(true, std::memory_order_release);
		if (fnf != nullptr && PyCallable_Check(fnf))
		{
			g_diff2f = fnf;
			g_fine_usable.store(true, std::memory_order_release);
		}
		else
		{
			Py_XDECREF(fnf);
			std::fprintf(stderr, "TTBridge: diff2_fine missing, "
			                     "the fine pass stays on RELION's own kernel\n");
		}
		std::fprintf(stderr, "TTBridge: tt_cryo.refine.relion loaded (fine=%s check=%s candidates=%s)\n",
		             g_fine_usable.load() ? "yes" : "no", g_check ? "yes" : "no", fnc ? "yes" : "no");
		std::atexit(&TTBridge::report);  // nothing else calls it, and the no-op trap needs the line
		return true;
	}

	// ---- The hand-out (TT_RELION_NATIVE=1, tt_relion.relion.native_config) ----
	// RELION's --j threads queue their calls here and sleep on a native lock; they never enter the interpreter. A few
	// threads of the bridge (lead) cut the batches, stack them and make one Python call a batch (native_batch), then
	// write each particle's answer into RELION's own buffers. The rules are relion.py's: _take for the cut, _idle
	// (through native_claim) for the chip, and a batch is cut only once it has a chip.

	struct Item
	{
		int kind;                               // 0 dense coarse, 1 candidates, 2 fine, 3 multi2d coarse
		const float *mdl, *eul, *tx, *ty, *re, *im, *corr, *lo, *lt;
		const float *const *mdls = nullptr;     // kind == 3: nr_classes 2D reference pointers
		const float *const *euls = nullptr;     // kind == 3: nr_classes Euler array pointers
		const long *cls_on = nullptr;           // kind == 3: orientation count per class
		long nr_classes = 0;                    // kind == 3: number of 2D classes
		long on, tn, tnum;                      // orientations, translations handed over, translation_num
		uint64_t eh;                            // hash of the orientation set (steers the cut; equality is memcmp)
		const unsigned long *rot, *tidx;        // fine: the samples asked for
		long sig;
		float sum_init;
		std::vector<float> utx, uty;            // fine: the distinct translations asked for
		std::vector<uint32_t> tinv;             //       and each sample's place among them
		float *out;                             // dense coarse [O, T] or fine [sig], added to
		unsigned long *idx; float *val; long cap;
		long n = -1; double best = 0.;
		bool ok = false, done = false;
		double t_in = 0., t_out = 0.;
		std::vector<double> rows;               // fine wavg_fused: [on, tn + 1, shells] (f64)
		std::vector<float> rows_f32;            // fine wavg_fused: [on, tn + 1, shells] (compact f32)
		long shells = 0;
		std::condition_variable cv;
	};

	struct KeptFine
	{
		bool valid = false;
		long on = 0, tn = 0, image_size = 0, shells = 0;
		std::vector<float> eul, tx, ty, ir, ii, corr;
		std::vector<double> rows;
		std::vector<float> rows_f32;
	};
	thread_local KeptFine t_fine;

	struct Group                                // calls that may share a batch: one model, one image geometry, one form
	{
		bool cand = false;
		bool multi2d = false;
		long nr_classes = 0;
		uint64_t multi_eh = 0;                  // kind == 3: hash of cls_on + euls so every batch has same == true
		long nvox, image_size;
		int geom[9]; float pf;
		std::vector<float> sample;              // 1024 evenly spaced model values (relion.py _model_key)
		std::deque<Item*> q;
		bool led = false;
		int running = 0;                        // batches cut and not yet home: the group stays
		double t_open = 0.;                     // the last cut: the wait for partners runs from here
	};

	struct Queue
	{
		std::mutex mu;
		std::condition_variable cv;             // the lead threads: a batch may be due, a chip may be free
		std::vector<std::unique_ptr<Group>> groups;
		long batch = 0, rows = 0, own_rows = 0, min_ori = 0;
		double wait = 0., idle_wait = -1.;
		int in_flight = 0, num_chips = 1;
		bool chips = false;
		PyObject *claim = nullptr, *run = nullptr, *run_multi2d = nullptr;
		double w_queue = 0., w_chip = 0., w_wake = 0.;
	};
	Queue &Q = *new Queue;                      // never destroyed: its threads outlive main
	std::atomic<int> g_native{-1};              // -1 not asked yet, 0 off, 1 on
	thread_local bool t_small = false;          // TT_RELION_MIN_ORI: the coarse call decides, the fine call asks
	const long TILE_ROWS = 512;

	double now()
	{
		return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
	}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
	__attribute__((target("avx512f,avx512dq"), noinline))
	uint64_t hashFloats_avx512(const float *p, long n, uint64_t h)
	{
		const __m512i mul = _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ull);
		__m512i acc = _mm512_set_epi64(
			(long long)(h ^ 0x100000001b3ull), (long long)(h ^ 0x200000001b3ull),
			(long long)(h ^ 0x300000001b3ull), (long long)(h ^ 0x400000001b3ull),
			(long long)(h ^ 0x500000001b3ull), (long long)(h ^ 0x600000001b3ull),
			(long long)(h ^ 0x700000001b3ull), (long long)h);
		long i = 0;
		for (; i + 16 <= n; i += 16)
		{
			__m512i v = _mm512_loadu_si512((const void *)(p + i));
			acc = _mm512_xor_si512(acc, v);
			acc = _mm512_mullo_epi64(acc, mul);
			acc = _mm512_xor_si512(acc, _mm512_srli_epi64(acc, 29));
		}
		uint64_t lanes[8];
		_mm512_storeu_si512((void *)lanes, acc);
		for (int k = 0; k < 8; k++)
		{
			h = (h ^ lanes[k]) * 0x9E3779B97F4A7C15ull;
			h ^= h >> 29;
		}
		for (; i < n; i++)
		{
			uint32_t v;
			std::memcpy(&v, p + i, 4);
			h = (h ^ v) * 0x9E3779B97F4A7C15ull;
			h ^= h >> 29;
		}
		return h;
	}
#endif

	uint64_t hashFloats(const float *p, long n, uint64_t h)
	{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
		static const bool has_avx512dq =
			__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
		if (has_avx512dq && n >= 16)
			return hashFloats_avx512(p, n, h);
#endif
		long i = 0;
		uint64_t h0 = h, h1 = h ^ 0x100000001b3ull, h2 = h ^ 0x200000001b3ull, h3 = h ^ 0x300000001b3ull;
		for (; i + 8 <= n; i += 8)
		{
			uint64_t v0, v1, v2, v3;
			std::memcpy(&v0, p + i, 8);
			std::memcpy(&v1, p + i + 2, 8);
			std::memcpy(&v2, p + i + 4, 8);
			std::memcpy(&v3, p + i + 6, 8);
			h0 = (h0 ^ v0) * 0x9E3779B97F4A7C15ull; h0 ^= h0 >> 29;
			h1 = (h1 ^ v1) * 0x9E3779B97F4A7C15ull; h1 ^= h1 >> 29;
			h2 = (h2 ^ v2) * 0x9E3779B97F4A7C15ull; h2 ^= h2 >> 29;
			h3 = (h3 ^ v3) * 0x9E3779B97F4A7C15ull; h3 ^= h3 >> 29;
		}
		h = (h0 ^ h1) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
		h = (h ^ h2) * 0x9E3779B97F4A7C15ull;  h ^= h >> 29;
		h = (h ^ h3) * 0x9E3779B97F4A7C15ull;  h ^= h >> 29;
		for (; i < n; i++)
		{
			uint32_t v;
			std::memcpy(&v, p + i, 4);
			h = (h ^ v) * 0x9E3779B97F4A7C15ull;
			h ^= h >> 29;
		}
		return h;
	}

	// relion.py _take: how many particles from the head of the queue make the next batch, and whether it is full.
	std::pair<long, bool> take(const Group &g)
	{
		const std::deque<Item*> &q = g.q;
		const bool own = Q.own_rows && q.size() > 1 && (q[0]->eh != q[1]->eh || q[0]->on != q[1]->on);
		const long cap = own ? Q.own_rows : Q.rows;
		long n = 0, rows = 0, whole_n = 0;
		bool full = false;
		const long top = std::min<long>(Q.batch, (long)q.size());
		std::vector<long> cum;
		for (long i = 0; i < top; i++)
		{
			if (n && cap && rows + q[i]->tn > cap) { full = true; break; }
			rows += q[i]->tn;
			n++;
			cum.push_back(rows);
		}
		full = full || n >= Q.batch || (cap && rows >= cap);
		if (cap && rows > TILE_ROWS)
		{
			const long whole = rows / TILE_ROWS * TILE_ROWS;
			if (rows < 0.75 * (whole + TILE_ROWS))
			{
				for (long c : cum) whole_n += c <= whole;
				if (whole_n) return {whole_n, full};
			}
		}
		return {n, full};
	}

	bool claim(bool full, bool peek)
	{
		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *res = PyObject_CallFunction(Q.claim, "ii", (int)full, (int)peek);
		const bool got = res != nullptr && PyObject_IsTrue(res) == 1;
		if (res == nullptr) PyErr_Print();
		Py_XDECREF(res);
		PyGILState_Release(gil);
		return got;
	}

	// One particle's answer from its float32 [tn, on] block.
	bool giveDense(Item &it, const Py_buffer &b)
	{
		if (b.ndim != 2 || b.itemsize != 4 || b.shape[0] != it.tn || b.shape[1] != it.on || b.strides == nullptr)
			return false;
		const char *base = (const char*)b.buf;
		const Py_ssize_t st = b.strides[0], so = b.strides[1];
		auto at = [&](long t, long o) { float v; std::memcpy(&v, base + t * st + o * so, 4); return v; };
		if (it.kind == 2)
		{
			if (so == 4 && (st & 3) == 0)
			{
				const float * __restrict__ src = (const float*)base;
				const long lds = (long)(st >> 2);
				const uint32_t * __restrict__ tinv = it.tinv.data();
				const unsigned long * __restrict__ rot = it.rot;
				float * __restrict__ out = it.out;
				const float si = it.sum_init;
				const long sig = it.sig;
				for (long j = 0; j < sig; j++)
					out[j] += src[(long)tinv[j] * lds + (long)rot[j]] + si;
			}
			else
				for (long j = 0; j < it.sig; j++)
					it.out[j] += at(it.tinv[(size_t)j], (long)it.rot[j]) + it.sum_init;
		}
		else if (it.kind == 3 && so == 4 && (st & 3) == 0)
		{
			const float *src = (const float*)base;
			const long lds = (long)(st >> 2), O = it.on, T = it.tn;
			float *dst = it.out;
			for (long o0 = 0; o0 < O; o0 += 64)
			{
				const long len = std::min<long>(64, O - o0);
				for (long t = 0; t < T; t++)
				{
					const float *sr = src + t * lds + o0;
					float *dr = dst + o0 * T + t;
					for (long o = 0; o < len; o++)
						dr[o * T] = sr[o];
				}
			}
		}
		else if (it.kind == 3)
			for (long o = 0; o < it.on; o++)
				for (long t = 0; t < it.tn; t++)
					it.out[o * it.tn + t] = at(t, o);
		else if (so == 4 && (st & 3) == 0)
		{
			const float *src = (const float*)base;
			const long lds = (long)(st >> 2), O = it.on, T = it.tn;
			float *dst = it.out;
			for (long o0 = 0; o0 < O; o0 += 64)
			{
				const long len = std::min<long>(64, O - o0);
				for (long t = 0; t < T; t++)
				{
					const float *sr = src + t * lds + o0;
					float *dr = dst + o0 * T + t;
					for (long o = 0; o < len; o++)
						dr[o * T] += sr[o];
				}
			}
		}
		else
			for (long o = 0; o < it.on; o++)
				for (long t = 0; t < it.tn; t++)
					it.out[o * it.tn + t] += at(t, o);
		return true;
	}

	// Hands a cut batch to Python and its answers to the callers. Sets ok on the items it served.
	void packBatch(Group &g, const std::vector<Item*> &b, std::vector<float> buf[8], std::vector<long> cnt[2],
	               bool &same_out, long &fine_out)
	{
		const long n = (long)b.size(), S = g.image_size;
		bool same = true;
		for (long i = 1; i < n && same; i++)
			same = b[i]->on == b[0]->on && b[i]->eh == b[0]->eh
			       && (b[i]->eul == b[0]->eul || std::memcmp(b[i]->eul, b[0]->eul, (size_t)b[0]->on * 9 * 4) == 0)
			       && (!g.cand || b[i]->lo == b[0]->lo || std::memcmp(b[i]->lo, b[0]->lo, (size_t)b[0]->on * 4) == 0);
		std::vector<float> &eul = buf[0], &lo = buf[1], &tx = buf[2], &ty = buf[3], &lt = buf[4], &ir = buf[5], &ii = buf[6], &w = buf[7];
		std::vector<long> &on = cnt[0], &tn = cnt[1];
		on.resize((size_t)n);
		tn.resize((size_t)n);
		long fine = 0;
		size_t tot_on = 0, tot_tn = 0;
		for (long i = 0; i < n; i++)
		{
			const Item &it = *b[i];
			on[(size_t)i] = it.on;
			tn[(size_t)i] = it.tn;
			fine += it.kind == 2;
			if (i == 0 || !same) tot_on += (size_t)it.on;
			tot_tn += (size_t)it.tn;
		}
		eul.resize(tot_on * 9);
		lo.resize(g.cand ? tot_on : 0);
		tx.resize(tot_tn);
		ty.resize(tot_tn);
		lt.resize(g.cand ? tot_tn : 0);
		ir.resize((size_t)n * (size_t)S);
		ii.resize((size_t)n * (size_t)S);
		w.resize((size_t)n * (size_t)S);
		size_t o_off = 0, t_off = 0;
		const size_t s_bytes = (size_t)S * sizeof(float);
		for (long i = 0; i < n; i++)
		{
			const Item &it = *b[i];
			if (i == 0 || !same)
			{
				const size_t oi = (size_t)it.on;
				if (oi > 0)
				{
					std::memcpy(eul.data() + o_off * 9, it.eul, oi * 9 * sizeof(float));
					if (g.cand) std::memcpy(lo.data() + o_off, it.lo, oi * sizeof(float));
					o_off += oi;
				}
			}
			const size_t ti = (size_t)it.tn;
			if (ti > 0)
			{
				std::memcpy(tx.data() + t_off, it.tx, ti * sizeof(float));
				std::memcpy(ty.data() + t_off, it.ty, ti * sizeof(float));
				if (g.cand) std::memcpy(lt.data() + t_off, it.lt, ti * sizeof(float));
				t_off += ti;
			}
			if (S > 0)
			{
				const size_t s_off = (size_t)i * (size_t)S;
				std::memcpy(ir.data() + s_off, it.re, s_bytes);
				std::memcpy(ii.data() + s_off, it.im, s_bytes);
				std::memcpy(w.data() + s_off, it.corr, s_bytes);
			}
		}
		same_out = same;
		fine_out = fine;
	}

	void runBatch(Group &g, const std::vector<Item*> &b, std::vector<float> buf[8], std::vector<long> cnt[2],
	              bool prepacked = false, bool pre_same = false, long pre_fine = 0)
	{
		const long n = (long)b.size(), S = g.image_size;
		if (g.multi2d)
		{
			const long K = g.nr_classes;
			std::vector<float> &eul = buf[0], &tx = buf[2], &ty = buf[3], &ir = buf[5], &ii = buf[6], &w = buf[7];
			std::vector<long> &cls_on = cnt[0], &tn = cnt[1];
			eul.clear(); tx.clear(); ty.clear(); ir.clear(); ii.clear(); w.clear();
			cls_on.clear(); tn.clear();
			for (long k = 0; k < K; k++)
			{
				const long ok = b[0]->cls_on[k];
				cls_on.push_back(ok);
				if (ok > 0)
					eul.insert(eul.end(), b[0]->euls[k], b[0]->euls[k] + ok * 9);
			}
			for (long i = 0; i < n; i++)
			{
				const Item &it = *b[i];
				tn.push_back(it.tn);
				tx.insert(tx.end(), it.tx, it.tx + it.tn);
				ty.insert(ty.end(), it.ty, it.ty + it.tn);
				ir.insert(ir.end(), it.re, it.re + S);
				ii.insert(ii.end(), it.im, it.im + S);
				w.insert(w.end(), it.corr, it.corr + S);
			}
			PyGILState_STATE gil = PyGILState_Ensure();
			const Py_ssize_t f = 4, l = (Py_ssize_t)sizeof(long);
			auto view = [&](std::vector<float> &v) { return PyMemoryView_FromMemory((char*)v.data(), (Py_ssize_t)v.size() * f, PyBUF_READ); };
			PyObject *mdls_list = PyList_New(K);
			bool all = mdls_list != nullptr;
			for (long k = 0; k < K && all; k++)
			{
				PyObject *mv = PyMemoryView_FromMemory((char*)b[0]->mdls[k], g.nvox * 2 * f, PyBUF_READ);
				if (mv == nullptr) { all = false; break; }
				PyList_SET_ITEM(mdls_list, k, mv);
			}
			PyObject *a[8] = {
				view(eul), PyMemoryView_FromMemory((char*)cls_on.data(), K * l, PyBUF_READ),
				view(tx), view(ty), PyMemoryView_FromMemory((char*)tn.data(), n * l, PyBUF_READ),
				view(ir), view(ii), view(w)};
			for (int k = 0; k < 8; k++) all = all && a[k] != nullptr;
			PyObject *res = nullptr;
			if (all)
				res = PyObject_CallFunction(Q.run_multi2d, "O(iiiiifii)OOOOOOOO(ddd)",
						mdls_list, g.geom[0], g.geom[1], g.geom[3], g.geom[5], g.geom[6],
						(double)g.pf, g.geom[7], g.geom[8],
						a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
						Q.w_queue, Q.w_chip, Q.w_wake);
			Py_XDECREF(mdls_list);
			for (int k = 0; k < 8; k++) Py_XDECREF(a[k]);
			if (res == nullptr)
			{
				PyErr_Print();
				std::fprintf(stderr, "TTBridge: native_batch_multi2d raised, %ld calls fall back\n", n);
			}
			else if (PyList_Check(res) && PyList_GET_SIZE(res) == n)
			{
				for (long i = 0; i < n; i++)
				{
					Py_buffer v;
					if (PyObject_GetBuffer(PyList_GET_ITEM(res, i), &v, PyBUF_STRIDES) != 0)
					{
						PyErr_Print();
						continue;
					}
					Py_BEGIN_ALLOW_THREADS
					b[i]->ok = giveDense(*b[i], v);
					Py_END_ALLOW_THREADS
					PyBuffer_Release(&v);
				}
			}
			else
				std::fprintf(stderr, "TTBridge: native_batch_multi2d returned no block list\n");
			Py_XDECREF(res);
			PyGILState_Release(gil);
			return;
		}
		bool same = pre_same;
		long fine = pre_fine;
		if (!prepacked)
			packBatch(g, b, buf, cnt, same, fine);
		std::vector<float> &eul = buf[0], &lo = buf[1], &tx = buf[2], &ty = buf[3], &lt = buf[4], &ir = buf[5], &ii = buf[6], &w = buf[7];
		std::vector<long> &on = cnt[0], &tn = cnt[1];

		PyGILState_STATE gil = PyGILState_Ensure();
		const Py_ssize_t f = 4, l = (Py_ssize_t)sizeof(long);
		auto view = [&](std::vector<float> &v) { return PyMemoryView_FromMemory((char*)v.data(), (Py_ssize_t)v.size() * f, PyBUF_READ); };
		PyObject *a[11] = {
			PyMemoryView_FromMemory((char*)b[0]->mdl, g.nvox * 2 * f, PyBUF_READ),
			view(eul), view(lo), PyMemoryView_FromMemory((char*)on.data(), n * l, PyBUF_READ),
			view(tx), view(ty), view(lt), PyMemoryView_FromMemory((char*)tn.data(), n * l, PyBUF_READ),
			view(ir), view(ii), view(w)};
		const char *win = std::getenv("TT_RELION_CAND_WINDOW");
		PyObject *window = g.cand ? PyFloat_FromDouble(std::atof(win ? win : "0")) : (Py_INCREF(Py_None), Py_None);
		bool all = window != nullptr;
		for (int k = 0; k < 11; k++) all = all && a[k] != nullptr;
		PyObject *res = nullptr;
		if (all)
			res = PyObject_CallFunction(Q.run, "O(iiiiiiifii)OiOOOOOOOOOOl(ddd)",
					a[0], g.geom[0], g.geom[1], g.geom[2], g.geom[3], g.geom[4], g.geom[5], g.geom[6],
					(double)g.pf, g.geom[7], g.geom[8], window, (int)same,
					a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], fine,
					Q.w_queue, Q.w_chip, Q.w_wake);
		for (int k = 0; k < 11; k++) Py_XDECREF(a[k]);
		Py_XDECREF(window);
		// Wake waiting leaders as soon as native_batch has released its chip, before unpacking results.
		Py_BEGIN_ALLOW_THREADS
		{
			std::lock_guard<std::mutex> nlk(Q.mu);
			Q.cv.notify_all();
		}
		Py_END_ALLOW_THREADS
		if (res == nullptr)
		{
			PyErr_Print();
			std::fprintf(stderr, "TTBridge: native_batch raised, %ld calls go back to RELION's kernel\n", n);
		}
		else if (g.cand)
		{
			Py_buffer r, o, d, be;
			PyObject *pr, *po, *pd, *pb;
			int have = 0;
			if (PyArg_ParseTuple(res, "OOOO", &pr, &po, &pd, &pb)
			    && PyObject_GetBuffer(pr, &r, PyBUF_C_CONTIGUOUS) == 0 && ++have
			    && PyObject_GetBuffer(po, &o, PyBUF_C_CONTIGUOUS) == 0 && ++have
			    && PyObject_GetBuffer(pd, &d, PyBUF_C_CONTIGUOUS) == 0 && ++have
			    && PyObject_GetBuffer(pb, &be, PyBUF_C_CONTIGUOUS) == 0 && ++have
			    && r.itemsize == 4 && o.itemsize == 4 && d.itemsize == 4 && be.itemsize == 8
			    && o.len == r.len && d.len == r.len && be.len == n * 8)
			{
				Py_BEGIN_ALLOW_THREADS
				const int32_t *row = (const int32_t*)r.buf, *ori = (const int32_t*)o.buf;
				const float *dl = (const float*)d.buf;
				const long K = (long)(r.len / 4);
				long k = 0, r0 = 0;
				struct Cand { unsigned long key; float val; };
				std::vector<Cand> s, tmp;
				uint32_t hist[256];
				for (long i = 0; i < n; i++)
				{
					Item &it = *b[i];
					const long r1 = r0 + it.tn;
					const long k0 = k;
					while (k < K && row[k] < r1) k++;
					const long cnt = k - k0;
					const long r0_cur = r0;
					r0 = r1;
					it.best = ((const double*)be.buf)[i];
					it.ok = true;
					if (cnt > it.cap || !std::isfinite(it.best))
						continue;               // n stays -1: RELION runs the dense pass for this particle
					if (cnt == 0) { it.n = 0; continue; }
					s.resize((size_t)cnt);
					const unsigned long utnum = (unsigned long)it.tnum;
					unsigned long max_key = 0;
					for (long j = 0; j < cnt; j++)
					{
						const long p = k0 + j;
						const unsigned long key = (unsigned long)ori[p] * utnum + (unsigned long)(row[p] - r0_cur);
						if (key > max_key) max_key = key;
						s[(size_t)j] = {key, dl[p]};
					}
					const Cand *res_ptr = s.data();
					if (cnt <= 64)
					{
						std::stable_sort(s.begin(), s.end(), [](const Cand &x, const Cand &y) { return x.key < y.key; });
					}
					else
					{
						tmp.resize((size_t)cnt);
						Cand *src = s.data(), *dst = tmp.data();
						for (unsigned shift = 0; shift < 64 && (max_key >> shift) != 0; shift += 8)
						{
							std::memset(hist, 0, sizeof(hist));
							for (long j = 0; j < cnt; j++) hist[(src[j].key >> shift) & 0xFFu]++;
							uint32_t sum = 0;
							for (int bkt = 0; bkt < 256; bkt++) { uint32_t c = hist[bkt]; hist[bkt] = sum; sum += c; }
							for (long j = 0; j < cnt; j++)
							{
								uint32_t pos = hist[(src[j].key >> shift) & 0xFFu]++;
								dst[pos] = src[j];
							}
							std::swap(src, dst);
						}
						res_ptr = src;
					}
					for (long j = 0; j < cnt; j++) { it.idx[j] = res_ptr[j].key; it.val[j] = res_ptr[j].val; }
					it.n = cnt;
				}
				Py_END_ALLOW_THREADS
			}
			else
			{
				if (PyErr_Occurred()) PyErr_Print();
				std::fprintf(stderr, "TTBridge: native_batch returned no candidate arrays\n");
			}
			if (have > 0) PyBuffer_Release(&r);
			if (have > 1) PyBuffer_Release(&o);
			if (have > 2) PyBuffer_Release(&d);
			if (have > 3) PyBuffer_Release(&be);
		}
		else if (PyTuple_Check(res) && PyTuple_GET_SIZE(res) == 2
		         && PyList_Check(PyTuple_GET_ITEM(res, 0)) && PyList_GET_SIZE(PyTuple_GET_ITEM(res, 0)) == n
		         && PyList_Check(PyTuple_GET_ITEM(res, 1)) && PyList_GET_SIZE(PyTuple_GET_ITEM(res, 1)) == n)
		{
			PyObject *blocks = PyTuple_GET_ITEM(res, 0);
			PyObject *rlist = PyTuple_GET_ITEM(res, 1);
			for (long i = 0; i < n; i++)
			{
				Py_buffer v, rv;
				if (PyObject_GetBuffer(PyList_GET_ITEM(blocks, i), &v, PyBUF_STRIDES) != 0)
				{
					PyErr_Print();
					continue;
				}
				bool has_r = (PyObject_GetBuffer(PyList_GET_ITEM(rlist, i), &rv, PyBUF_C_CONTIGUOUS) == 0);
				if (!has_r) PyErr_Clear();
				Py_BEGIN_ALLOW_THREADS
				b[i]->ok = giveDense(*b[i], v);
				if (has_r && rv.itemsize == 4 && rv.ndim == 3)
				{
					const long nel = (long)(rv.len / 4);
					b[i]->rows_f32.assign((const float*)rv.buf, (const float*)rv.buf + nel);
					b[i]->rows.clear();
					b[i]->shells = (long)rv.shape[2];
				}
				else if (has_r && rv.itemsize == 8 && rv.ndim == 3)
				{
					const long nel = (long)(rv.len / 8);
					b[i]->rows.assign((const double*)rv.buf, (const double*)rv.buf + nel);
					b[i]->rows_f32.clear();
					b[i]->shells = (long)rv.shape[2];
				}
				Py_END_ALLOW_THREADS
				if (has_r) PyBuffer_Release(&rv);
				PyBuffer_Release(&v);
			}
		}
		else if (PyList_Check(res) && PyList_GET_SIZE(res) == n)
		{
			for (long i = 0; i < n; i++)
			{
				Py_buffer v;
				if (PyObject_GetBuffer(PyList_GET_ITEM(res, i), &v, PyBUF_STRIDES) != 0)
				{
					PyErr_Print();
					continue;
				}
				Py_BEGIN_ALLOW_THREADS
				b[i]->ok = giveDense(*b[i], v);
				Py_END_ALLOW_THREADS
				PyBuffer_Release(&v);
			}
		}
		else
			std::fprintf(stderr, "TTBridge: native_batch returned no block list\n");
		Py_XDECREF(res);
		PyGILState_Release(gil);
	}

	void lead()
	{
		std::vector<float> buf[8];
		std::vector<long> cnt[2];
		std::vector<Item*> b;
		// This thread keeps one Python thread state for good: native_claim leaves the chip it booked in a thread-local
		// for native_batch, and a state made per call would take it along when it goes.
		PyGILState_Ensure();
		PyEval_SaveThread();
		std::unique_lock<std::mutex> lk(Q.mu);
		for (;;)
		{
			// A group with a batch due: full, or its first particle has waited out the partners' time.
			static const bool wait_scale = []{
				const char *e = std::getenv("TT_RELION_BATCH_WAIT_SCALE");
				return !(e && e[0] == '0' && e[1] == '\0');
			}();
			Group *g = nullptr;
			double wake = 0.;
			const double t = now();
			for (auto &gp : Q.groups)
			{
				if (gp->led || gp->q.empty()) continue;
				double gw = (wait_scale && gp->image_size >= 20000)
					? std::min(0.200, Q.wait * (double)gp->image_size / 12000.0)
					: Q.wait;
				if (Q.idle_wait >= 0. && Q.in_flight < Q.num_chips && Q.idle_wait < gw)
					gw = Q.idle_wait;
				const double due = std::max(gp->q.front()->t_in, gp->t_open) + gw;
				if (due <= t || take(*gp).second) { g = gp.get(); break; }
				if (wake == 0. || due < wake) wake = due;
			}
			if (g == nullptr)
			{
				if (wake == 0.) Q.cv.wait(lk);
				else Q.cv.wait_for(lk, std::chrono::duration<double>(wake - t));
				continue;
			}
			g->led = true;
			const double t_col = now();
			const auto tk0 = take(*g);
			if (!g->multi2d && tk0.second)
			{
				// Batch is already full: pop it, release the group for the next leader, pack buf[0..7]
				// BEFORE claiming a chip so no chip sits idle during the ~40-50 MB host copy.
				const long n = tk0.first;
				b.assign(g->q.begin(), g->q.begin() + n);
				g->q.erase(g->q.begin(), g->q.begin() + n);
				const double t_cut = now();
				for (Item *it : b) Q.w_queue += t_cut - it->t_in;
				g->led = false;
				g->running++;
				Q.in_flight++;
				g->t_open = t_cut;
				if (!g->q.empty()) Q.cv.notify_all();
				lk.unlock();
				bool pre_same = false;
				long pre_fine = 0;
				packBatch(*g, b, buf, cnt, pre_same, pre_fine);
				if (Q.chips)
				{
					const double t_cl = now();
					while (!claim(true, false))
					{
						lk.lock();
						Q.cv.wait_for(lk, std::chrono::milliseconds(2));
						lk.unlock();
					}
					const double w_cl = now() - t_cl;
					if (w_cl > 0.)
					{
						lk.lock();
						Q.w_chip += w_cl;
						lk.unlock();
					}
				}
				runBatch(*g, b, buf, cnt, true, pre_same, pre_fine);
			}
			else if (!g->multi2d)
			{
				// Non-full due batch: peek until a chip is free (or batch becomes full / reaches stage_min),
				// then pop and pack buf[0..7] BEFORE claiming the chip so the chip does not sit idle during the copy.
				static const long stage_min = []{
					const char *e = std::getenv("TT_RELION_STAGE_MIN");
					return (e && std::atol(e) > 0) ? std::atol(e) : 0;
				}();
				bool was_full = false;
				if (Q.chips)
				{
					bool waited = false;
					int graces = 0;
					for (;;)
					{
						const bool full = take(*g).second || (stage_min > 0 && (long)g->q.size() >= stage_min);
						if (full) { was_full = true; break; }
						const bool grace = waited && graces < 3 && (long)g->q.size() < std::max<long>(2, Q.batch / 4);
						lk.unlock();
						const bool got = claim(false, true);
						lk.lock();
						if (!got)
						{
							waited = true;
							Q.cv.wait_for(lk, std::chrono::milliseconds(2));
						}
						else if (grace)
						{
							graces++;
							const double end = now() + std::min(Q.wait, 0.025);
							while (!take(*g).second && now() < end)
								Q.cv.wait_for(lk, std::chrono::duration<double>(end - now()));
						}
						else
							break;
					}
				}
				const auto tk1 = take(*g);
				const long n = tk1.first;
				was_full = was_full || tk1.second;
				b.assign(g->q.begin(), g->q.begin() + n);
				g->q.erase(g->q.begin(), g->q.begin() + n);
				const double t_cut = now();
				Q.w_chip += t_cut - t_col;
				for (Item *it : b) Q.w_queue += t_cut - it->t_in;
				g->led = false;
				g->running++;
				Q.in_flight++;
				g->t_open = t_cut;
				if (!g->q.empty()) Q.cv.notify_all();
				lk.unlock();
				bool pre_same = false;
				long pre_fine = 0;
				packBatch(*g, b, buf, cnt, pre_same, pre_fine);
				if (Q.chips)
				{
					const double t_cl = now();
					while (!claim(was_full, false))
					{
						lk.lock();
						Q.cv.wait_for(lk, std::chrono::milliseconds(2));
						lk.unlock();
					}
					const double w_cl = now() - t_cl;
					if (w_cl > 0.)
					{
						lk.lock();
						Q.w_chip += w_cl;
						lk.unlock();
					}
				}
				runBatch(*g, b, buf, cnt, true, pre_same, pre_fine);
			}
			else
			{
				if (Q.chips)                        // until a chip is idle, or the batch is full and a chip can queue it
				{
					bool waited = false;
					int graces = 0;
					for (;;)
					{
						const bool full = take(*g).second;
						const bool grace = waited && graces < 3 && !full && (long)g->q.size() < std::max<long>(2, Q.batch / 4);
						lk.unlock();
						const bool got = claim(full, grace);
						lk.lock();
						if (!got)
						{
							waited = true;
							Q.cv.wait_for(lk, std::chrono::milliseconds(2));
						}
						else if (grace)             // a chip came free for a thin batch: a moment for the particles on their way
						{
							graces++;
							const double end = now() + std::min(Q.wait, 0.025);
							while (!take(*g).second && now() < end)
								Q.cv.wait_for(lk, std::chrono::duration<double>(end - now()));
						}
						else
							break;
					}
				}
				const long n = take(*g).first;
				b.assign(g->q.begin(), g->q.begin() + n);
				g->q.erase(g->q.begin(), g->q.begin() + n);
				const double t_cut = now();
				Q.w_chip += t_cut - t_col;
				for (Item *it : b) Q.w_queue += t_cut - it->t_in;
				g->led = false;
				g->running++;
				Q.in_flight++;
				g->t_open = t_cut;
				if (!g->q.empty()) Q.cv.notify_all();   // the next batch collects while this one runs
				lk.unlock();
				runBatch(*g, b, buf, cnt);
			}
			lk.lock();
			g->running--;
			Q.in_flight--;
			const double t_out = now();
			for (Item *it : b)
			{
				it->t_out = t_out;
				it->done = true;
				it->cv.notify_one();
			}
			Q.cv.notify_all();                  // a chip is free
		}
	}

	bool nativeOn()
	{
		int on = g_native.load(std::memory_order_acquire);
		if (on >= 0) return on == 1;
		if (!ensureReady()) return false;
		std::lock_guard<std::mutex> lock(g_init_mutex);
		if ((on = g_native.load(std::memory_order_acquire)) >= 0) return on == 1;
		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *mod = importRelionModule();
		PyObject *cfg = mod ? PyObject_CallMethod(mod, "native_config", nullptr) : nullptr;
		long threads = 0;
		int chips = 0;
		on = 0;
		if (cfg != nullptr && cfg != Py_None
		    && PyArg_ParseTuple(cfg, "ldlllli", &Q.batch, &Q.wait, &Q.rows, &Q.own_rows, &threads, &Q.min_ori, &chips))
		{
			const long nt = g_nr_threads.load(std::memory_order_acquire);
			if (nt > 0 && Q.batch > nt)
				Q.batch = nt;
			Q.chips = chips != 0;
			Q.num_chips = std::max<int>(1, (int)((threads - 2) / 2));
			if (const char *iw = std::getenv("TT_RELION_IDLE_WAIT_MS"); iw && iw[0])
				Q.idle_wait = std::max(0.0, std::atof(iw) * 1e-3);
			Q.claim = PyObject_GetAttrString(mod, "native_claim");
			Q.run = PyObject_GetAttrString(mod, "native_batch");
			Q.run_multi2d = PyObject_GetAttrString(mod, "native_batch_multi2d");
			if (Q.run_multi2d == nullptr) PyErr_Clear();
			on = Q.claim != nullptr && Q.run != nullptr && threads > 0;
			const char *nf = std::getenv("TT_RELION_WAVG_FUSED_NATIVE");
			if (on && !(nf && nf[0] == '0' && nf[1] == '\0'))
			{
				PyObject_SetAttrString(mod, "_native_wavg_fused", Py_True);
				PyObject_SetAttrString(mod, "_native_wavg_fused_f32", Py_True);
			}
		}
		if (cfg != nullptr && PyErr_Occurred()) PyErr_Print();
		PyErr_Clear();                          // a tt_relion without the entry is not an error
		Py_XDECREF(cfg);
		Py_XDECREF(mod);
		PyGILState_Release(gil);
		if (on)
		{
			for (long i = 0; i < threads; i++) std::thread(lead).detach();
			std::fprintf(stderr, "TTBridge: native hand-out on (%ld lead threads, batch %ld)\n", threads, Q.batch);
		}
		g_native.store(on, std::memory_order_release);
		return on == 1;
	}

	// Queues the call with its group and sleeps until its batch is home.
	void submit(Item &it, const float *mdl, int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
	            int maxR, int maxR2_padded, float pf, int imgX, int imgY, long image_size)
	{
		const long z_eff = mdlZ > 0 ? (long)mdlZ : 1L;
		const long nvox = (long)mdlX * (long)mdlY * z_eff, len = nvox * 2;
		const long step = std::max<long>(1, len / 512);
		float sample[1024];
		long ns = 0;
		for (long i = 0; i < len && ns < 512; i += step) sample[ns++] = mdl[i];
		const long idx0 = 2L * (((mdlZ > 0 ? (long)(-mdlInitZ) * (long)mdlY : 0L) - (long)mdlInitY) * (long)mdlX);
		const long c0 = std::max<long>(0, std::min<long>(idx0, std::max<long>(0, len - 512)));
		for (long i = c0; i < len && ns < 1024; i++) sample[ns++] = mdl[i];
		const int geom[9] = {mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, imgX, imgY};
		it.eh = hashFloats(it.eul, it.on * 9, 0);
		if (it.kind == 1) it.eh = hashFloats(it.lo, it.on, it.eh);
		it.t_in = now();

		std::unique_lock<std::mutex> lk(Q.mu);
		Group *g = nullptr;
		for (auto &gp : Q.groups)
			if (!gp->multi2d && gp->cand == (it.kind == 1) && gp->nvox == nvox && gp->image_size == image_size && gp->pf == pf
			    && std::memcmp(gp->geom, geom, sizeof geom) == 0
			    && std::memcmp(gp->sample.data(), sample, (size_t)ns * 4) == 0)
			{ g = gp.get(); break; }
		if (g == nullptr)
		{
			for (size_t i = Q.groups.size(); i-- > 0;)      // an iteration's groups go when the next one's come
				if (Q.groups[i]->q.empty() && !Q.groups[i]->led && !Q.groups[i]->running && Q.groups.size() > 256)
					Q.groups.erase(Q.groups.begin() + (long)i);
			Q.groups.emplace_back(new Group);
			g = Q.groups.back().get();
			g->cand = it.kind == 1; g->nvox = nvox; g->image_size = image_size; g->pf = pf;
			std::memcpy(g->geom, geom, sizeof geom);
			g->sample.assign(sample, sample + ns);
		}
		it.mdl = mdl;
		g->q.push_back(&it);
		if (g->q.size() == 1 || take(*g).second) Q.cv.notify_all();
		it.cv.wait(lk, [&] { return it.done; });
		Q.w_wake += now() - it.t_out;
	}

	// Queues a multi-class 2D coarse call with its group (all K classes together) and sleeps until its batch is home.
	void submitMulti2D(Item &it, const float *const *mdls, long K,
	                   int mdlX, int mdlY, int mdlInitY, int maxR, int maxR2_padded, float pf,
	                   int imgX, int imgY, long image_size)
	{
		const long nvox = (long)mdlX * (long)mdlY, len = nvox * 2;
		const long step = std::max<long>(1, len / 16);
		const long idx0 = 2L * (-(long)mdlInitY * (long)mdlX);
		const long c0 = std::max<long>(0, std::min<long>(idx0, std::max<long>(0, len - 16)));
		std::vector<float> sample;
		sample.reserve((size_t)K * 32);
		for (long k = 0; k < K; k++)
		{
			const float *m = mdls[k];
			long ns = 0;
			for (long i = 0; i < len && ns < 16; i += step, ns++) sample.push_back(m[i]);
			for (long i = c0; i < len && ns < 32; i++, ns++) sample.push_back(m[i]);
		}
		const int geom[9] = {mdlX, mdlY, 0, mdlInitY, 0, maxR, maxR2_padded, imgX, imgY};
		uint64_t eh = 0x517cc1b727220a95ull ^ (uint64_t)K;
		for (long k = 0; k < K; k++)
		{
			const long ok = it.cls_on[k];
			eh = (eh ^ (uint64_t)ok) * 0x9E3779B97F4A7C15ull;
			if (ok > 0) eh = hashFloats(it.euls[k], ok * 9, eh);
		}
		it.eh = eh;
		it.t_in = now();

		std::unique_lock<std::mutex> lk(Q.mu);
		Group *g = nullptr;
		for (auto &gp : Q.groups)
			if (gp->multi2d && gp->nr_classes == K && gp->nvox == nvox && gp->image_size == image_size
			    && gp->pf == pf && gp->multi_eh == eh
			    && std::memcmp(gp->geom, geom, sizeof geom) == 0
			    && gp->sample.size() == sample.size()
			    && std::memcmp(gp->sample.data(), sample.data(), sample.size() * sizeof(float)) == 0)
			{ g = gp.get(); break; }
		if (g == nullptr)
		{
			for (size_t i = Q.groups.size(); i-- > 0;)
				if (Q.groups[i]->q.empty() && !Q.groups[i]->led && !Q.groups[i]->running && Q.groups.size() > 256)
					Q.groups.erase(Q.groups.begin() + (long)i);
			Q.groups.emplace_back(new Group);
			g = Q.groups.back().get();
			g->multi2d = true; g->nr_classes = K; g->multi_eh = eh;
			g->nvox = nvox; g->image_size = image_size; g->pf = pf;
			std::memcpy(g->geom, geom, sizeof geom);
			g->sample.swap(sample);
		}
		it.mdls = mdls;
		it.nr_classes = K;
		g->q.push_back(&it);
		if (g->q.size() == 1 || take(*g).second) Q.cv.notify_all();
		it.cv.wait(lk, [&] { return it.done; });
		Q.w_wake += now() - it.t_out;
	}
	static long coarseMinWork()
	{
		static const long v = []{
			const char *e = std::getenv("TT_RELION_COARSE_MIN_WORK");
			if (e && e[0]) return std::atol(e);
			const char *be = std::getenv("TT_RELION_BACKEND");
			return (be && std::strcmp(be, "ttnn") == 0) ? 1000000L : 0L;
		}();
		return v;
	}

	static long fineMinWork()
	{
		static const long v = []{
			const char *e = std::getenv("TT_RELION_FINE_MIN_WORK");
			if (e && e[0]) return std::atol(e);
			const char *be = std::getenv("TT_RELION_BACKEND");
			return (be && std::strcmp(be, "ttnn") == 0) ? 5000000L : 0L;
		}();
		return v;
	}
}

namespace TTBridge
{

bool diff2Coarse(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		float *diff2s,
		long orientation_num, long translation_num, long image_size)
{
	const long min_work = coarseMinWork();
	if (min_work > 0 && (double)orientation_num * (double)translation_num * (double)image_size < (double)min_work)
	{
		g_declined.fetch_add(1);
		return false;
	}
	if (!ensureReady())
	{
		g_declined.fetch_add(1);
		return false;
	}
	if (nativeOn())
	{
		Item it;
		it.kind = 0;
		it.eul = eulers; it.tx = trans_x; it.ty = trans_y; it.re = Fimg_real; it.im = Fimg_imag; it.corr = corr_img;
		it.on = orientation_num; it.tn = it.tnum = translation_num; it.out = diff2s;
		t_small = Q.min_ori && orientation_num < Q.min_ori;
		if (!t_small)
			submit(it, mdlComplex, mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY, image_size);
		if (it.ok) g_handled.fetch_add(1); else g_declined.fetch_add(1);
		return it.ok;
	}

	PyGILState_STATE gil = PyGILState_Ensure();

	const long nvox = (long)mdlX * (long)mdlY * (mdlZ > 0 ? (long)mdlZ : 1L);
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);

	PyObject *a_mdl  = PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ);
	PyObject *a_eul  = PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ);
	PyObject *a_tx   = PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ);
	PyObject *a_ty   = PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ);
	PyObject *a_re   = PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ);
	PyObject *a_im   = PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ);
	PyObject *a_corr = PyMemoryView_FromMemory((char*)corr_img,   image_size * f, PyBUF_READ);
	PyObject *a_out  = PyMemoryView_FromMemory((char*)diff2s,
	                                           orientation_num * translation_num * f, PyBUF_WRITE);

	PyObject *res = nullptr;
	if (a_mdl && a_eul && a_tx && a_ty && a_re && a_im && a_corr && a_out)
		res = PyObject_CallFunction(g_diff2, "OOOOOOOOiiiiiiifiilll",
				a_mdl, a_eul, a_tx, a_ty, a_re, a_im, a_corr, a_out,
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY,
				orientation_num, translation_num, image_size);

	Py_XDECREF(a_mdl); Py_XDECREF(a_eul); Py_XDECREF(a_tx); Py_XDECREF(a_ty);
	Py_XDECREF(a_re);  Py_XDECREF(a_im);  Py_XDECREF(a_corr); Py_XDECREF(a_out);

	bool handled = false;
	if (res == nullptr)
	{
		// A Python-side failure is a bug, not a shape we decline. Print it once and stop trying, so
		// the run finishes on the CPU path instead of drowning the log.
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: diff2_coarse raised, disabling the device path\n");
		g_usable.store(false, std::memory_order_release);
	}
	else
	{
		handled = PyObject_IsTrue(res) == 1;
		Py_DECREF(res);
	}
	PyGILState_Release(gil);

	if (handled) g_handled.fetch_add(1); else g_declined.fetch_add(1);
	return handled;
}

bool candOn()
{
	return ensureReady() && g_cand.load(std::memory_order_acquire) != nullptr && !g_check;
}

double candWindow()
{
	const char *win = std::getenv("TT_RELION_CAND_WINDOW");
	return (win != nullptr && win[0] != '\0') ? std::atof(win) : 0.0;
}

bool diff2CoarseMulti2D(
		const float *const *mdlComplexes, long nr_classes,
		int mdlX, int mdlY, int mdlInitY,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *const *eulers, const long *orientation_nums,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		float *diff2s_out,
		long translation_num, long image_size)
{
	static const bool enabled = []{
		const char *e = std::getenv("TT_RELION_MULTI2D");
		return !(e && e[0] == '0' && e[1] == '\0');
	}();
	if (!enabled || nr_classes <= 1 || translation_num <= 0 || image_size <= 0)
		return false;
	long total_on = 0;
	for (long k = 0; k < nr_classes; k++) total_on += orientation_nums[k];
	if (total_on <= 0)
		return false;
	const long min_work = coarseMinWork();
	if (min_work > 0 && (double)total_on * (double)translation_num * (double)image_size < (double)min_work)
	{
		g_declined.fetch_add(1);
		return false;
	}
	if (!ensureReady() || !nativeOn() || Q.run_multi2d == nullptr)
		return false;
	Item it;
	it.kind = 3;
	it.euls = eulers;
	it.cls_on = orientation_nums;
	it.tx = trans_x; it.ty = trans_y;
	it.re = Fimg_real; it.im = Fimg_imag; it.corr = corr_img;
	it.on = total_on; it.tn = it.tnum = translation_num;
	it.out = diff2s_out;
	t_small = Q.min_ori && total_on < Q.min_ori;
	if (!t_small)
		submitMulti2D(it, mdlComplexes, nr_classes, mdlX, mdlY, mdlInitY,
		              maxR, maxR2_padded, padding_factor, imgX, imgY, image_size);
	if (it.ok) g_handled.fetch_add(1); else g_declined.fetch_add(1);
	return it.ok;
}

long diff2CoarseCand(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		const float *lo, const float *lt,
		unsigned long *idx, float *val, long cap, double *best,
		long orientation_num, long translation_num, long image_size)
{
	const long min_work = coarseMinWork();
	if (min_work > 0 && (double)orientation_num * (double)translation_num * (double)image_size < (double)min_work)
	{
		g_cand_declined.fetch_add(1);
		return -1;
	}
	PyObject *fn = ensureReady() && !g_check ? g_cand.load(std::memory_order_acquire) : nullptr;
	if (fn == nullptr || !g_usable.load(std::memory_order_acquire))
		return -1;
	if (nativeOn())
	{
		Item it;
		it.kind = 1;
		it.eul = eulers; it.tx = trans_x; it.ty = trans_y; it.re = Fimg_real; it.im = Fimg_imag; it.corr = corr_img;
		it.lo = lo; it.lt = lt; it.idx = idx; it.val = val; it.cap = cap;
		it.on = orientation_num; it.tn = it.tnum = translation_num;
		t_small = Q.min_ori && orientation_num < Q.min_ori;
		if (!t_small)
			submit(it, mdlComplex, mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY, image_size);
		if (it.n >= 0) { *best = it.best; g_cand_handled.fetch_add(1); g_cand_n.fetch_add(it.n); } else g_cand_declined.fetch_add(1);
		return it.n;
	}

	PyGILState_STATE gil = PyGILState_Ensure();

	const long nvox = (long)mdlX * (long)mdlY * (mdlZ > 0 ? (long)mdlZ : 1L);
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);

	PyObject *a_mdl  = PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ);
	PyObject *a_eul  = PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ);
	PyObject *a_tx   = PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ);
	PyObject *a_ty   = PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ);
	PyObject *a_re   = PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ);
	PyObject *a_im   = PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ);
	PyObject *a_corr = PyMemoryView_FromMemory((char*)corr_img,   image_size * f, PyBUF_READ);
	PyObject *a_lo   = PyMemoryView_FromMemory((char*)lo,         orientation_num * f, PyBUF_READ);
	PyObject *a_lt   = PyMemoryView_FromMemory((char*)lt,         translation_num * f, PyBUF_READ);
	PyObject *a_idx  = PyMemoryView_FromMemory((char*)idx, cap * (Py_ssize_t)sizeof(unsigned long), PyBUF_WRITE);
	PyObject *a_val  = PyMemoryView_FromMemory((char*)val, cap * f, PyBUF_WRITE);

	PyObject *res = nullptr;
	if (a_mdl && a_eul && a_tx && a_ty && a_re && a_im && a_corr && a_lo && a_lt && a_idx && a_val)
		res = PyObject_CallFunction(fn, "OOOOOOOOOOOiiiiiiifiilll",
				a_mdl, a_eul, a_tx, a_ty, a_re, a_im, a_corr, a_lo, a_lt, a_idx, a_val,
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY,
				orientation_num, translation_num, image_size);

	Py_XDECREF(a_mdl); Py_XDECREF(a_eul); Py_XDECREF(a_tx); Py_XDECREF(a_ty);
	Py_XDECREF(a_re);  Py_XDECREF(a_im);  Py_XDECREF(a_corr);
	Py_XDECREF(a_lo);  Py_XDECREF(a_lt);  Py_XDECREF(a_idx); Py_XDECREF(a_val);

	long n = -1;
	if (res == nullptr)
	{
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: diff2_coarse_cand raised, the coarse pass goes back to the dense block\n");
		g_cand.store(nullptr, std::memory_order_release);
	}
	else
	{
		if (res != Py_None && !PyArg_ParseTuple(res, "ld", &n, best))
		{
			PyErr_Print();
			n = -1;
		}
		Py_DECREF(res);
	}
	PyGILState_Release(gil);

	if (n >= 0) { g_cand_handled.fetch_add(1); g_cand_n.fetch_add(n); } else g_cand_declined.fetch_add(1);
	return n;
}

bool diff2Fine(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		const unsigned long *rot_idx, const unsigned long *trans_idx,
		float *diff2s, float sum_init,
		long orientation_num, long translation_num, long significant_num,
		long image_size, long job_num_count)
{
	t_ours_valid = false;
	if (significant_num <= 0)
	{
		g_fine_declined.fetch_add(1);
		return false;
	}
	const long fine_min_work = fineMinWork();
	if (fine_min_work > 0 && (double)significant_num * (double)image_size < (double)fine_min_work)
	{
		g_fine_declined.fetch_add(1);
		return false;
	}
	if (!ensureReady() || !g_fine_usable.load(std::memory_order_acquire))
	{
		g_fine_declined.fetch_add(1);
		return false;
	}

	if (nativeOn())
	{
		Item it;
		it.kind = 2;
		it.eul = eulers; it.re = Fimg_real; it.im = Fimg_imag; it.corr = corr_img;
		it.on = orientation_num; it.tnum = translation_num;
		it.rot = rot_idx; it.tidx = trans_idx; it.sig = significant_num; it.sum_init = sum_init; it.out = diff2s;
		// The fine pass asks for the children of the significant coarse samples: a handful of the oversampled
		// translations. Only those are scored, in ascending order, as in RELION's own kernel.
		int32_t place_stk[256];
		std::vector<int32_t> place_vec;
		int32_t *place = place_stk;
		if (translation_num > 256)
		{
			place_vec.assign((size_t)translation_num, -1);
			place = place_vec.data();
		}
		else
			std::memset(place_stk, 0xFF, (size_t)translation_num * sizeof(int32_t));
		for (long j = 0; j < significant_num; j++) place[trans_idx[j]] = 0;
		for (long t = 0; t < translation_num; t++)
			if (place[t] == 0)
			{
				place[t] = (int32_t)it.utx.size();
				it.utx.push_back(trans_x[t]); it.uty.push_back(trans_y[t]);
			}
		it.tinv.resize((size_t)significant_num);
		for (long j = 0; j < significant_num; j++) it.tinv[(size_t)j] = (uint32_t)place[trans_idx[j]];
		it.tx = it.utx.data(); it.ty = it.uty.data(); it.tn = (long)it.utx.size();
		if (!t_small)
			submit(it, mdlComplex, mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded, padding_factor, imgX, imgY, image_size);
		if (it.ok && (!it.rows.empty() || !it.rows_f32.empty()) && it.shells > 0)
		{
			t_fine.valid = true;
			t_fine.on = orientation_num;
			t_fine.tn = (long)it.utx.size();
			t_fine.image_size = image_size;
			t_fine.shells = it.shells;
			t_fine.eul.assign(eulers, eulers + orientation_num * 9);
			t_fine.tx.swap(it.utx);
			t_fine.ty.swap(it.uty);
			t_fine.ir.assign(Fimg_real, Fimg_real + image_size);
			t_fine.ii.assign(Fimg_imag, Fimg_imag + image_size);
			t_fine.corr.assign(corr_img, corr_img + image_size);
			t_fine.rows.swap(it.rows);
			t_fine.rows_f32.swap(it.rows_f32);
		}
		else
			t_fine.valid = false;
		if (it.ok) g_fine_handled.fetch_add(1); else g_fine_declined.fetch_add(1);
		return it.ok;
	}

	// In check mode the answer goes into a private buffer and the call declines, so RELION's own
	// kernel still writes diff2s and diff2FineCheck has two independent answers to grade.
	float *dst = diff2s;
	if (g_check)
	{
		t_ours.assign((size_t)significant_num, 0.0f);
		dst = t_ours.data();
	}

	PyGILState_STATE gil = PyGILState_Ensure();

	const long nvox = (long)mdlX * (long)mdlY * (mdlZ > 0 ? (long)mdlZ : 1L);
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);
	const Py_ssize_t u = (Py_ssize_t)sizeof(unsigned long);

	PyObject *a_mdl  = PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ);
	PyObject *a_eul  = PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ);
	PyObject *a_tx   = PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ);
	PyObject *a_ty   = PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ);
	PyObject *a_re   = PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ);
	PyObject *a_im   = PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ);
	PyObject *a_corr = PyMemoryView_FromMemory((char*)corr_img,   image_size * f, PyBUF_READ);
	PyObject *a_ri   = PyMemoryView_FromMemory((char*)rot_idx,    significant_num * u, PyBUF_READ);
	PyObject *a_ti   = PyMemoryView_FromMemory((char*)trans_idx,  significant_num * u, PyBUF_READ);
	PyObject *a_out  = PyMemoryView_FromMemory((char*)dst,        significant_num * f, PyBUF_WRITE);

	PyObject *res = nullptr;
	if (a_mdl && a_eul && a_tx && a_ty && a_re && a_im && a_corr && a_ri && a_ti && a_out)
		res = PyObject_CallFunction(g_diff2f, "OOOOOOOOOOiiiiiiifiiflllll",
				a_mdl, a_eul, a_tx, a_ty, a_re, a_im, a_corr, a_ri, a_ti, a_out,
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY, (double)sum_init,
				orientation_num, translation_num, significant_num, image_size, job_num_count);

	Py_XDECREF(a_mdl); Py_XDECREF(a_eul); Py_XDECREF(a_tx); Py_XDECREF(a_ty);
	Py_XDECREF(a_re);  Py_XDECREF(a_im);  Py_XDECREF(a_corr);
	Py_XDECREF(a_ri);  Py_XDECREF(a_ti);  Py_XDECREF(a_out);

	bool handled = false;
	if (res == nullptr)
	{
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: diff2_fine raised, disabling the fine device path\n");
		g_fine_usable.store(false, std::memory_order_release);
	}
	else
	{
		handled = PyObject_IsTrue(res) == 1;
		Py_DECREF(res);
	}
	PyGILState_Release(gil);

	if (g_check)
	{
		t_ours_valid = handled;
		if (handled) g_fine_handled.fetch_add(1); else g_fine_declined.fetch_add(1);
		return false;                    // let RELION compute its own answer to grade against
	}

	if (handled) g_fine_handled.fetch_add(1); else g_fine_declined.fetch_add(1);
	return handled;
}

namespace {

// Pure C++ implementation of relion.py:_wavg_fused + wavg_shells output packing.
// Runs on the particle thread with zero Python GIL acquisition, zero locks, and reused thread_local buffers.
// Returns true if the particle's fine-pass shell rows satisfied every validity check and outputs were written.
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f")))
bool wavg_pixel_pass_avx512(
		long P, long S,
		const int * __restrict__ ires,
		const float * __restrict__ ctfs,
		const float * __restrict__ Fimg_real,
		const float * __restrict__ Fimg_imag,
		const float * __restrict__ kf_c,
		const float * __restrict__ kf_ir,
		const float * __restrict__ kf_ii,
		bool refs_are_ctf_corrected, double g_const,
		int * __restrict__ first_p, int * __restrict__ second_p,
		int * __restrict__ cnt_p, double * __restrict__ half_p,
		double * __restrict__ x2_sh_p, double * __restrict__ x2_dead_p,
		bool &has_origin)
{
	double max_re = 0.0, max_im = 0.0, max_err_re = 0.0, max_err_im = 0.0;
	auto do_scalar = [&](long p) -> bool {
		const int s = ires[p];
		if (s < 0) return true;
		if (s >= S) return false;
		if (first_p[s] < 0) first_p[s] = (int)p;
		else if (second_p[s] < 0) second_p[s] = (int)p;
		const double gp = refs_are_ctf_corrected ? (double)ctfs[p] : g_const;
		const double rep = (double)Fimg_real[p], imp = (double)Fimg_imag[p];
		const double cp = (double)kf_c[p];
		const double x2p = rep * rep + imp * imp;
		x2_sh_p[s] += x2p;
		bool live = std::fabs(gp) > 1e-8;
		if (p == 0 && live && cp == 0.0) { has_origin = true; live = false; }
		if (live) {
			if (cp <= 0.0) return false;
			const double are = std::fabs(rep), aim = std::fabs(imp);
			if (are > max_re) max_re = are;
			if (aim > max_im) max_im = aim;
			const double ere = std::fabs((double)kf_ir[p] * gp - rep);
			const double eim = std::fabs((double)kf_ii[p] * gp - imp);
			if (ere > max_err_re) max_err_re = ere;
			if (eim > max_err_im) max_err_im = eim;
			const double two_gp2 = 2.0 * gp * gp;
			if (cnt_p[s] == 0) { half_p[s] = cp / two_gp2; cnt_p[s] = 1; }
			else if (std::fabs(cp - half_p[s] * two_gp2) > 2e-5 * cp) return false;
		} else {
			if (!(p == 0 && has_origin)) {
				if (cp != 0.0) return false;
				x2_dead_p[s] += x2p;
			}
		}
		return true;
	};

	if (P > 0 && !do_scalar(0)) return false;

	const __m512d vzero = _mm512_setzero_pd();
	const __m512d veps = _mm512_set1_pd(1e-8);
	const __m512d vtwo = _mm512_set1_pd(2.0);
	const __m512d vtol = _mm512_set1_pd(2e-5);
	const __m512d vg_const = _mm512_set1_pd(g_const);
	const __m256i vSm1 = _mm256_set1_epi32((int)S - 1);
	const __m256i vzero32 = _mm256_setzero_si256();

	__m512d vmax_re = _mm512_set1_pd(max_re);
	__m512d vmax_im = _mm512_set1_pd(max_im);
	__m512d vmax_err_re = _mm512_set1_pd(max_err_re);
	__m512d vmax_err_im = _mm512_set1_pd(max_err_im);

	// 4-stripe shell accumulation breaks serial fp64 RMW chains when adjacent pixels hit the same shell.
	double x2_stk[4][256];
	std::vector<double> x2_heap;
	double *x2_0, *x2_1, *x2_2, *x2_3;
	if (S <= 256) {
		x2_0 = x2_stk[0]; x2_1 = x2_stk[1]; x2_2 = x2_stk[2]; x2_3 = x2_stk[3];
		std::memset(x2_0, 0, (size_t)S * sizeof(double));
		std::memset(x2_1, 0, (size_t)S * sizeof(double));
		std::memset(x2_2, 0, (size_t)S * sizeof(double));
		std::memset(x2_3, 0, (size_t)S * sizeof(double));
	} else {
		x2_heap.assign((size_t)(4 * S), 0.0);
		x2_0 = x2_heap.data();
		x2_1 = x2_0 + S;
		x2_2 = x2_1 + S;
		x2_3 = x2_2 + S;
	}

	long p = 1;
	for (; p + 8 <= P; p += 8) {
		__m256i vs = _mm256_loadu_si256((const __m256i *)(ires + p));
		__m256i vge = _mm256_cmpgt_epi32(vs, vSm1);
		if (__builtin_expect(!_mm256_testz_si256(vge, vge), 0)) return false;
		__m256i vneg = _mm256_cmpgt_epi32(vzero32, vs);
		int neg_bits = _mm256_movemask_ps(_mm256_castsi256_ps(vneg));
		__mmask8 valid_m = (unsigned char)(~neg_bits);
		if (!valid_m) continue;

		__m512d vgp = refs_are_ctf_corrected ? _mm512_cvtps_pd(_mm256_loadu_ps(ctfs + p)) : vg_const;
		__m512d vrep = _mm512_cvtps_pd(_mm256_loadu_ps(Fimg_real + p));
		__m512d vimp = _mm512_cvtps_pd(_mm256_loadu_ps(Fimg_imag + p));
		__m512d vcp  = _mm512_cvtps_pd(_mm256_loadu_ps(kf_c + p));
		__m512d vx2  = _mm512_fmadd_pd(vrep, vrep, _mm512_mul_pd(vimp, vimp));

		__m512d vagp = _mm512_abs_pd(vgp);
		__mmask8 live_m = _mm512_mask_cmp_pd_mask(valid_m, vagp, veps, _CMP_GT_OQ);

		if (__builtin_expect(live_m == 0xFF, 1)) {
			if (__builtin_expect(_mm512_cmp_pd_mask(vcp, vzero, _CMP_LE_OQ) != 0, 0)) return false;
			vmax_re = _mm512_max_pd(vmax_re, _mm512_abs_pd(vrep));
			vmax_im = _mm512_max_pd(vmax_im, _mm512_abs_pd(vimp));
			__m512d vkir = _mm512_cvtps_pd(_mm256_loadu_ps(kf_ir + p));
			__m512d vkii = _mm512_cvtps_pd(_mm256_loadu_ps(kf_ii + p));
			vmax_err_re = _mm512_max_pd(vmax_err_re, _mm512_abs_pd(_mm512_fmsub_pd(vkir, vgp, vrep)));
			vmax_err_im = _mm512_max_pd(vmax_err_im, _mm512_abs_pd(_mm512_fmsub_pd(vkii, vgp, vimp)));

			__m512d vtwo_gp2 = _mm512_mul_pd(vtwo, _mm512_mul_pd(vgp, vgp));
			alignas(64) double x2_arr[8];
			_mm512_store_pd(x2_arr, vx2);

			const int s0 = ires[p + 0], s1 = ires[p + 1], s2 = ires[p + 2], s3 = ires[p + 3];
			const int s4 = ires[p + 4], s5 = ires[p + 5], s6 = ires[p + 6], s7 = ires[p + 7];

			x2_0[s0] += x2_arr[0];
			x2_1[s1] += x2_arr[1];
			x2_2[s2] += x2_arr[2];
			x2_3[s3] += x2_arr[3];
			x2_0[s4] += x2_arr[4];
			x2_1[s5] += x2_arr[5];
			x2_2[s6] += x2_arr[6];
			x2_3[s7] += x2_arr[7];

			const int need_init = (second_p[s0] | second_p[s1] | second_p[s2] | second_p[s3] |
			                       second_p[s4] | second_p[s5] | second_p[s6] | second_p[s7]);
			const int all_cnt   = (cnt_p[s0] & cnt_p[s1] & cnt_p[s2] & cnt_p[s3] &
			                       cnt_p[s4] & cnt_p[s5] & cnt_p[s6] & cnt_p[s7]);
			if (__builtin_expect(need_init >= 0 && all_cnt != 0, 1)) {
				alignas(64) double hp[8] = {
					half_p[s0], half_p[s1], half_p[s2], half_p[s3],
					half_p[s4], half_p[s5], half_p[s6], half_p[s7]
				};
				__m512d vhp = _mm512_load_pd(hp);
				__m512d vdiff = _mm512_abs_pd(_mm512_fnmadd_pd(vhp, vtwo_gp2, vcp));
				if (__builtin_expect(_mm512_cmp_pd_mask(vdiff, _mm512_mul_pd(vtol, vcp), _CMP_GT_OQ) != 0, 0))
					return false;
			} else {
				alignas(64) double cp_arr[8], tgp2_arr[8];
				_mm512_store_pd(cp_arr, vcp);
				_mm512_store_pd(tgp2_arr, vtwo_gp2);
				const int sa[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
				for (int k = 0; k < 8; k++) {
					const int s = sa[k];
					if (first_p[s] < 0) first_p[s] = (int)(p + k);
					else if (second_p[s] < 0) second_p[s] = (int)(p + k);
					if (cnt_p[s] == 0) { half_p[s] = cp_arr[k] / tgp2_arr[k]; cnt_p[s] = 1; }
					else if (std::fabs(cp_arr[k] - half_p[s] * tgp2_arr[k]) > 2e-5 * cp_arr[k]) return false;
				}
			}
			continue;
		}

		__mmask8 dead_m = valid_m & (~live_m);
		if (live_m) {
			if (_mm512_mask_cmp_pd_mask(live_m, vcp, vzero, _CMP_LE_OQ)) return false;
			vmax_re = _mm512_mask_max_pd(vmax_re, live_m, vmax_re, _mm512_abs_pd(vrep));
			vmax_im = _mm512_mask_max_pd(vmax_im, live_m, vmax_im, _mm512_abs_pd(vimp));

			__m512d vkir = _mm512_cvtps_pd(_mm256_loadu_ps(kf_ir + p));
			__m512d vkii = _mm512_cvtps_pd(_mm256_loadu_ps(kf_ii + p));
			vmax_err_re = _mm512_mask_max_pd(vmax_err_re, live_m, vmax_err_re, _mm512_abs_pd(_mm512_fmsub_pd(vkir, vgp, vrep)));
			vmax_err_im = _mm512_mask_max_pd(vmax_err_im, live_m, vmax_err_im, _mm512_abs_pd(_mm512_fmsub_pd(vkii, vgp, vimp)));
		}
		if (dead_m) {
			if (_mm512_mask_cmp_pd_mask(dead_m, vcp, vzero, _CMP_NEQ_UQ)) return false;
		}

		__m512d vtwo_gp2 = _mm512_mul_pd(vtwo, _mm512_mul_pd(vgp, vgp));
		alignas(64) double x2_arr[8], cp_arr[8], tgp2_arr[8];
		_mm512_store_pd(x2_arr, vx2);
		if (live_m) {
			_mm512_store_pd(cp_arr, vcp);
			_mm512_store_pd(tgp2_arr, vtwo_gp2);
		}
		unsigned m = valid_m;
		while (m) {
			int k = __builtin_ctz(m);
			m &= m - 1;
			const int s = ires[p + k];
			if (first_p[s] < 0) first_p[s] = (int)(p + k);
			else if (second_p[s] < 0) second_p[s] = (int)(p + k);
			x2_0[s] += x2_arr[k];
			if ((live_m >> k) & 1) {
				if (cnt_p[s] == 0) { half_p[s] = cp_arr[k] / tgp2_arr[k]; cnt_p[s] = 1; }
				else if (std::fabs(cp_arr[k] - half_p[s] * tgp2_arr[k]) > 2e-5 * cp_arr[k]) return false;
			} else {
				x2_dead_p[s] += x2_arr[k];
			}
		}
	}
	for (long s = 0; s < S; s++)
		x2_sh_p[s] += (x2_0[s] + x2_1[s]) + (x2_2[s] + x2_3[s]);
	max_re = _mm512_reduce_max_pd(vmax_re);
	max_im = _mm512_reduce_max_pd(vmax_im);
	max_err_re = _mm512_reduce_max_pd(vmax_err_re);
	max_err_im = _mm512_reduce_max_pd(vmax_err_im);
	for (; p < P; p++) {
		if (!do_scalar(p)) return false;
	}
	if (max_err_re > 1e-5 * max_re || max_err_im > 1e-5 * max_im) return false;
	return true;
}

__attribute__((target("avx512f")))
void wavg_accum_f32_avx512(double * __restrict__ dst, const float * __restrict__ src, double w, long S)
{
	__m512d vw = _mm512_set1_pd(w);
	long s = 0;
	for (; s + 8 <= S; s += 8) {
		__m512d vd = _mm512_loadu_pd(dst + s);
		__m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(src + s));
		_mm512_storeu_pd(dst + s, _mm512_fmadd_pd(vw, vs, vd));
	}
	if (s < S) {
		const __mmask8 m = (__mmask8)((1u << (S - s)) - 1u);
		__m512d vd = _mm512_maskz_loadu_pd(m, dst + s);
		__m512d vs = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps((__mmask16)m, src + s)));
		_mm512_mask_storeu_pd(dst + s, m, _mm512_fmadd_pd(vw, vs, vd));
	}
}

__attribute__((target("avx512f")))
void wavg_accum4_f32_avx512(double * __restrict__ dst,
                            const float * __restrict__ r0, double w0,
                            const float * __restrict__ r1, double w1,
                            const float * __restrict__ r2, double w2,
                            const float * __restrict__ r3, double w3, long S)
{
	const __m512d vw0 = _mm512_set1_pd(w0);
	const __m512d vw1 = _mm512_set1_pd(w1);
	const __m512d vw2 = _mm512_set1_pd(w2);
	const __m512d vw3 = _mm512_set1_pd(w3);
	long s = 0;
	for (; s + 8 <= S; s += 8) {
		__m512d vd = _mm512_loadu_pd(dst + s);
		vd = _mm512_fmadd_pd(vw0, _mm512_cvtps_pd(_mm256_loadu_ps(r0 + s)), vd);
		vd = _mm512_fmadd_pd(vw1, _mm512_cvtps_pd(_mm256_loadu_ps(r1 + s)), vd);
		vd = _mm512_fmadd_pd(vw2, _mm512_cvtps_pd(_mm256_loadu_ps(r2 + s)), vd);
		vd = _mm512_fmadd_pd(vw3, _mm512_cvtps_pd(_mm256_loadu_ps(r3 + s)), vd);
		_mm512_storeu_pd(dst + s, vd);
	}
	if (s < S) {
		const __mmask8 m = (__mmask8)((1u << (S - s)) - 1u);
		const __mmask16 m16 = (__mmask16)m;
		__m512d vd = _mm512_maskz_loadu_pd(m, dst + s);
		vd = _mm512_fmadd_pd(vw0, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(m16, r0 + s))), vd);
		vd = _mm512_fmadd_pd(vw1, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(m16, r1 + s))), vd);
		vd = _mm512_fmadd_pd(vw2, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(m16, r2 + s))), vd);
		vd = _mm512_fmadd_pd(vw3, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(m16, r3 + s))), vd);
		_mm512_mask_storeu_pd(dst + s, m, vd);
	}
}

__attribute__((target("avx512f")))
void wavg_accum_f64_avx512(double * __restrict__ dst, const double * __restrict__ src, double w, long S)
{
	__m512d vw = _mm512_set1_pd(w);
	long s = 0;
	for (; s + 8 <= S; s += 8) {
		__m512d vd = _mm512_loadu_pd(dst + s);
		__m512d vs = _mm512_loadu_pd(src + s);
		_mm512_storeu_pd(dst + s, _mm512_fmadd_pd(vw, vs, vd));
	}
	if (s < S) {
		const __mmask8 m = (__mmask8)((1u << (S - s)) - 1u);
		__m512d vd = _mm512_maskz_loadu_pd(m, dst + s);
		__m512d vs = _mm512_maskz_loadu_pd(m, src + s);
		_mm512_mask_storeu_pd(dst + s, m, _mm512_fmadd_pd(vw, vs, vd));
	}
}

__attribute__((target("avx512f")))
void wavg_accum4_f64_avx512(double * __restrict__ dst,
                            const double * __restrict__ r0, double w0,
                            const double * __restrict__ r1, double w1,
                            const double * __restrict__ r2, double w2,
                            const double * __restrict__ r3, double w3, long S)
{
	const __m512d vw0 = _mm512_set1_pd(w0);
	const __m512d vw1 = _mm512_set1_pd(w1);
	const __m512d vw2 = _mm512_set1_pd(w2);
	const __m512d vw3 = _mm512_set1_pd(w3);
	long s = 0;
	for (; s + 8 <= S; s += 8) {
		__m512d vd = _mm512_loadu_pd(dst + s);
		vd = _mm512_fmadd_pd(vw0, _mm512_loadu_pd(r0 + s), vd);
		vd = _mm512_fmadd_pd(vw1, _mm512_loadu_pd(r1 + s), vd);
		vd = _mm512_fmadd_pd(vw2, _mm512_loadu_pd(r2 + s), vd);
		vd = _mm512_fmadd_pd(vw3, _mm512_loadu_pd(r3 + s), vd);
		_mm512_storeu_pd(dst + s, vd);
	}
	if (s < S) {
		const __mmask8 m = (__mmask8)((1u << (S - s)) - 1u);
		__m512d vd = _mm512_maskz_loadu_pd(m, dst + s);
		vd = _mm512_fmadd_pd(vw0, _mm512_maskz_loadu_pd(m, r0 + s), vd);
		vd = _mm512_fmadd_pd(vw1, _mm512_maskz_loadu_pd(m, r1 + s), vd);
		vd = _mm512_fmadd_pd(vw2, _mm512_maskz_loadu_pd(m, r2 + s), vd);
		vd = _mm512_fmadd_pd(vw3, _mm512_maskz_loadu_pd(m, r3 + s), vd);
		_mm512_mask_storeu_pd(dst + s, m, vd);
	}
}

__attribute__((target("avx2,fma")))
void wavg_accum_f32_avx2(double * __restrict__ dst, const float * __restrict__ src, double w, long S)
{
	__m256d vw = _mm256_set1_pd(w);
	long s = 0;
	for (; s + 4 <= S; s += 4) {
		__m256d vd = _mm256_loadu_pd(dst + s);
		__m256d vs = _mm256_cvtps_pd(_mm_loadu_ps(src + s));
		_mm256_storeu_pd(dst + s, _mm256_fmadd_pd(vw, vs, vd));
	}
	for (; s < S; s++) dst[s] += w * (double)src[s];
}

__attribute__((target("avx2,fma")))
void wavg_accum_f64_avx2(double * __restrict__ dst, const double * __restrict__ src, double w, long S)
{
	__m256d vw = _mm256_set1_pd(w);
	long s = 0;
	for (; s + 4 <= S; s += 4) {
		__m256d vd = _mm256_loadu_pd(dst + s);
		__m256d vs = _mm256_loadu_pd(src + s);
		_mm256_storeu_pd(dst + s, _mm256_fmadd_pd(vw, vs, vd));
	}
	for (; s < S; s++) dst[s] += w * src[s];
}
#endif

bool wavgFusedNative(
		const KeptFine &kf,
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlInitY, int mdlInitZ,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag,
		const float *weights, const float *ctfs, const int *ires,
		float *wdiff2s_parts, float *wdiff2s_XA, float *wdiff2s_AA,
		double significant_weight, double weight_norm, double part_scale, bool refs_are_ctf_corrected,
		long O, long T, long P, long S)
{
	const long Tf = kf.tn;
	const long expected_rows = O * (Tf + 1) * S;
	if (!kf.rows_f32.empty() ? (long)kf.rows_f32.size() != expected_rows
	                         : (long)kf.rows.size() != expected_rows)
		return false;

	struct Scratch {
		std::vector<uint8_t> any_o, any_t;
		std::vector<long> t_map;
		std::vector<double> wf, w_o_sum;
		std::vector<int> first, second, cnt;
		std::vector<double> half, x2_sh, x2_dead, parts, xa, aa;
	};
	thread_local Scratch sc;

	const float sig_f = (float)significant_weight;
	sc.any_o.assign((size_t)O, 0);
	sc.any_t.assign((size_t)T, 0);
	bool any_w = false;
	for (long o = 0; o < O; o++)
	{
		const float *wo = weights + o * T;
		for (long t = 0; t < T; t++)
		{
			if (wo[t] >= sig_f)
			{
				sc.any_o[(size_t)o] = 1;
				sc.any_t[(size_t)t] = 1;
				any_w = true;
			}
		}
	}
	if (!any_w)
	{
		std::memset(wdiff2s_parts, 0, (size_t)P * sizeof(float));
		std::memset(wdiff2s_XA,    0, (size_t)P * sizeof(float));
		std::memset(wdiff2s_AA,    0, (size_t)P * sizeof(float));
		return true;
	}

	sc.t_map.assign((size_t)T, -1);
	for (long t = 0; t < T; t++)
	{
		if (!sc.any_t[(size_t)t]) continue;
		const float txv = trans_x[t], tyv = trans_y[t];
		long hit = -1;
		for (long j = Tf - 1; j >= 0; j--)
		{
			if (kf.tx[(size_t)j] == txv && kf.ty[(size_t)j] == tyv) { hit = j; break; }
		}
		if (hit < 0) return false;
		sc.t_map[(size_t)t] = hit;
	}

	sc.wf.assign((size_t)(O * Tf), 0.0);
	sc.w_o_sum.assign((size_t)O, 0.0);
	double w_sum = 0.0;
	for (long o = 0; o < O; o++)
	{
		if (!sc.any_o[(size_t)o]) continue;
		const float *wo = weights + o * T;
		double *wfo = sc.wf.data() + o * Tf;
		double osum = 0.0;
		for (long t = 0; t < T; t++)
		{
			const float wv = wo[t];
			if (wv >= sig_f)
			{
				const double wn = (double)wv / weight_norm;
				wfo[sc.t_map[(size_t)t]] += wn;
				osum += wn;
			}
		}
		sc.w_o_sum[(size_t)o] = osum;
		w_sum += osum;
	}

	sc.first.assign((size_t)S, -1);
	sc.second.assign((size_t)S, -1);
	sc.cnt.assign((size_t)S, 0);
	sc.half.assign((size_t)S, 0.0);
	sc.x2_sh.assign((size_t)S, 0.0);
	sc.x2_dead.assign((size_t)S, 0.0);

	const double g_const = (double)(float)part_scale;
	bool has_origin = false;
	const float * __restrict__ kf_ir = kf.ir.data();
	const float * __restrict__ kf_ii = kf.ii.data();
	const float * __restrict__ kf_c = kf.corr.data();
	int * __restrict__ first_p = sc.first.data();
	int * __restrict__ second_p = sc.second.data();
	int * __restrict__ cnt_p = sc.cnt.data();
	double * __restrict__ half_p = sc.half.data();
	double * __restrict__ x2_sh_p = sc.x2_sh.data();
	double * __restrict__ x2_dead_p = sc.x2_dead.data();

#if defined(__x86_64__) || defined(_M_X64)
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
	if (has_avx512)
	{
		if (!wavg_pixel_pass_avx512(P, S, ires, ctfs, Fimg_real, Fimg_imag,
		                            kf_c, kf_ir, kf_ii, refs_are_ctf_corrected, g_const,
		                            first_p, second_p, cnt_p, half_p, x2_sh_p, x2_dead_p,
		                            has_origin))
			return false;
	}
	else
#endif
	{
		double max_re = 0.0, max_im = 0.0, max_err_re = 0.0, max_err_im = 0.0;
		for (long p = 0; p < P; p++)
		{
			const int s = ires[p];
			if (s < 0) continue;
			if (s >= S) return false;
			if (first_p[s] < 0) first_p[s] = (int)p;
			else if (second_p[s] < 0) second_p[s] = (int)p;

			const double gp = refs_are_ctf_corrected ? (double)ctfs[p] : g_const;
			const double rep = (double)Fimg_real[p], imp = (double)Fimg_imag[p];
			const double cp = (double)kf_c[p];
			const double x2p = rep * rep + imp * imp;
			x2_sh_p[s] += x2p;

			bool live = std::fabs(gp) > 1e-8;
			if (p == 0 && live && cp == 0.0)
			{
				has_origin = true;
				live = false;
			}
			if (live)
			{
				if (cp <= 0.0) return false;
				const double are = std::fabs(rep), aim = std::fabs(imp);
				if (are > max_re) max_re = are;
				if (aim > max_im) max_im = aim;
				const double ere = std::fabs((double)kf_ir[p] * gp - rep);
				const double eim = std::fabs((double)kf_ii[p] * gp - imp);
				if (ere > max_err_re) max_err_re = ere;
				if (eim > max_err_im) max_err_im = eim;
				const double two_gp2 = 2.0 * gp * gp;
				if (cnt_p[s] == 0)
				{
					half_p[s] = cp / two_gp2;
					cnt_p[s] = 1;
				}
				else if (std::fabs(cp - half_p[s] * two_gp2) > 2e-5 * cp)
				{
					return false;
				}
			}
			else
			{
				if (!(p == 0 && has_origin))
				{
					if (cp != 0.0) return false;
					x2_dead_p[s] += x2p;
				}
			}
		}

		if (max_err_re > 1e-5 * max_re || max_err_im > 1e-5 * max_im)
			return false;
	}
	for (long s = 0; s < S; s++)
	{
		if (cnt_p[s] == 0)
			half_p[s] = 1.0;
	}

	sc.parts.assign((size_t)S, 0.0);
	sc.aa.assign((size_t)S, 0.0);
	sc.xa.assign((size_t)S, 0.0);
	const long stride_o = (Tf + 1) * S;
	double * __restrict__ parts_p = sc.parts.data();
	double * __restrict__ aa_p = sc.aa.data();
	if (!kf.rows_f32.empty())
	{
		const float * __restrict__ rows_p = kf.rows_f32.data();
#if defined(__x86_64__) || defined(_M_X64)
		if (has_avx512)
		{
			const float *pr[4]; double pw[4]; int pn = 0;
			const float *ar[4]; double aw[4]; int an = 0;
			for (long o = 0; o < O; o++)
			{
				if (!sc.any_o[(size_t)o]) continue;
				const float *ro = rows_p + o * stride_o;
				const double *wfo = sc.wf.data() + o * Tf;
				for (long j = 0; j < Tf; j++)
				{
					const double wv = wfo[j];
					if (wv == 0.0) continue;
					pr[pn] = ro + j * S;
					pw[pn] = wv;
					if (++pn == 4)
					{
						wavg_accum4_f32_avx512(parts_p, pr[0], pw[0], pr[1], pw[1], pr[2], pw[2], pr[3], pw[3], S);
						pn = 0;
					}
				}
				ar[an] = ro + Tf * S;
				aw[an] = sc.w_o_sum[(size_t)o];
				if (++an == 4)
				{
					wavg_accum4_f32_avx512(aa_p, ar[0], aw[0], ar[1], aw[1], ar[2], aw[2], ar[3], aw[3], S);
					an = 0;
				}
			}
			for (int k = 0; k < pn; k++) wavg_accum_f32_avx512(parts_p, pr[k], pw[k], S);
			for (int k = 0; k < an; k++) wavg_accum_f32_avx512(aa_p, ar[k], aw[k], S);
		}
		else
#endif
		for (long o = 0; o < O; o++)
		{
			if (!sc.any_o[(size_t)o]) continue;
			const float *ro = rows_p + o * stride_o;
			const double *wfo = sc.wf.data() + o * Tf;
			for (long j = 0; j < Tf; j++)
			{
				const double wv = wfo[j];
				if (wv == 0.0) continue;
				const float * __restrict__ r = ro + j * S;
#if defined(__x86_64__) || defined(_M_X64)
				if (has_avx2) wavg_accum_f32_avx2(parts_p, r, wv, S);
				else
#endif
				{
					#pragma omp simd
					for (long s = 0; s < S; s++) parts_p[s] += wv * (double)r[s];
				}
			}
			const double wo = sc.w_o_sum[(size_t)o];
			const float * __restrict__ rz = ro + Tf * S;
#if defined(__x86_64__) || defined(_M_X64)
			if (has_avx2) wavg_accum_f32_avx2(aa_p, rz, wo, S);
			else
#endif
			{
				#pragma omp simd
				for (long s = 0; s < S; s++) aa_p[s] += wo * (double)rz[s];
			}
		}
	}
	else
	{
		const double * __restrict__ rows_p = kf.rows.data();
#if defined(__x86_64__) || defined(_M_X64)
		if (has_avx512)
		{
			const double *pr[4]; double pw[4]; int pn = 0;
			const double *ar[4]; double aw[4]; int an = 0;
			for (long o = 0; o < O; o++)
			{
				if (!sc.any_o[(size_t)o]) continue;
				const double *ro = rows_p + o * stride_o;
				const double *wfo = sc.wf.data() + o * Tf;
				for (long j = 0; j < Tf; j++)
				{
					const double wv = wfo[j];
					if (wv == 0.0) continue;
					pr[pn] = ro + j * S;
					pw[pn] = wv;
					if (++pn == 4)
					{
						wavg_accum4_f64_avx512(parts_p, pr[0], pw[0], pr[1], pw[1], pr[2], pw[2], pr[3], pw[3], S);
						pn = 0;
					}
				}
				ar[an] = ro + Tf * S;
				aw[an] = sc.w_o_sum[(size_t)o];
				if (++an == 4)
				{
					wavg_accum4_f64_avx512(aa_p, ar[0], aw[0], ar[1], aw[1], ar[2], aw[2], ar[3], aw[3], S);
					an = 0;
				}
			}
			for (int k = 0; k < pn; k++) wavg_accum_f64_avx512(parts_p, pr[k], pw[k], S);
			for (int k = 0; k < an; k++) wavg_accum_f64_avx512(aa_p, ar[k], aw[k], S);
		}
		else
#endif
		for (long o = 0; o < O; o++)
		{
			if (!sc.any_o[(size_t)o]) continue;
			const double *ro = rows_p + o * stride_o;
			const double *wfo = sc.wf.data() + o * Tf;
			for (long j = 0; j < Tf; j++)
			{
				const double wv = wfo[j];
				if (wv == 0.0) continue;
				const double * __restrict__ r = ro + j * S;
#if defined(__x86_64__) || defined(_M_X64)
				if (has_avx2) wavg_accum_f64_avx2(parts_p, r, wv, S);
				else
#endif
				{
					#pragma omp simd
					for (long s = 0; s < S; s++) parts_p[s] += wv * r[s];
				}
			}
			const double wo = sc.w_o_sum[(size_t)o];
			const double * __restrict__ rz = ro + Tf * S;
#if defined(__x86_64__) || defined(_M_X64)
			if (has_avx2) wavg_accum_f64_avx2(aa_p, rz, wo, S);
			else
#endif
			{
				#pragma omp simd
				for (long s = 0; s < S; s++) aa_p[s] += wo * rz[s];
			}
		}
	}
	for (long s = 0; s < S; s++)
	{
		parts_p[s] /= sc.half[(size_t)s];
		aa_p[s]    /= sc.half[(size_t)s];
	}

	if (has_origin)
	{
		const long idx0 = 2L * (((long)(-mdlInitZ) * (long)mdlY - (long)mdlInitY) * (long)mdlX);
		const double g0 = refs_are_ctf_corrected ? (double)ctfs[0] : g_const;
		const double a0r = g0 * (double)mdlComplex[idx0];
		const double a0i = g0 * (double)mdlComplex[idx0 + 1];
		const double dr = a0r - (double)Fimg_real[0];
		const double di = a0i - (double)Fimg_imag[0];
		const int s0 = ires[0];
		parts_p[s0] += (dr * dr + di * di) * w_sum;
		aa_p[s0]    += (a0r * a0r + a0i * a0i) * w_sum;
	}
	for (long s = 0; s < S; s++)
	{
		parts_p[s] += sc.x2_dead[(size_t)s] * w_sum;
		sc.xa[(size_t)s] = (aa_p[s] + sc.x2_sh[(size_t)s] * w_sum - parts_p[s]) * 0.5;
		if (sc.first[(size_t)s] < 0 && (parts_p[s] != 0.0 || sc.xa[(size_t)s] != 0.0 || aa_p[s] != 0.0))
			return false;
	}

	std::memset(wdiff2s_parts, 0, (size_t)P * sizeof(float));
	std::memset(wdiff2s_XA,    0, (size_t)P * sizeof(float));
	std::memset(wdiff2s_AA,    0, (size_t)P * sizeof(float));
	for (long s = 0; s < S; s++)
	{
		const int f1 = sc.first[(size_t)s];
		if (f1 < 0) continue;
		const int f2 = sc.second[(size_t)s];
		auto put = [&](float *dst, double v) {
			const float hi = (float)v;
			dst[f1] = hi;
			if (f2 >= 0) dst[f2] = (float)(v - (double)hi);
		};
		put(wdiff2s_parts, parts_p[s]);
		put(wdiff2s_XA,    sc.xa[(size_t)s]);
		put(wdiff2s_AA,    aa_p[s]);
	}
	return true;
}

} // namespace

bool wavgShells(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag,
		const float *weights, const float *ctfs, const int *ires,
		float *wdiff2s_parts, float *wdiff2s_XA, float *wdiff2s_AA,
		double significant_weight, double weight_norm, double part_scale, bool refs_are_ctf_corrected,
		long orientation_num, long translation_num, long image_size, long shells)
{
	static const int wavg_thresh = []{ const char *e = std::getenv("TT_RELION_WAVG"); return (e && e[0]) ? std::atoi(e) : 0; }();
	static const int fused_thresh = []{ const char *e = std::getenv("TT_RELION_WAVG_FUSED"); return (e && e[0]) ? std::atoi(e) : 0; }();
	static const bool native_fused = []{ const char *e = std::getenv("TT_RELION_WAVG_FUSED_NATIVE"); return !(e && e[0] == '0' && e[1] == '\0'); }();
	static std::atomic<bool> usable{true};
	static std::atomic<PyObject*> fn{nullptr};
	static std::atomic<long> n_handled{0}, n_declined{0}, n_native_fused{0};
	const bool wavg_ok = (wavg_thresh > 0 && 2 * (shells - 1) >= wavg_thresh);
	const bool fused_ok = (fused_thresh > 0 && 2 * (shells - 1) >= fused_thresh);
	if ((!wavg_ok && !fused_ok) || !usable.load(std::memory_order_acquire) || orientation_num <= 0)
		return false;

	if (native_fused && fused_thresh > 0 && 2 * (shells - 1) >= fused_thresh && t_fine.valid)
	{
		const bool match = (t_fine.on == orientation_num && t_fine.image_size == image_size && t_fine.shells == shells
		                    && std::memcmp(eulers, t_fine.eul.data(), (size_t)orientation_num * 9 * sizeof(float)) == 0);
		if (match)
		{
			const bool ok = wavgFusedNative(t_fine, mdlComplex, mdlX, mdlY, mdlInitY, mdlInitZ,
					trans_x, trans_y, Fimg_real, Fimg_imag, weights, ctfs, ires,
					wdiff2s_parts, wdiff2s_XA, wdiff2s_AA,
					significant_weight, weight_norm, part_scale, refs_are_ctf_corrected,
					orientation_num, translation_num, image_size, shells);
			t_fine.valid = false;
			if (ok)
			{
				const long nf = n_native_fused.fetch_add(1) + 1;
				const long h = n_handled.fetch_add(1) + 1;
				if (((h + n_declined.load()) & 4095) == 1)
					std::fprintf(stderr, "TTBridge: wavgShells handled=%ld native_fused=%ld declined=%ld\n", h, nf, n_declined.load());
				return true;
			}
		}
		else
			t_fine.valid = false;
	}
	if (!wavg_ok)
		return false;
	if (!ensureReady())
		return false;

	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f_wavg = fn.load(std::memory_order_acquire);
	if (f_wavg == nullptr)
	{
		PyObject *mod = importRelionModule();
		f_wavg = mod ? PyObject_GetAttrString(mod, "wavg_shells") : nullptr;
		Py_XDECREF(mod);
		if (f_wavg == nullptr || !PyCallable_Check(f_wavg))
		{
			PyErr_Clear();
			std::fprintf(stderr, "TTBridge: wavg_shells missing, wavg stays on the host\n");
			usable.store(false, std::memory_order_release);
			PyGILState_Release(gil);
			return false;
		}
		fn.store(f_wavg, std::memory_order_release);
	}

	const long nvox = (long)mdlX * (long)mdlY * (mdlZ > 0 ? (long)mdlZ : 1L);
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);
	PyObject *a[12] = {
		PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)weights,    orientation_num * translation_num * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)ctfs,       image_size * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)ires,       image_size * (Py_ssize_t)sizeof(int), PyBUF_READ),
		PyMemoryView_FromMemory((char*)wdiff2s_parts, image_size * f, PyBUF_WRITE),
		PyMemoryView_FromMemory((char*)wdiff2s_XA,    image_size * f, PyBUF_WRITE),
		PyMemoryView_FromMemory((char*)wdiff2s_AA,    image_size * f, PyBUF_WRITE)};
	bool all = true;
	for (int i = 0; i < 12; i++) all = all && a[i] != nullptr;
	PyObject *res = nullptr;
	if (all)
		res = PyObject_CallFunction(f_wavg, "OOOOOOOOOOOOiiiiiiifiidddillll",
				a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY,
				significant_weight, weight_norm, part_scale, (int)refs_are_ctf_corrected,
				orientation_num, translation_num, image_size, shells);
	for (int i = 0; i < 12; i++) Py_XDECREF(a[i]);

	bool handled = false;
	if (res == nullptr)
	{
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: wavg_shells raised, wavg stays on the host\n");
		usable.store(false, std::memory_order_release);
	}
	else
	{
		handled = PyObject_IsTrue(res) == 1;
		Py_DECREF(res);
	}
	PyGILState_Release(gil);
	const long h = handled ? n_handled.fetch_add(1) + 1 : n_handled.load(), d = handled ? n_declined.load() : n_declined.fetch_add(1) + 1;
	if (((h + d) & 4095) == 1)
		std::fprintf(stderr, "TTBridge: wavgShells handled=%ld native_fused=%ld declined=%ld\n", h, n_native_fused.load(), d);
	return handled;
}

void diff2FineCheck(const float *diff2s, long significant_num)
{
	if (!g_check || !t_ours_valid || (long)t_ours.size() != significant_num)
		return;
	t_ours_valid = false;

	double mx = 0.0;
	long exact = 0;
	long bucket[10] = {0};
	for (long i = 0; i < significant_num; i++)
	{
		const double a = (double)t_ours[(size_t)i];
		const double b = (double)diff2s[i];
		if (t_ours[(size_t)i] == diff2s[i]) { exact++; continue; }
		const double den = std::fabs(b) > 0.0 ? std::fabs(b) : 1.0;
		const double r = std::fabs(a - b) / den;
		if (r > mx) mx = r;
		int k = (int)std::floor(-std::log10(r > 0.0 ? r : 1e-30));
		if (k < 0) k = 0;
		if (k > 9) k = 9;
		bucket[k]++;
	}

	std::lock_guard<std::mutex> lock(g_res_mutex);
	if (mx > g_res_max) g_res_max = mx;
	g_res_n += significant_num;
	g_res_exact += exact;
	for (int k = 0; k < 10; k++) g_res_bucket[k] += bucket[k];
	if (g_res_n - g_res_flushed >= 500000)
	{
		g_res_flushed = g_res_n;
		reportResidualLocked();
	}
}

namespace
{
	// tt_cryo.refine.relion.<name> (fallback tt_relion.relion.<name>), looked up once. GIL held.
	PyObject *relionFn(std::atomic<PyObject*> &slot, const char *name)
	{
		PyObject *f = slot.load(std::memory_order_acquire);
		if (f != nullptr)
			return f;
		PyObject *mod = importRelionModule();
		f = mod ? PyObject_GetAttrString(mod, name) : nullptr;
		Py_XDECREF(mod);
		if (f == nullptr || !PyCallable_Check(f))
		{
			PyErr_Clear();
			std::fprintf(stderr, "TTBridge: relion module attribute %s missing\n", name);
			return nullptr;
		}
		slot.store(f, std::memory_order_release);
		return f;
	}
}

bool splatBatch(const float *eulers, const int *wimg, const int *cnt, const int *timg, const float *tw, const float *rows,
		long O, long K, long n, int r, float padding_factor)
{
	static std::atomic<bool> usable{true};
	static std::atomic<PyObject*> fn{nullptr};
	if (O <= 0 || !usable.load(std::memory_order_acquire) || !ensureReady())
		return false;
	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f = relionFn(fn, "splat_batch"), *res = nullptr;
	if (f != nullptr)
	{
		const Py_ssize_t image = (Py_ssize_t)(2 * r + 1) * (r + 1) * 2;
		const char *at[6] = {(const char*)eulers, (const char*)wimg, (const char*)cnt, (const char*)timg, (const char*)tw, (const char*)rows};
		const Py_ssize_t words[6] = {O * 9, O, O, K, K, n * image};
		PyObject *v[6];
		bool ok = true;
		for (int i = 0; i < 6; i++)
			ok = (v[i] = PyMemoryView_FromMemory((char*)at[i], words[i] * 4, PyBUF_READ)) != nullptr && ok;
		if (ok)
			res = PyObject_CallFunction(f, "OOOOOOlllid", v[0], v[1], v[2], v[3], v[4], v[5], O, K, n, r, (double)padding_factor);
		for (int i = 0; i < 6; i++)
			Py_XDECREF(v[i]);
		if (res == nullptr)
		{
			PyErr_Print();
			std::fprintf(stderr, "TTBridge: splat_batch raised, the back-projection stays on the host\n");
		}
	}
	if (res == nullptr)
		usable.store(false, std::memory_order_release);
	Py_XDECREF(res);
	PyGILState_Release(gil);
	return res != nullptr;
}

bool splatVolume(double *out, int Z, int Y, int X, int initZ, int initY)
{
	static std::atomic<PyObject*> fn{nullptr};
	if (!ensureReady())
		return false;
	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f = relionFn(fn, "splat_volume"), *res = nullptr;
	if (f != nullptr)
	{
		PyObject *o = PyMemoryView_FromMemory((char*)out, (Py_ssize_t)Z * Y * X * 3 * (Py_ssize_t)sizeof(double), PyBUF_WRITE);
		if (o != nullptr)
			res = PyObject_CallFunction(f, "Oiiiii", o, Z, Y, X, initZ, initY);
		Py_XDECREF(o);
		if (res == nullptr)
			PyErr_Print();
	}
	const bool ok = res != nullptr;
	Py_XDECREF(res);
	PyGILState_Release(gil);
	return ok;
}

bool splatVolume(float *out, int Z, int Y, int X, int initZ, int initY)
{
	static std::atomic<PyObject*> fn{nullptr};
	if (!ensureReady())
		return false;
	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f = relionFn(fn, "splat_volume"), *res = nullptr;
	if (f != nullptr)
	{
		PyObject *o = PyMemoryView_FromMemory((char*)out, (Py_ssize_t)Z * Y * X * 3 * (Py_ssize_t)sizeof(float), PyBUF_WRITE);
		if (o != nullptr)
			res = PyObject_CallFunction(f, "Oiiiii", o, Z, Y, X, initZ, initY);
		Py_XDECREF(o);
		if (res == nullptr)
			PyErr_Print();
	}
	const bool ok = res != nullptr;
	Py_XDECREF(res);
	PyGILState_Release(gil);
	return ok;
}

static void shutdownPrewarm()
	{
		if (g_shutdown_done.exchange(true, std::memory_order_acq_rel))
			return;
		if (g_prewarm_thread.joinable())
			g_prewarm_thread.join();
		if (g_usable.load(std::memory_order_acquire) && Py_IsInitialized())
		{
			PyGILState_STATE gil = PyGILState_Ensure();
			PyObject *mod = importRelionModule();
			if (mod != nullptr)
			{
				PyObject *res = PyObject_CallMethod(mod, "shutdown", nullptr);
				Py_XDECREF(res);
				Py_DECREF(mod);
			}
			PyErr_Clear();
			PyGILState_Release(gil);
		}
	}

void prewarm(int nr_threads)
{
	if (nr_threads > 0)
		g_nr_threads.store((long)nr_threads, std::memory_order_release);
	const char *pw = std::getenv("TT_RELION_PREWARM");
	if (pw != nullptr && pw[0] == '0' && pw[1] == '\0')
		return;
	const char *be = std::getenv("TT_RELION_BACKEND");
	if (be == nullptr || std::strcmp(be, "ttnn") != 0)
		return;
	std::call_once(g_prewarm_once, [] {
		std::atexit(&shutdownPrewarm);
		g_prewarm_thread = std::thread([] {
			if (!ensureReady())
				return;
			PyGILState_STATE gil = PyGILState_Ensure();
			PyObject *mod = importRelionModule();
			if (mod != nullptr)
			{
				PyObject *res = PyObject_CallMethod(mod, "prewarm", nullptr);
				Py_XDECREF(res);
				Py_DECREF(mod);
			}
			PyErr_Clear();
			PyGILState_Release(gil);
		});
	});
}

void report()
{
	shutdownPrewarm();
	std::fprintf(stderr, "TTBridge: diff2Coarse handled=%ld declined=%ld\n",
	             g_handled.load(), g_declined.load());
	std::fprintf(stderr, "TTBridge: diff2Fine   handled=%ld declined=%ld\n",
	             g_fine_handled.load(), g_fine_declined.load());
	if (g_cand_handled.load() + g_cand_declined.load() > 0)
		std::fprintf(stderr, "TTBridge: diff2CoarseCand handled=%ld declined=%ld candidates=%ld\n",
		             g_cand_handled.load(), g_cand_declined.load(), g_cand_n.load());
	if (g_check && g_res_n > 0)
	{
		std::lock_guard<std::mutex> lock(g_res_mutex);
		reportResidualLocked();
	}
}

}

#endif // _TT_ENABLED
