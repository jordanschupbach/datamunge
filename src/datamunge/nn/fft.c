/** @file fft.c
 *  @brief Mixed-radix Stockham, Bluestein and real-packed FFT kernels. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/fft.h>
#include <datamunge/nn/parallel.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "../base/platform/thread.h"
#include "parallel_impl.h"

/** @brief Independent double components with ordinary real arithmetic. */
typedef struct Complex {
  double re, im;
} Complex;

_Static_assert(
    sizeof(Complex) == 2 * sizeof(double) && offsetof(Complex, im) == sizeof(double),
    "Complex must match the interleaved double format");

static const double fft_pi = 3.14159265358979323846;

/** @brief Complex addition with independent component arithmetic. */
static inline Complex add(Complex a, Complex b) {
  return (Complex){a.re + b.re, a.im + b.im};
}

/** @brief Complex subtraction with independent component arithmetic. */
static inline Complex sub(Complex a, Complex b) {
  return (Complex){a.re - b.re, a.im - b.im};
}

/** @brief Plain complex product, without Annex G infinity recovery. */
static inline Complex mul(Complex a, Complex b) {
  return (Complex){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

/** @brief Multiply both components by a real factor. */
static inline Complex scale(Complex a, double s) {
  return (Complex){a.re * s, a.im * s};
}

/** @brief Complex conjugate. */
static inline Complex conjugate(Complex a) {
  return (Complex){a.re, -a.im};
}

/** @brief Multiply by negative i. */
static inline Complex neg_i(Complex a) {
  return (Complex){a.im, -a.re};
}

/** @brief Unit complex exponential of a real angle. */
static Complex unit_root(double angle) {
  return (Complex){cos(angle), sin(angle)};
}

enum {
  FFT_MAX_RADIX      = 103, /**< Above this prime factor, use Bluestein. */
  FFT_MAX_STAGES     = 63,  /**< An int64 length has at most 62 prime factors. */
  FFT_CACHE_CAPACITY = 65   /**< Clear a full cache on the next miss. */
};

/** @brief A Stockham pass over p groups of length m with stride s. */
typedef struct Stage {
  int64_t p, m, s;
  size_t  tw, gen;
} Stage;

/** @brief Immutable transform tables with shared in-flight ownership. */
typedef struct Plan {
  atomic_size_t     references;
  int64_t           n, m;
  size_t            scratch;
  size_t            stage_count;
  Stage             stages[FFT_MAX_STAGES];
  Complex*          twiddles;
  double*           generic;
  DATAMUNGE_ATOMIC(Complex*) real_twiddles;
  struct Plan*      inner;
  Complex*          chirp;
  double*           filter;
} Plan;

/** @brief Prime factors in stage order, with radix four preferred to two. */
static size_t factor(int64_t n, int64_t radices[FFT_MAX_STAGES]) {
  size_t count = 0;
  while (n % 4 == 0) {
    radices[count++] = 4;
    n /= 4;
  }
  if (n % 2 == 0) {
    radices[count++] = 2;
    n /= 2;
  }
  for (int64_t p = 3; p <= FFT_MAX_RADIX && n > 1; p += 2) {
    while (n % p == 0) {
      radices[count++] = p;
      n /= p;
    }
  }
  return n == 1 ? count : 0;
}

/** @brief Smallest 2^a 3^b 5^c >= n. The caller bounds n by the complex byte extent. */
static int64_t next_smooth(int64_t n) {
  int64_t best = 1;
  while (best < n)
    best *= 2;
  for (int64_t p5 = 1; p5 < best; p5 *= 5) {
    for (int64_t p35 = p5; p35 < best; p35 *= 3) {
      int64_t value = p35;
      while (value < n)
        value *= 2;
      if (value < best)
        best = value;
    }
  }
  return best;
}

/** @brief Read both components of one interleaved sample. */
static inline Complex load_pair(const double* data, int64_t index) {
  return (Complex){data[2 * index], data[2 * index + 1]};
}

/** @brief Store both components of one interleaved sample. */
static inline void store_pair(double* data, int64_t index, Complex value) {
  data[2 * index]     = value.re;
  data[2 * index + 1] = value.im;
}

/** @brief Radix-two butterfly with stage twiddle. */
static inline void radix2(const double* in, int64_t is, double* out, int64_t os, const Complex* w) {
  const Complex a0 = load_pair(in, 0), a1 = load_pair(in, is);
  store_pair(out, 0, add(a0, a1));
  store_pair(out, os, mul(sub(a0, a1), w[0]));
}

/** @brief Radix-three butterfly with stage twiddles. */
static inline void radix3(const double* in, int64_t is, double* out, int64_t os, const Complex* w) {
  const double  h  = 0.86602540378443864676;
  const Complex a0 = load_pair(in, 0), a1 = load_pair(in, is), a2 = load_pair(in, 2 * is);
  const Complex t = add(a1, a2), u = neg_i(scale(sub(a1, a2), h)), v = sub(a0, scale(t, 0.5));
  store_pair(out, 0, add(a0, t));
  store_pair(out, os, mul(add(v, u), w[0]));
  store_pair(out, 2 * os, mul(sub(v, u), w[1]));
}

/** @brief Radix-four butterfly with stage twiddles. */
static inline void radix4(const double* in, int64_t is, double* out, int64_t os, const Complex* w) {
  const Complex a0 = load_pair(in, 0), a1 = load_pair(in, is), a2 = load_pair(in, 2 * is),
                a3 = load_pair(in, 3 * is);
  const Complex t0 = add(a0, a2), t1 = sub(a0, a2), t2 = add(a1, a3), t3 = neg_i(sub(a1, a3));
  store_pair(out, 0, add(t0, t2));
  store_pair(out, os, mul(add(t1, t3), w[0]));
  store_pair(out, 2 * os, mul(sub(t0, t2), w[1]));
  store_pair(out, 3 * os, mul(sub(t1, t3), w[2]));
}

/** @brief Radix-five butterfly with stage twiddles. */
static inline void radix5(const double* in, int64_t is, double* out, int64_t os, const Complex* w) {
  const double  c1 = 0.30901699437494742410, c2 = -0.80901699437494742410;
  const double  s1 = 0.95105651629515357212, s2 = 0.58778525229247312917;
  const Complex a0 = load_pair(in, 0), a1 = load_pair(in, is), a2 = load_pair(in, 2 * is),
                a3 = load_pair(in, 3 * is), a4 = load_pair(in, 4 * is);
  const Complex t1 = add(a1, a4), t2 = add(a2, a3), d1 = sub(a1, a4), d2 = sub(a2, a3);
  const Complex m1 = add(add(a0, scale(t1, c1)), scale(t2, c2));
  const Complex m2 = add(add(a0, scale(t1, c2)), scale(t2, c1));
  const Complex n1 = neg_i(add(scale(d1, s1), scale(d2, s2)));
  const Complex n2 = neg_i(sub(scale(d1, s2), scale(d2, s1)));
  store_pair(out, 0, add(add(a0, t1), t2));
  store_pair(out, os, mul(add(m1, n1), w[0]));
  store_pair(out, 2 * os, mul(add(m2, n2), w[1]));
  store_pair(out, 3 * os, mul(sub(m2, n2), w[2]));
  store_pair(out, 4 * os, mul(sub(m1, n1), w[3]));
}

/** @brief Pair inputs j and p-j for an odd prime radix. */
static void radix_odd(
    int64_t        p,
    const double*  g,
    const double*  in,
    int64_t        is,
    double*        out,
    int64_t        os,
    const Complex* w) {
  const int64_t h = (p - 1) / 2;
  Complex       sp[FFT_MAX_RADIX / 2 + 1], dm[FFT_MAX_RADIX / 2 + 1];
  const Complex a0  = load_pair(in, 0);
  Complex       sum = a0;
  for (int64_t j = 1; j <= h; ++j) {
    const Complex aj = load_pair(in, j * is), ak = load_pair(in, (p - j) * is);
    sp[j] = add(aj, ak);
    dm[j] = sub(aj, ak);
    sum   = add(sum, sp[j]);
  }
  store_pair(out, 0, sum);
  for (int64_t k = 1; k <= h; ++k) {
    const double* row = g + 2 * h * (k - 1);
    double        rr = a0.re, ri = a0.im, ir = 0, ii = 0;
    for (int64_t j = 1; j <= h; ++j) {
      const double c = row[2 * (j - 1)], s = row[2 * (j - 1) + 1];
      rr += c * sp[j].re;
      ri += c * sp[j].im;
      ir += s * dm[j].re;
      ii += s * dm[j].im;
    }
    store_pair(out, k * os, mul((Complex){rr + ii, ri - ir}, w[k - 1]));
    store_pair(out, (p - k) * os, mul((Complex){rr - ii, ri + ir}, w[p - k - 1]));
  }
}

/** @brief A stage over q < m and offset < stride, with radix resolved outside the loops. */
#define FFT_STAGE(radix, ...)                                               \
  do {                                                                      \
    if (s == 1) {                                                           \
      for (int64_t q = 0; q < m; ++q)                                       \
        radix(__VA_ARGS__ x + 2 * q, m, y + 2 * p * q, 1, w + (p - 1) * q); \
    } else {                                                                \
      for (int64_t q = 0; q < m; ++q)                                       \
        for (int64_t offset = 0; offset < s; ++offset)                      \
          radix(                                                            \
              __VA_ARGS__ x + 2 * (offset + s * q),                         \
              s * m,                                                        \
              y + 2 * (offset + s * p * q),                                 \
              s,                                                            \
              w + (p - 1) * q);                                             \
    }                                                                       \
  } while (0)

/** @brief Execute the Stockham passes, alternating between data and scratch. */
static void stockham(const Plan* plan, double* data, double* work) {
  double* x = data;
  double* y = work;
  for (size_t i = 0; i < plan->stage_count; ++i) {
    const Stage*   stage = &plan->stages[i];
    const int64_t  p = stage->p, m = stage->m, s = stage->s;
    const Complex* w = plan->twiddles + stage->tw;
    switch (p) {
      case 2:
        FFT_STAGE(radix2, );
        break;
      case 3:
        FFT_STAGE(radix3, );
        break;
      case 4:
        FFT_STAGE(radix4, );
        break;
      case 5:
        FFT_STAGE(radix5, );
        break;
      default:
        FFT_STAGE(radix_odd, p, plan->generic + stage->gen, );
        break;
    }
    double* tmp = x;
    x           = y;
    y           = tmp;
  }
  if (x != data)
    memcpy(data, x, (size_t)plan->n * sizeof(Complex));
}
#undef FFT_STAGE

/** @brief Run an unnormalized negative-exponent DFT. Bluestein uses a smooth inner plan. */
static void forward(const Plan* plan, double* data, double* work) {
  if (!plan->inner) {
    stockham(plan, data, work);
    return;
  }
  double* inner_work = work + 2 * plan->m;
  for (int64_t k = 0; k < plan->n; ++k)
    store_pair(work, k, mul(load_pair(data, k), plan->chirp[k]));
  for (int64_t k = plan->n; k < plan->m; ++k)
    store_pair(work, k, (Complex){0, 0});
  stockham(plan->inner, work, inner_work);
  for (int64_t k = 0; k < plan->m; ++k)
    store_pair(work, k, conjugate(mul(load_pair(work, k), load_pair(plan->filter, k))));
  stockham(plan->inner, work, inner_work);
  for (int64_t k = 0; k < plan->n; ++k)
    store_pair(data, k, mul(conjugate(load_pair(work, k)), plan->chirp[k]));
}

/** @brief Positive-exponent transform via conjugation. */
static void inverse(const Plan* plan, double* data, double* work) {
  for (int64_t k = 0; k < plan->n; ++k)
    data[2 * k + 1] = -data[2 * k + 1];
  forward(plan, data, work);
  for (int64_t k = 0; k < plan->n; ++k)
    data[2 * k + 1] = -data[2 * k + 1];
}

/** @brief Drop the cache or caller's ownership of a plan. */
static void release_plan(Plan* plan) {
  if (plan && atomic_fetch_sub_explicit(&plan->references, 1, memory_order_acq_rel) == 1) {
    release_plan(plan->inner);
    datamunge_free(plan->twiddles);
    datamunge_free(plan->generic);
    datamunge_free(atomic_load_explicit(&plan->real_twiddles, memory_order_relaxed));
    datamunge_free(plan->chirp);
    datamunge_free(plan->filter);
    datamunge_free(plan);
  }
}

/** @brief Allocate and populate the per-pass twiddle and generic butterfly tables. */
static datamunge_status stockham_tables(Plan* plan, const int64_t* radices, size_t count) {
  int64_t cur = plan->n, stride = 1;
  size_t  tw = 0, gen = 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t p = radices[i], m = cur / p, h = (p - 1) / 2;
    plan->stages[i] = (Stage){p, m, stride, tw, gen};
    tw += (size_t)(cur - m);
    if (p > 5)
      gen += (size_t)(2 * h * h);
    cur = m;
    stride *= p;
  }
  if (tw)
    plan->twiddles = datamunge_alloc(tw * sizeof *plan->twiddles);
  if (gen)
    plan->generic = datamunge_alloc(gen * sizeof *plan->generic);
  if ((tw && !plan->twiddles) || (gen && !plan->generic))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fft: Stockham table allocation");

  for (size_t i = 0; i < count; ++i) {
    const Stage   st = plan->stages[i];
    const int64_t p = st.p, h = (p - 1) / 2;
    cur = p * st.m;
    tw  = st.tw;
    for (int64_t q = 0; q < st.m; ++q)
      for (int64_t k = 1; k < p; ++k)
        plan->twiddles[tw++] = unit_root(-2.0 * fft_pi * (double)(q * k) / (double)cur);
    if (p > 5) {
      gen = st.gen;
      for (int64_t k = 1; k <= h; ++k)
        for (int64_t j = 1; j <= h; ++j) {
          const double angle   = 2.0 * fft_pi * (double)(j * k % p) / (double)p;
          plan->generic[gen++] = cos(angle);
          plan->generic[gen++] = sin(angle);
        }
    }
  }
  plan->stage_count = count;
  plan->scratch     = (size_t)plan->n;
  return DATAMUNGE_OK;
}

static datamunge_status create_plan(int64_t n, Plan** out);

/** @brief Precompute the Bluestein chirp and transformed, normalized convolution filter. */
static datamunge_status bluestein_tables(Plan* plan) {
  const int64_t n = plan->n, m = next_smooth(2 * n - 1);
  if ((uint64_t)m > SIZE_MAX / sizeof(Complex) / 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "fft: Bluestein scratch extent overflow");
  plan->m = m;
  DATAMUNGE_TRY(create_plan(m, &plan->inner));
  plan->scratch = (size_t)m + plan->inner->scratch;
  plan->chirp   = datamunge_alloc((size_t)n * sizeof *plan->chirp);
  plan->filter  = datamunge_calloc((size_t)m, sizeof(Complex));
  double* work  = datamunge_alloc(plan->inner->scratch * sizeof(Complex));
  if (!plan->chirp || !plan->filter || !work) {
    datamunge_free(work);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fft: Bluestein table allocation");
  }

  int64_t k2 = 0;
  for (int64_t k = 0; k < n; ++k) {
    plan->chirp[k] = unit_root(-fft_pi * (double)k2 / (double)n);
    k2             = (k2 + 2 * k + 1) % (2 * n);
  }
  store_pair(plan->filter, 0, conjugate(plan->chirp[0]));
  for (int64_t k = 1; k < n; ++k) {
    const Complex value = conjugate(plan->chirp[k]);
    store_pair(plan->filter, k, value);
    store_pair(plan->filter, m - k, value);
  }
  stockham(plan->inner, plan->filter, work);
  datamunge_free(work);
  const double normalization = 1.0 / (double)m;
  for (int64_t k = 0; k < m; ++k)
    store_pair(plan->filter, k, scale(load_pair(plan->filter, k), normalization));
  return DATAMUNGE_OK;
}

/** @brief Select the algorithm and construct an independently owned immutable plan. */
static datamunge_status create_plan(int64_t n, Plan** out) {
  if ((uint64_t)n > SIZE_MAX / sizeof(Complex))
    return datamunge_error(DATAMUNGE_OVERFLOW, "fft: plan extent overflow");
  Plan* plan = datamunge_calloc(1, sizeof *plan);
  if (!plan)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fft: plan allocation");
  atomic_init(&plan->references, 1);
  atomic_init(&plan->real_twiddles, NULL);
  plan->n = n;
  int64_t                radices[FFT_MAX_STAGES];
  const size_t           count = factor(n, radices);
  const datamunge_status status =
      n == 1 || count ? stockham_tables(plan, radices, count) : bluestein_tables(plan);
  if (status != DATAMUNGE_OK) {
    release_plan(plan);
    return status;
  }
  *out = plan;
  return DATAMUNGE_OK;
}

/** @brief Sorted, bounded cache with a retryable initialization gate. */
static struct {
  atomic_flag      init;
  atomic_bool      ready;
  datamunge_mutex* mutex;
  size_t           count;
  Plan*            plans[FFT_CACHE_CAPACITY];
} cache = {.init = ATOMIC_FLAG_INIT};

/** @brief Release cached plans while the cache mutex is held. */
static void clear_cache(void) {
  for (size_t i = 0; i < cache.count; ++i)
    release_plan(cache.plans[i]);
  cache.count = 0;
}

/** @brief Release shared cache ownership at library teardown. */
static void destroy_cache(void) {
  datamunge_mutex_lock(cache.mutex);
  clear_cache();
  datamunge_mutex_unlock(cache.mutex);
  datamunge_mutex_free(cache.mutex);
}

/** @brief Initialize the cache or retry after a prior allocation failure. */
static datamunge_status ensure_cache(void) {
  if (atomic_load_explicit(&cache.ready, memory_order_acquire))
    return DATAMUNGE_OK;
  while (atomic_flag_test_and_set_explicit(&cache.init, memory_order_acquire))
    datamunge_thread_yield();
  datamunge_status status = DATAMUNGE_OK;
  if (!atomic_load_explicit(&cache.ready, memory_order_relaxed)) {
    status = datamunge_mutex_create(&cache.mutex);
    if (status == DATAMUNGE_OK && atexit(destroy_cache) != 0) {
      datamunge_mutex_free(cache.mutex);
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fft: cache teardown registration");
    }
    if (status == DATAMUNGE_OK)
      atomic_store_explicit(&cache.ready, true, memory_order_release);
  }
  atomic_flag_clear_explicit(&cache.init, memory_order_release);
  return status;
}

/** @brief Return a caller reference to a cached plan of length n. */
static datamunge_status get_plan(int64_t n, Plan** out) {
  DATAMUNGE_TRY(ensure_cache());
  datamunge_mutex_lock(cache.mutex);
  size_t lo = 0, hi = cache.count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (cache.plans[mid]->n < n)
      lo = mid + 1;
    else
      hi = mid;
  }

  datamunge_status status = DATAMUNGE_OK;
  Plan*            plan   = NULL;
  if (lo < cache.count && cache.plans[lo]->n == n) {
    plan = cache.plans[lo];
  } else {
    status = create_plan(n, &plan);
    if (status == DATAMUNGE_OK) {
      if (cache.count == FFT_CACHE_CAPACITY) {
        clear_cache();
        lo = 0;
      }
      if (lo < cache.count)
        memmove(cache.plans + lo + 1, cache.plans + lo, (cache.count - lo) * sizeof *cache.plans);
      cache.plans[lo] = plan;
      ++cache.count;
    }
  }
  if (plan)
    atomic_fetch_add_explicit(&plan->references, 1, memory_order_relaxed);
  datamunge_mutex_unlock(cache.mutex);
  *out = plan;
  return status;
}

/** @brief Share the real-to-complex postprocessing roots across calls at twice this plan's length.
 */
static datamunge_status real_twiddles(Plan* plan, const Complex** out, const char* operation) {
  Complex* twiddles = atomic_load_explicit(&plan->real_twiddles, memory_order_acquire);
  if (!twiddles) {
    const int64_t bins = plan->n + 1;
    if ((uint64_t)bins > SIZE_MAX / sizeof *twiddles)
      return datamunge_error(DATAMUNGE_OVERFLOW, "%s: real twiddle extent overflow", operation);
    Complex* candidate = datamunge_alloc((size_t)bins * sizeof *candidate);
    if (!candidate)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: real twiddle allocation", operation);

    const double length = (double)(2 * plan->n);
    for (int64_t k = 0; k < bins; ++k)
      candidate[k] = unit_root(-2.0 * fft_pi * (double)k / length);
    if (atomic_compare_exchange_strong_explicit(
            &plan->real_twiddles,
            &twiddles,
            candidate,
            memory_order_acq_rel,
            memory_order_acquire)) {
      twiddles = candidate;
    } else {
      datamunge_free(candidate);
    }
  }
  *out = twiddles;
  return DATAMUNGE_OK;
}

/** @brief Allocate one buffer for a transform row and its scratch. */
static datamunge_status row_workspace(const Plan* plan, double** result) {
  if ((uint64_t)plan->n > SIZE_MAX / sizeof(Complex) - plan->scratch)
    return datamunge_error(DATAMUNGE_OVERFLOW, "fft: row workspace extent overflow");
  *result = datamunge_alloc(((size_t)plan->n + plan->scratch) * sizeof(Complex));
  return *result ? DATAMUNGE_OK
                 : datamunge_error(DATAMUNGE_NO_MEMORY, "fft: row workspace allocation");
}

datamunge_status datamunge_nn_fft_inplace(double* data, int64_t length, bool use_inverse) {
  if (length <= 0)
    return DATAMUNGE_OK;
  if (!data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fft: missing interleaved data");
  if (length == 1)
    return DATAMUNGE_OK;
  if (length == 2) {
    const Complex root = {1.0, -0.0};
    if (use_inverse) {
      data[1] = -data[1];
      data[3] = -data[3];
    }
    radix2(data, 1, data, 1, &root);
    if (use_inverse) {
      data[1] = -data[1];
      data[3] = -data[3];
    }
    return DATAMUNGE_OK;
  }
  Plan* plan;
  DATAMUNGE_TRY(get_plan(length, &plan));
  double           local[64];
  const bool       small  = plan->scratch <= sizeof local / (2 * sizeof *local);
  double*          work   = small ? local : datamunge_alloc(plan->scratch * sizeof(Complex));
  datamunge_status status = DATAMUNGE_OK;
  if (work) {
    if (use_inverse)
      inverse(plan, data, work);
    else
      forward(plan, data, work);
    if (!small)
      datamunge_free(work);
  } else {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "fft: raw workspace allocation");
  }
  release_plan(plan);
  return status;
}

/** @brief The three native row transformations. */
typedef enum Transform { DFT, RDFT, RDFT_ADJOINT } Transform;

/** @brief Borrowed immutable inputs and disjoint output ranges for worker tasks. */
typedef struct Rows {
  const Plan*    plan;
  const Complex* twiddles;
  const void*    real;
  const void*    imag;
  void*          out_real;
  void*          out_imag;
  int64_t        length;
  Transform      transform;
  bool           use_inverse;
} Rows;

/** @brief Instantiate row reads and writes at the native Float32 or Float64 width. */
#define FFT_ROWS(SUFFIX, T)                                                                    \
  static inline Complex half_##SUFFIX(const T* re, const T* im, int64_t k, int64_t n) {        \
    if (k == 0 || (n % 2 == 0 && k == n / 2))                                                  \
      return (Complex){(double)re[k], 0.0};                                                    \
    return (Complex){0.5 * (double)re[k], 0.5 * (double)im[k]};                                \
  }                                                                                            \
                                                                                               \
  static datamunge_status rows_##SUFFIX(void* userdata, int64_t lo, int64_t hi) {              \
    const Rows*   rows = userdata;                                                             \
    const Plan*   plan = rows->plan;                                                           \
    const int64_t n = rows->length, h = n / 2, m = h + 1;                                      \
    double*       buf;                                                                         \
    DATAMUNGE_TRY(row_workspace(plan, &buf));                                                  \
    double* work = buf + 2 * plan->n;                                                          \
    for (int64_t r = lo; r < hi; ++r) {                                                        \
      if (rows->transform == DFT) {                                                            \
        const T* re     = (const T*)rows->real + r * n;                                        \
        const T* im     = (const T*)rows->imag + r * n;                                        \
        T*       out_re = (T*)rows->out_real + r * n;                                          \
        T*       out_im = (T*)rows->out_imag + r * n;                                          \
        for (int64_t k = 0; k < n; ++k)                                                        \
          store_pair(buf, k, (Complex){(double)re[k], (double)im[k]});                         \
        if (rows->use_inverse)                                                                 \
          inverse(plan, buf, work);                                                            \
        else                                                                                   \
          forward(plan, buf, work);                                                            \
        for (int64_t k = 0; k < n; ++k) {                                                      \
          out_re[k] = (T)buf[2 * k];                                                           \
          out_im[k] = (T)buf[2 * k + 1];                                                       \
        }                                                                                      \
      } else if (rows->transform == RDFT) {                                                    \
        const T* input  = (const T*)rows->real + r * n;                                        \
        T*       out_re = (T*)rows->out_real + r * m;                                          \
        T*       out_im = (T*)rows->out_imag + r * m;                                          \
        if (rows->twiddles) {                                                                  \
          for (int64_t j = 0; j < h; ++j)                                                      \
            store_pair(buf, j, (Complex){(double)input[2 * j], (double)input[2 * j + 1]});     \
          forward(plan, buf, work);                                                            \
          for (int64_t k = 0; k <= h; ++k) {                                                   \
            const Complex zk = load_pair(buf, k == h ? 0 : k),                                 \
                          zc = conjugate(load_pair(buf, k == 0 ? 0 : h - k));                  \
            const Complex e = scale(add(zk, zc), 0.5), d = sub(zk, zc);                        \
            const Complex o     = {0.5 * d.im, -0.5 * d.re};                                   \
            const Complex value = add(e, mul(rows->twiddles[k], o));                           \
            out_re[k]           = (T)value.re;                                                 \
            out_im[k]           = (T)value.im;                                                 \
          }                                                                                    \
        } else {                                                                               \
          for (int64_t k = 0; k < n; ++k)                                                      \
            store_pair(buf, k, (Complex){(double)input[k], 0.0});                              \
          forward(plan, buf, work);                                                            \
          for (int64_t k = 0; k < m; ++k) {                                                    \
            out_re[k] = (T)buf[2 * k];                                                         \
            out_im[k] = (T)buf[2 * k + 1];                                                     \
          }                                                                                    \
        }                                                                                      \
      } else {                                                                                 \
        const T* re  = (const T*)rows->real + r * m;                                           \
        const T* im  = (const T*)rows->imag + r * m;                                           \
        T*       out = (T*)rows->out_real + r * n;                                             \
        if (rows->twiddles) {                                                                  \
          for (int64_t k = 0; k < h; ++k) {                                                    \
            const Complex xk = half_##SUFFIX(re, im, k, n);                                    \
            const Complex xc = conjugate(half_##SUFFIX(re, im, h - k, n));                     \
            const Complex s = add(xk, xc), d = mul(conjugate(rows->twiddles[k]), sub(xk, xc)); \
            store_pair(buf, k, add(s, (Complex){-d.im, d.re}));                                \
          }                                                                                    \
          inverse(plan, buf, work);                                                            \
          for (int64_t j = 0; j < h; ++j) {                                                    \
            out[2 * j]     = (T)buf[2 * j];                                                    \
            out[2 * j + 1] = (T)buf[2 * j + 1];                                                \
          }                                                                                    \
        } else {                                                                               \
          store_pair(buf, 0, half_##SUFFIX(re, im, 0, n));                                     \
          for (int64_t k = 1; k < m; ++k) {                                                    \
            const Complex value = half_##SUFFIX(re, im, k, n);                                 \
            store_pair(buf, k, value);                                                         \
            store_pair(buf, n - k, conjugate(value));                                          \
          }                                                                                    \
          inverse(plan, buf, work);                                                            \
          for (int64_t k = 0; k < n; ++k)                                                      \
            out[k] = (T)buf[2 * k];                                                            \
        }                                                                                      \
      }                                                                                        \
    }                                                                                          \
    datamunge_free(buf);                                                                       \
    return DATAMUNGE_OK;                                                                       \
  }
FFT_ROWS(f32, float)
FFT_ROWS(f64, double)
#undef FFT_ROWS

/** @brief Validate packed extents, prepare shared tables and submit row tasks. */
static datamunge_status
transform_rows(datamunge_nn_DType dtype, Rows* rows, int64_t count, const char* operation) {
  const int64_t n = rows->length;
  if (!datamunge_nn_dtype_is_floating(dtype) || count < 0 || n < 0 ||
      (n == 0 && rows->transform != DFT))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "%s: invalid dtype or row extent", operation);
  if (count == 0 || n == 0)
    return DATAMUNGE_OK;
  if (!rows->real || !rows->out_real || (rows->transform != RDFT && !rows->imag) ||
      (rows->transform != RDFT_ADJOINT && !rows->out_imag))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing row buffer", operation);
  const size_t item_size = dtype == DATAMUNGE_NN_FLOAT32 ? sizeof(float) : sizeof(double);
  if (n > INT64_MAX / count || (uint64_t)n > SIZE_MAX / item_size / (uint64_t)count)
    return datamunge_error(DATAMUNGE_OVERFLOW, "%s: packed extent overflow", operation);

  const bool packed_real = rows->transform != DFT && n % 2 == 0;
  Plan*      plan;
  DATAMUNGE_TRY(get_plan(packed_real ? n / 2 : n, &plan));
  rows->plan = plan;
  datamunge_status status =
      packed_real ? real_twiddles(plan, &rows->twiddles, operation) : DATAMUNGE_OK;
  if (status == DATAMUNGE_OK) {
    const int64_t                   grain = n >= 16384 ? 1 : 16384 / n;
    const datamunge_nn_ParallelTask task  = dtype == DATAMUNGE_NN_FLOAT32 ? rows_f32 : rows_f64;
    status                                = datamunge_nn_parallel_one_thread()
                                                ? task(rows, 0, count)
                                                : datamunge_nn_parallel_for(0, count, grain, task, rows);
  }
  release_plan(plan);
  return status;
}

datamunge_status datamunge_nn_dft_rows(
    datamunge_nn_DType dtype,
    const void*        real,
    const void*        imag,
    void*              out_real,
    void*              out_imag,
    int64_t            rows,
    int64_t            length,
    bool               use_inverse) {
  Rows data = {
      .real        = real,
      .imag        = imag,
      .out_real    = out_real,
      .out_imag    = out_imag,
      .length      = length,
      .transform   = DFT,
      .use_inverse = use_inverse};
  return transform_rows(dtype, &data, rows, "fft");
}

datamunge_status datamunge_nn_rdft_rows(
    datamunge_nn_DType dtype,
    const void*        input,
    void*              out_real,
    void*              out_imag,
    int64_t            rows,
    int64_t            length) {
  Rows data = {
      .real      = input,
      .out_real  = out_real,
      .out_imag  = out_imag,
      .length    = length,
      .transform = RDFT};
  return transform_rows(dtype, &data, rows, "rfft");
}

datamunge_status datamunge_nn_rdft_adjoint_rows(
    datamunge_nn_DType dtype,
    const void*        real,
    const void*        imag,
    void*              output,
    int64_t            rows,
    int64_t            length) {
  Rows data = {
      .real = real, .imag = imag, .out_real = output, .length = length, .transform = RDFT_ADJOINT};
  return transform_rows(dtype, &data, rows, "irfft");
}

datamunge_status datamunge_nn_fft_frequencies(int64_t n, double spacing, bool half, double* out) {
  const char* name = half ? "rfftfreq" : "fftfreq";
  if (n < 1 || spacing == 0 || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need n >= 1 and d != 0", name);
  const int64_t count = half ? n / 2 + 1 : n;
  if ((uint64_t)count > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "%s: frequency extent overflow", name);
  const int64_t positives = n / 2 + n % 2;
  const double  divisor   = spacing * (double)n;
  for (int64_t i = 0; i < count; ++i)
    out[i] = (double)(half || i < positives ? i : i - n) / divisor;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_irfft_weights(int64_t n, double* out) {
  if (n < 1 || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "irfft: need positive length and output buffer");
  const int64_t count = n / 2 + 1;
  if ((uint64_t)count > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "irfft: weight extent overflow");
  const double special = 1.0 / (double)n, other = 2.0 / (double)n;
  out[0] = special;
  for (int64_t i = 1; i < count; ++i)
    out[i] = other;
  if (n % 2 == 0)
    out[count - 1] = special;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_next_power_of_two(int64_t n, int64_t* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "next_power_of_two: missing result");
  if (n > (INT64_C(1) << 62))
    return datamunge_error(DATAMUNGE_OVERFLOW, "next_power_of_two: length overflow");
  int64_t power = 1;
  while (power < n)
    power *= 2;
  *out = power;
  return DATAMUNGE_OK;
}
