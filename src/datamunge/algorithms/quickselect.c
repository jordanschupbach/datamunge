/** @file quickselect.c
 *  @brief Three-way selection with counted comparisons/swaps/writes and nested BFPRT pivot
 *         searches (see quickselect.h). */
#include <datamunge/algorithms/quickselect.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <string.h>

static datamunge_status qs_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "quickselect: out of memory"); }

/** @brief Selection state. */
typedef struct qs_sel {
  int64_t* a;
  datamunge_algorithms_QuickselectOptions o;
  bool capture;
  datamunge_algorithms_QuickselectResult* r;
  size_t history, step_cap, pool_size, pool_cap;
} qs_sel;

/** @brief Admits one operation and bumps @p count. */
static datamunge_status qs_tick(qs_sel* s, size_t* count) {
  if (s->r->operations == SIZE_MAX || (s->o.max_operations && s->r->operations >= s->o.max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickselect: work policy");
  ++s->r->operations;
  ++*count;
  return DATAMUNGE_OK;
}

/** @brief Counted x < y. */
static datamunge_status qs_less(qs_sel* s, int64_t x, int64_t y, bool* out) {
  DATAMUNGE_TRY(qs_tick(s, &s->r->comparisons));
  *out = x < y;
  return DATAMUNGE_OK;
}

static datamunge_status qs_swap(qs_sel* s, size_t i, size_t j) {
  DATAMUNGE_TRY(qs_tick(s, &s->r->swaps));
  const int64_t t = s->a[i];
  s->a[i] = s->a[j];
  s->a[j] = t;
  return DATAMUNGE_OK;
}

static datamunge_status qs_write(qs_sel* s, size_t i, int64_t value) {
  DATAMUNGE_TRY(qs_tick(s, &s->r->writes));
  s->a[i] = value;
  return DATAMUNGE_OK;
}

/** @brief Grows a buffer to hold @p need elements. */
static datamunge_status qs_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return qs_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return qs_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return qs_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

/** @brief Selects rank @p k of [lo, hi). */
static datamunge_status qs_select(qs_sel* s, size_t lo, size_t hi, size_t k, size_t depth, int64_t* out) {
  int64_t* a = s->a;
  while (hi - lo > 1) {
    int64_t pivot;
    bool lt_res;
    if (s->o.median_of_medians) {
      size_t groups = 0;
      for (size_t g = lo; g < hi;) {
        const size_t end = g + (hi - g < 5 ? hi - g : 5);
        for (size_t i = g + 1; i < end; ++i) {
          const int64_t key = a[i];
          size_t j = i;
          while (j > g) {
            DATAMUNGE_TRY(qs_less(s, key, a[j - 1], &lt_res));
            if (!lt_res) break;
            DATAMUNGE_TRY(qs_write(s, j, a[j - 1]));
            --j;
          }
          DATAMUNGE_TRY(qs_write(s, j, key));
        }
        DATAMUNGE_TRY(qs_swap(s, lo + groups, g + (end - g - 1) / 2));
        ++groups;
        g = end;
      }
      if (groups == 1) pivot = a[lo];
      else DATAMUNGE_TRY(qs_select(s, lo, lo + groups, lo + (groups - 1) / 2, depth + 1, &pivot));
    } else {
      const size_t mid = lo + (hi - lo - 1) / 2;
      int64_t x = a[lo], y = a[mid], z = a[hi - 1], t;
      DATAMUNGE_TRY(qs_less(s, y, x, &lt_res));
      if (lt_res) { t = x; x = y; y = t; }
      DATAMUNGE_TRY(qs_less(s, z, x, &lt_res));
      if (lt_res) { t = x; x = z; z = t; }
      DATAMUNGE_TRY(qs_less(s, z, y, &lt_res));
      if (lt_res) { t = y; y = z; z = t; }
      pivot = y;
    }
    size_t lt = lo, i = lo, gt = hi;
    while (i < gt) {
      DATAMUNGE_TRY(qs_less(s, a[i], pivot, &lt_res));
      if (lt_res) {
        DATAMUNGE_TRY(qs_swap(s, lt, i));
        ++lt;
        ++i;
        continue;
      }
      DATAMUNGE_TRY(qs_less(s, pivot, a[i], &lt_res));
      if (lt_res) {
        --gt;
        DATAMUNGE_TRY(qs_swap(s, i, gt));
      } else {
        ++i;
      }
    }
    ++s->r->partitions;
    if (s->capture) {
      const size_t cost = hi - lo + 1;
      if (cost > SIZE_MAX - s->history ||
          (s->o.max_trace_entries && (s->history > s->o.max_trace_entries || cost > s->o.max_trace_entries - s->history)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickselect: history policy");
      s->history += cost;
      datamunge_algorithms_QuickselectResult* r = s->r;
      DATAMUNGE_TRY(qs_grow((void**)&r->steps, &s->step_cap, r->step_count + 1, sizeof *r->steps));
      DATAMUNGE_TRY(qs_grow((void**)&r->step_values, &s->pool_cap, s->pool_size + (hi - lo), sizeof(int64_t)));
      const datamunge_algorithms_QuickselectStep st = {lo, hi, k, lt, gt, depth, pivot, s->pool_size};
      memcpy(r->step_values + s->pool_size, a + lo, (hi - lo) * sizeof(int64_t));
      s->pool_size += hi - lo;
      r->steps[r->step_count++] = st;
    }
    if (k < lt) hi = lt;
    else if (k >= gt) lo = gt;
    else {
      *out = pivot;
      return DATAMUNGE_OK;
    }
  }
  *out = a[lo];
  return DATAMUNGE_OK;
}

void datamunge_algorithms_QuickselectResult_free(datamunge_algorithms_QuickselectResult* result) {
  if (!result) return;
  datamunge_free(result->values);
  datamunge_free(result->steps);
  datamunge_free(result->step_values);
  memset(result, 0, sizeof *result);
}

/** @brief Validates, copies and selects. */
static datamunge_status qs_solve(const int64_t* data, size_t n, size_t k,
                                 const datamunge_algorithms_QuickselectOptions* o, bool capture,
                                 datamunge_algorithms_QuickselectResult* out) {
  memset(out, 0, sizeof *out);
  if (n == 0 || k >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quickselect: empty input or invalid rank");
  if (n > SIZE_MAX / sizeof(int64_t)) return qs_oom();
  out->values = (int64_t*)datamunge_alloc(n * sizeof(int64_t));
  if (!out->values) return qs_oom();
  memcpy(out->values, data, n * sizeof(int64_t));
  out->size = n;
  qs_sel s = {out->values, *o, capture, out, 0, 0, 0, 0};
  const datamunge_status st = qs_select(&s, 0, n, k, 0, &out->value);
  if (st != DATAMUNGE_OK) datamunge_algorithms_QuickselectResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_quickselect_run(const int64_t* data, size_t n, size_t k,
                                                      const datamunge_algorithms_QuickselectOptions* options,
                                                      datamunge_algorithms_QuickselectResult* out) {
  return qs_solve(data, n, k, options, false, out);
}

datamunge_status datamunge_algorithms_quickselect_trace(const int64_t* data, size_t n, size_t k,
                                                        const datamunge_algorithms_QuickselectOptions* options,
                                                        datamunge_algorithms_QuickselectResult* out) {
  return qs_solve(data, n, k, options, true, out);
}

/** @brief Uncapped selection returning only the key. */
static datamunge_status qs_value(const int64_t* data, size_t n, size_t k, bool mom, int64_t* out) {
  const datamunge_algorithms_QuickselectOptions o = {mom, 0, 0};
  datamunge_algorithms_QuickselectResult r;
  DATAMUNGE_TRY(qs_solve(data, n, k, &o, false, &r));
  *out = r.value;
  datamunge_algorithms_QuickselectResult_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quickselect(const int64_t* data, size_t n, size_t k, int64_t* out) {
  return qs_value(data, n, k, false, out);
}

datamunge_status datamunge_algorithms_quickselect_mom(const int64_t* data, size_t n, size_t k, int64_t* out) {
  return qs_value(data, n, k, true, out);
}

/** @brief Raw-word callback over an MT19937-64 engine. */
static datamunge_status qs_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quickselect_scaling(const size_t* sizes, size_t count, size_t trials,
                                                          uint64_t seed, size_t max_keys,
                                                          datamunge_algorithms_QuickselectScaling* out) {
  if (!trials) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quickselect_scaling: zero trials");
  size_t total = 0, largest = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t n = sizes[i];
    if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quickselect_scaling: zero size");
    if (n > SIZE_MAX / trials || n * trials > SIZE_MAX - total)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickselect_scaling: key capacity");
    total += n * trials;
    if (max_keys && total > max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickselect_scaling: key policy");
    if (largest < n) largest = n;
  }
  if (largest > SIZE_MAX / sizeof(int64_t)) return qs_oom();
  int64_t* a = (int64_t*)datamunge_alloc(largest * sizeof(int64_t));
  if (!a) return qs_oom();
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source src = datamunge_random_source(qs_mt_next, &mt);
  datamunge_status st = DATAMUNGE_OK;
  const datamunge_algorithms_QuickselectOptions plain_o = {false, 10000000u, 1000000u};
  const datamunge_algorithms_QuickselectOptions bfprt_o = {true, 10000000u, 1000000u};
  for (size_t i = 0; i < count && st == DATAMUNGE_OK; ++i) {
    const size_t n = sizes[i];
    datamunge_algorithms_QuickselectScaling row = {n, trials, 0, 0};
    for (size_t t = 0; t < trials; ++t) {
      for (size_t j = 0; j < n; ++j) {
        uint64_t v = 0;
        if ((st = datamunge_random_uniform_u64(&src, 0, 1000000, &v)) != DATAMUNGE_OK) goto done;
        a[j] = (int64_t)v;
      }
      datamunge_algorithms_QuickselectResult plain, bfprt;
      if ((st = qs_solve(a, n, n / 2, &plain_o, false, &plain)) != DATAMUNGE_OK) goto done;
      st = qs_solve(a, n, n / 2, &bfprt_o, false, &bfprt);
      if (st != DATAMUNGE_OK) {
        datamunge_algorithms_QuickselectResult_free(&plain);
        goto done;
      }
      const bool agree = plain.value == bfprt.value;
      const size_t pc = plain.comparisons, bc = bfprt.comparisons;
      datamunge_algorithms_QuickselectResult_free(&plain);
      datamunge_algorithms_QuickselectResult_free(&bfprt);
      if (!agree) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "quickselect_scaling: producer disagreement");
        goto done;
      }
      if (pc > SIZE_MAX - row.comparisons || bc > SIZE_MAX - row.bfprt_comparisons) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickselect_scaling: comparison capacity");
        goto done;
      }
      row.comparisons += pc;
      row.bfprt_comparisons += bc;
    }
    out[i] = row;
  }
done:
  datamunge_free(a);
  return st;
}
