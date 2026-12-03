/** @file quicksort.c
 *  @brief Counted median-of-three Lomuto quicksort (see quicksort.h). */
#include <datamunge/algorithms/quicksort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

static datamunge_status qk_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "quicksort: out of memory"); }

typedef struct qk_sorter {
  int64_t* a;
  datamunge_algorithms_QuicksortOptions o;
  bool capture;
  datamunge_algorithms_QuicksortResult* r;
  size_t history, step_cap, pool_size, pool_cap;
} qk_sorter;

static datamunge_status qk_tick(qk_sorter* s) {
  if (s->r->operations == SIZE_MAX || (s->o.max_operations && s->r->operations >= s->o.max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quicksort: work policy");
  ++s->r->operations;
  return DATAMUNGE_OK;
}

static datamunge_status qk_less(qk_sorter* s, int64_t x, int64_t y, bool* out) {
  DATAMUNGE_TRY(qk_tick(s));
  ++s->r->comparisons;
  *out = x < y;
  return DATAMUNGE_OK;
}

static datamunge_status qk_swap(qk_sorter* s, ptrdiff_t i, ptrdiff_t j) {
  DATAMUNGE_TRY(qk_tick(s));
  ++s->r->swaps;
  const int64_t t = s->a[i];
  s->a[i] = s->a[j];
  s->a[j] = t;
  return DATAMUNGE_OK;
}

static datamunge_status qk_write(qk_sorter* s, ptrdiff_t i, int64_t x) {
  DATAMUNGE_TRY(qk_tick(s));
  ++s->r->writes;
  s->a[i] = x;
  return DATAMUNGE_OK;
}

static datamunge_status qk_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return qk_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return qk_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return qk_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

/** @brief Records the inclusive range [lo, hi] when capturing. */
static datamunge_status qk_record(qk_sorter* s, ptrdiff_t lo, ptrdiff_t hi, ptrdiff_t p, size_t depth, bool insertion) {
  if (!s->capture || hi < lo) return DATAMUNGE_OK;
  const size_t cost = (size_t)(hi - lo) + 2;
  if (cost > SIZE_MAX - s->history ||
      (s->o.max_trace_entries && (s->history > s->o.max_trace_entries || cost > s->o.max_trace_entries - s->history)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quicksort: history policy");
  s->history += cost;
  datamunge_algorithms_QuicksortResult* r = s->r;
  const size_t len = (size_t)(hi - lo) + 1;
  DATAMUNGE_TRY(qk_grow((void**)&r->steps, &s->step_cap, r->step_count + 1, sizeof *r->steps));
  DATAMUNGE_TRY(qk_grow((void**)&r->step_values, &s->pool_cap, s->pool_size + len, sizeof(int64_t)));
  const datamunge_algorithms_QuicksortStep st = {(size_t)lo, (size_t)(hi + 1), (size_t)p, depth, insertion, s->pool_size};
  memcpy(r->step_values + s->pool_size, s->a + lo, len * sizeof(int64_t));
  s->pool_size += len;
  r->steps[r->step_count++] = st;
  return DATAMUNGE_OK;
}

static datamunge_status qk_partition(qk_sorter* s, ptrdiff_t lo, ptrdiff_t hi, ptrdiff_t* out) {
  int64_t* a = s->a;
  bool b;
  const ptrdiff_t mid = lo + (hi - lo) / 2;
  DATAMUNGE_TRY(qk_less(s, a[mid], a[lo], &b));
  if (b) DATAMUNGE_TRY(qk_swap(s, mid, lo));
  DATAMUNGE_TRY(qk_less(s, a[hi], a[lo], &b));
  if (b) DATAMUNGE_TRY(qk_swap(s, hi, lo));
  DATAMUNGE_TRY(qk_less(s, a[hi], a[mid], &b));
  if (b) DATAMUNGE_TRY(qk_swap(s, hi, mid));
  DATAMUNGE_TRY(qk_swap(s, mid, hi));
  const int64_t pivot = a[hi];
  ptrdiff_t store = lo;
  for (ptrdiff_t j = lo; j < hi; ++j) {
    DATAMUNGE_TRY(qk_less(s, a[j], pivot, &b));
    if (b) {
      DATAMUNGE_TRY(qk_swap(s, store, j));
      ++store;
    }
  }
  DATAMUNGE_TRY(qk_swap(s, store, hi));
  ++s->r->partitions;
  *out = store;
  return DATAMUNGE_OK;
}

static datamunge_status qk_range(qk_sorter* s, ptrdiff_t lo, ptrdiff_t hi, size_t depth) {
  if (s->r->max_depth < depth) s->r->max_depth = depth;
  while (hi - lo + 1 > 16) {
    ptrdiff_t p;
    DATAMUNGE_TRY(qk_partition(s, lo, hi, &p));
    DATAMUNGE_TRY(qk_record(s, lo, hi, p, depth, false));
    if (p - lo < hi - p) {
      DATAMUNGE_TRY(qk_range(s, lo, p - 1, depth + 1));
      lo = p + 1;
    } else {
      DATAMUNGE_TRY(qk_range(s, p + 1, hi, depth + 1));
      hi = p - 1;
    }
  }
  int64_t* a = s->a;
  for (ptrdiff_t i = lo + 1; i <= hi; ++i) {
    const int64_t key = a[i];
    ptrdiff_t j = i - 1;
    while (j >= lo) {
      bool b;
      DATAMUNGE_TRY(qk_less(s, key, a[j], &b));
      if (!b) break;
      DATAMUNGE_TRY(qk_write(s, j + 1, a[j]));
      --j;
    }
    DATAMUNGE_TRY(qk_write(s, j + 1, key));
  }
  return qk_record(s, lo, hi, hi + 1, depth, true);
}

void datamunge_algorithms_QuicksortResult_free(datamunge_algorithms_QuicksortResult* result) {
  if (!result) return;
  datamunge_free(result->steps);
  datamunge_free(result->step_values);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_algorithms_quicksort_sort(int64_t* data, size_t n,
                                                     const datamunge_algorithms_QuicksortOptions* options, bool capture,
                                                     datamunge_algorithms_QuicksortResult* out) {
  memset(out, 0, sizeof *out);
  if (n > (size_t)PTRDIFF_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quicksort: signed indexing capacity");
  qk_sorter s = {data, *options, capture, out, 0, 0, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  if (n > 1) st = qk_range(&s, 0, (ptrdiff_t)n - 1, 1);
  if (st != DATAMUNGE_OK) datamunge_algorithms_QuicksortResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_quicksort(int64_t* data, size_t n, uint64_t* comparisons) {
  const datamunge_algorithms_QuicksortOptions o = {0, 0};
  datamunge_algorithms_QuicksortResult r;
  if (comparisons) *comparisons = 0;
  DATAMUNGE_TRY(datamunge_algorithms_quicksort_sort(data, n, &o, false, &r));
  if (comparisons) *comparisons = r.comparisons;
  datamunge_algorithms_QuicksortResult_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quicksort_scaling(const size_t* sizes, size_t count, uint64_t seed,
                                                        size_t max_keys, datamunge_algorithms_QuicksortScaling* out) {
  size_t total = 0, largest = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t n = sizes[i];
    if (n > SIZE_MAX - total) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quicksort_scaling: key capacity");
    total += n;
    if (max_keys && total > max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quicksort_scaling: key policy");
    if (largest < n) largest = n;
  }
  if (largest > SIZE_MAX / sizeof(int64_t)) return qk_oom();
  int64_t* a = (int64_t*)datamunge_alloc(largest ? largest * sizeof(int64_t) : 1);
  if (!a) return qk_oom();
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  const datamunge_algorithms_QuicksortOptions o = {20000000u, 1000000u};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < count; ++i) {
    const size_t n = sizes[i];
    for (size_t j = 0; j < n; ++j) a[j] = (int64_t)(datamunge_random_MersenneTwister64_next(&mt) % 1000000u);
    datamunge_algorithms_QuicksortResult r;
    if ((st = datamunge_algorithms_quicksort_sort(a, n, &o, false, &r)) != DATAMUNGE_OK) break;
    out[i].size = n;
    out[i].comparisons = r.comparisons;
    out[i].reference = n ? (double)n * log2((double)n) : 0;
    datamunge_algorithms_QuicksortResult_free(&r);
  }
  datamunge_free(a);
  return st;
}
