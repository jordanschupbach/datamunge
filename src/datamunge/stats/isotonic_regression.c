/** @file isotonic_regression.c
 *  @brief Weighted pool-adjacent-violators fit over sorted predictor ties. */
#include <datamunge/stats/isotonic_regression.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

/* Contiguous range [first, end) of sorted observations with a local weight scale. */
typedef struct iso_pool {
  size_t first;
  size_t end;
  long double scale;  /* largest case weight in the block */
  long double weight; /* sum of case weights divided by scale */
  long double level;  /* weighted block mean */
} iso_pool;

/* Monotone, exact-at-endpoints linear interpolation a + t (b - a) (C++20 std::lerp semantics). */
static long double lerpl(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

static iso_pool merge(iso_pool left, iso_pool right) {
  const long double scale = left.scale < right.scale ? right.scale : left.scale;
  const long double a = left.weight * (left.scale / scale), b = right.weight * (right.scale / scale);
  const long double sum = a + b;
  const long double level = a >= b ? lerpl(left.level, right.level, b / sum) : lerpl(right.level, left.level, a / sum);
  iso_pool p;
  p.first = left.first;
  p.end = right.end;
  p.scale = scale;
  p.weight = sum;
  p.level = level;
  return p;
}

/* Stable merge sort of indices by x[index]. */
static void merge_sort_index(size_t* a, size_t* tmp, size_t n, const double* x) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort_index(a, tmp, h, x);
  merge_sort_index(a + h, tmp, n - h, x);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = x[a[j]] < x[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

void datamunge_stats_IsotonicModel_free(datamunge_stats_IsotonicModel* model) {
  if (!model) return;
  datamunge_free(model->blocks);
  datamunge_free(model->fitted);
  memset(model, 0, sizeof *model);
}

datamunge_status datamunge_stats_fit_isotonic(const double* x, const double* response, size_t n,
                                              datamunge_stats_IsotonicDirection direction, const double* weights,
                                              size_t weight_count, datamunge_stats_IsotonicModel* out) {
  memset(out, 0, sizeof *out);
  const int increasing = direction == DATAMUNGE_STATS_ISOTONIC_INCREASING;
  int ok = n != 0 && (weight_count == 0 || weight_count == n) &&
           (increasing || direction == DATAMUNGE_STATS_ISOTONIC_DECREASING);
  for (size_t i = 0; ok && i < n; ++i) ok = isfinite(x[i]) && isfinite(response[i]);
  for (size_t i = 0; ok && i < weight_count; ++i) ok = weights[i] > 0 && isfinite(weights[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "isotonic regression: invalid data, weights or direction");
  size_t* order = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  iso_pool* pools = (iso_pool*)datamunge_alloc(n * sizeof(iso_pool));
  datamunge_stats_IsotonicModel m;
  memset(&m, 0, sizeof m);
  m.fitted = (double*)datamunge_alloc(n * sizeof(double));
  if (!order || !pools || !m.fitted) {
    datamunge_free(order);
    datamunge_free(pools);
    datamunge_free(m.fitted);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  m.fitted_count = n;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort_index(order, order + n, n, x);
  size_t npools = 0;
  for (size_t i = 0; i < n;) {
    iso_pool pool;
    {
      const size_t row = order[i];
      pool.first = i;
      pool.end = i + 1;
      pool.scale = weight_count == 0 ? 1 : weights[row];
      pool.weight = 1;
      pool.level = response[row];
      ++i;
    }
    while (i < n && x[order[i]] == x[order[pool.first]]) {
      const size_t row = order[i];
      iso_pool single;
      single.first = i;
      single.end = i + 1;
      single.scale = weight_count == 0 ? 1 : weights[row];
      single.weight = 1;
      single.level = response[row];
      pool = merge(pool, single);
      ++i;
    }
    while (npools > 0) {
      const iso_pool left = pools[npools - 1];
      if (increasing ? left.level < pool.level : left.level > pool.level) break;
      pool = merge(left, pool);
      --npools;
    }
    pools[npools++] = pool;
  }
  m.blocks = (datamunge_stats_IsotonicBlock*)datamunge_alloc(npools * sizeof(datamunge_stats_IsotonicBlock));
  if (!m.blocks) {
    datamunge_free(order);
    datamunge_free(pools);
    datamunge_stats_IsotonicModel_free(&m);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t p = 0; p < npools; ++p) {
    const iso_pool* pool = &pools[p];
    const double level = (double)pool->level;
    const double first = x[order[pool->first]], last = x[order[pool->end - 1]];
    if (m.block_count > 0 && m.blocks[m.block_count - 1].level == level) {
      m.blocks[m.block_count - 1].last_x = last;
      m.blocks[m.block_count - 1].observations += pool->end - pool->first;
    } else {
      datamunge_stats_IsotonicBlock* b = &m.blocks[m.block_count++];
      b->first_x = first;
      b->last_x = last;
      b->level = level;
      b->observations = pool->end - pool->first;
    }
    for (size_t j = pool->first; j < pool->end; ++j) m.fitted[order[j]] = level;
  }
  datamunge_free(order);
  datamunge_free(pools);
  *out = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_isotonic_predict(const datamunge_stats_IsotonicBlock* blocks, size_t count, double x,
                                                  double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "isotonic regression: query must be finite");
  if (count == 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "isotonic regression: model has no fitted blocks");
  /* upper_bound on first_x: the first block starting above x. */
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (x < blocks[mid].first_x)
      hi = mid;
    else
      lo = mid + 1;
  }
  *out = blocks[lo == 0 ? 0 : lo - 1].level;
  return DATAMUNGE_OK;
}
