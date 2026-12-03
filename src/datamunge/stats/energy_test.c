/** @file energy_test.c
 *  @brief Cached Euclidean distances and pooled-label energy calibration.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/energy_test.h>

#include "pooled_permutations.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Borrowed row-major sample. */
typedef struct Sample {
  const double* data;
  size_t rows, cols, size;
} Sample;

/** @brief Kahan accumulation. */
typedef struct DistanceSum {
  long double sum;
  long double carry;
} DistanceSum;

/** @brief Adds @p value to @p s. */
static void sum_add(DistanceSum* s, long double value) {
  const long double adjusted = value - s->carry;
  const long double next = s->sum + adjusted;
  s->carry = (next - s->sum) - adjusted;
  s->sum = next;
}

/** @brief Cached unordered pair distances and pooled row totals. */
typedef struct Pool {
  long double* pairs; /**< Strict lower triangle in row order. */
  DistanceSum* rows;  /**< Per-observation sums. */
  size_t n;           /**< Pooled rows. */
  long double total;  /**< Sum over all unordered pairs. */
} Pool;

/** @brief Releases the cache. */
static void pool_free(Pool* p) {
  datamunge_free(p->pairs);
  datamunge_free(p->rows);
}

/** @brief Cached distance between distinct rows. */
static long double between(const Pool* p, size_t i, size_t j) {
  const size_t row = i < j ? j : i, low = j < i ? j : i;
  return p->pairs[row * (row - 1) / 2 + low];
}

/** @brief Validates both samples; yields the pooled row count. */
static datamunge_status check_samples(const Sample* first, const Sample* second, size_t* n) {
  if (first->rows == 0 || second->rows == 0 || first->cols == 0 || first->cols != second->cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "energy test: need nonempty samples with the same feature count");
  const Sample* samples[2] = {first, second};
  for (int k = 0; k < 2; ++k) {
    const Sample* s = samples[k];
    if (s->rows > SIZE_MAX / s->cols || s->size != s->rows * s->cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "energy test: matrix dimensions do not match its storage");
    for (size_t i = 0; i < s->size; ++i)
      if (!isfinite(s->data[i]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "energy test: coordinates must be finite");
  }
  if (second->rows > SIZE_MAX - first->rows)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "energy test: pooled sample is too large");
  *n = first->rows + second->rows;
  return DATAMUNGE_OK;
}

/** @brief Coordinate of pooled row @p row (first sample rows first). */
static long double coordinate(const Sample* a, const Sample* b, size_t row, size_t col) {
  return row < a->rows ? a->data[row * a->cols + col] : b->data[(row - a->rows) * b->cols + col];
}

/** @brief Builds the cache with the rows of @p a before those of @p b. */
static datamunge_status cache_distances(const Sample* a, const Sample* b, size_t n, Pool* out) {
  memset(out, 0, sizeof *out);
  const size_t pa = n % 2 == 0 ? n / 2 : n;
  const size_t pb = n % 2 == 0 ? n - 1 : (n - 1) / 2;
  if (pa > ((size_t)PTRDIFF_MAX / sizeof(long double)) / pb)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "energy test: pooled distance cache is too large");
  out->n = n;
  out->pairs = (long double*)datamunge_alloc(pa * pb * sizeof(long double));
  out->rows = (DistanceSum*)datamunge_alloc(n * sizeof(DistanceSum));
  if (!out->pairs || !out->rows) {
    pool_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "energy test: out of memory");
  }
  memset(out->rows, 0, n * sizeof(DistanceSum));
  DistanceSum total = {0, 0};
  size_t k = 0;
  for (size_t i = 1; i < n; ++i) {
    for (size_t j = 0; j < i; ++j) {
      long double distance = 0;
      for (size_t c = 0; c < a->cols; ++c)
        distance = hypotl(distance, coordinate(a, b, i, c) - coordinate(a, b, j, c));
      if (!isfinite(distance)) {
        pool_free(out);
        return datamunge_error(DATAMUNGE_OVERFLOW, "energy test: unrepresentable Euclidean distance");
      }
      out->pairs[k++] = distance;
      sum_add(&out->rows[i], distance);
      sum_add(&out->rows[j], distance);
      sum_add(&total, distance);
    }
  }
  if (!isfinite(total.sum)) {
    pool_free(out);
    return datamunge_error(DATAMUNGE_OVERFLOW, "energy test: unrepresentable pooled distance sum");
  }
  out->total = total.sum;
  return DATAMUNGE_OK;
}

/** @brief Statistic and the scale of its signed sum. */
typedef struct Score {
  long double value;
  long double scale;
} Score;

/** @brief Statistic for the pooled indices in @p group. */
static Score energy_score(const Pool* p, const size_t* group, size_t size) {
  DistanceSum selected = {0, 0}, within = {0, 0};
  for (size_t i = 0; i < size; ++i) {
    sum_add(&selected, p->rows[group[i]].sum);
    for (size_t j = 0; j < i; ++j) sum_add(&within, between(p, group[i], group[j]));
  }
  const long double n = (long double)size, total = (long double)p->n, m = total - n;
  const long double within_weighted = (within.sum / n) * total;
  const long double pooled_weighted = (n / total) * p->total;
  const long double difference = (selected.sum - pooled_weighted) - within_weighted;
  long double scale = selected.sum; /* std::max({...}) keeps the first largest */
  if (scale < within_weighted) scale = within_weighted;
  if (scale < pooled_weighted) scale = pooled_weighted;
  Score s;
  s.value = 2 * ((0.L < difference ? difference : 0.L) / m);
  s.scale = 2 * (scale / m);
  return s;
}

/** @brief Whether @p candidate is at least as extreme as @p observed, within roundoff. */
static int upper_tail(Score candidate, Score observed) {
  const long double scale = candidate.scale < observed.scale ? observed.scale : candidate.scale;
  const long double tolerance = 64 * LDBL_EPSILON * scale;
  return observed.value - candidate.value <= tolerance;
}

/** @brief Fills the shared fields of the result. */
static datamunge_status observed_result(Score observed, size_t first, size_t second, size_t draws, int exact,
                                        datamunge_stats_HypothesisTestResult* r) {
  const long double unscaled = observed.value * (1.L / (long double)first + 1.L / (long double)second);
  const long double largest = DBL_MAX;
  if (!(observed.value <= largest && unscaled <= largest))
    return datamunge_error(DATAMUNGE_OVERFLOW, "energy test: unrepresentable observed statistic");
  *r = datamunge_stats_HypothesisTestResult_init();
  r->estimate1 = (double)unscaled;
  r->statistic = (double)observed.value;
  r->parameter1 = (double)draws;
  r->alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  return datamunge_stats_HypothesisTestResult_set_method(
      r, datamunge_text_of(exact ? "Exact pooled-label energy test" : "Simulated pooled-label energy test"));
}

/** @brief Validates, then caches with the smaller sample first. */
static datamunge_status prepare(const Sample* first, const Sample* second, size_t* n, size_t* smaller, Pool* pool,
                                size_t max_assignments, size_t* assignments) {
  DATAMUNGE_TRY(check_samples(first, second, n));
  *smaller = second->rows < first->rows ? second->rows : first->rows;
  if (assignments) DATAMUNGE_TRY(datamunge_stats_fixed_assignment_count(*n, *smaller, max_assignments, assignments));
  return first->rows <= second->rows ? cache_distances(first, second, *n, pool)
                                     : cache_distances(second, first, *n, pool);
}

datamunge_status datamunge_stats_energy_distance_test(const double* first, size_t first_rows, size_t first_cols,
                                                      size_t first_size, const double* second, size_t second_rows,
                                                      size_t second_cols, size_t second_size, size_t draws,
                                                      datamunge_random_Source* rng,
                                                      datamunge_stats_HypothesisTestResult* out) {
  if (draws == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "energy test: draw count must be positive");
  const Sample a = {first, first_rows, first_cols, first_size}, b = {second, second_rows, second_cols, second_size};
  size_t n = 0, smaller = 0;
  Pool pool;
  DATAMUNGE_TRY(prepare(&a, &b, &n, &smaller, &pool, 0, NULL));
  size_t* order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!order) {
    pool_free(&pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "energy test: out of memory");
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  const Score observed = energy_score(&pool, order, smaller);
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_status s = observed_result(observed, smaller, n - smaller, draws, 0, &r);
  size_t tail = 0;
  for (size_t draw = 0; s == DATAMUNGE_OK && draw < draws; ++draw) {
    s = datamunge_stats_shuffle_assignment(order, n, smaller, rng);
    if (s == DATAMUNGE_OK) tail += (size_t)upper_tail(energy_score(&pool, order, smaller), observed);
  }
  datamunge_free(order);
  pool_free(&pool);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(&r);
    return s;
  }
  r.parameter2 = (double)tail;
  r.p_value = (double)((1.L + (long double)tail) / (1.L + (long double)draws));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_energy_distance_test_exact(const double* first, size_t first_rows,
                                                            size_t first_cols, size_t first_size, const double* second,
                                                            size_t second_rows, size_t second_cols,
                                                            size_t second_size, size_t max_assignments,
                                                            datamunge_stats_HypothesisTestResult* out) {
  if (max_assignments == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "energy test: exact assignment cap must be positive");
  const Sample a = {first, first_rows, first_cols, first_size}, b = {second, second_rows, second_cols, second_size};
  size_t n = 0, smaller = 0, assignments = 0;
  Pool pool;
  DATAMUNGE_TRY(prepare(&a, &b, &n, &smaller, &pool, max_assignments, &assignments));
  size_t* group = (size_t*)datamunge_alloc(smaller * sizeof(size_t));
  if (!group) {
    pool_free(&pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "energy test: out of memory");
  }
  for (size_t i = 0; i < smaller; ++i) group[i] = i;
  const Score observed = energy_score(&pool, group, smaller);
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  const datamunge_status s = observed_result(observed, smaller, n - smaller, assignments, 1, &r);
  size_t tail = 0;
  if (s == DATAMUNGE_OK) do {
      tail += (size_t)upper_tail(energy_score(&pool, group, smaller), observed);
    } while (datamunge_stats_next_fixed_assignment(group, smaller, n));
  datamunge_free(group);
  pool_free(&pool);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(&r);
    return s;
  }
  r.parameter2 = (double)tail;
  r.p_value = (double)((long double)tail / (long double)assignments);
  *out = r;
  return DATAMUNGE_OK;
}
