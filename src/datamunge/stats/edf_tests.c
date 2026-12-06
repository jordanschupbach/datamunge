/** @file edf_tests.c
 *  @brief Anderson-Darling and Cramer-von Mises statistics (long double) with simulated or exact
 *         pooled-label calibration. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/edf_tests.h>

#include "pooled_permutations.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief sqrt(2) and pi as long double (std::numbers values). */
#define EDF_SQRT2_LD 1.414213562373095048801688724209698079L
#define EDF_PI_LD 3.141592653589793238462643383279502884L

/** @brief Largest double vector size (std::vector<double>::max_size()). */
#define EDF_MAX_DOUBLES ((size_t)PTRDIFF_MAX / sizeof(double))

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static int compare_ld(const void* a, const void* b) {
  const long double x = *(const long double*)a, y = *(const long double*)b;
  return (x > y) - (x < y);
}

/** @brief Moves @p result into @p out with the label @p method. */
static datamunge_status commit(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result,
                               const char* method) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

/** @brief Observed statistic, counts and the (plus-one unless exact) p-value. */
static void edf_result(datamunge_stats_HypothesisTestResult* result, long double observed, size_t draws,
                       size_t extreme, int exact) {
  const long double correction = exact ? 0 : 1;
  result->statistic = (double)observed;
  result->p_value = (double)((correction + extreme) / (correction + draws));
  result->parameter1 = (double)draws;
  result->parameter2 = (double)extreme;
  result->alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
}

/** @brief std::max(0.L, value). */
static long double clamp_nonnegative(long double value) {
  return 0.L < value ? value : 0.L;
}

/** @brief Sorted null probabilities of the sample (values has n entries). */
static datamunge_status null_probabilities(const double* sample, size_t n, datamunge_random_CdfFn cdf, void* context,
                                           double* values) {
  double previous = 0;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(sample, n, 1));
  if (!cdf) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: a CDF is required");
  memcpy(values, sample, n * sizeof(double));
  qsort(values, n, sizeof(double), compare_double);
  for (i = 0; i < n; ++i) {
    double p = 0;
    DATAMUNGE_TRY(cdf(context, values[i], &p));
    if (!(p >= previous && p <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "EDF test: CDF must be nondecreasing with probabilities in [0,1]");
    previous = values[i] = p;
  }
  return DATAMUNGE_OK;
}

/** @brief Anderson-Darling statistic of sorted uniform probabilities. */
static long double ad_uniform(const double* p, size_t n) {
  long double result = 0;
  size_t i;
  for (i = 0; i < n; ++i)
    result -= ((2.L * i + 1) / n) * (logl((long double)p[i]) + log1pl(-(long double)p[n - 1 - i]));
  return clamp_nonnegative(result - n);
}

/** @brief Cramer-von Mises statistic of sorted uniform probabilities. */
static long double cvm_uniform(const double* p, size_t size) {
  const long double n = (long double)size;
  long double score = 1 / (12 * n);
  size_t i;
  for (i = 0; i < size; ++i) {
    const long double delta = p[i] - (i + .5L) / n;
    score += delta * delta;
  }
  return score;
}

/** @brief log Phi(z), with the Mills-ratio series once erfc underflows. */
static long double normal_log_cdf(long double z) {
  const long double tail = erfcl(fabsl(z) / EDF_SQRT2_LD) / 2;
  long double inv_square;
  if (z >= 0) return log1pl(-tail);
  if (tail >= LDBL_MIN) return logl(tail);
  inv_square = (1 / z) / z;
  return -z * z / 2 - logl(-z) - logl(2 * EDF_PI_LD) / 2 +
         log1pl(inv_square * (-1 + inv_square * (3 - 15 * inv_square)));
}

/** @brief Offset and scale of the fitted-normal standardization. */
typedef struct Centering {
  long double origin, scale;
} Centering;

static long double centered(const Centering* c, long double x) {
  const long double difference = x - c->origin;
  return isfinite(difference) ? difference / c->scale : x / c->scale - c->origin / c->scale;
}

/** @brief Fitted-normal Anderson-Darling statistic of a sorted sample, with mean and SD. */
static datamunge_status ad_normal(const double* sorted, size_t count, long double* statistic, long double* mean_out,
                                  long double* sd_out) {
  Centering c;
  long double a, b, mean = 0, ss = 0, sd, result = 0;
  size_t n = 0, i;
  c.origin = sorted[0];
  a = fabsl(c.origin);
  b = fabsl((long double)sorted[count - 1]);
  c.scale = a < b ? b : a;
  if (c.origin == sorted[count - 1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Anderson–Darling normality test: sample must vary");
  for (i = 0; i < count; ++i) {
    const long double y = centered(&c, sorted[i]);
    const long double delta = y - mean;
    mean += delta / ++n;
    ss += delta * (y - mean);
  }
  sd = sqrtl(ss / (n - 1));
  for (i = 0; i < n; ++i)
    result -= ((2.L * i + 1) / n) * (normal_log_cdf((centered(&c, sorted[i]) - mean) / sd) +
                                     normal_log_cdf((mean - centered(&c, sorted[n - 1 - i])) / sd));
  *statistic = clamp_nonnegative(result - n);
  if (mean_out) *mean_out = fmal(mean, c.scale, c.origin);
  if (sd_out) *sd_out = sd * c.scale;
  return DATAMUNGE_OK;
}

/** @brief Statistic of sorted uniform probabilities. */
typedef long double (*UniformScore)(const double*, size_t);

/** @brief Specified-CDF test simulated from sorted uniform samples. */
static datamunge_status uniform_reference(const double* sample, size_t n, datamunge_random_CdfFn cdf, void* context,
                                          size_t draws, datamunge_random_Source* rng, UniformScore score,
                                          const char* method, datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double* p;
  long double observed = 0;
  size_t extreme = 0, d, i;
  datamunge_status status;
  if (draws == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: draw count must be positive");
  p = (double*)datamunge_alloc((n + 1) * sizeof(double));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  status = null_probabilities(sample, n, cdf, context, p);
  if (status == DATAMUNGE_OK) {
    observed = score(p, n);
    for (d = 0; d < draws && status == DATAMUNGE_OK; ++d) {
      for (i = 0; i < n && status == DATAMUNGE_OK; ++i) {
        do {
          status = datamunge_random_uniform01(rng, &p[i]);
        } while (status == DATAMUNGE_OK && p[i] == 0);
      }
      if (status != DATAMUNGE_OK) break;
      qsort(p, n, sizeof(double), compare_double);
      extreme += score(p, n) >= observed;
    }
  }
  datamunge_free(p);
  if (status != DATAMUNGE_OK) return status;
  edf_result(&result, observed, draws, extreme, 0);
  return commit(out, &result, method);
}

datamunge_status datamunge_stats_anderson_darling_test(const double* x, size_t n, datamunge_random_CdfFn cdf,
                                                       void* context, size_t draws, datamunge_random_Source* rng,
                                                       datamunge_stats_HypothesisTestResult* out) {
  return uniform_reference(x, n, cdf, context, draws, rng, ad_uniform,
                           "Anderson–Darling test (specified continuous CDF)", out);
}

datamunge_status datamunge_stats_cramer_von_mises_test(const double* x, size_t n, datamunge_random_CdfFn cdf,
                                                       void* context, size_t draws, datamunge_random_Source* rng,
                                                       datamunge_stats_HypothesisTestResult* out) {
  return uniform_reference(x, n, cdf, context, draws, rng, cvm_uniform,
                           "Cramér–von Mises test (specified continuous CDF)", out);
}

datamunge_status datamunge_stats_anderson_darling_normal_test(const double* x, size_t n, size_t draws,
                                                              datamunge_random_Source* rng,
                                                              datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double* values;
  long double observed = 0, mean = 0, sd = 0, candidate = 0;
  size_t extreme = 0, d, i;
  datamunge_status status;
  if (draws == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: draw count must be positive");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 3));
  values = (double*)datamunge_alloc(n * sizeof(double));
  if (!values) return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  memcpy(values, x, n * sizeof(double));
  qsort(values, n, sizeof(double), compare_double);
  status = ad_normal(values, n, &observed, &mean, &sd);
  for (d = 0; d < draws && status == DATAMUNGE_OK; ++d) {
    for (i = 0; i < n && status == DATAMUNGE_OK; ++i) status = datamunge_random_normal(rng, &values[i]);
    if (status != DATAMUNGE_OK) break;
    qsort(values, n, sizeof(double), compare_double);
    status = ad_normal(values, n, &candidate, NULL, NULL);
    if (status == DATAMUNGE_OK) extreme += candidate >= observed;
  }
  datamunge_free(values);
  if (status != DATAMUNGE_OK) return status;
  edf_result(&result, observed, draws, extreme, 0);
  result.estimate1 = (double)mean;
  result.estimate2 = sd > DBL_MAX ? INFINITY : (double)sd;
  return commit(out, &result, "Anderson–Darling test (fitted normal)");
}

/** @brief Row order sorted by value (ties in any order). */
typedef struct ValueRow {
  double value;
  size_t row;
} ValueRow;

static int compare_value_row(const void* a, const void* b) {
  const ValueRow* x = (const ValueRow*)a;
  const ValueRow* y = (const ValueRow*)b;
  if (x->value < y->value) return -1;
  if (y->value < x->value) return 1;
  return (x->row > y->row) - (x->row < y->row);
}

/** @brief Tie-block index of each pooled row (blocks, n entries) and block sizes (totals, returns count). */
static datamunge_status rank_pool(const double* values, size_t n, size_t* blocks, size_t* totals,
                                  size_t* block_count) {
  ValueRow* order = (ValueRow*)datamunge_alloc((n + 1) * sizeof(ValueRow));
  size_t i, count = 0;
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  for (i = 0; i < n; ++i) {
    order[i].value = values[i];
    order[i].row = i;
  }
  qsort(order, n, sizeof(ValueRow), compare_value_row);
  for (i = 0; i < n; ++i) {
    if (i == 0 || order[i].value != order[i - 1].value) totals[count++] = 0;
    blocks[order[i].row] = count - 1;
    ++totals[count - 1];
  }
  datamunge_free(order);
  *block_count = count;
  return DATAMUNGE_OK;
}

/** @brief Pooled tie blocks and the reused count workspace of the two-sample CvM statistic. */
typedef struct CvmPool {
  size_t total;   /* pooled rows */
  size_t* blocks; /* tie block of each row */
  size_t* totals; /* block sizes */
  size_t count;   /* number of blocks */
  size_t* hits;   /* reused group counts */
} CvmPool;

static void cvm_pool_free(CvmPool* pool) {
  datamunge_free(pool->blocks);
  pool->blocks = NULL;
}

/** @brief Pools @p first then @p second and ranks them. */
static datamunge_status cvm_pool_init(CvmPool* pool, const double* first, size_t n1, const double* second, size_t n2) {
  const size_t total = n1 + n2;
  double* values;
  datamunge_status status;
  pool->total = total;
  pool->count = 0;
  pool->blocks = (size_t*)datamunge_alloc((3 * total + 1) * sizeof(size_t));
  values = (double*)datamunge_alloc((total + 1) * sizeof(double));
  if (!pool->blocks || !values) {
    datamunge_free(values);
    cvm_pool_free(pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  pool->totals = pool->blocks + total;
  pool->hits = pool->totals + total;
  memcpy(values, first, n1 * sizeof(double));
  memcpy(values + n1, second, n2 * sizeof(double));
  status = rank_pool(values, total, pool->blocks, pool->totals, &pool->count);
  datamunge_free(values);
  if (status != DATAMUNGE_OK) cvm_pool_free(pool);
  return status;
}

/** @brief Scaled integrated squared ECDF difference for the rows in @p group. */
static long double cvm_score(CvmPool* pool, const size_t* group, size_t size) {
  const long double n = (long double)size, total = (long double)pool->total, m = total - n;
  size_t first = 0, second = 0, i;
  long double sum = 0;
  memset(pool->hits, 0, pool->count * sizeof(size_t));
  for (i = 0; i < size; ++i) ++pool->hits[pool->blocks[group[i]]];
  for (i = 0; i < pool->count; ++i) {
    long double delta;
    first += pool->hits[i];
    second += pool->totals[i] - pool->hits[i];
    delta = first * m - second * n;
    sum += pool->totals[i] * delta * delta;
  }
  return sum / (total * total * n * m);
}

/** @brief Validated finite samples and their pooled size. */
static datamunge_status pooled_size(const double* first, size_t n1, const double* second, size_t n2, size_t* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(first, n1, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(second, n2, 1));
  if (n2 > EDF_MAX_DOUBLES - n1)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cramér–von Mises test: pooled sample is too large");
  *out = n1 + n2;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cramer_von_mises_test_two_sample(const double* first, size_t n_first,
                                                                  const double* second, size_t n_second, size_t draws,
                                                                  datamunge_random_Source* rng,
                                                                  datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  CvmPool pool;
  size_t total = 0, selected, extreme = 0, d, i;
  size_t* order;
  long double observed = 0;
  datamunge_status status = DATAMUNGE_OK;
  int first_is_smaller;
  if (draws == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: draw count must be positive");
  DATAMUNGE_TRY(pooled_size(first, n_first, second, n_second, &total));
  selected = n_second < n_first ? n_second : n_first;
  first_is_smaller = n_first <= n_second;
  if (first_is_smaller)
    DATAMUNGE_TRY(cvm_pool_init(&pool, first, n_first, second, n_second));
  else
    DATAMUNGE_TRY(cvm_pool_init(&pool, second, n_second, first, n_first));
  order = (size_t*)datamunge_alloc(total * sizeof(size_t));
  if (!order) {
    cvm_pool_free(&pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  for (i = 0; i < total; ++i) order[i] = i;
  observed = cvm_score(&pool, order, selected);
  for (d = 0; d < draws; ++d) {
    status = datamunge_stats_shuffle_assignment(order, total, selected, rng);
    if (status != DATAMUNGE_OK) break;
    extreme += cvm_score(&pool, order, selected) >= observed;
  }
  datamunge_free(order);
  cvm_pool_free(&pool);
  if (status != DATAMUNGE_OK) return status;
  edf_result(&result, observed, draws, extreme, 0);
  return commit(out, &result, "Cramér–von Mises test (simulated pooled labels)");
}

datamunge_status datamunge_stats_cramer_von_mises_test_two_sample_exact(const double* first, size_t n_first,
                                                                        const double* second, size_t n_second,
                                                                        size_t max_assignments,
                                                                        datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  CvmPool pool;
  size_t total = 0, selected, count = 0, tail = 0, i;
  size_t* group;
  long double observed = 0;
  if (max_assignments == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: exact assignment cap must be positive");
  DATAMUNGE_TRY(pooled_size(first, n_first, second, n_second, &total));
  selected = n_second < n_first ? n_second : n_first;
  DATAMUNGE_TRY(datamunge_stats_fixed_assignment_count(total, selected, max_assignments, &count));
  if (n_first <= n_second)
    DATAMUNGE_TRY(cvm_pool_init(&pool, first, n_first, second, n_second));
  else
    DATAMUNGE_TRY(cvm_pool_init(&pool, second, n_second, first, n_first));
  group = (size_t*)datamunge_alloc((selected + 1) * sizeof(size_t));
  if (!group) {
    cvm_pool_free(&pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  for (i = 0; i < selected; ++i) group[i] = i;
  observed = cvm_score(&pool, group, selected);
  do {
    tail += cvm_score(&pool, group, selected) >= observed;
  } while (datamunge_stats_next_fixed_assignment(group, selected, total));
  datamunge_free(group);
  cvm_pool_free(&pool);
  edf_result(&result, observed, count, tail, 1);
  return commit(out, &result, "Cramér–von Mises test (exact pooled labels)");
}

/** @brief Validated groups and their prefix offsets (k + 1 entries). */
static datamunge_status group_offsets(const double* const* groups, const size_t* sizes, size_t k, size_t* offsets) {
  size_t i;
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "k-sample Anderson–Darling: need at least two groups");
  offsets[0] = 0;
  for (i = 0; i < k; ++i) {
    DATAMUNGE_TRY(datamunge_stats_detail_check_sample(groups[i], sizes[i], 1));
    if (sizes[i] > EDF_MAX_DOUBLES - offsets[i])
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "k-sample Anderson–Darling: pooled sample is too large");
    offsets[i + 1] = offsets[i] + sizes[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Pooled midranks and Scholz-Stephens weights for repeated k-sample scoring. */
typedef struct AdPool {
  size_t k;
  size_t* block_of_row;
  size_t count;               /* blocks (0 when all values tie) */
  long double* double_midrank; /* per block */
  long double* weight;         /* per block */
  size_t* hits;                /* per block */
  long double* group_scores;   /* per group */
} AdPool;

static void ad_pool_free(AdPool* pool) {
  datamunge_free(pool->block_of_row);
  datamunge_free(pool->double_midrank);
  pool->block_of_row = NULL;
  pool->double_midrank = NULL;
}

static datamunge_status ad_pool_init(AdPool* pool, const double* const* groups, const size_t* sizes, size_t k,
                                     size_t total) {
  double* values;
  size_t *totals, count = 0, before = 0, i, at = 0;
  datamunge_status status;
  pool->k = k;
  pool->count = 0;
  pool->double_midrank = NULL;
  pool->block_of_row = (size_t*)datamunge_alloc((3 * total + 1) * sizeof(size_t));
  values = (double*)datamunge_alloc((total + 1) * sizeof(double));
  if (!pool->block_of_row || !values) {
    datamunge_free(values);
    ad_pool_free(pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  totals = pool->block_of_row + total;
  pool->hits = totals + total;
  for (i = 0; i < k; ++i) {
    memcpy(values + at, groups[i], sizes[i] * sizeof(double));
    at += sizes[i];
  }
  status = rank_pool(values, total, pool->block_of_row, totals, &count);
  datamunge_free(values);
  if (status != DATAMUNGE_OK) {
    ad_pool_free(pool);
    return status;
  }
  if (count == 1) return DATAMUNGE_OK;
  pool->double_midrank = (long double*)datamunge_alloc((2 * count + k + 1) * sizeof(long double));
  if (!pool->double_midrank) {
    ad_pool_free(pool);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  pool->weight = pool->double_midrank + count;
  pool->group_scores = pool->weight + count;
  for (i = 0; i < count; ++i) {
    const size_t tied = totals[i];
    const long double after = (long double)(total - before - tied);
    const long double denominator = 4.L * before * after + tied * (before + after);
    pool->double_midrank[i] = 2.L * before + tied;
    pool->weight[i] = tied / denominator;
    before += tied;
  }
  pool->count = count;
  return DATAMUNGE_OK;
}

/** @brief Unstandardized midrank k-sample Anderson-Darling statistic of an assignment. */
static long double ad_score(AdPool* pool, const size_t* order, const size_t* offsets) {
  long double total, sum = 0;
  size_t group, i;
  if (pool->count == 0) return 0;
  total = (long double)offsets[pool->k];
  for (group = 0; group < pool->k; ++group) {
    long double n, gsum = 0;
    size_t before = 0;
    memset(pool->hits, 0, pool->count * sizeof(size_t));
    for (i = offsets[group]; i < offsets[group + 1]; ++i) ++pool->hits[pool->block_of_row[order[i]]];
    n = (long double)(offsets[group + 1] - offsets[group]);
    for (i = 0; i < pool->count; ++i) {
      const long double difference = total * (2.L * before + pool->hits[i]) - n * pool->double_midrank[i];
      gsum += pool->weight[i] * difference * difference;
      before += pool->hits[i];
    }
    pool->group_scores[group] = gsum / n;
  }
  qsort(pool->group_scores, pool->k, sizeof(long double), compare_ld);
  for (group = 0; group < pool->k; ++group) sum += pool->group_scores[group];
  return (total - 1) / total * (sum / total);
}

/** @brief Upper-tail membership allowing near-equality from floating-point sums. */
static int ad_k_upper(long double candidate, long double observed) {
  const long double larger = candidate < observed ? observed : candidate;
  return observed - candidate <= 64 * LDBL_EPSILON * larger;
}

datamunge_status datamunge_stats_anderson_darling_k_sample_test(const double* const* groups, const size_t* sizes,
                                                                size_t k, size_t draws, datamunge_random_Source* rng,
                                                                datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  AdPool pool;
  size_t *offsets, *order, total, tail = 0, d, i;
  long double observed = 0;
  datamunge_status status = DATAMUNGE_OK;
  if (draws == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: draw count must be positive");
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "k-sample Anderson–Darling: need at least two groups");
  offsets = (size_t*)datamunge_alloc((k + 1) * sizeof(size_t));
  if (!offsets) return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  status = group_offsets(groups, sizes, k, offsets);
  if (status == DATAMUNGE_OK) status = ad_pool_init(&pool, groups, sizes, k, offsets[k]);
  if (status != DATAMUNGE_OK) {
    datamunge_free(offsets);
    return status;
  }
  total = offsets[k];
  order = (size_t*)datamunge_alloc(total * sizeof(size_t));
  if (!order) {
    ad_pool_free(&pool);
    datamunge_free(offsets);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  for (i = 0; i < total; ++i) order[i] = i;
  observed = ad_score(&pool, order, offsets);
  for (d = 0; d < draws; ++d) {
    status = datamunge_stats_shuffle_assignment(order, total, offsets[k - 1], rng);
    if (status != DATAMUNGE_OK) break;
    tail += ad_k_upper(ad_score(&pool, order, offsets), observed);
  }
  datamunge_free(order);
  ad_pool_free(&pool);
  datamunge_free(offsets);
  if (status != DATAMUNGE_OK) return status;
  edf_result(&result, observed, draws, tail, 0);
  return commit(out, &result, "Midrank Anderson–Darling k-sample test (simulated pooled labels)");
}

/** @brief Lexicographic successor of a multiset arrangement (std::next_permutation); 0 after the last. */
static int next_permutation(size_t* a, size_t n) {
  size_t i, j;
  if (n < 2) return 0;
  i = n - 1;
  while (i > 0 && !(a[i - 1] < a[i])) --i;
  if (i == 0) {
    for (j = 0; j < n / 2; ++j) {
      const size_t t = a[j];
      a[j] = a[n - 1 - j];
      a[n - 1 - j] = t;
    }
    return 0;
  }
  j = n - 1;
  while (!(a[i - 1] < a[j])) --j;
  {
    const size_t t = a[i - 1];
    a[i - 1] = a[j];
    a[j] = t;
  }
  for (j = n - 1; i < j; ++i, --j) {
    const size_t t = a[i];
    a[i] = a[j];
    a[j] = t;
  }
  return 1;
}

datamunge_status datamunge_stats_anderson_darling_k_sample_test_exact(const double* const* groups,
                                                                      const size_t* sizes, size_t k,
                                                                      size_t max_assignments,
                                                                      datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  AdPool pool;
  size_t *offsets, *order, *labels, *cursor, total, count = 1, tail = 0, i, j, at = 0;
  long double observed = 0;
  datamunge_status status = DATAMUNGE_OK;
  if (max_assignments == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EDF test: exact assignment cap must be positive");
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "k-sample Anderson–Darling: need at least two groups");
  offsets = (size_t*)datamunge_alloc(2 * (k + 1) * sizeof(size_t));
  if (!offsets) return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  cursor = offsets + k + 1;
  status = group_offsets(groups, sizes, k, offsets);
  for (i = 0; i < k && status == DATAMUNGE_OK; ++i) {
    const size_t selected = sizes[i] < offsets[i] ? sizes[i] : offsets[i];
    size_t factor = 0;
    status = datamunge_stats_fixed_assignment_count(offsets[i + 1], selected, max_assignments / count, &factor);
    count *= factor;
  }
  if (status == DATAMUNGE_OK) status = ad_pool_init(&pool, groups, sizes, k, offsets[k]);
  if (status != DATAMUNGE_OK) {
    datamunge_free(offsets);
    return status;
  }
  total = offsets[k];
  order = (size_t*)datamunge_alloc((2 * total + 1) * sizeof(size_t));
  if (!order) {
    ad_pool_free(&pool);
    datamunge_free(offsets);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EDF test: out of memory");
  }
  labels = order + total;
  for (i = 0; i < total; ++i) order[i] = i;
  observed = ad_score(&pool, order, offsets);
  for (i = 0; i < k; ++i)
    for (j = 0; j < sizes[i]; ++j) labels[at++] = i;
  do {
    memcpy(cursor, offsets, (k + 1) * sizeof(size_t));
    for (i = 0; i < total; ++i) order[cursor[labels[i]]++] = i;
    tail += ad_k_upper(ad_score(&pool, order, offsets), observed);
  } while (next_permutation(labels, total));
  datamunge_free(order);
  ad_pool_free(&pool);
  datamunge_free(offsets);
  edf_result(&result, observed, count, tail, 1);
  return commit(out, &result, "Midrank Anderson–Darling k-sample test (exact pooled labels)");
}
