/** @file table_symmetry.c
 *  @brief Native tests for stratified and matched categorical tables.
 */
#include <datamunge/stats/table_symmetry.h>

#include <datamunge/base/alloc.h>
#include <datamunge/stats/classical_tests.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <stdint.h>

/** @brief Reports failed allocation of table-test scratch space. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "table symmetry: out of memory");
}

/** @brief Checks the dimensions and observation count of a matched table. */
static datamunge_status check_paired_table(const datamunge_cvec_sz* rows, size_t n) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired table: need at least two categories");
  if (!rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired table: missing rows");
  bool observed = false;
  for (size_t i = 0; i < n; ++i) {
    if (rows[i].size != n || !rows[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired table: counts must form a square table");
    for (size_t j = 0; j < n && !observed; ++j) observed = datamunge_cvec_sz_get(rows[i], j) != 0;
  }
  if (!observed) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired table: no observations");
  return DATAMUNGE_OK;
}

/** @brief Forms the integer count difference before widening it. */
static long double count_difference(size_t a, size_t b) {
  return a >= b ? (long double)(a - b) : -(long double)(b - a);
}

/** @brief Replaces a result atomically and uses a neutral p-value when the reference has no df. */
static datamunge_status table_result(long double statistic, size_t df, double estimate, const char* method,
    datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  result.statistic = (double)statistic;
  result.parameter1 = (double)df;
  result.p_value = df ? datamunge_stats_detail_chi_squared_test_survival(result.statistic, result.parameter1) : 1;
  result.estimate1 = estimate;
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(&result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Fitted residual and reciprocal information in one stratum. */
typedef struct OddsStratum {
  long double residual; /**< Observed minus fitted upper-left count. */
  long double variance; /**< Reciprocal sum of inverse fitted cell counts. */
} OddsStratum;

/** @brief Whether the fixed margins admit any movement from the observed counts. */
static bool informative(const size_t cells[4]) {
  return (cells[0] && cells[3]) || (cells[1] && cells[2]);
}

/** @brief Log odds at a signed distance from a feasible endpoint. */
static long double odds_at(const long double origin[4], long double step) {
  const long double a = origin[0] + step, b = origin[1] - step,
                    c = origin[2] - step, d = origin[3] + step;
  return logl(a) + logl(d) - logl(b) - logl(c);
}

/** @brief Fits the stratum at fixed margins and the common log odds ratio. */
static OddsStratum fit_stratum(const size_t table[4], long double log_odds) {
  const size_t left = table[0] < table[3] ? table[0] : table[3];
  const size_t right = table[1] < table[2] ? table[1] : table[2];
  const long double half_width = ((long double)left + right) / 2;
  const long double low[] = {(long double)(table[0] - left), (long double)table[1] + left,
                            (long double)table[2] + left, (long double)(table[3] - left)};
  const long double high[] = {(long double)table[0] + right, (long double)(table[1] - right),
                             (long double)(table[2] - right), (long double)table[3] + right};

  /* Measure from the nearer feasible endpoint to retain tiny fitted cells. */
  const bool from_low = log_odds <= odds_at(low, half_width);
  const long double* origin = from_low ? low : high;
  const long double log_half = logl(half_width);
  long double lo = log_half - 512, hi = log_half;
  for (int step = 0; step < 96; ++step) {
    const long double mid = (lo + hi) / 2;
    if (mid == lo || mid == hi) break;
    const long double distance = expl(mid);
    const long double odds = odds_at(origin, from_low ? distance : -distance);
    if (from_low ? odds < log_odds : odds > log_odds) lo = mid;
    else hi = mid;
  }
  const long double mid = (lo + hi) / 2;
  const long double distance = expl(mid);
  const long double offset = from_low ? distance : -distance;
  const long double fitted[] = {origin[0] + offset, origin[1] - offset, origin[2] - offset, origin[3] + offset};
  long double information_inverse = 0;
  for (size_t j = 0; j < 4; ++j) information_inverse += 1 / fitted[j];
  return (OddsStratum){from_low ? left - distance : distance - right, 1 / information_inverse};
}

datamunge_status datamunge_stats_breslow_day_test(const datamunge_cvec_sz* strata, size_t n, bool tarone,
    datamunge_stats_HypothesisTestResult* out) {
  if (!out || (n && !strata)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Breslow–Day: missing input or output");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Breslow–Day: need two informative strata");
  if (n > SIZE_MAX / (4 * sizeof(size_t))) return no_memory();
  size_t* tables = datamunge_alloc(n * 4 * sizeof(*tables));
  if (!tables) return no_memory();
  size_t count = 0;
  OddsStratum* fits = NULL;
  datamunge_status status = DATAMUNGE_OK;
  datamunge_stats_HypothesisTestResult pooled = datamunge_stats_HypothesisTestResult_init();
  for (size_t i = 0; i < n; ++i) {
    if (!strata[i].data || strata[i].size != 4) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Breslow–Day: expected four counts per stratum");
      goto done;
    }
    size_t* row = tables + 4 * count;
    for (size_t j = 0; j < 4; ++j) row[j] = datamunge_cvec_sz_get(strata[i], j);
    if (informative(row)) ++count;
  }
  if (count < 2) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Breslow–Day: need two informative strata");
    goto done;
  }
  status = datamunge_stats_mantel_haenszel_test(tables, count, 0, &pooled);
  if (status != DATAMUNGE_OK) goto done;
  const double common = pooled.estimate1;
  if (!(common > 0 && isfinite(common))) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Breslow–Day: common odds ratio must be finite and positive");
    goto done;
  }
  if (count > SIZE_MAX / sizeof(*fits) || !(fits = datamunge_alloc(count * sizeof(*fits)))) {
    status = no_memory();
    goto done;
  }
  const long double odds = common;
  const long double log_odds = logl(odds);
  long double total_residual = 0, total_variance = 0;
  for (size_t i = 0; i < count; ++i) {
    fits[i] = fit_stratum(tables + 4 * i, log_odds);
    total_residual += fits[i].residual;
    total_variance += fits[i].variance;
  }
  const long double pooled_score = tarone ? total_residual / total_variance : 0;
  long double statistic = 0;
  for (size_t i = 0; i < count; ++i) {
    const long double residual = fits[i].residual - fits[i].variance * pooled_score;
    statistic += residual * residual / fits[i].variance;
  }
  status = table_result(statistic, count - 1, common,
      tarone ? "Tarone-adjusted Breslow–Day test" : "Breslow–Day test", out);
done:
  datamunge_stats_HypothesisTestResult_clear(&pooled);
  datamunge_free(fits);
  datamunge_free(tables);
  return status;
}

/** @brief Finds one connected component in the order of the matched-table categories. */
static size_t find_component(const datamunge_cvec_sz* rows, size_t n, size_t start, bool* seen, size_t* component) {
  seen[start] = true;
  component[0] = start;
  size_t size = 1;
  for (size_t queue = 0; queue < size; ++queue) {
    const size_t i = component[queue];
    for (size_t j = 0; j < n; ++j) {
      if (!seen[j] && (datamunge_cvec_sz_get(rows[i], j) || datamunge_cvec_sz_get(rows[j], i))) {
        seen[j] = true;
        component[size++] = j;
      }
    }
  }
  return size;
}

/** @brief Accumulates a component's statistic by eliminating its grounded graph Laplacian. */
static datamunge_status accumulate_component(const datamunge_cvec_sz* rows, const size_t* component, size_t size,
    long double* statistic) {
  if (size > SIZE_MAX / sizeof(long double) / size) return no_memory();
  long double* weights = datamunge_alloc(size * size * sizeof(*weights));
  long double* difference = datamunge_calloc(size, sizeof(*difference));
  if (!weights || !difference) {
    datamunge_free(weights);
    datamunge_free(difference);
    return no_memory();
  }
  for (size_t i = 0; i < size; ++i) {
    for (size_t j = i + 1; j < size; ++j) {
      const size_t a = datamunge_cvec_sz_get(rows[component[i]], component[j]);
      const size_t b = datamunge_cvec_sz_get(rows[component[j]], component[i]);
      weights[i * size + j] = (long double)a + b;
      const long double delta = count_difference(a, b);
      difference[i] += delta;
      difference[j] -= delta;
    }
  }
  /* Positive edge updates avoid subtracting large neighboring pivots. */
  for (size_t i = 0; i + 1 < size; ++i) {
    long double pivot = 0;
    for (size_t j = i + 1; j < size; ++j) pivot += weights[i * size + j];
    *statistic += difference[i] * (difference[i] / pivot);
    for (size_t j = i + 1; j < size; ++j) {
      const long double share = weights[i * size + j] / pivot;
      difference[j] += share * difference[i];
      for (size_t column = j + 1; column < size; ++column)
        weights[j * size + column] += share * weights[i * size + column];
    }
  }
  datamunge_free(weights);
  datamunge_free(difference);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_stuart_maxwell_test(const datamunge_cvec_sz* rows, size_t n,
    datamunge_stats_HypothesisTestResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired table: missing output");
  DATAMUNGE_TRY(check_paired_table(rows, n));
  if (n > SIZE_MAX / sizeof(size_t)) return no_memory();
  bool* seen = datamunge_calloc(n, sizeof(*seen));
  size_t* component = datamunge_alloc(n * sizeof(*component));
  datamunge_status status = DATAMUNGE_OK;
  if (!seen || !component) {
    status = no_memory();
    goto done;
  }
  long double statistic = 0;
  size_t df = 0;
  for (size_t start = 0; start < n; ++start) {
    if (seen[start]) continue;
    const size_t size = find_component(rows, n, start, seen, component);
    if (size == 1) continue;
    df += size - 1;
    status = accumulate_component(rows, component, size, &statistic);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = table_result(statistic, df, 0, "Stuart–Maxwell marginal homogeneity test", out);
done:
  datamunge_free(seen);
  datamunge_free(component);
  return status;
}

datamunge_status datamunge_stats_bowker_test(const datamunge_cvec_sz* rows, size_t n,
    datamunge_stats_HypothesisTestResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired table: missing output");
  DATAMUNGE_TRY(check_paired_table(rows, n));
  long double statistic = 0;
  size_t df = 0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const size_t a = datamunge_cvec_sz_get(rows[i], j), b = datamunge_cvec_sz_get(rows[j], i);
      if (!a && !b) continue;
      const long double delta = count_difference(a, b);
      statistic += delta * delta / ((long double)a + b);
      ++df;
    }
  }
  return table_result(statistic, df, 0, "Bowker symmetry test", out);
}
