/** @file v_statistic.c
 *  @brief Exact and Monte Carlo V-statistics (see v_statistic.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/v_statistic.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "VStatistic: out of memory"); }

void datamunge_stats_VStatisticTrace_free(datamunge_stats_VStatisticTrace* t) {
  if (!t) return;
  datamunge_free(t->indices);
  datamunge_free(t->arguments);
  datamunge_free(t->values);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_stats_VStatistic_init(datamunge_stats_VStatistic* v, size_t degree,
                                                 datamunge_stats_VStatisticOptions options) {
  if (!degree || degree > 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "VStatistic degree");
  if (options.max_terms > 5000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "VStatistic draw cap");
  v->degree = degree;
  v->options = options;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_VStatistic_trace(const datamunge_stats_VStatistic* v, const double* sample,
                                                  size_t n, datamunge_stats_SymmetricKernel kernel, void* userdata,
                                                  size_t max_records, datamunge_stats_VStatisticTrace* out) {
  memset(out, 0, sizeof *out);
  const size_t m = v->degree;
  if (!n || !kernel) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "VStatistic empty sample/kernel");
  if (n > 1000000 || max_records > 1000000 / (2 * m))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "VStatistic storage cap");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(sample[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "VStatistic sample");
  size_t total = 1;
  bool small = true;
  for (size_t k = 0; k < m; ++k) {
    if (total > 5000000 / n) {
      small = false;
      break;
    }
    total *= n;
  }
  const bool exact = v->options.max_terms == 0 && small;
  const size_t terms = exact ? total : (v->options.max_terms ? v->options.max_terms : 200000);
  if (terms > 20000000 / m) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "VStatistic work cap");
  out->result.degree = m;
  out->result.exact = exact;
  const size_t records = terms < max_records ? terms : max_records;
  datamunge_status st = DATAMUNGE_OK;
  size_t* digit = datamunge_calloc(m, sizeof *digit);
  double* tuple = datamunge_alloc(m * sizeof *tuple);
  if (records) {
    out->indices = datamunge_alloc(records * m * sizeof *out->indices);
    out->arguments = datamunge_alloc(records * m * sizeof *out->arguments);
    out->values = datamunge_alloc(records * sizeof *out->values);
  }
  if (!digit || !tuple || (records && (!out->indices || !out->arguments || !out->values))) {
    st = no_memory();
    goto done;
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, v->options.seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  double sum = 0;
  for (size_t t = 0; t < terms; ++t) {
    if (!exact)
      for (size_t k = 0; k < m; ++k) {
        uint64_t pick = 0;
        if ((st = datamunge_random_uniform_u64(&rng, 0, n - 1, &pick)) != DATAMUNGE_OK) goto done;
        digit[k] = (size_t)pick;
      }
    for (size_t k = 0; k < m; ++k) tuple[k] = sample[digit[k]];
    double value = 0;
    if ((st = kernel(tuple, m, &value, userdata)) != DATAMUNGE_OK) goto done;
    if (!isfinite(value)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "VStatistic nonfinite kernel");
      goto done;
    }
    sum += value;
    if (!isfinite(sum)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "VStatistic sum");
      goto done;
    }
    if (out->term_count < max_records) {
      memcpy(out->indices + out->term_count * m, digit, m * sizeof *digit);
      memcpy(out->arguments + out->term_count * m, tuple, m * sizeof *tuple);
      out->values[out->term_count++] = value;
    }
    ++out->result.num_terms;
    if (exact)
      for (size_t k = m; k-- > 0;) {
        if (++digit[k] < n) break;
        digit[k] = 0;
      }
  }
  out->result.estimate = sum / (double)terms;
done:
  datamunge_free(digit);
  datamunge_free(tuple);
  if (st != DATAMUNGE_OK) datamunge_stats_VStatisticTrace_free(out);
  return st;
}

datamunge_status datamunge_stats_VStatistic_run(const datamunge_stats_VStatistic* v, const double* sample, size_t n,
                                                datamunge_stats_SymmetricKernel kernel, void* userdata,
                                                datamunge_stats_VStatisticResult* out) {
  datamunge_stats_VStatisticTrace t;
  DATAMUNGE_TRY(datamunge_stats_VStatistic_trace(v, sample, n, kernel, userdata, 0, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_empirical_variance_kernel(const double* args, size_t m, double* out,
                                                           void* userdata) {
  (void)userdata;
  if (m != 2 || !isfinite(args[0]) || !isfinite(args[1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "variance kernel pair");
  const long double d = (long double)args[0] - args[1];
  const double value = (double)(d * d / 2);
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "variance kernel");
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_v_statistic_example_sample(size_t n, uint64_t seed, double* out) {
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "normal sample cap");
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(datamunge_random_normal_scaled(&rng, 0, 2, &out[i]));
  return DATAMUNGE_OK;
}
