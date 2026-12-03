/** @file acceptance_sampling.c
 *  @brief OC functions, plan search and rectifying-inspection measures for attribute sampling. */
#include <datamunge/stats/acceptance_sampling.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>

/* log C(n, k). */
static double log_choose(double n, double k) { return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1); }

/* Binomial CDF P(X <= c), summed in log space. */
static double binomial_cdf(size_t n, size_t c, double p) {
  if (c >= n || p <= 0) return 1.0;
  if (p >= 1) return 0.0;
  const double nd = (double)n, lp = log(p), lq = log1p(-p);
  double s = 0;
  for (size_t k = 0; k <= c; ++k) {
    const double kd = (double)k;
    s += exp(log_choose(nd, kd) + kd * lp + (nd - kd) * lq);
  }
  return s < 1.0 ? s : 1.0;
}

/* ratio(k) = P(k + 1) / P(k) of the hypergeometric distribution. */
static double hyper_ratio(double nd, double bn, double dd, size_t k) {
  const double kd = (double)k;
  return (dd - kd) * (nd - kd) / ((kd + 1) * (bn - dd - nd + kd + 1));
}

/* Hypergeometric CDF, terms built outward from the mode and normalised by their total. */
static datamunge_status hypergeometric_cdf(size_t n, size_t c, size_t big_n, size_t d, double* out) {
  const size_t lo = n + d > big_n ? n + d - big_n : 0, hi = d < n ? d : n;
  if (c >= hi) {
    *out = 1.0;
    return DATAMUNGE_OK;
  }
  if (c < lo) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  const double nd = (double)n, bn = (double)big_n, dd = (double)d;
  size_t mode = (size_t)floor((nd + 1) * (dd + 1) / (bn + 2));
  mode = mode < lo ? lo : (hi < mode ? hi : mode);
  double* term = (double*)datamunge_alloc((hi - lo + 1) * sizeof(double));
  if (!term) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t k = 0; k < hi - lo + 1; ++k) term[k] = 0.0;
  term[mode - lo] = 1;
  for (size_t k = mode; k > lo; --k) term[k - 1 - lo] = term[k - lo] / hyper_ratio(nd, bn, dd, k - 1);
  for (size_t k = mode; k < hi; ++k) term[k + 1 - lo] = term[k - lo] * hyper_ratio(nd, bn, dd, k);
  double total = 0, below = 0;
  for (size_t k = lo; k <= hi; ++k) {
    total += term[k - lo];
    if (k <= c) below += term[k - lo];
  }
  datamunge_free(term);
  const double r = below / total;
  *out = r < 1.0 ? r : 1.0;
  return DATAMUNGE_OK;
}

/* Poisson CDF P(X <= c) with mean lambda. */
static double poisson_cdf(size_t c, double lambda) {
  if (lambda <= 0) return 1.0;
  double s = 0;
  for (size_t k = 0; k <= c; ++k) {
    const double kd = (double)k;
    s += exp(kd * log(lambda) - lambda - lgamma(kd + 1));
  }
  return s < 1.0 ? s : 1.0;
}

datamunge_stats_SamplingOptions datamunge_stats_sampling_options_default(void) {
  datamunge_stats_SamplingOptions o;
  o.model = DATAMUNGE_STATS_SAMPLING_BINOMIAL;
  o.lot_size = 0;
  o.max_sample = 1000000;
  return o;
}

datamunge_status datamunge_stats_acceptance_probability(datamunge_stats_AttributePlan plan, double p,
                                                        const datamunge_stats_SamplingOptions* options, double* out) {
  if (plan.n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "acceptance_probability: n must be positive");
  if (!(p >= 0) || (options->model != DATAMUNGE_STATS_SAMPLING_POISSON && p > 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "acceptance_probability: quality out of range");
  switch (options->model) {
  case DATAMUNGE_STATS_SAMPLING_BINOMIAL:
    *out = binomial_cdf(plan.n, plan.c, p);
    return DATAMUNGE_OK;
  case DATAMUNGE_STATS_SAMPLING_POISSON:
    *out = poisson_cdf(plan.c, (double)plan.n * p);
    return DATAMUNGE_OK;
  case DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC: {
    if (options->lot_size < plan.n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "acceptance_probability: lot size must be at least n");
    const size_t d = (size_t)llround(p * (double)options->lot_size);
    return hypergeometric_cdf(plan.n, plan.c, options->lot_size, d, out);
  }
  }
  *out = 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_find_attribute_plan(double aql, double producer_risk, double rql, double consumer_risk,
                                                     const datamunge_stats_SamplingOptions* options,
                                                     datamunge_stats_AttributePlan* out) {
  const int poisson = options->model == DATAMUNGE_STATS_SAMPLING_POISSON;
  if (!(aql >= 0) || !(rql > aql) || (!poisson && rql > 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "find_attribute_plan: need 0 <= AQL < RQL (<= 1)");
  if (!(producer_risk > 0 && producer_risk < 1) || !(consumer_risk > 0 && consumer_risk < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "find_attribute_plan: risks must be in (0, 1)");
  const size_t limit = options->model == DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC
                           ? (options->lot_size < options->max_sample ? options->lot_size : options->max_sample)
                           : options->max_sample;
  if (options->model == DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC && options->lot_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "find_attribute_plan: the hypergeometric model needs a lot size");
  datamunge_stats_AttributePlan plan = {1, 0};
  while (plan.n <= limit) {
    double pa = 0.0;
    DATAMUNGE_TRY(datamunge_stats_acceptance_probability(plan, rql, options, &pa));
    if (pa > consumer_risk) {
      ++plan.n;
    } else {
      DATAMUNGE_TRY(datamunge_stats_acceptance_probability(plan, aql, options, &pa));
      if (pa < 1 - producer_risk) {
        ++plan.c;
      } else {
        *out = plan;
        return DATAMUNGE_OK;
      }
    }
    if (plan.c >= plan.n) ++plan.n;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "find_attribute_plan: no plan within the sample-size limit");
}

datamunge_status datamunge_stats_rectifying_performance(datamunge_stats_AttributePlan plan, double p, size_t lot_size,
                                                        datamunge_stats_SamplingOptions options,
                                                        datamunge_stats_RectifyingPerformance* out) {
  if (lot_size < plan.n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rectifying_performance: lot size must be at least n");
  options.lot_size = lot_size;
  datamunge_stats_RectifyingPerformance r = {0.0, 0.0, 0.0};
  DATAMUNGE_TRY(datamunge_stats_acceptance_probability(plan, p, &options, &r.acceptance));
  const double big_n = (double)lot_size, n = (double)plan.n;
  r.aoq = p * r.acceptance * (big_n - n) / big_n;
  r.ati = n + (1 - r.acceptance) * (big_n - n);
  *out = r;
  return DATAMUNGE_OK;
}

/* AOQ(p) for the AOQL search. */
static datamunge_status aoq_at(datamunge_stats_AttributePlan plan, size_t lot_size,
                               datamunge_stats_SamplingOptions options, double p, double* out) {
  datamunge_stats_RectifyingPerformance r;
  DATAMUNGE_TRY(datamunge_stats_rectifying_performance(plan, p, lot_size, options, &r));
  *out = r.aoq;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_average_outgoing_quality_limit(datamunge_stats_AttributePlan plan, size_t lot_size,
                                                                datamunge_stats_SamplingOptions options,
                                                                datamunge_stats_Aoql* out) {
  /* AOQ is unimodal in p; locate the maximum on a grid, then refine (continuous models only). */
  const double top = options.model == DATAMUNGE_STATS_SAMPLING_POISSON ? 20.0 / (double)plan.n + 1 : 1.0;
  const int grid = 2000;
  double best = 0, at = 0, v = 0;
  for (int i = 1; i <= grid; ++i) {
    const double p = top * i / grid;
    DATAMUNGE_TRY(aoq_at(plan, lot_size, options, p, &v));
    if (v > best) best = v, at = p;
  }
  if (options.model != DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC) {
    const double lo0 = at - top / grid, hi0 = at + top / grid;
    double a = 0.0 < lo0 ? lo0 : 0.0, b = hi0 < top ? hi0 : top;
    const double g = (sqrt(5.0) - 1) / 2;
    for (int it = 0; it < 200; ++it) {
      const double x1 = b - g * (b - a), x2 = a + g * (b - a);
      double v1 = 0, v2 = 0;
      DATAMUNGE_TRY(aoq_at(plan, lot_size, options, x1, &v1));
      DATAMUNGE_TRY(aoq_at(plan, lot_size, options, x2, &v2));
      if (v1 < v2)
        a = x1;
      else
        b = x2;
    }
    const double p = (a + b) / 2;
    DATAMUNGE_TRY(aoq_at(plan, lot_size, options, p, &v));
    if (v > best) best = v, at = p;
  } else {
    /* Hypergeometric quality is discrete: D / N. */
    for (size_t d = 0; d <= lot_size; ++d) {
      const double p = (double)d / (double)lot_size;
      DATAMUNGE_TRY(aoq_at(plan, lot_size, options, p, &v));
      if (v > best) best = v, at = p;
      if (d == SIZE_MAX) break;
    }
  }
  out->aoql = best;
  out->quality = at;
  return DATAMUNGE_OK;
}

/* CDF of the first or second-stage count (binomial or Poisson); 0 for a negative cutoff. */
static double stage_cdf(int poisson, size_t n, long long c, double p) {
  if (c < 0) return 0.0;
  return poisson ? poisson_cdf((size_t)c, (double)n * p) : binomial_cdf(n, (size_t)c, p);
}

datamunge_status datamunge_stats_double_plan_performance(datamunge_stats_DoublePlan plan, double p, size_t lot_size,
                                                         const datamunge_stats_SamplingOptions* options,
                                                         datamunge_stats_DoublePerformance* out) {
  if (plan.n1 == 0 || plan.n2 == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "double_plan_performance: sample sizes must be positive");
  if (plan.c1 > plan.c2 || plan.r1 <= plan.c1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "double_plan_performance: need c1 <= c2 and r1 > c1");
  if (options->model == DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "double_plan_performance: use the binomial or Poisson model");
  const int poisson = options->model == DATAMUNGE_STATS_SAMPLING_POISSON;
  if (!(p >= 0) || (!poisson && p > 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "double_plan_performance: quality out of range");
  if (lot_size != 0 && lot_size < plan.n1 + plan.n2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "double_plan_performance: lot size must be at least n1 + n2");
  datamunge_stats_DoublePerformance r;
  r.acceptance = 0;
  r.second_sample = 0;
  r.asn = 0;
  r.aoq = NAN;
  r.ati = NAN;
  r.accept_first = stage_cdf(poisson, plan.n1, (long long)plan.c1, p);
  double second_accept = 0;
  for (size_t d = plan.c1 + 1; d < plan.r1; ++d) {
    const double pd = stage_cdf(poisson, plan.n1, (long long)d, p) - stage_cdf(poisson, plan.n1, (long long)d - 1, p);
    r.second_sample += pd;
    if (d <= plan.c2) second_accept += pd * stage_cdf(poisson, plan.n2, (long long)(plan.c2 - d), p);
  }
  r.acceptance = r.accept_first + second_accept;
  r.asn = (double)plan.n1 + (double)plan.n2 * r.second_sample;
  if (lot_size != 0) {
    const double N = (double)lot_size;
    const double uninspected =
        r.accept_first * (N - (double)plan.n1) + second_accept * (N - (double)(plan.n1 + plan.n2));
    r.aoq = p * uninspected / N;
    r.ati = N - uninspected;
  }
  *out = r;
  return DATAMUNGE_OK;
}
