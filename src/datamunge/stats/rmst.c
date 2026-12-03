/** @file rmst.c
 *  @brief Kaplan-Meier area to a horizon with its Greenwood-type variance. */

#include <datamunge/stats/rmst.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdbool.h>
#include <string.h>

/** @brief A follow-up time with its event flag. */
typedef struct Exit {
  double time; /**< Time. */
  bool event;  /**< Event flag. */
} Exit;

/** @brief Lexicographic (time, event) order with censorings first. */
static int exit_less(const Exit* a, const Exit* b) {
  if (a->time < b->time) return 1;
  if (b->time < a->time) return 0;
  return a->event < b->event;
}

/** @brief Bottom-up stable merge sort of exits (tmp holds n entries). */
static void sort_exits(Exit* v, Exit* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = exit_less(&v[b], &v[a]) ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Integrates the Kaplan-Meier curve to tau and accumulates its Greenwood-type variance. */
static datamunge_status restricted_area(const datamunge_stats_SurvivalObservation* obs, size_t n, double tau,
                                        double* rmst, double* variance) {
  double last = 0, s = 1, previous_time = 0, previous_survival = 1, after = 0;
  double *event_time, *survival_after, *weight;
  Exit *sorted, *tmp;
  size_t i, k, m = 0;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rmst: no observations");
  for (i = 0; i < n; ++i) {
    if (!isfinite(obs[i].time) || obs[i].time < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rmst: times must be finite and nonnegative");
    last = last < obs[i].time ? obs[i].time : last;
  }
  if (!(tau > 0) || !isfinite(tau) || tau > last)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "rmst: tau must be positive and at most the largest observed time");
  sorted = (Exit*)datamunge_alloc(2 * n * sizeof *sorted);
  event_time = (double*)datamunge_alloc(3 * n * sizeof *event_time);
  if (!sorted || !event_time) {
    datamunge_free(sorted);
    datamunge_free(event_time);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "rmst: out of memory");
  }
  tmp = sorted + n;
  survival_after = event_time + n;
  weight = event_time + 2 * n;
  for (i = 0; i < n; ++i) {
    sorted[i].time = obs[i].time;
    sorted[i].event = obs[i].event;
  }
  sort_exits(sorted, tmp, n);
  /* Event times up to tau with survival after each and its variance weight. */
  for (i = 0; i < n && sorted[i].time <= tau;) {
    const double t = sorted[i].time;
    const double at_risk = (double)(n - i);
    double deaths = 0;
    for (; i < n && sorted[i].time == t; ++i) deaths += sorted[i].event ? 1 : 0;
    if (deaths == 0) continue;
    s *= (at_risk - deaths) / at_risk;
    event_time[m] = t;
    survival_after[m] = s;
    weight[m] = at_risk > deaths ? deaths / (at_risk * (at_risk - deaths)) : 0.0;
    ++m;
  }
  *rmst = 0;
  *variance = 0;
  for (k = 0; k < m; ++k) {
    *rmst += previous_survival * (event_time[k] - previous_time);
    previous_time = event_time[k];
    previous_survival = survival_after[k];
  }
  *rmst += previous_survival * (tau - previous_time);
  /* Area after each event time, accumulated backward from tau. */
  for (k = m; k-- > 0;) {
    const double next = k + 1 < m ? event_time[k + 1] : tau;
    after += survival_after[k] * (next - event_time[k]);
    *variance += after * after * weight[k];
  }
  datamunge_free(sorted);
  datamunge_free(event_time);
  return DATAMUNGE_OK;
}

/** @brief Rejects a confidence level outside (0, 1). */
static datamunge_status check_confidence(double confidence) {
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rmst: confidence must be in (0, 1)");
  return DATAMUNGE_OK;
}

/** @brief Wald interval and two-sided normal p-value (null value 0). */
static datamunge_status wald(double estimate, double se, double z, datamunge_stats_RmstContrast* c) {
  c->estimate = estimate;
  c->standard_error = se;
  c->lower = estimate - z * se;
  c->upper = estimate + z * se;
  c->p_value = 1;
  if (se > 0) {
    double cdf;
    DATAMUNGE_TRY(datamunge_random_normal_cdf(-fabs(estimate - 0) / se, 0.0, 1.0, &cdf));
    c->p_value = 2 * cdf;
  }
  return DATAMUNGE_OK;
}

/** @brief Ratio of two restricted means with a log-scale delta-method interval (NaN if a mean is
 *         not positive). */
static datamunge_status log_ratio(double num, double num_var, double den, double den_var, double z,
                                  datamunge_stats_RmstContrast* out) {
  double lr, se;
  datamunge_stats_RmstContrast c;
  if (!(num > 0) || !(den > 0)) {
    out->estimate = out->standard_error = out->lower = out->upper = out->p_value = NAN;
    return DATAMUNGE_OK;
  }
  lr = log(num / den);
  se = sqrt(num_var / (num * num) + den_var / (den * den));
  DATAMUNGE_TRY(wald(lr, se, z, &c));
  out->estimate = exp(lr);
  out->standard_error = se;
  out->lower = exp(c.lower);
  out->upper = exp(c.upper);
  out->p_value = c.p_value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_rmst(const datamunge_stats_SurvivalObservation* observations, size_t n, double tau,
                                     double confidence, datamunge_stats_RmstEstimate* out) {
  double area = 0, variance = 0, z = 0, se;
  DATAMUNGE_TRY(check_confidence(confidence));
  DATAMUNGE_TRY(restricted_area(observations, n, tau, &area, &variance));
  DATAMUNGE_TRY(datamunge_random_normal_quantile(.5 + confidence / 2, 0.0, 1.0, &z));
  se = sqrt(variance);
  out->tau = tau;
  out->rmst = area;
  out->standard_error = se;
  out->lower = area - z * se;
  out->upper = area + z * se;
  out->rmtl = tau - area;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_rmst_compare(const datamunge_stats_SurvivalObservation* observations, size_t n,
                                             const int* groups, size_t n_groups, double tau, double confidence,
                                             datamunge_stats_RmstComparison* out) {
  datamunge_stats_RmstComparison c;
  datamunge_stats_SurvivalObservation* arm;
  double variance[2] = {0, 0}, z = 0;
  int labels[2] = {0, 0};
  size_t i, g, distinct = 0;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(check_confidence(confidence));
  if (n_groups != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rmst_compare: need one group per observation");
  /* Distinct labels: exactly two are required. */
  for (i = 0; i < n_groups && distinct <= 2; ++i) {
    if (distinct >= 1 && groups[i] == labels[0]) continue;
    if (distinct >= 2 && groups[i] == labels[1]) continue;
    if (distinct < 2) labels[distinct] = groups[i];
    ++distinct;
  }
  if (distinct != 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rmst_compare: need exactly two groups");
  if (labels[1] < labels[0]) {
    const int t = labels[0];
    labels[0] = labels[1];
    labels[1] = t;
  }
  arm = (datamunge_stats_SurvivalObservation*)datamunge_alloc(n * sizeof *arm);
  if (!arm) return datamunge_error(DATAMUNGE_NO_MEMORY, "rmst: out of memory");
  memset(&c, 0, sizeof c);
  for (g = 0; g < 2 && st == DATAMUNGE_OK; ++g) {
    size_t m = 0;
    c.groups[g] = labels[g];
    for (i = 0; i < n_groups; ++i)
      if (groups[i] == labels[g]) arm[m++] = observations[i];
    st = datamunge_stats_rmst(arm, m, tau, confidence, &c.arms[g]);
    variance[g] = c.arms[g].standard_error * c.arms[g].standard_error;
  }
  datamunge_free(arm);
  DATAMUNGE_TRY(st);
  DATAMUNGE_TRY(datamunge_random_normal_quantile(.5 + confidence / 2, 0.0, 1.0, &z));
  DATAMUNGE_TRY(wald(c.arms[1].rmst - c.arms[0].rmst, sqrt(variance[0] + variance[1]), z, &c.difference));
  DATAMUNGE_TRY(log_ratio(c.arms[1].rmst, variance[1], c.arms[0].rmst, variance[0], z, &c.ratio));
  DATAMUNGE_TRY(log_ratio(c.arms[1].rmtl, variance[1], c.arms[0].rmtl, variance[0], z, &c.time_lost_ratio));
  *out = c;
  return DATAMUNGE_OK;
}
