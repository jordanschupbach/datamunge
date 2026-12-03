/** @file rosenbaum.c
 *  @brief Signed-rank, sign and m-test sensitivity bounds, sensitivity values and amplification
 *         (C port of rosenbaum.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/rosenbaum.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static datamunge_status check_gamma(double gamma, const char* who) {
  if (!(gamma >= 1) || !isfinite(gamma))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: gamma must be finite and at least 1", who);
  return DATAMUNGE_OK;
}

static double upper_tail(double z) { return 0.5 * erfc(z / sqrt(2.0)); }

static double binomial_upper(size_t t, size_t n, double p) {
  if (t == 0) return 1.0;
  if (t > n) return 0.0;
  double total = 0;
  for (size_t k = t; k <= n; ++k) {
    const double lk = lgamma((double)n + 1.0) - lgamma((double)k + 1.0) - lgamma((double)(n - k) + 1.0) +
                      (double)k * log(p) + (double)(n - k) * log1p(-p);
    total += exp(lk);
  }
  return total < 1.0 ? total : 1.0;
}

/* Stable merge sort of doubles ascending (values here are never NaN). */
static void sort_doubles(double* v, double* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    for (size_t i = 0; i < n; ++i) v[i] = tmp[i];
    if (width > SIZE_MAX / 2) break;
  }
}

/* Stable merge sort of indices by |d[index]| ascending. */
static void sort_by_abs(size_t* o, size_t* tmp, size_t n, const double* d) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = fabs(d[o[j]]) < fabs(d[o[i]]) ? o[j++] : o[i++];
      while (i < mid) tmp[k++] = o[i++];
      while (j < hi) tmp[k++] = o[j++];
    }
    for (size_t i = 0; i < n; ++i) o[i] = tmp[i];
    if (width > SIZE_MAX / 2) break;
  }
}

/* Type-7 quantile of v (sorted in place, n > 0). */
static double quantile7(double* v, double* tmp, size_t n, double p) {
  sort_doubles(v, tmp, n);
  const double h = ((double)n - 1) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = n - 1 < lo + 1 ? n - 1 : lo + 1;
  return v[lo] + (h - (double)lo) * (v[hi] - v[lo]);
}

/* Extreme null mean and variance of one set's treated score (scores ascending). */
static void separable(const double* scores, size_t m, double gamma, bool largest, double* mean, double* var) {
  *mean = largest ? -INFINITY : INFINITY;
  *var = -INFINITY;
  for (size_t a = 1; a < m; ++a) {
    const double w_low = largest ? 1.0 : gamma, w_high = largest ? gamma : 1.0;
    double s1 = 0, s2 = 0, den = 0;
    for (size_t j = 0; j < m; ++j) {
      const double w = j < a ? w_low : w_high;
      s1 += w * scores[j];
      s2 += w * scores[j] * scores[j];
      den += w;
    }
    const double mu = s1 / den, v = s2 / den - mu * mu;
    if (largest ? mu > *mean : mu < *mean) {
      *mean = mu;
      *var = v;
    } else if (mu == *mean) {
      *var = *var < v ? v : *var;
    }
  }
}

datamunge_status datamunge_causal_rosenbaum_wilcoxon(const double* differences, size_t count, double gamma,
                                                     datamunge_causal_RosenbaumBound* out) {
  DATAMUNGE_TRY(check_gamma(gamma, "rosenbaum_wilcoxon"));
  size_t n = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(differences[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_wilcoxon: differences must be finite");
    if (differences[i] != 0) ++n;
  }
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_wilcoxon: no nonzero differences");
  if (n > SIZE_MAX / (2 * sizeof(size_t) + 2 * sizeof(double)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "rosenbaum_wilcoxon: out of memory");
  double* d = (double*)datamunge_alloc(n * sizeof(double));
  double* rank = (double*)datamunge_alloc(n * sizeof(double));
  size_t* order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!d || !rank || !order || !tmp) {
    datamunge_free(d);
    datamunge_free(rank);
    datamunge_free(order);
    datamunge_free(tmp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "rosenbaum_wilcoxon: out of memory");
  }
  for (size_t i = 0, k = 0; i < count; ++i)
    if (differences[i] != 0) d[k++] = differences[i];
  for (size_t i = 0; i < n; ++i) order[i] = i;
  sort_by_abs(order, tmp, n, d);
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j + 1 < n && fabs(d[order[j + 1]]) == fabs(d[order[i]])) ++j;
    const double avg = 0.5 * (double)(i + j) + 1;
    for (size_t k = i; k <= j; ++k) rank[order[k]] = avg;
    i = j + 1;
  }
  double t = 0, s1 = 0, s2 = 0;
  for (size_t i = 0; i < n; ++i) {
    if (d[i] > 0) t += rank[i];
    s1 += rank[i];
    s2 += rank[i] * rank[i];
  }
  datamunge_free(d);
  datamunge_free(rank);
  datamunge_free(order);
  datamunge_free(tmp);
  const double p_plus = gamma / (1 + gamma), p_minus = 1 / (1 + gamma);
  datamunge_causal_RosenbaumBound b = {0};
  b.gamma = gamma;
  b.statistic = t;
  b.expectation = p_plus * s1;
  b.variance = p_plus * (1 - p_plus) * s2;
  b.deviate = (t - b.expectation) / sqrt(b.variance);
  b.p_upper = upper_tail(b.deviate);
  b.p_lower = upper_tail((t - p_minus * s1) / sqrt(b.variance));
  *out = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_rosenbaum_sign_test(size_t treated_events, size_t control_events, double gamma,
                                                      datamunge_causal_RosenbaumBound* out) {
  DATAMUNGE_TRY(check_gamma(gamma, "rosenbaum_sign_test"));
  const size_t d = treated_events + control_events;
  if (d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_sign_test: no discordant pairs");
  const double p_plus = gamma / (1 + gamma);
  datamunge_causal_RosenbaumBound b = {0};
  b.gamma = gamma;
  b.statistic = (double)treated_events;
  b.expectation = (double)d * p_plus;
  b.variance = (double)d * p_plus * (1 - p_plus);
  b.deviate = NAN;
  b.p_upper = binomial_upper(treated_events, d, p_plus);
  b.p_lower = binomial_upper(treated_events, d, 1 - p_plus);
  *out = b;
  return DATAMUNGE_OK;
}

typedef struct Psi {
  bool scaled;
  double h, inner, trim;
} Psi;

static double psi(const Psi* p, double x) {
  if (!p->scaled) return x;
  x /= p->h;
  const double ax = fabs(x), sg = (double)((x > 0) - (x < 0));
  const double over = ax - p->inner, pos = 0.0 < over ? over : 0.0;
  if (!isfinite(p->trim)) return sg * pos;
  if (p->trim == p->inner) return sg * (ax > p->inner ? 1.0 : 0.0);
  const double r = pos / (p->trim - p->inner);
  return sg * (r < 1.0 ? r : 1.0);
}

datamunge_status datamunge_causal_rosenbaum_m_test(const double* sets, size_t n, size_t m, double gamma,
                                                   const datamunge_causal_MTestOptions* options,
                                                   datamunge_causal_RosenbaumBound* out) {
  DATAMUNGE_TRY(check_gamma(gamma, "rosenbaum_m_test"));
  const datamunge_causal_MTestOptions o = options ? *options : datamunge_causal_MTestOptions_default();
  if (!(o.inner >= 0) || !(o.trim >= o.inner) || !(o.scale_quantile > 0) || !(o.scale_quantile < 1) ||
      !isfinite(o.shift) || isnan(o.trim))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_m_test: bad options");
  if (m < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "rosenbaum_m_test: need a treated column and at least one control column");
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(sets[i * m]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_m_test: treated responses must be finite");
    for (size_t j = 1; j < m; ++j)
      if (isinf(sets[i * m + j]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_m_test: responses must be finite or NaN");
  }
#define Y(i, j) ((j) == 0 ? sets[(i) * m] - o.shift : sets[(i) * m + (j)])
  Psi p = {isfinite(o.trim) || o.inner > 0, 1, o.inner, o.trim};
  if (m > SIZE_MAX / (2 * sizeof(double)) / m)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "rosenbaum_m_test: out of memory");
  if (p.scaled) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
      size_t present = 0;
      for (size_t j = 0; j < m; ++j) present += !isnan(Y(i, j));
      count += present * (present - (present > 0));
    }
    if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_m_test: no set with a control");
    if (count > SIZE_MAX / (2 * sizeof(double)))
      return datamunge_error(DATAMUNGE_NO_MEMORY, "rosenbaum_m_test: out of memory");
    double* diffs = (double*)datamunge_alloc(2 * count * sizeof(double));
    if (!diffs) return datamunge_error(DATAMUNGE_NO_MEMORY, "rosenbaum_m_test: out of memory");
    size_t c = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < m; ++j)
        for (size_t k = 0; k < m; ++k)
          if (j != k && !isnan(Y(i, j)) && !isnan(Y(i, k))) diffs[c++] = fabs(Y(i, j) - Y(i, k));
    p.h = quantile7(diffs, diffs + count, count, o.scale_quantile);
    datamunge_free(diffs);
    if (!(p.h > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_m_test: the scale is zero; raise scale_quantile");
  }
  size_t* present = (size_t*)datamunge_alloc(m * sizeof(size_t));
  double* scores = (double*)datamunge_alloc(2 * m * sizeof(double));
  if (!present || !scores) {
    datamunge_free(present);
    datamunge_free(scores);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "rosenbaum_m_test: out of memory");
  }
  datamunge_causal_RosenbaumBound b = {0};
  b.gamma = gamma;
  double mean_low = 0, var_low = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t np = 0;
    for (size_t j = 0; j < m; ++j)
      if (!isnan(Y(i, j))) present[np++] = j;
    if (np < 2) continue;
    for (size_t a = 0; a < np; ++a) {
      const size_t j = present[a];
      double s = 0;
      for (size_t q = 0; q < np; ++q)
        if (present[q] != j) s += psi(&p, Y(i, j) - Y(i, present[q]));
      scores[a] = s / (double)np;
    }
    b.statistic += scores[0];
    sort_doubles(scores, scores + m, np);
    double mu = 0, v = 0;
    separable(scores, np, gamma, true, &mu, &v);
    b.expectation += mu;
    b.variance += v;
    separable(scores, np, gamma, false, &mu, &v);
    mean_low += mu;
    var_low += v;
  }
#undef Y
  datamunge_free(present);
  datamunge_free(scores);
  if (!(b.variance > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_m_test: no set with a control or no variation");
  b.deviate = (b.statistic - b.expectation) / sqrt(b.variance);
  b.p_upper = upper_tail(b.deviate);
  b.p_lower = upper_tail((b.statistic - mean_low) / sqrt(var_low));
  *out = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_rosenbaum_sensitivity_value(datamunge_causal_PValueFunction f, void* user,
                                                              double alpha, double max_gamma, double* out) {
  if (!(alpha > 0 && alpha < 1) || !(max_gamma >= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_sensitivity_value: bad alpha or max_gamma");
  double pv = 0;
  DATAMUNGE_TRY(f(1.0, &pv, user));
  if (pv > alpha) {
    *out = 1.0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(f(max_gamma, &pv, user));
  if (pv <= alpha) {
    *out = max_gamma;
    return DATAMUNGE_OK;
  }
  double lo = 0, hi = log(max_gamma);
  for (int it = 0; it < 200 && hi - lo > 1e-12; ++it) {
    const double mid = 0.5 * (lo + hi);
    DATAMUNGE_TRY(f(exp(mid), &pv, user));
    if (pv <= alpha)
      lo = mid;
    else
      hi = mid;
  }
  *out = exp(lo);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_rosenbaum_amplify(double gamma, double lambda, double* out) {
  if (!(gamma > 1) || !(lambda > gamma) || !isfinite(lambda))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rosenbaum_amplify: need 1 < gamma < lambda");
  *out = (gamma * lambda - 1) / (lambda - gamma);
  return DATAMUNGE_OK;
}
