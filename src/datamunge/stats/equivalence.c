/** @file equivalence.c
 *  @brief TOST for means and Wald or Farrington–Manning noninferiority tests for risk differences. */
#include <datamunge/stats/equivalence.h>

#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define EQ_PI 3.141592653589793238462643383279502884
#define EQ_SQRT2 1.414213562373095048801688724209698079

/* Mean and unbiased variance of a sample with at least two finite values. */
static datamunge_status summarize(const double* x, size_t size, double* mean, double* variance) {
  int ok = size >= 2;
  for (size_t i = 0; i < size && ok; ++i) ok = isfinite(x[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tost: each sample needs at least two finite values");
  const double n = (double)size;
  double m = 0;
  for (size_t i = 0; i < size; ++i) m += x[i] / n;
  double v = 0;
  for (size_t i = 0; i < size; ++i) v += (x[i] - m) * (x[i] - m) / (n - 1);
  *mean = m;
  *variance = v;
  return DATAMUNGE_OK;
}

static datamunge_status finish_tost(double estimate, double se, double df, const datamunge_stats_TostOptions* options,
                                    datamunge_stats_TostResult* out) {
  if (!isfinite(options->lower_margin) || !isfinite(options->upper_margin) ||
      !(options->lower_margin < options->upper_margin))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tost: need finite margins with lower < upper");
  if (!(options->alpha > 0 && options->alpha < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tost: alpha must be in (0, 0.5)");
  if (!(se > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tost: standard error must be positive");
  datamunge_stats_TostResult r;
  memset(&r, 0, sizeof r);
  r.estimate = estimate;
  r.std_error = se;
  r.df = df;
  r.t_lower = (estimate - options->lower_margin) / se;
  r.t_upper = (estimate - options->upper_margin) / se;
  double c = 0;
  DATAMUNGE_TRY(datamunge_random_student_t_cdf(r.t_lower, df, &c));
  r.p_lower = 1 - c;
  DATAMUNGE_TRY(datamunge_random_student_t_cdf(r.t_upper, df, &c));
  r.p_upper = c;
  r.p_value = r.p_lower < r.p_upper ? r.p_upper : r.p_lower;
  double t = 0;
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(1 - options->alpha, df, &t));
  r.conf_low = estimate - t * se;
  r.conf_high = estimate + t * se;
  r.equivalent = r.p_value < options->alpha;
  *out = r;
  return DATAMUNGE_OK;
}

static double phi(double x) { return .5 * erfc(-x / EQ_SQRT2); }

/* std::clamp as min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/* MLE of p1 subject to p1 - p2 = delta (Miettinen–Nurminen cubic). */
static double restricted_p1(double p1, double n1, double p2, double n2, double delta) {
  const double theta = n2 / n1;
  const double a = 1 + theta;
  const double b = -(1 + theta + p1 + theta * p2 + delta * (theta + 2));
  const double c = delta * delta + delta * (2 * p1 + theta + 1) + p1 + theta * p2;
  const double d = -p1 * delta * (1 + delta);
  const double v = b * b * b / (27 * a * a * a) - b * c / (6 * a * a) + d / (2 * a);
  const double s = b * b / (9 * a * a) - c / (3 * a);
  double tilde;
  if (s <= 0) {
    tilde = -b / (3 * a);
  } else {
    const double u = (v < 0 ? -1.0 : 1.0) * sqrt(s);
    const double w = (EQ_PI + acos(clamp(v / (u * u * u), -1.0, 1.0))) / 3;
    tilde = 2 * u * cos(w) - b / (3 * a);
  }
  const double lo = 0.0 < delta ? delta : 0.0;
  const double hi = (1 + delta) < 1.0 ? 1 + delta : 1.0;
  return clamp(tilde, lo, hi);
}

/* Farrington–Manning score statistic for H0: p1 - p2 = delta. */
static double score_z(double p1, double n1, double p2, double n2, double delta) {
  const double t1 = restricted_p1(p1, n1, p2, n2, delta), t2 = t1 - delta;
  const double variance = t1 * (1 - t1) / n1 + t2 * (1 - t2) / n2;
  const double diff = p1 - p2 - delta;
  if (!(variance > 0)) return diff == 0 ? 0.0 : (diff > 0 ? INFINITY : -INFINITY);
  return diff / sqrt(variance);
}

datamunge_status datamunge_stats_tost_mean(const double* x, size_t n, const datamunge_stats_TostOptions* options,
                                           datamunge_stats_TostResult* out) {
  double mean, variance;
  DATAMUNGE_TRY(summarize(x, n, &mean, &variance));
  const double nn = (double)n;
  return finish_tost(mean, sqrt(variance / nn), nn - 1, options, out);
}

datamunge_status datamunge_stats_tost_mean_difference(const double* x, size_t nx, const double* y, size_t ny,
                                                      const datamunge_stats_TostOptions* options,
                                                      datamunge_stats_TostResult* out) {
  double mx, vx, my, vy;
  DATAMUNGE_TRY(summarize(x, nx, &mx, &vx));
  DATAMUNGE_TRY(summarize(y, ny, &my, &vy));
  const double fx = (double)nx, fy = (double)ny;
  if (options->equal_variance) {
    const double pooled = ((fx - 1) * vx + (fy - 1) * vy) / (fx + fy - 2);
    return finish_tost(mx - my, sqrt(pooled * (1 / fx + 1 / fy)), fx + fy - 2, options, out);
  }
  const double ax = vx / fx, ay = vy / fy;
  const double df = (ax + ay) * (ax + ay) / (ax * ax / (fx - 1) + ay * ay / (fy - 1));
  return finish_tost(mx - my, sqrt(ax + ay), df, options, out);
}

/* Bisection for score_z(delta) = target on [lo, hi] (score_z decreases in delta). */
static double solve(double p1, double m1, double p2, double m2, double target, double lo, double hi) {
  for (int it = 0; it < 200 && hi - lo > 1e-13; ++it) {
    const double mid = .5 * (lo + hi);
    if (score_z(p1, m1, p2, m2, mid) > target)
      lo = mid;
    else
      hi = mid;
  }
  return .5 * (lo + hi);
}

datamunge_status datamunge_stats_noninferiority_risk_difference(size_t successes1, size_t n1, size_t successes2,
                                                                size_t n2, double margin, double alpha,
                                                                datamunge_stats_RiskDifferenceMethod method,
                                                                datamunge_stats_RiskDifferenceTest* out) {
  if (n1 == 0 || n2 == 0 || successes1 > n1 || successes2 > n2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "noninferiority_risk_difference: need positive sizes and counts not above them");
  if (!(margin > 0 && margin < 1) || !(alpha > 0 && alpha < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "noninferiority_risk_difference: margin must be in (0, 1) and alpha in (0, 0.5)");
  const double m1 = (double)n1, m2 = (double)n2;
  const double p1 = (double)successes1 / m1, p2 = (double)successes2 / m2;
  double z_crit = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - alpha, 0.0, 1.0, &z_crit));
  datamunge_stats_RiskDifferenceTest r;
  memset(&r, 0, sizeof r);
  r.estimate = p1 - p2;
  if (method == DATAMUNGE_STATS_RISK_DIFFERENCE_WALD) {
    const double variance = p1 * (1 - p1) / m1 + p2 * (1 - p2) / m2;
    if (!(variance > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noninferiority_risk_difference: Wald variance is zero");
    r.restricted_p1 = p1;
    r.restricted_p2 = p2;
    r.statistic = (r.estimate + margin) / sqrt(variance);
    r.conf_low = r.estimate - z_crit * sqrt(variance);
    r.conf_high = r.estimate + z_crit * sqrt(variance);
  } else {
    r.restricted_p1 = restricted_p1(p1, m1, p2, m2, -margin);
    r.restricted_p2 = r.restricted_p1 + margin;
    r.statistic = score_z(p1, m1, p2, m2, -margin);
    /* z(delta) decreases in delta: lower limit solves z = z_crit, upper solves z = -z_crit. */
    const double eps = 1e-12;
    r.conf_low = score_z(p1, m1, p2, m2, -1 + eps) <= z_crit ? -1.0 : solve(p1, m1, p2, m2, z_crit, -1 + eps, r.estimate);
    r.conf_high = score_z(p1, m1, p2, m2, 1 - eps) >= -z_crit ? 1.0 : solve(p1, m1, p2, m2, -z_crit, r.estimate, 1 - eps);
  }
  r.p_value = isinf(r.statistic) ? (r.statistic > 0 ? 0.0 : 1.0) : 1 - phi(r.statistic);
  r.noninferior = r.p_value < alpha;
  *out = r;
  return DATAMUNGE_OK;
}
