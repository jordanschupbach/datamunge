/** @file noncentral_distributions.c
 *  @brief Literal C port of noncentral_distributions.cpp (Poisson mixtures, saddle points and
 *         log-scale bisection, in long double). */
#include "../base/platform/floating_point.h"

#include <datamunge/random/distributions.h>
#include <datamunge/random/noncentral_distributions.h>

#include <float.h>
#include <math.h>
#include <stddef.h>

#include "kernels.h"

#define MIXTURE_LIMIT 2000000.0L
#define PI_L 3.141592653589793238462643383279502884L
#define SQRT2_L 1.414213562373095048801688724209698079L

static long double min_l(long double a, long double b) { return b < a ? b : a; }
static long double max_l(long double a, long double b) { return a < b ? b : a; }
static long double clamp_l(long double v, long double lo, long double hi) { return v < lo ? lo : (hi < v ? hi : v); }

static datamunge_status check_chi_square(double df, double noncentrality) {
  if (!(df >= 0 && noncentrality >= 0) || !isfinite(df) || !isfinite(noncentrality))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "noncentral chi-square: degrees of freedom and noncentrality must be finite and nonnegative");
  return DATAMUNGE_OK;
}

static datamunge_status check_f(double first, double second, double noncentrality) {
  DATAMUNGE_TRY(check_chi_square(first, noncentrality));
  if (!(first > 0 && second > 0) || !isfinite(second))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noncentral F: degrees of freedom must be positive and finite");
  return DATAMUNGE_OK;
}

static datamunge_status check_t(double df, double noncentrality) {
  if (!(df > 0) || !isfinite(df) || !isfinite(noncentrality))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "noncentral t: degrees of freedom must be positive and parameters finite");
  return DATAMUNGE_OK;
}

static long double beta_tail(long double a, long double b, long double ratio, long double crossing, int lower) {
  if (ratio == 0 || isinf(ratio)) return (ratio > 0) == lower ? 1 : 0;
  const long double p = 1 / (1 + 1 / ratio);
  const long double q = 1 / (1 + ratio);
  const long double deviance = a >= 16 && b >= 16 ? datamunge_random_beta_deviance(a, b, 1 / ratio, crossing) : 0;
  if (min_l(a, b) >= 1e8L) return datamunge_random_large_beta_tail(a, b, crossing, deviance, lower);
  const long double log_front = a >= 16 && b >= 16 ? datamunge_random_beta_kernel_log(a, b, deviance)
                                                   : -datamunge_random_count_log_beta(a, b) - a * log1pl(1 / ratio) -
                                                         b * log1pl(ratio);
  const int direct_lower = p * (b + 1) < q * (a + 1);
  const long double fraction = direct_lower ? datamunge_random_incomplete_beta_cf_ld(a, b, p, 10000) / a
                                            : datamunge_random_incomplete_beta_cf_ld(b, a, q, 10000) / b;
  const long double log_tail = min_l(0.L, log_front + logl(fraction));
  return direct_lower == lower ? expl(log_tail) : -expm1l(log_tail);
}

/* ------------------------------------------------------------------ Poisson mixtures */

typedef struct Component {
  int is_f;                /* 0: chi-square gamma tails; 1: F beta tails */
  long double shape, scaled; /* chi-square: df / 2 and x / 2 */
  long double a, b, ratio; /* F: halves of the degrees of freedom and (a / b) x */
  double x;                /* F: the cutoff */
  int lower;
} Component;

static long double component_at(const Component* c, size_t k) {
  if (!c->is_f) {
    if (c->shape == 0 && k == 0) return c->lower ? 1 : 0;
    const double s = (double)(c->shape + k);
    const double a = s < datamunge_double_true_min() ? datamunge_double_true_min() : s; /* std::max(s, denorm_min) */
    return datamunge_random_gamma_probability(c->scaled, a, c->lower);
  }
  const long double crossing = fmal(c->a, (long double)c->x - 1, -(long double)k) / (1 + c->ratio);
  return beta_tail(c->a + k, c->b, c->ratio, crossing, c->lower);
}

static long double poisson_mixture(long double mean, int lower, const Component* component) {
  if (mean == 0) return component_at(component, 0);
  size_t first = (size_t)mean, last = first;
  long double left = first == 0 ? expl(-mean) : expl(first * logl(mean) - mean - lgammal(first + 1.L));
  long double right = left;
  long double left_term = component_at(component, first), right_term = left_term;
  long double sum = left * left_term;
  const long double resolution = datamunge_double_true_min();
  for (;;) {
    const long double left_next = first == 0 ? 0.L : left * (first / mean);
    const long double right_next = right * (mean / (last + 1.L));
    const long double left_bound = first == 0 ? 0.L : left_next / (1 - (first - 1.L) / mean);
    const long double right_bound = right_next / (1 - mean / (last + 2.L));
    const long double left_error = left_bound * (lower ? 1 : left_term);
    const long double right_error = right_bound * (lower ? right_term : 1);
    if (left_error + right_error <= max_l(resolution / 4, 8 * LDBL_EPSILON * sum)) break;
    if (left_error >= right_error && first != 0) {
      left = left_next;
      left_term = component_at(component, --first);
      sum += left * left_term;
    } else {
      right = right_next;
      right_term = component_at(component, ++last);
      sum += right * right_term;
    }
  }
  return clamp_l(sum, 0.L, 1.L);
}

/* ------------------------------------------------------------------ saddle points */

static long double saddle_probability(long double deviance, long double u, long double near_mean, int lower) {
  const long double w = copysignl(sqrtl(2 * deviance), u);
  const long double correction = fabsl(w) < .001L ? near_mean : 1 / w - 1 / u;
  const long double direction = lower ? 1.L : -1.L;
  const long double density = expl(-deviance) / sqrtl(2 * PI_L);
  return clamp_l(erfcl(-direction * w / SQRT2_L) / 2 + direction * density * correction, 0.L, 1.L);
}

static long double chi_square_saddle(long double x, long double df, long double lambda, int lower) {
  const long double h = 2 * x / (df + hypotl(df, 2 * sqrtl(x) * sqrtl(lambda)));
  const long double d = (x - (df + lambda)) / (df + lambda * (h + 1));
  const long double deviance =
      .5L * (df * (d < -.5L ? d - logl(h) : datamunge_random_gamma_divergence(d)) + lambda * d * d);
  const long double u = d * sqrtl(df / 2 + lambda * h);
  const long double skew = (df + 3 * lambda) / (3 * (df + 2 * lambda) * sqrtl((df + 2 * lambda) / 2));
  return saddle_probability(deviance, u, skew, lower);
}

static long double f_saddle(long double x, long double df1, long double df2, long double lambda, int lower) {
  /* At the cutoff the F event is a sign comparison of independent scaled chi-squares. Solve
   * the saddle equation using the ratio r of their two tilted rates. */
  const long double c = (df1 / df2) * x;
  const long double u = 1 / (1 + c), v = 1 / (1 + 1 / c);
  const long double linear = df1 + v * lambda;
  const long double r = (linear + hypotl(linear, 2 * sqrtl(v * df2) * sqrtl(lambda))) / (2 * df1 * x);
  const long double difference = u * fmal(-df1, x - 1, lambda) / (v * df2 + u * (u / r) * lambda);
  const long double ha = u / r + v, hb = u + v * r;
  const long double da = -u * difference / r, db = v * difference;
  const long double dev_a = da < -.5L ? da - logl(ha) : datamunge_random_gamma_divergence(da);
  const long double dev_b = db < -.5L ? db - logl(hb) : datamunge_random_gamma_divergence(db);
  const long double deviance = (df1 * dev_a + lambda * da * da + df2 * dev_b) / 2;
  const long double tilted = copysignl(sqrtl(da * da * (df1 / 2 + lambda * ha) + db * db * df2 / 2), -difference);
  const long double variance_half = u * u * (df1 + 2 * lambda) + v * v * df2;
  const long double skew =
      (u * u * u * (df1 + 3 * lambda) - v * v * v * df2) / (3 * variance_half * sqrtl(variance_half / 2));
  return saddle_probability(deviance, tilted, skew, lower);
}

static long double large_f_tail(long double x, long double a, long double b, long double mean, int lower) {
  const long double expected = a + mean;
  const long double saddle_weight = clamp_l((16 * (b / expected) - 1) / 3, 0.L, 1.L);
  if (saddle_weight == 1) return f_saddle(x, 2 * a, 2 * b, 2 * mean, lower);
  const long double matched = expected * (expected / (a + 2 * mean));
  const long double ratio = (matched / b) * (a / expected) * x;
  const long double crossing = (matched / expected) * fmal(a, x - 1, -mean) / (1 + ratio);
  const long double moment = beta_tail(matched, b, ratio, crossing, lower);
  return saddle_weight == 0 ? moment : datamunge_lerpl(moment, f_saddle(x, 2 * a, 2 * b, 2 * mean, lower), saddle_weight);
}

/* ------------------------------------------------------------------ tails */

static long double chi_tail(double x, double df, double noncentrality, int lower) {
  if (x < 0 || (x == 0 && df != 0)) return lower ? 0 : 1;
  if (isinf(x)) return lower ? 1 : 0;
  const long double mean = noncentrality / 2.L;
  if (x == 0) return lower ? expl(-mean) : -expm1l(-mean);
  if (noncentrality > MIXTURE_LIMIT) return chi_square_saddle(x, df, noncentrality, lower);
  Component c = {0, df / 2.L, x / 2.L, 0, 0, 0, 0, lower};
  const long double exact = poisson_mixture(mean, lower, &c);
  const long double weight = clamp_l((noncentrality / MIXTURE_LIMIT - .9L) * 10, 0.L, 1.L);
  return weight == 0 ? exact : datamunge_lerpl(exact, chi_square_saddle(x, df, noncentrality, lower), weight);
}

static long double f_tail(double x, double first, double second, double noncentrality, int lower) {
  if (x <= 0 || isinf(x)) return (x > 0) == lower ? 1 : 0;
  const long double a = first / 2.L, b = second / 2.L, mean = noncentrality / 2.L;
  if (noncentrality > MIXTURE_LIMIT) return large_f_tail(x, a, b, mean, lower);
  const long double ratio = (a / b) * x;
  Component c = {1, 0, 0, a, b, ratio, x, lower};
  const long double exact = poisson_mixture(mean, lower, &c);
  const long double weight = clamp_l((noncentrality / MIXTURE_LIMIT - .9L) * 10, 0.L, 1.L);
  return weight == 0 ? exact : datamunge_lerpl(exact, large_f_tail(x, a, b, mean, lower), weight);
}

static long double t_tail(double x, double df, double noncentrality, int lower) {
  if (isinf(x)) return (x > 0) == lower ? 1 : 0;
  if (x == 0) return expl(datamunge_random_noncentral_t_log_normal(lower ? -noncentrality : noncentrality));
  if (x < 0) return t_tail(-x, df, -noncentrality, !lower);
  const long double d = df, t = x;
  if (noncentrality == 0) {
    const long double ratio = (d / t) / t;
    const long double crossing = (ratio - d) / (2 * (1 + ratio));
    const long double tail = beta_tail(d / 2, .5L, ratio, crossing, 1) / 2;
    return lower ? 1 - tail : tail;
  }
  return datamunge_random_noncentral_t_integrated_tail(t, d, noncentrality, lower);
}

/* A tail as a function of one varying argument (the cutoff or the noncentrality). */
typedef enum TailKind { CHI_X, CHI_NCP, F_X, F_NCP, T_X, T_NCP } TailKind;

typedef struct Tail {
  TailKind kind;
  double p1, p2, p3; /* the fixed parameters, in the C++ argument order */
} Tail;

static long double tail_at(const Tail* t, double v, int lower) {
  switch (t->kind) {
    case CHI_X: return chi_tail(v, t->p1, t->p2, lower);          /* df, ncp */
    case CHI_NCP: return chi_tail(t->p1, t->p2, v, lower);        /* x, df */
    case F_X: return f_tail(v, t->p1, t->p2, t->p3, lower);       /* df1, df2, ncp */
    case F_NCP: return f_tail(t->p1, t->p2, t->p3, v, lower);     /* x, df1, df2 */
    case T_X: return t_tail(v, t->p1, t->p2, lower);              /* df, ncp */
    case T_NCP: return t_tail(t->p1, t->p2, v, lower);            /* x, df */
  }
  return 0;
}

/* The predicate bisected by invert_positive. */
typedef enum ReachKind { REACH_QUANTILE, REACH_NCP, REACH_SIGNED } ReachKind;

typedef struct Reach {
  ReachKind kind;
  const Tail* tail;
  double p, sign;
  int lower, above;
} Reach;

static int reaches(const Reach* r, double v) {
  switch (r->kind) {
    case REACH_QUANTILE: {
      const long double value = tail_at(r->tail, v, r->lower);
      return r->lower ? value >= r->p : value <= r->p;
    }
    case REACH_NCP: {
      const long double value = tail_at(r->tail, v, r->lower);
      return r->lower ? value <= r->p : value >= r->p;
    }
    case REACH_SIGNED: {
      const long double value = tail_at(r->tail, r->sign * v, r->lower);
      return r->above ? value >= r->p : value <= r->p;
    }
  }
  return 0;
}

static double positive_at(long double log_value) {
  const long double e = expl(log_value);
  return (double)((long double)DBL_MAX < e ? (long double)DBL_MAX : e);
}

static double invert_positive(const Reach* r) {
  const long double log_min = logl((long double)datamunge_double_true_min());
  const long double log_max = logl((long double)DBL_MAX);
  long double lo = 0, hi = 0;
  if (reaches(r, 1)) {
    lo = -1;
    while (reaches(r, positive_at(lo))) {
      if (lo == log_min) return 0;
      hi = lo;
      lo = max_l(log_min, 2 * lo);
    }
  } else {
    hi = 1;
    while (!reaches(r, positive_at(hi))) {
      if (hi == log_max) return INFINITY;
      lo = hi;
      hi = min_l(log_max, 2 * hi);
    }
  }
  for (int i = 0; i < 70; ++i) {
    const long double mid = datamunge_midpointl(lo, hi);
    if (mid == lo || mid == hi) break;
    if (reaches(r, positive_at(mid)))
      hi = mid;
    else
      lo = mid;
  }
  return positive_at(hi);
}

static datamunge_status quantile(double p, int lower, const Tail* tail, double* out) {
  DATAMUNGE_TRY(datamunge_random_require_probability(p, "noncentral quantile"));
  if (p == 0 || p == 1) {
    *out = (p == 1) == lower ? INFINITY : 0;
    return DATAMUNGE_OK;
  }
  const double endpoint = (double)tail_at(tail, 0, lower);
  if (lower ? p <= endpoint : p >= endpoint) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (p > .5) {
    p = 1 - p;
    lower = !lower;
  }
  const Reach reach = {REACH_QUANTILE, tail, p, 0, lower, 0};
  if (reaches(&reach, 0)) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if ((double)tail_at(tail, datamunge_double_true_min(), lower) == p) {
    *out = datamunge_double_true_min();
    return DATAMUNGE_OK;
  }
  *out = invert_positive(&reach);
  return DATAMUNGE_OK;
}

static datamunge_status invert_noncentrality(double p, int lower, const Tail* tail, double* out) {
  DATAMUNGE_TRY(datamunge_random_require_probability(p, "noncentrality"));
  if ((lower && p == 0) || (!lower && p == 1)) {
    *out = INFINITY;
    return DATAMUNGE_OK;
  }
  if ((double)tail_at(tail, 0, lower) == p) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (p > .5) {
    p = 1 - p;
    lower = !lower;
  }
  const double central = (double)tail_at(tail, 0, lower);
  if (p == central) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if ((lower && p > central) || (!lower && p < central))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "noncentrality: requested probability is outside the attainable range");
  const Reach reach = {REACH_NCP, tail, p, 0, lower, 0};
  *out = invert_positive(&reach);
  return DATAMUNGE_OK;
}

static datamunge_status invert_signed_tail(double p, int lower, int increasing_lower, const Tail* tail, double* out) {
  DATAMUNGE_TRY(datamunge_random_require_probability(p, "noncentral t inverse probability"));
  if (p == 0 || p == 1) {
    *out = copysign(INFINITY, ((p == 1) == (lower == increasing_lower)) ? 1 : -1);
    return DATAMUNGE_OK;
  }
  if ((double)tail_at(tail, 0, lower) == p) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (p > .5) {
    p = 1 - p;
    lower = !lower;
  }
  const double at_zero = (double)tail_at(tail, 0, lower);
  if (p == at_zero) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const int above = p > at_zero;
  const double sign = above == (increasing_lower == lower) ? 1 : -1;
  const Reach reach = {REACH_SIGNED, tail, p, sign, lower, above};
  *out = sign * invert_positive(&reach);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ public API */

datamunge_status datamunge_random_noncentral_t_cdf(double x, double df, double noncentrality, int lower_tail,
                                                   double* out) {
  DATAMUNGE_TRY(check_t(df, noncentrality));
  if (isnan(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noncentral t: evaluation point is NaN");
  *out = (double)t_tail(x, df, noncentrality, lower_tail != 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_noncentral_t_quantile(double probability, double df, double noncentrality,
                                                        int lower_tail, double* out) {
  DATAMUNGE_TRY(check_t(df, noncentrality));
  const Tail tail = {T_X, df, noncentrality, 0};
  return invert_signed_tail(probability, lower_tail != 0, 1, &tail, out);
}

datamunge_status datamunge_random_noncentral_t_noncentrality(double probability, double x, double df, int lower_tail,
                                                             double* out) {
  DATAMUNGE_TRY(check_t(df, 0));
  if (!isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noncentral t: noncentrality inversion requires a finite cutoff");
  const Tail tail = {T_NCP, x, df, 0};
  return invert_signed_tail(probability, lower_tail != 0, 0, &tail, out);
}

datamunge_status datamunge_random_noncentral_chi_square_cdf(double x, double df, double noncentrality, int lower_tail,
                                                            double* out) {
  DATAMUNGE_TRY(check_chi_square(df, noncentrality));
  if (isnan(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noncentral chi-square: evaluation point is NaN");
  *out = (double)chi_tail(x, df, noncentrality, lower_tail != 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_noncentral_chi_square_quantile(double probability, double df, double noncentrality,
                                                                 int lower_tail, double* out) {
  DATAMUNGE_TRY(check_chi_square(df, noncentrality));
  if (df == 0 && noncentrality == 0) {
    DATAMUNGE_TRY(datamunge_random_require_probability(probability, "noncentral quantile"));
    *out = 0;
    return DATAMUNGE_OK;
  }
  const Tail tail = {CHI_X, df, noncentrality, 0};
  return quantile(probability, lower_tail != 0, &tail, out);
}

datamunge_status datamunge_random_noncentral_chi_square_noncentrality(double probability, double x, double df,
                                                                      int lower_tail, double* out) {
  DATAMUNGE_TRY(check_chi_square(df, 0));
  if (!isfinite(x) || !(x > 0 || (x == 0 && df == 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "noncentral chi-square: require a positive finite cutoff, or zero with zero degrees of "
                           "freedom");
  const Tail tail = {CHI_NCP, x, df, 0};
  return invert_noncentrality(probability, lower_tail != 0, &tail, out);
}

datamunge_status datamunge_random_noncentral_f_cdf(double x, double numerator_df, double denominator_df,
                                                   double noncentrality, int lower_tail, double* out) {
  DATAMUNGE_TRY(check_f(numerator_df, denominator_df, noncentrality));
  if (isnan(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noncentral F: evaluation point is NaN");
  *out = (double)f_tail(x, numerator_df, denominator_df, noncentrality, lower_tail != 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_noncentral_f_quantile(double probability, double numerator_df,
                                                        double denominator_df, double noncentrality, int lower_tail,
                                                        double* out) {
  DATAMUNGE_TRY(check_f(numerator_df, denominator_df, noncentrality));
  const Tail tail = {F_X, numerator_df, denominator_df, noncentrality};
  return quantile(probability, lower_tail != 0, &tail, out);
}

datamunge_status datamunge_random_noncentral_f_noncentrality(double probability, double x, double numerator_df,
                                                             double denominator_df, int lower_tail, double* out) {
  DATAMUNGE_TRY(check_f(numerator_df, denominator_df, 0));
  if (!(x > 0) || !isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "noncentral F: require a positive finite cutoff");
  const Tail tail = {F_NCP, x, numerator_df, denominator_df};
  return invert_noncentrality(probability, lower_tail != 0, &tail, out);
}
