/** @file distributions.c
 *  @brief Literal C port of the distribution functions formerly inline in distributions.hpp.
 *
 *  Precision follows the C++ original exactly: double arithmetic where it used double, long
 *  double (the *l libm functions) where it used long double.
 */
#include "../base/platform/floating_point.h"

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#define PI 3.14159265358979323846
#define SQRT_TWO 1.41421356237309504880
#define INV_SQRT_TWO_PI 0.39894228040143267794

#define TRY DATAMUNGE_TRY
#define FN_OUT(expr) \
  do {               \
    *out = (expr);   \
    return DATAMUNGE_OK; \
  } while (0)

/* std::min / std::max / std::clamp, including their NaN behaviour */
static double min_d(double a, double b) { return b < a ? b : a; }
static double max_d(double a, double b) { return a < b ? b : a; }
static double clamp_d(double v, double lo, double hi) { return v < lo ? lo : (hi < v ? hi : v); }
static long double clamp_ld(long double v, long double lo, long double hi) { return v < lo ? lo : (hi < v ? hi : v); }

/* ------------------------------------------------------------------ validation */

datamunge_status datamunge_random_require_probability(double p, const char* fn) {
  if (!(p >= 0.0 && p <= 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: probability must be in [0, 1]", fn);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_require_positive(double x, const char* fn, const char* name) {
  if (!(x > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %s must be > 0", fn, name);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_require_nonnegative(double x, const char* fn, const char* name) {
  if (!(x >= 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %s must be >= 0", fn, name);
  return DATAMUNGE_OK;
}

#define REQ_P(p, fn) TRY(datamunge_random_require_probability(p, fn))
#define REQ_POS(x, fn, name) TRY(datamunge_random_require_positive(x, fn, name))

/* ------------------------------------------------------------------ special functions */

double datamunge_random_normal_quantile_acklam(double p) {
  static const double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02, a3 = -2.759285104469687e+02,
                      a4 = 1.383577518672690e+02, a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
  static const double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02, b3 = -1.556989798598866e+02,
                      b4 = 6.680131188771972e+01, b5 = -1.328068155288572e+01;
  static const double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01, c3 = -2.400758277161838e+00,
                      c4 = -2.549732539343734e+00, c5 = 4.374664141464968e+00, c6 = 2.938163982698783e+00;
  static const double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01, d3 = 2.445134137142996e+00,
                      d4 = 3.754408661907416e+00;
  static const double plow = 0.02425;
  const double phigh = 1.0 - plow;
  if (p < plow) {
    const double q = sqrt(-2.0 * log(p));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  if (p > phigh) {
    const double q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  const double q = p - 0.5;
  const double r = q * q;
  return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
         (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
}

datamunge_status datamunge_random_normal_quantile_unit(double p, double* out) {
  REQ_P(p, "normal_quantile");
  if (p == 0.0) FN_OUT(-INFINITY);
  if (p == 1.0) FN_OUT(INFINITY);
  const double x = datamunge_random_normal_quantile_acklam(p);
  /* Phi(x) - p, from the lower tail when x < 0 and from the upper tail otherwise. */
  const double e = x < 0.0 ? 0.5 * erfc(-x / SQRT_TWO) - p : (1.0 - p) - 0.5 * erfc(x / SQRT_TWO);
  const double u = e * sqrt(2.0 * PI) * exp(0.5 * x * x);
  FN_OUT(x - u / (1.0 + 0.5 * x * u));
}

double datamunge_random_poisson_pdf_nonneg(size_t k, double lambda) {
  return exp(-lambda + (double)k * log(lambda) - lgamma((double)k + 1.0));
}

double datamunge_random_log_beta(double a, double b) { return lgamma(a) + lgamma(b) - lgamma(a + b); }

#define DEFINE_BETA_CF(NAME, Real, ABS, EPS, MINV)                         \
  Real NAME(Real a, Real b, Real x, int max_iterations) {                  \
    const Real epsilon = 2 * (EPS);                                        \
    const Real tiny = 16 * (MINV);                                         \
    const Real qab = a + b;                                                \
    const Real qap = a + 1.0;                                              \
    const Real qam = a - 1.0;                                              \
    Real c = 1.0;                                                          \
    Real d = 1 - (qab / qap) * x;                                          \
    if (ABS(d) < tiny) d = tiny;                                           \
    d = 1.0 / d;                                                           \
    Real h = d;                                                            \
    for (int m = 1; m <= max_iterations; ++m) {                            \
      const Real m2 = 2.0 * m;                                             \
      Real aa = (m / (a + m2)) * ((b - m) / (qam + m2)) * x;               \
      d = 1.0 + aa * d;                                                    \
      if (ABS(d) < tiny) d = tiny;                                         \
      c = 1.0 + aa / c;                                                    \
      if (ABS(c) < tiny) c = tiny;                                         \
      d = 1.0 / d;                                                         \
      h *= d * c;                                                          \
      aa = -((a + m) / (a + m2)) * ((qab + m) / (qap + m2)) * x;           \
      d = 1.0 + aa * d;                                                    \
      if (ABS(d) < tiny) d = tiny;                                         \
      c = 1.0 + aa / c;                                                    \
      if (ABS(c) < tiny) c = tiny;                                         \
      d = 1.0 / d;                                                         \
      const Real delta = d * c;                                            \
      h *= delta;                                                          \
      if (ABS(delta - 1.0) < epsilon) break;                               \
    }                                                                      \
    return h;                                                              \
  }

DEFINE_BETA_CF(datamunge_random_incomplete_beta_cf_f64, double, fabs, DBL_EPSILON, DBL_MIN)
DEFINE_BETA_CF(datamunge_random_incomplete_beta_cf_ld, long double, fabsl, LDBL_EPSILON, LDBL_MIN)

datamunge_status datamunge_random_regularized_incomplete_beta(double a, double b, double x, double* out) {
  if (!(a > 0.0) || !(b > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regularized_incomplete_beta: a and b must be > 0");
  if (x < 0.0 || x > 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regularized_incomplete_beta: x must be in [0, 1]");
  if (x == 0.0 || x == 1.0) FN_OUT(x);
  const double front = exp(a * log(x) + b * log1p(-x) - datamunge_random_log_beta(a, b));
  if (x < (a + 1.0) / (a + b + 2.0)) FN_OUT(front * datamunge_random_incomplete_beta_cf_f64(a, b, x, 200) / a);
  FN_OUT(1.0 - front * datamunge_random_incomplete_beta_cf_f64(b, a, 1.0 - x, 200) / b);
}

datamunge_status datamunge_random_invert_cdf(double p, datamunge_random_CdfFn cdf, void* context, double lo,
                                             double hi, double* out) {
  double v = 0.0;
  for (;;) {
    TRY(cdf(context, lo, &v));
    if (!(v > p)) break;
    lo *= 2.0;
  }
  for (;;) {
    TRY(cdf(context, hi, &v));
    if (!(v < p)) break;
    hi *= 2.0;
  }
  for (int iteration = 0; iteration < 200; ++iteration) {
    const double mid = 0.5 * (lo + hi);
    TRY(cdf(context, mid, &v));
    if (v < p)
      lo = mid;
    else
      hi = mid;
    if (hi - lo < 1e-12 * (fabs(hi) + 1.0)) break;
  }
  FN_OUT(0.5 * (lo + hi));
}

double datamunge_random_incomplete_gamma_series(double a, double x) {
  const int max_iterations = 10000;
  const double epsilon = 3.0e-16;
  if (x <= 0.0) return 0.0;
  double term = 1.0 / a;
  double sum = term;
  double ap = a;
  for (int n = 0; n < max_iterations; ++n) {
    ap += 1.0;
    term *= x / ap;
    sum += term;
    if (fabs(term) < fabs(sum) * epsilon) break;
  }
  return sum * exp(-x + a * log(x) - lgamma(a));
}

double datamunge_random_incomplete_gamma_cf(double a, double x) {
  const int max_iterations = 10000;
  const double epsilon = 3.0e-16;
  const double tiny = 1.0e-300;
  double b = x + 1.0 - a;
  double c = 1.0 / tiny;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1; i <= max_iterations; ++i) {
    const double an = -(double)i * ((double)i - a);
    b += 2.0;
    d = an * d + b;
    if (fabs(d) < tiny) d = tiny;
    c = b + an / c;
    if (fabs(c) < tiny) c = tiny;
    d = 1.0 / d;
    const double delta = d * c;
    h *= delta;
    if (fabs(delta - 1.0) < epsilon) break;
  }
  return exp(-x + a * log(x) - lgamma(a)) * h;
}

datamunge_status datamunge_random_regularized_lower_incomplete_gamma(double a, double x, double* out) {
  if (!(a > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regularized_lower_incomplete_gamma: a must be > 0");
  if (x < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regularized_lower_incomplete_gamma: x must be >= 0");
  if (x == 0.0) FN_OUT(0.0);
  if (x < a + 1.0) FN_OUT(datamunge_random_incomplete_gamma_series(a, x));
  FN_OUT(1.0 - datamunge_random_incomplete_gamma_cf(a, x));
}

double datamunge_random_log_choose(double n, double k) { return lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0); }

double datamunge_random_digamma(double x) {
  if (isnan(x) || (x <= 0 && floor(x) == x)) return NAN;
  if (x < 0) return datamunge_random_digamma(1 - x) - PI / tan(PI * x);
  double shift = 0;
  for (; x < 16; x += 1) shift -= 1 / x;
  const double f = 1 / (x * x);
  return shift + log(x) - 0.5 / x -
         f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132 - f * 691.0 / 32760)))));
}

double datamunge_random_trigamma(double x) {
  if (isnan(x)) return x;
  if (x <= 0 && floor(x) == x) return INFINITY;
  if (x < 0) {
    const double s = sin(PI * x);
    return PI * PI / (s * s) - datamunge_random_trigamma(1 - x);
  }
  double shift = 0;
  for (; x < 16; x += 1) shift += 1 / (x * x);
  const double f = 1 / (x * x);
  return shift + 1 / x + f / 2 +
         (f / x) * (1.0 / 6 - f * (1.0 / 30 - f * (1.0 / 42 - f * (1.0 / 30 - f * (5.0 / 66 - f * 691.0 / 2730)))));
}

/* ------------------------------------------------------------------ continuous */

datamunge_status datamunge_random_uniform_pdf(double x, double a, double b, double* out) {
  if (!(b > a)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_pdf: require b > a");
  FN_OUT((x >= a && x <= b) ? 1.0 / (b - a) : 0.0);
}

datamunge_status datamunge_random_uniform_cdf(double x, double a, double b, double* out) {
  if (!(b > a)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_cdf: require b > a");
  if (x <= a) FN_OUT(0.0);
  if (x >= b) FN_OUT(1.0);
  FN_OUT((x - a) / (b - a));
}

datamunge_status datamunge_random_uniform_quantile(double p, double a, double b, double* out) {
  REQ_P(p, "uniform_quantile");
  if (!(b > a)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_quantile: require b > a");
  FN_OUT(a + (b - a) * p);
}

datamunge_status datamunge_random_normal_pdf(double x, double mean, double sd, double* out) {
  REQ_POS(sd, "normal_pdf", "sd");
  const double z = (x - mean) / sd;
  FN_OUT(INV_SQRT_TWO_PI * exp(-0.5 * z * z) / sd);
}

datamunge_status datamunge_random_normal_cdf(double x, double mean, double sd, double* out) {
  REQ_POS(sd, "normal_cdf", "sd");
  const double z = (x - mean) / (sd * SQRT_TWO);
  FN_OUT(0.5 * (1.0 + erf(z)));
}

datamunge_status datamunge_random_normal_quantile(double p, double mean, double sd, double* out) {
  REQ_POS(sd, "normal_quantile", "sd");
  double z = 0.0;
  TRY(datamunge_random_normal_quantile_unit(p, &z));
  FN_OUT(mean + sd * z);
}

datamunge_status datamunge_random_lognormal_pdf(double x, double log_mean, double log_sd, double* out) {
  REQ_POS(log_sd, "lognormal_pdf", "log_sd");
  if (x <= 0.0) FN_OUT(0.0);
  const double z = (log(x) - log_mean) / log_sd;
  FN_OUT(INV_SQRT_TWO_PI * exp(-0.5 * z * z) / (x * log_sd));
}

datamunge_status datamunge_random_lognormal_cdf(double x, double log_mean, double log_sd, double* out) {
  REQ_POS(log_sd, "lognormal_cdf", "log_sd");
  if (x <= 0.0) FN_OUT(0.0);
  return datamunge_random_normal_cdf(log(x), log_mean, log_sd, out);
}

datamunge_status datamunge_random_lognormal_quantile(double p, double log_mean, double log_sd, double* out) {
  double v = 0.0;
  TRY(datamunge_random_normal_quantile(p, log_mean, log_sd, &v));
  FN_OUT(exp(v));
}

datamunge_status datamunge_random_exponential_pdf(double x, double rate, double* out) {
  REQ_POS(rate, "exponential_pdf", "rate");
  if (x < 0.0) FN_OUT(0.0);
  FN_OUT(rate * exp(-rate * x));
}

datamunge_status datamunge_random_exponential_cdf(double x, double rate, double* out) {
  REQ_POS(rate, "exponential_cdf", "rate");
  if (x <= 0.0) FN_OUT(0.0);
  FN_OUT(1.0 - exp(-rate * x));
}

datamunge_status datamunge_random_exponential_quantile(double p, double rate, double* out) {
  REQ_P(p, "exponential_quantile");
  REQ_POS(rate, "exponential_quantile", "rate");
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(-log1p(-p) / rate);
}

datamunge_status datamunge_random_laplace_pdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "laplace_pdf", "scale");
  FN_OUT(0.5 / scale * exp(-fabs(x - location) / scale));
}

datamunge_status datamunge_random_laplace_cdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "laplace_cdf", "scale");
  if (x < location) FN_OUT(0.5 * exp((x - location) / scale));
  FN_OUT(1.0 - 0.5 * exp(-(x - location) / scale));
}

datamunge_status datamunge_random_laplace_quantile(double p, double location, double scale, double* out) {
  REQ_P(p, "laplace_quantile");
  REQ_POS(scale, "laplace_quantile", "scale");
  if (p == 0.0) FN_OUT(-INFINITY);
  if (p == 1.0) FN_OUT(INFINITY);
  if (p < 0.5) FN_OUT(location + scale * log(2.0 * p));
  FN_OUT(location - scale * log(2.0 * (1.0 - p)));
}

datamunge_status datamunge_random_logistic_pdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "logistic_pdf", "scale");
  const double z = exp(-(x - location) / scale);
  const double d = 1.0 + z;
  FN_OUT(z / (scale * d * d));
}

datamunge_status datamunge_random_logistic_cdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "logistic_cdf", "scale");
  FN_OUT(1.0 / (1.0 + exp(-(x - location) / scale)));
}

datamunge_status datamunge_random_logistic_quantile(double p, double location, double scale, double* out) {
  REQ_P(p, "logistic_quantile");
  REQ_POS(scale, "logistic_quantile", "scale");
  if (p == 0.0) FN_OUT(-INFINITY);
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(location + scale * log(p / (1.0 - p)));
}

datamunge_status datamunge_random_cauchy_pdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "cauchy_pdf", "scale");
  const double z = (x - location) / scale;
  FN_OUT(1.0 / (PI * scale * (1.0 + z * z)));
}

datamunge_status datamunge_random_cauchy_cdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "cauchy_cdf", "scale");
  FN_OUT(0.5 + atan((x - location) / scale) / PI);
}

datamunge_status datamunge_random_cauchy_quantile(double p, double location, double scale, double* out) {
  REQ_P(p, "cauchy_quantile");
  REQ_POS(scale, "cauchy_quantile", "scale");
  if (p == 0.0) FN_OUT(-INFINITY);
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(location + scale * tan(PI * (p - 0.5)));
}

datamunge_status datamunge_random_weibull_pdf(double x, double shape, double scale, double* out) {
  REQ_POS(shape, "weibull_pdf", "shape");
  REQ_POS(scale, "weibull_pdf", "scale");
  if (x < 0.0) FN_OUT(0.0);
  if (x == 0.0 && shape < 1.0) FN_OUT(INFINITY);
  const double xs = x / scale;
  FN_OUT((shape / scale) * pow(xs, shape - 1.0) * exp(-pow(xs, shape)));
}

datamunge_status datamunge_random_weibull_cdf(double x, double shape, double scale, double* out) {
  REQ_POS(shape, "weibull_cdf", "shape");
  REQ_POS(scale, "weibull_cdf", "scale");
  if (x <= 0.0) FN_OUT(0.0);
  FN_OUT(1.0 - exp(-pow(x / scale, shape)));
}

datamunge_status datamunge_random_weibull_quantile(double p, double shape, double scale, double* out) {
  REQ_P(p, "weibull_quantile");
  REQ_POS(shape, "weibull_quantile", "shape");
  REQ_POS(scale, "weibull_quantile", "scale");
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(scale * pow(-log1p(-p), 1.0 / shape));
}

datamunge_status datamunge_random_rayleigh_pdf(double x, double scale, double* out) {
  REQ_POS(scale, "rayleigh_pdf", "scale");
  if (x < 0.0) FN_OUT(0.0);
  FN_OUT(x / (scale * scale) * exp(-(x * x) / (2.0 * scale * scale)));
}

datamunge_status datamunge_random_rayleigh_cdf(double x, double scale, double* out) {
  REQ_POS(scale, "rayleigh_cdf", "scale");
  if (x <= 0.0) FN_OUT(0.0);
  FN_OUT(1.0 - exp(-(x * x) / (2.0 * scale * scale)));
}

datamunge_status datamunge_random_rayleigh_quantile(double p, double scale, double* out) {
  REQ_P(p, "rayleigh_quantile");
  REQ_POS(scale, "rayleigh_quantile", "scale");
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(scale * sqrt(-2.0 * log1p(-p)));
}

datamunge_status datamunge_random_pareto_pdf(double x, double shape, double scale, double* out) {
  REQ_POS(shape, "pareto_pdf", "shape");
  REQ_POS(scale, "pareto_pdf", "scale");
  if (x < scale) FN_OUT(0.0);
  FN_OUT(shape * pow(scale, shape) / pow(x, shape + 1.0));
}

datamunge_status datamunge_random_pareto_cdf(double x, double shape, double scale, double* out) {
  REQ_POS(shape, "pareto_cdf", "shape");
  REQ_POS(scale, "pareto_cdf", "scale");
  if (x < scale) FN_OUT(0.0);
  FN_OUT(1.0 - pow(scale / x, shape));
}

datamunge_status datamunge_random_pareto_quantile(double p, double shape, double scale, double* out) {
  REQ_P(p, "pareto_quantile");
  REQ_POS(shape, "pareto_quantile", "shape");
  REQ_POS(scale, "pareto_quantile", "scale");
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(scale / pow(1.0 - p, 1.0 / shape));
}

datamunge_status datamunge_random_gumbel_pdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "gumbel_pdf", "scale");
  const double z = (x - location) / scale;
  FN_OUT((1.0 / scale) * exp(-(z + exp(-z))));
}

datamunge_status datamunge_random_gumbel_cdf(double x, double location, double scale, double* out) {
  REQ_POS(scale, "gumbel_cdf", "scale");
  const double z = (x - location) / scale;
  FN_OUT(exp(-exp(-z)));
}

datamunge_status datamunge_random_gumbel_quantile(double p, double location, double scale, double* out) {
  REQ_P(p, "gumbel_quantile");
  REQ_POS(scale, "gumbel_quantile", "scale");
  if (p == 0.0) FN_OUT(-INFINITY);
  if (p == 1.0) FN_OUT(INFINITY);
  FN_OUT(location - scale * log(-log(p)));
}

datamunge_status datamunge_random_student_t_pdf(double x, double df, double* out) {
  REQ_POS(df, "student_t_pdf", "df");
  const double half_df = 0.5 * df;
  const double log_norm = lgamma(half_df + 0.5) - lgamma(half_df) - 0.5 * log(df * PI);
  FN_OUT(exp(log_norm - (half_df + 0.5) * log1p(x * x / df)));
}

datamunge_status datamunge_random_student_t_cdf(double x, double df, double* out) {
  REQ_POS(df, "student_t_cdf", "df");
  const double xt = df / (df + x * x);
  double tail = 0.0;
  TRY(datamunge_random_regularized_incomplete_beta(0.5 * df, 0.5, xt, &tail));
  tail *= 0.5;
  FN_OUT((x >= 0.0) ? (1.0 - tail) : tail);
}

static datamunge_status student_t_cdf_at(void* context, double x, double* out) {
  return datamunge_random_student_t_cdf(x, *(const double*)context, out);
}

datamunge_status datamunge_random_student_t_quantile(double p, double df, double* out) {
  REQ_P(p, "student_t_quantile");
  REQ_POS(df, "student_t_quantile", "df");
  if (p == 0.0) FN_OUT(-INFINITY);
  if (p == 1.0) FN_OUT(INFINITY);
  if (p == 0.5) FN_OUT(0.0);
  return datamunge_random_invert_cdf(p, student_t_cdf_at, &df, -1.0, 1.0, out);
}

datamunge_status datamunge_random_f_pdf(double x, double df1, double df2, double* out) {
  REQ_POS(df1, "f_pdf", "df1");
  REQ_POS(df2, "f_pdf", "df2");
  if (x < 0.0) FN_OUT(0.0);
  if (x == 0.0) FN_OUT((df1 < 2.0) ? INFINITY : 0.0);
  const double half1 = 0.5 * df1;
  const double half2 = 0.5 * df2;
  const double log_pdf = half1 * log(df1 / df2) + (half1 - 1.0) * log(x) - (half1 + half2) * log1p(df1 * x / df2) -
                         datamunge_random_log_beta(half1, half2);
  FN_OUT(exp(log_pdf));
}

datamunge_status datamunge_random_f_cdf(double x, double df1, double df2, double* out) {
  REQ_POS(df1, "f_cdf", "df1");
  REQ_POS(df2, "f_cdf", "df2");
  if (x <= 0.0) FN_OUT(0.0);
  const double xt = df1 * x / (df1 * x + df2);
  return datamunge_random_regularized_incomplete_beta(0.5 * df1, 0.5 * df2, xt, out);
}

static datamunge_status f_cdf_at(void* context, double x, double* out) {
  const double* df = (const double*)context;
  return datamunge_random_f_cdf(x, df[0], df[1], out);
}

datamunge_status datamunge_random_f_quantile(double p, double df1, double df2, double* out) {
  REQ_P(p, "f_quantile");
  REQ_POS(df1, "f_quantile", "df1");
  REQ_POS(df2, "f_quantile", "df2");
  if (p == 0.0) FN_OUT(0.0);
  if (p == 1.0) FN_OUT(INFINITY);
  double df[2] = {df1, df2};
  return datamunge_random_invert_cdf(p, f_cdf_at, df, 1e-6, 1.0, out);
}

datamunge_status datamunge_random_beta_pdf(double x, double a, double b, double* out) {
  REQ_POS(a, "beta_pdf", "a");
  REQ_POS(b, "beta_pdf", "b");
  if (x < 0.0 || x > 1.0) FN_OUT(0.0);
  if (x == 0.0) FN_OUT(a < 1.0 ? INFINITY : (a == 1.0 ? b : 0.0));
  if (x == 1.0) FN_OUT(b < 1.0 ? INFINITY : (b == 1.0 ? a : 0.0));
  FN_OUT(exp((a - 1.0) * log(x) + (b - 1.0) * log1p(-x) - datamunge_random_log_beta(a, b)));
}

datamunge_status datamunge_random_beta_cdf(double x, double a, double b, double* out) {
  REQ_POS(a, "beta_cdf", "a");
  REQ_POS(b, "beta_cdf", "b");
  if (x <= 0.0) FN_OUT(0.0);
  if (x >= 1.0) FN_OUT(1.0);
  return datamunge_random_regularized_incomplete_beta(a, b, x, out);
}

datamunge_status datamunge_random_beta_quantile(double p, double a, double b, double* out) {
  REQ_P(p, "beta_quantile");
  REQ_POS(a, "beta_quantile", "a");
  REQ_POS(b, "beta_quantile", "b");
  if (p == 0.0) FN_OUT(0.0);
  if (p == 1.0) FN_OUT(1.0);
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 200 && hi - lo > 1e-15; ++it) {
    const double mid = 0.5 * (lo + hi);
    double v = 0.0;
    TRY(datamunge_random_regularized_incomplete_beta(a, b, mid, &v));
    if (v < p)
      lo = mid;
    else
      hi = mid;
  }
  FN_OUT(0.5 * (lo + hi));
}

datamunge_status datamunge_random_chi_squared_pdf(double x, double df, double* out) {
  REQ_POS(df, "chi_squared_pdf", "df");
  if (x < 0.0) FN_OUT(0.0);
  if (x == 0.0) FN_OUT((df < 2.0) ? INFINITY : (df == 2.0 ? 0.5 : 0.0));
  const double half_df = 0.5 * df;
  const double log_pdf = (half_df - 1.0) * log(x) - 0.5 * x - lgamma(half_df) - half_df * log(2.0);
  FN_OUT(exp(log_pdf));
}

datamunge_status datamunge_random_chi_squared_cdf(double x, double df, double* out) {
  REQ_POS(df, "chi_squared_cdf", "df");
  if (x <= 0.0) FN_OUT(0.0);
  return datamunge_random_regularized_lower_incomplete_gamma(0.5 * df, 0.5 * x, out);
}

datamunge_status datamunge_random_chi_squared_survival(double x, double df, double* out) {
  REQ_POS(df, "chi_squared_survival", "df");
  if (x <= 0.0) FN_OUT(1.0);
  const double a = 0.5 * df, h = 0.5 * x;
  if (h < a + 1.0) FN_OUT(1.0 - datamunge_random_incomplete_gamma_series(a, h));
  FN_OUT(datamunge_random_incomplete_gamma_cf(a, h));
}

static datamunge_status chi_squared_cdf_at(void* context, double x, double* out) {
  return datamunge_random_chi_squared_cdf(x, *(const double*)context, out);
}

datamunge_status datamunge_random_chi_squared_quantile(double p, double df, double* out) {
  REQ_P(p, "chi_squared_quantile");
  REQ_POS(df, "chi_squared_quantile", "df");
  if (p == 0.0) FN_OUT(0.0);
  if (p == 1.0) FN_OUT(INFINITY);
  return datamunge_random_invert_cdf(p, chi_squared_cdf_at, &df, 1e-6, max_d(df, 1.0), out);
}

/* ------------------------------------------------------------------ gamma */

datamunge_status datamunge_random_check_gamma_parameters(double shape, double scale) {
  if (!(shape > 0 && scale > 0) || !isfinite(shape) || !isfinite(scale))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gamma distribution: shape and scale must be positive and finite");
  return DATAMUNGE_OK;
}

long double datamunge_random_gamma_divergence(long double d) {
  if (fabsl(d) < 1e-3L)
    return d * d * (.5L + d * (-1.0L / 3 + d * (.25L + d * (-.2L + d * (1.0L / 6 - d / 7)))));
  return d - log1pl(d);
}

double datamunge_random_gamma_probability(long double scaled, double shape, int lower_tail) {
  lower_tail = lower_tail != 0;
  if (scaled == 0 || isinf(scaled)) return (scaled > 0) == lower_tail ? 1 : 0;
  if (shape >= 1e6) {
    const long double d = (scaled - shape) / shape;
    const long double deviance = datamunge_random_gamma_divergence(d) * shape;
    const long double z = copysignl(sqrtl(deviance), d);
    const long double c0 = fabsl(d) < 1e-3L ? -1.0L / 3 + d * (1.0L / 12 - d * 23.0L / 540)
                                            : 1 / d - copysignl(sqrtl(shape / (2 * deviance)), d);
    const long double correction = expl(-deviance) * c0 / sqrtl(2 * PI * (long double)shape);
    const long double tail = lower_tail ? .5L * erfcl(-z) - correction : .5L * erfcl(z) + correction;
    return (double)clamp_ld(tail, 0.0L, 1.0L);
  }
  if (shape < 1 && scaled <= 1) {
    /* DLMF 8.7.3. Form the upper tail without subtracting a lower probability that can round
     * to one when the shape is small. */
    const long double a = shape;
    const long double log_gamma =
        a < 1e-5L ? a * (-0.5772156649015328606L + a * (.8224670334241132182L - a * .4006856343865314285L))
                  : lgammal(1 + a);
    const long double exponent = a * logl(scaled) - log_gamma;
    long double term = 1, sum = 0;
    for (int k = 1; k <= 32; ++k) {
      term *= -scaled / k;
      sum += term / (a + k);
    }
    const long double factor = a * sum;
    const long double tail =
        lower_tail ? expl(exponent) * (1 + factor) : -expm1l(exponent) - expl(exponent) * factor;
    return (double)clamp_ld(tail, 0.0L, 1.0L);
  }
  if (scaled > DBL_MAX) return lower_tail ? 1 : 0;
  const double x = (double)scaled;
  if (x >= shape + 1 || shape < 1) {
    const double upper = datamunge_random_incomplete_gamma_cf(shape, x);
    return clamp_d(lower_tail ? 1 - upper : upper, 0.0, 1.0);
  }
  const double lower = datamunge_random_incomplete_gamma_series(shape, x);
  return clamp_d(lower_tail ? lower : 1 - lower, 0.0, 1.0);
}

datamunge_status datamunge_random_gamma_pdf(double x, double shape, double scale, double* out) {
  TRY(datamunge_random_check_gamma_parameters(shape, scale));
  if (isnan(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gamma_pdf: x cannot be NaN");
  if (x < 0 || isinf(x)) FN_OUT(0);
  if (x == 0) FN_OUT(shape < 1 ? INFINITY : (shape == 1 ? 1 / scale : 0));
  const long double a = shape;
  const long double scaled = (long double)x / scale;
  if (isinf(scaled)) FN_OUT(0);
  const long double logarithm =
      a >= 1e6 ? .5L * logl(a / (2 * PI)) - logl((long double)x) -
                     a * datamunge_random_gamma_divergence((scaled - a) / a) - 1 / (12 * a)
               : (a - 1) * (logl((long double)x) - logl((long double)scale)) - scaled - lgammal(a) -
                     logl((long double)scale);
  FN_OUT((double)expl(logarithm));
}

datamunge_status datamunge_random_gamma_cdf(double x, double shape, double scale, int lower_tail, double* out) {
  TRY(datamunge_random_check_gamma_parameters(shape, scale));
  if (isnan(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gamma_cdf: x cannot be NaN");
  if (x <= 0) FN_OUT(lower_tail ? 0 : 1);
  FN_OUT(datamunge_random_gamma_probability((long double)x / scale, shape, lower_tail));
}

datamunge_status datamunge_random_gamma_quantile(double probability, double shape, double scale, int lower_tail,
                                                 double* out) {
  TRY(datamunge_random_check_gamma_parameters(shape, scale));
  REQ_P(probability, "gamma_quantile");
  lower_tail = lower_tail != 0;
  if (probability == 0 || probability == 1) FN_OUT((probability > 0) == lower_tail ? INFINITY : 0);
  if (probability > .5) {
    probability = 1 - probability;
    lower_tail = !lower_tail;
  }
  const long double scale_log = logl((long double)scale);
  const double minimum = datamunge_double_true_min();
  const double maximum = DBL_MAX;
  long double lo = logl((long double)minimum);
  long double hi = logl((long double)maximum);
#define REACHES(log_x)                                                                                        \
  (lower_tail ? datamunge_random_gamma_probability(expl((log_x) - scale_log), shape, lower_tail) >= probability \
              : datamunge_random_gamma_probability(expl((log_x) - scale_log), shape, lower_tail) <= probability)
  if (!REACHES(hi)) FN_OUT(INFINITY);
  if (REACHES(lo)) {
    double at_min = 0.0;
    TRY(datamunge_random_gamma_cdf(minimum, shape, scale, lower_tail, &at_min));
    FN_OUT(at_min == probability ? minimum : 0);
  }
  for (int i = 0; i < 80; ++i) {
    const long double mid = (lo + hi) / 2; /* std::midpoint for values far from overflow */
    if (REACHES(mid))
      hi = mid;
    else
      lo = mid;
  }
#undef REACHES
  const long double e = expl(hi);
  FN_OUT((double)((long double)maximum < e ? (long double)maximum : e));
}

/* ------------------------------------------------------------------ discrete */

datamunge_status datamunge_random_bernoulli_pdf(int k, double p, double* out) {
  REQ_P(p, "bernoulli_pdf");
  if (k == 0) FN_OUT(1.0 - p);
  if (k == 1) FN_OUT(p);
  FN_OUT(0.0);
}

datamunge_status datamunge_random_bernoulli_cdf(int k, double p, double* out) {
  REQ_P(p, "bernoulli_cdf");
  if (k < 0) FN_OUT(0.0);
  if (k == 0) FN_OUT(1.0 - p);
  FN_OUT(1.0);
}

datamunge_status datamunge_random_bernoulli_quantile(double q, double p, int* out) {
  REQ_P(q, "bernoulli_quantile");
  REQ_P(p, "bernoulli_quantile");
  FN_OUT((q <= 1.0 - p) ? 0 : 1);
}

datamunge_status datamunge_random_geometric_pdf(size_t k, double p, double* out) {
  REQ_P(p, "geometric_pdf");
  if (p == 0.0) FN_OUT(0.0);
  if (p == 1.0) FN_OUT(k == 0 ? 1.0 : 0.0);
  FN_OUT(p * pow(1.0 - p, (double)k));
}

datamunge_status datamunge_random_geometric_cdf(size_t k, double p, double* out) {
  REQ_P(p, "geometric_cdf");
  if (p == 0.0) FN_OUT(0.0);
  FN_OUT(1.0 - pow(1.0 - p, (double)k + 1.0));
}

datamunge_status datamunge_random_geometric_quantile(double q, double p, size_t* out) {
  REQ_P(q, "geometric_quantile");
  REQ_P(p, "geometric_quantile");
  if (q == 0.0) FN_OUT(0);
  if (q == 1.0) FN_OUT(SIZE_MAX);
  if (p == 0.0) FN_OUT(SIZE_MAX);
  if (p == 1.0) FN_OUT(0);
  FN_OUT((size_t)ceil(log1p(-q) / log(1.0 - p) - 1.0));
}

datamunge_status datamunge_random_poisson_pdf(size_t k, double lambda, double* out) {
  REQ_POS(lambda, "poisson_pdf", "lambda");
  FN_OUT(datamunge_random_poisson_pdf_nonneg(k, lambda));
}

datamunge_status datamunge_random_poisson_cdf(size_t k, double lambda, double* out) {
  REQ_POS(lambda, "poisson_cdf", "lambda");
  double sum = 0.0;
  for (size_t i = 0; i <= k; ++i) sum += datamunge_random_poisson_pdf_nonneg(i, lambda);
  FN_OUT(min_d(1.0, sum));
}

datamunge_status datamunge_random_poisson_quantile(double q, double lambda, size_t* out) {
  REQ_P(q, "poisson_quantile");
  REQ_POS(lambda, "poisson_quantile", "lambda");
  if (q == 0.0) FN_OUT(0);
  if (q == 1.0) FN_OUT(SIZE_MAX);
  double cumulative = 0.0;
  for (size_t k = 0;; ++k) {
    cumulative += datamunge_random_poisson_pdf_nonneg(k, lambda);
    if (cumulative >= q || cumulative >= 1.0 - 1e-15) FN_OUT(k);
  }
}

datamunge_status datamunge_random_binomial_pdf(size_t k, size_t n, double p, double* out) {
  REQ_P(p, "binomial_pdf");
  if (k > n) FN_OUT(0.0);
  if (p == 0.0) FN_OUT((k == 0) ? 1.0 : 0.0);
  if (p == 1.0) FN_OUT((k == n) ? 1.0 : 0.0);
  const double log_pmf = datamunge_random_log_choose((double)n, (double)k) + (double)k * log(p) +
                         (double)(n - k) * log1p(-p);
  FN_OUT(exp(log_pmf));
}

datamunge_status datamunge_random_binomial_cdf(size_t k, size_t n, double p, double* out) {
  REQ_P(p, "binomial_cdf");
  if (k >= n) FN_OUT(1.0);
  double sum = 0.0;
  for (size_t i = 0; i <= k; ++i) {
    double v = 0.0;
    TRY(datamunge_random_binomial_pdf(i, n, p, &v));
    sum += v;
  }
  FN_OUT(min_d(1.0, sum));
}

datamunge_status datamunge_random_binomial_quantile(double probability, size_t n, double p, size_t* out) {
  REQ_P(probability, "binomial_quantile");
  REQ_P(p, "binomial_quantile");
  if (p == 0 || p == 1) FN_OUT(p == 0 ? 0 : n);
  if (probability == 0 || probability == 1) FN_OUT(probability == 0 ? 0 : n);
  if (1 - p == 1) {
    /* In this regime the mean is at most about 1024 for 64-bit counts. Accumulate the lower
     * tail directly when 1 - p cannot encode the failure probability. */
    const long double lp = p;
    const long double log_odds = logl(lp) - log1pl(-lp);
    long double log_mass = (long double)n * log1pl(-lp);
    long double cumulative = expl(log_mass);
    const long double mean = (long double)n * p;
    const long double upper_target = 1 - (long double)probability;
    for (size_t k = 0; k < n; ++k) {
      if (probability <= .5 && (double)cumulative >= probability) FN_OUT(k);
      log_mass += logl((long double)(n - k)) - logl((long double)k + 1) + log_odds;
      const long double next_mass = expl(log_mass);
      cumulative += next_mass;
      if (probability > .5 && (long double)k >= floorl(mean)) {
        long double tail = next_mass, mass = next_mass;
        for (size_t j = k + 1; j < n && tail <= upper_target; ++j) {
          mass *= ((long double)(n - j) * lp) / (((long double)j + 1) * (1 - lp));
          const long double increased_tail = tail + mass;
          if (increased_tail == tail) break;
          tail = increased_tail;
        }
        if (tail <= upper_target) FN_OUT(k);
      }
    }
    FN_OUT(n);
  }
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t k = lo + (hi - lo) / 2;
    const double a = (double)(n - k);
    const double b = (double)k + 1;
    /* Evaluate the target tail directly, especially for quantiles near zero or one. */
    double v = 0.0;
    int reaches;
    if (probability > .5) {
      TRY(datamunge_random_regularized_incomplete_beta(b, a, p, &v));
      reaches = v <= 1 - probability;
    } else {
      TRY(datamunge_random_regularized_incomplete_beta(a, b, 1 - p, &v));
      reaches = v >= probability;
    }
    if (reaches)
      hi = k;
    else
      lo = k + 1;
  }
  FN_OUT(lo);
}

double datamunge_random_hypergeometric_pdf(size_t k, size_t population, size_t successes, size_t n) {
  if (successes > population || n > population) return 0.0;
  const size_t failures = population - successes;
  if (k > successes || (n - k) > failures) return 0.0;
  const double log_pmf = datamunge_random_log_choose((double)successes, (double)k) +
                         datamunge_random_log_choose((double)failures, (double)(n - k)) -
                         datamunge_random_log_choose((double)population, (double)n);
  return exp(log_pmf);
}

double datamunge_random_hypergeometric_cdf(size_t k, size_t population, size_t successes, size_t n) {
  const size_t lo = (n > population - successes) ? n - (population - successes) : 0;
  double sum = 0.0;
  for (size_t i = lo; i <= k; ++i) sum += datamunge_random_hypergeometric_pdf(i, population, successes, n);
  return min_d(1.0, sum);
}

datamunge_status datamunge_random_hypergeometric_quantile(double probability, size_t population, size_t successes,
                                                          size_t n, size_t* out) {
  REQ_P(probability, "hypergeometric_quantile");
  if (successes > population || n > population)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypergeometric_quantile: invalid population counts");
  const size_t failures = population - successes;
  const size_t lower = n > failures ? n - failures : 0;
  const size_t upper = successes < n ? successes : n;
  if (probability == 0 || lower == upper) FN_OUT(lower);
  if (probability == 1) FN_OUT(upper);
  const long double mode_rank =
      (((long double)n + 1) * ((long double)successes + 1)) / ((long double)population + 2);
  size_t mode;
  if (mode_rank >= (long double)upper) {
    mode = upper;
  } else {
    const size_t r = (size_t)mode_rank;
    mode = lower < r ? r : lower;
  }
  long double* below = (long double*)datamunge_alloc((upper - lower + 1) * sizeof *below);
  long double* above = (long double*)datamunge_alloc((upper - lower + 1) * sizeof *above);
  if (!below || !above) {
    datamunge_free(below);
    datamunge_free(above);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "hypergeometric_quantile: out of memory");
  }
  size_t nbelow = 0, nabove = 0;
  long double total = 1;
  long double mass = 1;
  for (size_t k = mode; k > lower; --k) {
    mass *= ((long double)k * (long double)(failures - (n - k))) /
            (((long double)(successes - k) + 1) * ((long double)(n - k) + 1));
    if (mass == 0) break;
    total += mass;
    below[nbelow++] = mass;
  }
  mass = 1;
  for (size_t k = mode; k < upper; ++k) {
    mass *= ((long double)(successes - k) * (long double)(n - k)) /
            (((long double)k + 1) * ((long double)(failures - (n - k)) + 1));
    if (mass == 0) break;
    total += mass;
    above[nabove++] = mass;
  }
  /* Select from the requested end of the support to avoid canceling a tiny tail. */
  size_t result = 0;
  int found = 0;
  long double cumulative = 0;
  if (probability <= .5) {
    for (size_t i = nbelow; i > 0 && !found; --i) {
      cumulative += below[i - 1];
      if ((double)(cumulative / total) >= probability) result = mode - i, found = 1;
    }
    if (!found) {
      cumulative += 1;
      if ((double)(cumulative / total) >= probability) result = mode, found = 1;
    }
    for (size_t i = 0; i < nabove && !found; ++i) {
      cumulative += above[i];
      if ((double)(cumulative / total) >= probability) result = mode + i + 1, found = 1;
    }
    if (!found) result = upper;
  } else {
    for (size_t i = nabove; i > 0 && !found; --i) {
      cumulative += above[i - 1];
      if ((double)(1 - cumulative / total) < probability) result = mode + i, found = 1;
    }
    if (!found) {
      cumulative += 1;
      if ((double)(1 - cumulative / total) < probability) result = mode, found = 1;
    }
    for (size_t i = 0; i < nbelow && !found; ++i) {
      cumulative += below[i];
      if ((double)(1 - cumulative / total) < probability) result = mode - i - 1, found = 1;
    }
    if (!found) result = lower;
  }
  datamunge_free(below);
  datamunge_free(above);
  FN_OUT(result);
}

/* ------------------------------------------------------------------ Poisson binomial */

datamunge_status datamunge_random_poisson_binomial_init(const double* probabilities, size_t size, long double* mass,
                                                        size_t* mass_size, size_t* minimum, long double* total) {
  for (size_t i = 0; i < size; ++i) REQ_P(probabilities[i], "PoissonBinomial");
  size_t count = 1, min = 0;
  mass[0] = 1;
  for (size_t i = 0; i < size; ++i) {
    const long double p = probabilities[i];
    if (p == 1) {
      ++min;
    } else if (p > 0) {
      mass[count++] = 0;
      for (size_t k = count - 1; k > 0; --k) mass[k] = p * mass[k - 1] + (1 - p) * mass[k];
      mass[0] *= 1 - p;
    }
  }
  long double sum = 0.0L;
  for (size_t i = 0; i < count; ++i) sum = sum + mass[i];
  *mass_size = count;
  *minimum = min;
  *total = sum;
  return DATAMUNGE_OK;
}

double datamunge_random_poisson_binomial_pmf(const long double* mass, size_t mass_size, size_t minimum,
                                             long double total, size_t k) {
  if (mass_size == 0) return k == minimum ? 1 : 0;
  if (k < minimum || k - minimum >= mass_size) return 0;
  return (double)(mass[k - minimum] / total);
}

double datamunge_random_poisson_binomial_cdf(const long double* mass, size_t mass_size, size_t minimum,
                                             long double total, size_t k, int lower_tail) {
  if (k < minimum) return lower_tail ? 0 : 1;
  const size_t index = k - minimum;
  if (mass_size <= 1 || index >= mass_size - 1) return lower_tail ? 1 : 0;
  long double tail = 0.0L;
  if (lower_tail)
    for (size_t i = 0; i <= index; ++i) tail = tail + mass[i];
  else
    for (size_t i = index + 1; i < mass_size; ++i) tail = tail + mass[i];
  const long double ratio = tail / total;
  return (double)(1.0L < ratio ? 1.0L : ratio);
}

datamunge_status datamunge_random_poisson_binomial_quantile(const long double* mass, size_t mass_size, size_t minimum,
                                                            long double total, double probability, size_t* out) {
  REQ_P(probability, "PoissonBinomial::quantile");
  if (probability == 0 || mass_size == 0) FN_OUT(minimum);
  const size_t maximum = minimum + mass_size - 1;
  if (probability == 1) FN_OUT(maximum);
  long double cumulative = 0;
  if (probability <= .5) {
    for (size_t i = 0; i < mass_size; ++i) {
      cumulative += mass[i];
      if ((double)(cumulative / total) >= probability) FN_OUT(minimum + i);
    }
    FN_OUT(maximum);
  }
  for (size_t i = mass_size; i > 0; --i) {
    cumulative += mass[i - 1];
    if ((double)(1 - cumulative / total) < probability) FN_OUT(minimum + i - 1);
  }
  FN_OUT(minimum);
}
