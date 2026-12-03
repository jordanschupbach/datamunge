/** @file circular.c
 *  @brief Trigonometric moments, circular spread, intervals, von Mises sampling and fitting, and
 *         uniformity tests (circular.h). Sorting uses a merge sort; I0 is a long double series. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/circular.h>
#include <float.h>
#include <math.h>
#include <string.h>

/** @brief pi to double precision. */
#define CI_PI 3.141592653589793238462643383279502884
/** @brief Mean resultant lengths below this are treated as zero. */
#define CI_ZERO_RESULTANT 1e-12

datamunge_stats_CircularTestOptions datamunge_stats_CircularTestOptions_default(void) {
  datamunge_stats_CircularTestOptions o = {0, 1};
  return o;
}

datamunge_stats_VonMisesFitOptions datamunge_stats_VonMisesFitOptions_default(void) {
  datamunge_stats_VonMisesFitOptions o = {NAN, 1, 0, 0.95};
  return o;
}

/** @brief Rejects an empty or nonfinite sample. */
static datamunge_status ci_check(const double* a, size_t n, const char* what) {
  size_t i;
  int    bad = n == 0;
  for (i = 0; i < n && !bad; ++i) bad = !isfinite(a[i]);
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need a nonempty sample of finite angles", what);
  return DATAMUNGE_OK;
}

/** @brief Wraps an angle to (-pi, pi]. */
static double ci_wrap(double x) {
  const double two_pi = 2 * CI_PI;
  double       y      = fmod(x + CI_PI, two_pi);
  if (y <= 0) y += two_pi;
  return y - CI_PI;
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double ci_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Mean direction (NaN when the resultant vanishes). */
static double ci_mean_direction(const double* a, size_t n) {
  double c = 0, s = 0, r;
  size_t i;
  for (i = 0; i < n; ++i) c += cos(a[i]), s += sin(a[i]);
  r = hypot(c, s) / (double)n;
  return r < CI_ZERO_RESULTANT ? NAN : atan2(s, c);
}

/** @brief Ascending merge sort of @p v using @p tmp. */
static void ci_sort(double* v, double* tmp, size_t n) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

datamunge_status datamunge_stats_trigonometric_moment(const double* angles, size_t n, size_t order,
                                                      datamunge_stats_TrigonometricMoment* out) {
  datamunge_stats_TrigonometricMoment m = {0, 0, 0, 0};
  double                              p, nn;
  size_t                              i;
  DATAMUNGE_TRY(ci_check(angles, n, "trigonometric_moment"));
  if (order == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trigonometric_moment: order must be at least 1");
  p  = (double)order;
  nn = (double)n;
  for (i = 0; i < n; ++i) m.cosine += cos(p * angles[i]) / nn, m.sine += sin(p * angles[i]) / nn;
  m.resultant_length = hypot(m.cosine, m.sine);
  m.direction        = m.resultant_length < CI_ZERO_RESULTANT ? NAN : atan2(m.sine, m.cosine);
  *out               = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_circular_summary(const double* angles, size_t n, double confidence,
                                                  datamunge_stats_CircularSummary* out) {
  datamunge_stats_TrigonometricMoment m;
  datamunge_stats_CircularSummary     s;
  double                              nn, r, c2 = 0, z = 0, arg;
  size_t                              i;
  DATAMUNGE_TRY(ci_check(angles, n, "circular_summary"));
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circular_summary: confidence must be in (0, 1)");
  DATAMUNGE_TRY(datamunge_stats_trigonometric_moment(angles, n, 1, &m));
  memset(&s, 0, sizeof s);
  s.n                 = n;
  nn                  = (double)n;
  r                   = m.resultant_length;
  s.mean_direction    = m.direction;
  s.resultant_length  = r;
  s.circular_variance = 1 - r;
  s.circular_sd       = r > 0 ? sqrt(-2 * log(r)) : INFINITY;
  s.angular_deviation = sqrt(2 * (1 - r));
  if (r < CI_ZERO_RESULTANT) {
    s.second_central_cosine = s.circular_dispersion = s.standard_error = s.lower = s.upper = NAN;
    *out                                                                                  = s;
    return DATAMUNGE_OK;
  }
  for (i = 0; i < n; ++i) c2 += cos(2 * (angles[i] - s.mean_direction)) / nn;
  s.second_central_cosine = c2;
  s.circular_dispersion   = (1 - c2) / (2 * r * r);
  s.standard_error        = sqrt(s.circular_dispersion / nn);
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + confidence / 2, 0.0, 1.0, &z));
  arg = z * s.standard_error;
  if (arg < 1) {
    s.lower = s.mean_direction - asin(arg);
    s.upper = s.mean_direction + asin(arg);
  } else
    s.lower = s.upper = NAN;
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_circular_mean_bootstrap_interval(const double* angles, size_t n, double confidence,
                                                                  size_t replicates, uint64_t seed, double out[2]) {
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source     source;
  double *                    dev, *resample, centre, alpha, q[2];
  size_t                      b, i, count = 0;
  int                         s;
  DATAMUNGE_TRY(ci_check(angles, n, "circular_mean_bootstrap_interval"));
  if (n < 2 || !(confidence > 0 && confidence < 1) || replicates < 100)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circular_mean_bootstrap_interval: need n >= 2, confidence in (0, 1) "
                                                       "and at least 100 replicates");
  centre = ci_mean_direction(angles, n);
  if (isnan(centre))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circular_mean_bootstrap_interval: the mean resultant is zero");
  dev = (double*)datamunge_alloc((2 * replicates + n) * sizeof(double));
  if (!dev) return datamunge_error(DATAMUNGE_NO_MEMORY, "circular_mean_bootstrap_interval: out of memory");
  resample = dev + 2 * replicates;
  datamunge_random_SplitMix64_seed(&engine, seed);
  source = datamunge_random_SplitMix64_source(&engine);
  for (b = 0; b < replicates; ++b) {
    double m;
    for (i = 0; i < n; ++i) {
      double       u = 0;
      size_t       k;
      datamunge_random_uniform01(&source, &u);
      k           = (size_t)(u * (double)n);
      resample[i] = angles[k < n - 1 ? k : n - 1];
    }
    m = ci_mean_direction(resample, n);
    if (!isnan(m)) dev[count++] = ci_wrap(m - centre);
  }
  ci_sort(dev, dev + replicates, count);
  alpha = 1 - confidence;
  for (s = 0; s < 2; ++s) {
    const double p = s == 0 ? alpha / 2 : 1 - alpha / 2;
    if (count == 0) {
      q[s] = NAN; /* every replicate lost its direction (undefined in the C++ original) */
      continue;
    }
    {
      const double pos = p * (double)(count - 1);
      const size_t k   = (size_t)pos;
      q[s]             = k + 1 < count ? dev[k] + (pos - (double)k) * (dev[k + 1] - dev[k]) : dev[k];
    }
  }
  datamunge_free(dev);
  out[0] = centre + q[0];
  out[1] = centre + q[1];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_von_mises_sample(size_t n, double mean_direction, double concentration, uint64_t seed,
                                                  double* out) {
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source     source;
  size_t                      i;
  double                      tau, rho, r;
  if (!(concentration >= 0) || !isfinite(concentration) || !isfinite(mean_direction))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "von_mises_sample: need a finite mean and a nonnegative finite concentration");
  datamunge_random_SplitMix64_seed(&engine, seed);
  source = datamunge_random_SplitMix64_source(&engine);
  if (concentration < 1e-12) {
    for (i = 0; i < n; ++i) {
      double u = 0;
      datamunge_random_uniform01(&source, &u);
      out[i] = ci_wrap(mean_direction + CI_PI * (2 * u - 1));
    }
    return DATAMUNGE_OK;
  }
  /* Best and Fisher (1979). */
  tau = 1 + sqrt(1 + 4 * concentration * concentration);
  rho = (tau - sqrt(2 * tau)) / (2 * concentration);
  r   = (1 + rho * rho) / (2 * rho);
  for (i = 0; i < n; ++i)
    for (;;) {
      double u1 = 0, u2 = 0, u3 = 0, z, f, c;
      datamunge_random_uniform01(&source, &u1);
      datamunge_random_uniform01(&source, &u2);
      datamunge_random_uniform01(&source, &u3);
      z = cos(CI_PI * u1);
      f = (1 + r * z) / (r + z);
      c = concentration * (r - f);
      if (c * (2 - c) - u2 > 0 || log(c / u2) + 1 - c >= 0) {
        const double theta = (u3 > 0.5 ? 1.0 : -1.0) * acos(ci_clamp(f, -1.0, 1.0));
        out[i]             = ci_wrap(mean_direction + theta);
        break;
      }
    }
  return DATAMUNGE_OK;
}

/** @brief Rayleigh p-value with the Greenwood-Durand correction for n < 50. */
static double ci_rayleigh_p(double rbar, double n) {
  const double z = n * rbar * rbar;
  double       p = exp(-z);
  if (n < 50)
    p *= 1 + (2 * z - z * z) / (4 * n) - (24 * z - 132 * z * z + 76 * z * z * z - 9 * z * z * z * z) / (288 * n * n);
  return ci_clamp(p, 0.0, 1.0);
}

/** @brief Mean resultant length. */
static double ci_rbar(const double* a, size_t n) {
  double c = 0, s = 0;
  size_t i;
  for (i = 0; i < n; ++i) c += cos(a[i]), s += sin(a[i]);
  return hypot(c, s) / (double)n;
}

/** @brief Mean resultant projected on @p mu. */
static double ci_r0(const double* a, size_t n, double mu) {
  double c = 0;
  size_t i;
  for (i = 0; i < n; ++i) c += cos(a[i] - mu);
  return c / (double)n;
}

/** @brief Kuiper's V of values in [0, 1] (sorted in place with @p tmp). */
static double ci_kuiper_v(double* u, double* tmp, size_t size) {
  const double n  = (double)size;
  double       dp = -1e300, dm = -1e300;
  size_t       i;
  ci_sort(u, tmp, size);
  for (i = 0; i < size; ++i) {
    const double k = (double)i, a = (k + 1) / n - u[i], b = u[i] - k / n;
    dp             = dp < a ? a : dp;
    dm             = dm < b ? b : dm;
  }
  return dp + dm;
}

/** @brief Stephens' modification of V. */
static double ci_kuiper_modified(double v, double n) { return v * (sqrt(n) + 0.155 + 0.24 / sqrt(n)); }

/** @brief Asymptotic upper tail of the Kuiper distribution. */
static double ci_kuiper_tail(double v) {
  double s = 0;
  int    k;
  if (v < 0.4) return 1.0;
  for (k = 1; k <= 100; ++k) {
    const double kk = (double)k * (double)k, term = (4 * kk * v * v - 1) * exp(-2 * kk * v * v);
    s += term;
    if (fabs(term) < 1e-16) break;
  }
  return ci_clamp(2 * s, 0.0, 1.0);
}

/** @brief Statistic simulated by ci_monte_carlo(). */
typedef enum ci_stat { CI_RBAR, CI_R0, CI_KUIPER } ci_stat;

/** @brief Monte Carlo p-value from uniform samples (NaN without simulations). */
static datamunge_status ci_monte_carlo(size_t n, double observed, const datamunge_stats_CircularTestOptions* o,
                                       ci_stat stat, double mu, double* out) {
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source     source;
  double *                    sim, tol, ab = fabs(observed);
  size_t                      s, i, ge = 0;
  if (o->simulations == 0) {
    *out = NAN;
    return DATAMUNGE_OK;
  }
  sim = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  if (!sim) return datamunge_error(DATAMUNGE_NO_MEMORY, "circular: out of memory");
  datamunge_random_SplitMix64_seed(&engine, o->seed);
  source = datamunge_random_SplitMix64_source(&engine);
  tol    = 1e-12 * (1.0 < ab ? ab : 1.0);
  for (s = 0; s < o->simulations; ++s) {
    double v;
    for (i = 0; i < n; ++i) {
      double u = 0;
      datamunge_random_uniform01(&source, &u);
      sim[i] = 2 * CI_PI * u;
    }
    if (stat == CI_RBAR) v = ci_rbar(sim, n);
    else if (stat == CI_R0) v = ci_r0(sim, n, mu);
    else {
      const double two_pi = 2 * CI_PI;
      for (i = 0; i < n; ++i) sim[i] = sim[i] / two_pi;
      v = ci_kuiper_modified(ci_kuiper_v(sim, sim + n, n), (double)n);
    }
    ge += v >= observed - tol;
  }
  datamunge_free(sim);
  *out = (1.0 + (double)ge) / (1.0 + (double)o->simulations);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_rayleigh_test(const double* angles, size_t n,
                                               const datamunge_stats_CircularTestOptions* options,
                                               datamunge_stats_CircularTest* out) {
  datamunge_stats_CircularTest t;
  DATAMUNGE_TRY(ci_check(angles, n, "rayleigh_test"));
  t.statistic = ci_rbar(angles, n);
  t.p_value   = ci_rayleigh_p(t.statistic, (double)n);
  DATAMUNGE_TRY(ci_monte_carlo(n, t.statistic, options, CI_RBAR, 0, &t.monte_carlo_p_value));
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_rayleigh_test_direction(const double* angles, size_t n, double direction,
                                                         const datamunge_stats_CircularTestOptions* options,
                                                         datamunge_stats_CircularTest* out) {
  datamunge_stats_CircularTest t;
  double                       nn, z, phi, z3, z5, z7, cdf = 0;
  DATAMUNGE_TRY(ci_check(angles, n, "rayleigh_test_direction"));
  if (!isfinite(direction))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rayleigh_test_direction: the direction must be finite");
  nn          = (double)n;
  t.statistic = ci_r0(angles, n, direction);
  z           = sqrt(2 * nn) * t.statistic;
  phi         = exp(-z * z / 2) / sqrt(2 * CI_PI);
  z3          = z * z * z;
  z5          = z3 * z * z;
  z7          = z5 * z * z;
  DATAMUNGE_TRY(datamunge_random_normal_cdf(z, 0.0, 1.0, &cdf));
  t.p_value = ci_clamp(1 - cdf + phi * ((3 * z - z3) / (16 * nn) + (15 * z + 305 * z3 - 125 * z5 + 9 * z7) / (4608 * nn * nn)),
                       0.0, 1.0);
  DATAMUNGE_TRY(ci_monte_carlo(n, t.statistic, options, CI_R0, direction, &t.monte_carlo_p_value));
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kuiper_test(const double* angles, size_t n, datamunge_stats_CircularCdf cdf,
                                             void* user, const datamunge_stats_CircularTestOptions* options,
                                             datamunge_stats_CircularTest* out) {
  const double                 two_pi = 2 * CI_PI;
  datamunge_stats_CircularTest t;
  double*                      u;
  size_t                       i;
  datamunge_status             st = DATAMUNGE_OK;
  DATAMUNGE_TRY(ci_check(angles, n, "kuiper_test"));
  u = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!u) return datamunge_error(DATAMUNGE_NO_MEMORY, "kuiper_test: out of memory");
  for (i = 0; i < n; ++i) {
    double r = fmod(angles[i], two_pi), f;
    if (r < 0) r += two_pi;
    if (cdf) {
      st = cdf(r, &f, user);
      if (st != DATAMUNGE_OK) goto done;
    } else
      f = r / two_pi;
    if (!(f >= 0 && f <= 1)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kuiper_test: the CDF must return values in [0, 1]");
      goto done;
    }
    u[i] = f;
  }
  t.statistic = ci_kuiper_modified(ci_kuiper_v(u, u + n, n), (double)n);
  t.p_value   = ci_kuiper_tail(t.statistic);
  st          = ci_monte_carlo(n, t.statistic, options, CI_KUIPER, 0, &t.monte_carlo_p_value);
  if (st == DATAMUNGE_OK) *out = t;
done:
  datamunge_free(u);
  return st;
}

/** @brief I0(x) for 0 <= x < 500 by its power series in long double. */
static double ci_bessel_i0(double x) {
  const long double q = (long double)x * (long double)x / 4;
  long double       term = 1, sum = 1;
  int               k;
  for (k = 1; k < 4000; ++k) {
    term *= q / ((long double)k * (long double)k);
    sum += term;
    if (term <= sum * LDBL_EPSILON) break;
  }
  return (double)sum;
}

/** @brief Bessel ratio A_1..A_m by backward recurrence of r_nu = I_{nu+1} / I_nu. */
static datamunge_status ci_bessel_ratios(double kappa, size_t m, double* a) {
  const double extent = kappa + 10 * sqrt(kappa);
  size_t       start, nu, p;
  double *     r, prod = 1;
  if (!(extent < 18446744073709551616.0)) return datamunge_error(DATAMUNGE_NO_MEMORY, "circular: Bessel recurrence too long");
  start = m + 30 + (size_t)extent;
  if (start < m || start + 1 > (size_t)-1 / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "circular: Bessel recurrence too long");
  r = (double*)datamunge_alloc((start + 1) * sizeof(double));
  if (!r) return datamunge_error(DATAMUNGE_NO_MEMORY, "circular: out of memory");
  r[start] = 0.0;
  for (nu = start; nu-- > 0;) r[nu] = kappa / (2 * (double)(nu + 1) + kappa * r[nu + 1]);
  for (p = 0; p < m; ++p) a[p] = prod *= r[p];
  datamunge_free(r);
  return DATAMUNGE_OK;
}

/** @brief log I0(kappa) without overflow. */
static double ci_log_i0(double kappa) {
  const double k = kappa;
  if (kappa < 500) return log(ci_bessel_i0(kappa));
  return k - 0.5 * log(2 * CI_PI * k) + log1p(1 / (8 * k) + 9 / (128 * k * k) + 225 / (3072 * k * k * k));
}

/** @brief Fisher's (1993) approximation to the inverse of A1. */
static double ci_a1_inverse_fisher(double r) {
  if (r < 0.53) return 2 * r + r * r * r + 5 * pow(r, 5) / 6;
  if (r < 0.85) return -0.4 + 1.39 * r + 0.43 / (1 - r);
  return 1 / (r * r * r - 4 * r * r + 3 * r);
}

/** @brief Per-observation profile log-likelihood of kappa. */
static double ci_profile(double kappa, double r0) { return kappa * r0 - ci_log_i0(kappa); }

datamunge_status datamunge_stats_von_mises_a1(double concentration, double* out) {
  if (!(concentration >= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "von_mises_a1: the concentration must be nonnegative");
  if (concentration == 0) *out = 0;
  else if (isinf(concentration)) *out = 1;
  else return ci_bessel_ratios(concentration, 1, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_von_mises_a1_inverse(double resultant_length, double* out) {
  const double r = resultant_length;
  double       k, f;
  int          it;
  if (!(r >= 0 && r <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "von_mises_a1_inverse: the resultant length must be in [0, 1]");
  if (r == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (r == 1) {
    *out = INFINITY;
    return DATAMUNGE_OK;
  }
  /* Newton from Fisher's approximation; A1' = 1 - A1/k - A1^2. */
  f = ci_a1_inverse_fisher(r);
  k = 1e-8 < f ? f : 1e-8;
  for (it = 0; it < 100; ++it) {
    double a = 0, d, next;
    DATAMUNGE_TRY(datamunge_stats_von_mises_a1(k, &a));
    d    = 1 - a / k - a * a;
    next = k - (a - r) / d;
    if (!(next > 0)) next = k / 2;
    if (fabs(next - k) <= 1e-14 * k) {
      k = next;
      break;
    }
    k = next;
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_von_mises_log_likelihood(const double* angles, size_t n, double mean_direction,
                                                          double concentration, double* out) {
  double s = 0, nn;
  size_t i;
  DATAMUNGE_TRY(ci_check(angles, n, "von_mises_log_likelihood"));
  if (!isfinite(mean_direction) || !(concentration >= 0) || !isfinite(concentration))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "von_mises_log_likelihood: need a finite mean and concentration >= 0");
  for (i = 0; i < n; ++i) s += cos(angles[i] - mean_direction);
  nn   = (double)n;
  *out = concentration * s - nn * (log(2 * CI_PI) + ci_log_i0(concentration));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_von_mises_cdf(double angle, double mean_direction, double concentration, double* out) {
  const double two_pi = 2 * CI_PI;
  double       th, f;
  if (!isfinite(angle) || !isfinite(mean_direction) || !(concentration >= 0) || !isfinite(concentration))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "von_mises_cdf: need finite inputs and concentration >= 0");
  th = fmod(angle, two_pi);
  if (th < 0) th += two_pi;
  f = th / two_pi;
  if (concentration > 0) {
    const size_t     m = (size_t)(concentration + 40 * sqrt(concentration) + 40);
    double *         a = (double*)datamunge_alloc(m * sizeof(double)), s = 0;
    datamunge_status st;
    size_t           p;
    if (!a) return datamunge_error(DATAMUNGE_NO_MEMORY, "von_mises_cdf: out of memory");
    st = ci_bessel_ratios(concentration, m, a);
    if (st != DATAMUNGE_OK) {
      datamunge_free(a);
      return st;
    }
    for (p = 1; p <= m; ++p) {
      const double pp = (double)p;
      s += a[p - 1] / pp * (sin(pp * (th - mean_direction)) + sin(pp * mean_direction));
      if (a[p - 1] < 1e-17) break;
    }
    datamunge_free(a);
    f += s / CI_PI;
  }
  *out = ci_clamp(f, 0.0, 1.0);
  return DATAMUNGE_OK;
}

/** @brief Profile drop below the maximum at @p k. */
static double ci_below(double top, double k, double r0, double drop) { return top - ci_profile(k, r0) - drop; }

/** @brief Bisection for the profile boundary in [lo, hi]. */
static double ci_bisect(double lo, double hi, double top, double r0, double drop) {
  int it;
  for (it = 0; it < 200; ++it) {
    const double mid = (lo + hi) / 2;
    if ((ci_below(top, lo, r0, drop) > 0) == (ci_below(top, mid, r0, drop) > 0)) lo = mid;
    else hi = mid;
    if (hi - lo <= 1e-12 * (1.0 < hi ? hi : 1.0)) break;
  }
  return (lo + hi) / 2;
}

datamunge_status datamunge_stats_von_mises_fit(const double* angles, size_t n,
                                               const datamunge_stats_VonMisesFitOptions* options,
                                               datamunge_stats_VonMisesFit* out) {
  datamunge_stats_VonMisesFit f;
  int                         estimate_mean;
  double                      nn, rbar, r0, kappa = 0, z = 0, a1 = 0, kmax = 0, top, drop, hi;
  DATAMUNGE_TRY(ci_check(angles, n, "von_mises_fit"));
  if (n < 2 || !(options->confidence > 0 && options->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "von_mises_fit: need two or more angles and confidence in (0, 1)");
  estimate_mean = isnan(options->mean_direction);
  if (!estimate_mean && !isfinite(options->mean_direction))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "von_mises_fit: the known mean direction must be finite");
  memset(&f, 0, sizeof f);
  f.n                   = n;
  nn                    = (double)n;
  rbar                  = ci_rbar(angles, n);
  f.rayleigh_p_value    = ci_rayleigh_p(rbar, nn);
  f.vanishing_resultant = f.rayleigh_p_value > 1 - options->confidence;
  f.mean_direction      = estimate_mean ? ci_mean_direction(angles, n) : options->mean_direction;
  f.resultant_length    = isnan(f.mean_direction) ? 0.0 : ci_r0(angles, n, f.mean_direction);
  r0                    = f.resultant_length < 1.0 ? f.resultant_length : 1.0;
  if (r0 > 0) {
    if (r0 >= 1) kappa = INFINITY;
    else if (options->exact_inverse) DATAMUNGE_TRY(datamunge_stats_von_mises_a1_inverse(r0, &kappa));
    else kappa = ci_a1_inverse_fisher(r0);
  }
  if (options->bias_correction && isfinite(kappa)) {
    if (kappa < 2) {
      const double v = kappa - 2 / (nn * kappa);
      kappa          = v < 0.0 ? 0.0 : v;
    } else
      kappa = pow(nn - 1, 3) * kappa / (nn * nn * nn + nn);
  }
  f.concentration = kappa;
  f.boundary      = kappa == 0;
  if (f.boundary && estimate_mean) f.mean_direction = NAN;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + options->confidence / 2, 0.0, 1.0, &z));
  if (isinf(kappa)) {
    f.mean_se = f.concentration_se = 0;
    f.log_likelihood                = INFINITY;
    f.aic                           = -INFINITY;
    f.mean_lower = f.mean_upper = f.mean_direction;
    f.concentration_lower = f.concentration_upper = INFINITY;
    *out                                          = f;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(datamunge_stats_von_mises_a1(kappa, &a1));
  f.mean_se          = !estimate_mean ? 0.0 : kappa > 0 ? 1 / sqrt(nn * kappa * a1) : INFINITY;
  f.concentration_se = kappa > 0 ? 1 / sqrt(nn * (1 - a1 / kappa - a1 * a1)) : 1 / sqrt(nn / 2);
  if (isnan(f.mean_direction)) f.log_likelihood = -nn * log(2 * CI_PI);
  else DATAMUNGE_TRY(datamunge_stats_von_mises_log_likelihood(angles, n, f.mean_direction, kappa, &f.log_likelihood));
  f.aic = -2 * f.log_likelihood + 2 * (estimate_mean ? 2.0 : 1.0);
  if (estimate_mean && kappa > 0 && z * f.mean_se < CI_PI) {
    f.mean_lower = f.mean_direction - z * f.mean_se;
    f.mean_upper = f.mean_direction + z * f.mean_se;
  } else if (!estimate_mean)
    f.mean_lower = f.mean_upper = f.mean_direction;
  else
    f.mean_lower = f.mean_upper = NAN;
  /* Profile-likelihood interval for kappa at the fitted mean (uses the uncorrected maximiser). */
  if (r0 > 0) DATAMUNGE_TRY(datamunge_stats_von_mises_a1_inverse(r0, &kmax));
  top                   = ci_profile(kmax, r0);
  drop                  = z * z / 2 / nn;
  f.concentration_lower = ci_below(top, 0.0, r0, drop) <= 0 ? 0.0 : ci_bisect(0.0, kmax, top, r0, drop);
  hi                    = 1.0 < 2 * kmax ? 2 * kmax : 1.0;
  while (ci_below(top, hi, r0, drop) < 0 && hi < 1e12) hi *= 2;
  f.concentration_upper = ci_bisect(kmax, hi, top, r0, drop);
  *out                  = f;
  return DATAMUNGE_OK;
}
