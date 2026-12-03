/** @file mvn_probability.c
 *  @brief Genz separation of variables with reordering and randomized lattice rules for
 *         multivariate normal and t rectangle probabilities. */
#include <datamunge/stats/mvn_probability.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

#define SQRT2 1.41421356237309504880
#define PI 3.14159265358979323846

static double phi_cdf(double x) { return .5 * erfc(-x / SQRT2); }

static double phi_pdf(double x) { return isinf(x) ? 0.0 : exp(-.5 * x * x) / sqrt(2 * PI); }

/* Acklam's approximation refined by one Halley step against phi_cdf(). */
static double phi_quantile(double p) {
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                             1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                             6.680131188771972e+01,  -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                             -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                             3.754408661907416e+00};
  double x;
  if (p < .02425) {
    const double q = sqrt(-2 * log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p > 1 - .02425) {
    const double q = sqrt(-2 * log1p(-p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else {
    const double q = p - .5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const double e = phi_cdf(x) - p;
  const double u = e * sqrt(2 * PI) * exp(.5 * x * x);
  return x - u / (1 + .5 * x * u);
}

/* std::clamp: min(max(v, lo), hi). */
static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static void swapd(double* x, double* y) {
  const double t = *x;
  *x = *y;
  *y = t;
}

/* Reorders (lower, upper, cov: d x d row-major, all modified in place) so the variable with the
 * smallest expected conditional probability comes next, and builds the Cholesky factor L. */
static datamunge_status reorder_and_factor(size_t d, double* lower, double* upper, double* cov, double* L,
                                           double* expected) {
  for (size_t i = 0; i < d * d; ++i) L[i] = 0.0;
  for (size_t i = 0; i < d; ++i) expected[i] = 0.0;
  for (size_t i = 0; i < d; ++i) {
    size_t best = i;
    double best_probability = INFINITY;
    for (size_t j = i; j < d; ++j) {
      double variance = cov[j * d + j], shift = 0;
      for (size_t k = 0; k < i; ++k) {
        variance -= L[j * d + k] * L[j * d + k];
        shift += L[j * d + k] * expected[k];
      }
      if (!(variance > 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mvn_rectangle_probability: covariance must be positive definite");
      const double sd = sqrt(variance);
      const double probability = phi_cdf((upper[j] - shift) / sd) - phi_cdf((lower[j] - shift) / sd);
      if (probability < best_probability) {
        best_probability = probability;
        best = j;
      }
    }
    if (best != i) {
      swapd(&lower[i], &lower[best]);
      swapd(&upper[i], &upper[best]);
      for (size_t k = 0; k < d; ++k) swapd(&cov[i * d + k], &cov[best * d + k]);
      for (size_t k = 0; k < d; ++k) swapd(&cov[k * d + i], &cov[k * d + best]);
      for (size_t k = 0; k < i; ++k) swapd(&L[i * d + k], &L[best * d + k]);
    }
    double pivot = cov[i * d + i], shift = 0;
    for (size_t k = 0; k < i; ++k) {
      pivot -= L[i * d + k] * L[i * d + k];
      shift += L[i * d + k] * expected[k];
    }
    L[i * d + i] = sqrt(pivot);
    for (size_t j = i + 1; j < d; ++j) {
      double s = cov[j * d + i];
      for (size_t k = 0; k < i; ++k) s -= L[j * d + k] * L[i * d + k];
      L[j * d + i] = s / L[i * d + i];
    }
    /* Mean of the standard normal truncated to this variable's conditional interval. */
    const double lo = (lower[i] - shift) / L[i * d + i], hi = (upper[i] - shift) / L[i * d + i];
    const double mass = phi_cdf(hi) - phi_cdf(lo);
    expected[i] = mass > 1e-300 ? (phi_pdf(lo) - phi_pdf(hi)) / mass : (isfinite(lo) ? lo : (isfinite(hi) ? hi : 0.0));
  }
  return DATAMUNGE_OK;
}

static double integrand(size_t d, const double* L, const double* lower, const double* upper, const double* w, double* y,
                        double scale) {
  double dlow = phi_cdf(scale * lower[0] / L[0]);
  double eup = phi_cdf(scale * upper[0] / L[0]);
  double f = eup - dlow;
  for (size_t i = 1; i < d && f > 0; ++i) {
    const double u = clampd(dlow + w[i - 1] * (eup - dlow), 1e-300, 1 - 1e-16);
    y[i - 1] = phi_quantile(u);
    double s = 0;
    for (size_t k = 0; k < i; ++k) s += L[i * d + k] * y[k];
    dlow = phi_cdf((scale * lower[i] - s) / L[i * d + i]);
    eup = phi_cdf((scale * upper[i] - s) / L[i * d + i]);
    f *= eup - dlow;
  }
  return f < 0.0 ? 0.0 : f;
}

/* sqrt(chi^2_df quantile(u) / df) by Wilson–Hilferty and Newton steps. */
static datamunge_status chi_scale(double u, double df, double* out) {
  u = clampd(u, 1e-15, 1 - 1e-15);
  const double z = phi_quantile(u), c = 2 / (9 * df);
  const double base = 1 - c + z * sqrt(c);
  double x = df * pow(base < .05 ? .05 : base, 3);
  const double log_norm = (df / 2) * log(2.0) + lgamma(df / 2);
  for (int it = 0; it < 8; ++it) {
    double cdf = 0;
    DATAMUNGE_TRY(datamunge_random_chi_squared_cdf(x, df, &cdf));
    const double f = cdf - u;
    const double density = exp((df / 2 - 1) * log(x) - x / 2 - log_norm);
    if (!(density > 0)) break;
    double next = x - f / density;
    if (!(next > 0)) next = x / 2;
    if (fabs(next - x) <= 1e-12 * x) {
      x = next;
      break;
    }
    x = next;
  }
  *out = sqrt(x / df);
  return DATAMUNGE_OK;
}

static datamunge_status integrate(const double* lower, size_t nl, const double* upper, size_t nu, const double* mean,
                                  size_t nm, datamunge_cmat_f64 cov, double df,
                                  const datamunge_stats_MvnProbabilityOptions* options,
                                  datamunge_stats_MvnProbability* out) {
  const int student = isfinite(df);
  const size_t d = nl;
  if (d == 0 || nu != d || nm != d || cov.rows != d || cov.cols != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multivariate rectangle probability: bounds, mean and covariance must have matching nonzero size");
  if (!(options->abs_tol > 0) || options->shifts < 2 || options->max_points == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multivariate rectangle probability: need abs_tol > 0, at least "
                                                       "two shifts and max_points > 0");
  for (size_t j = 0; j < d; ++j) {
    if (isnan(lower[j]) || isnan(upper[j]) || lower[j] == INFINITY || upper[j] == -INFINITY || lower[j] > upper[j])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multivariate rectangle probability: need lower <= upper with "
                                                         "-inf/+inf only on the open side");
    if (!isfinite(mean[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multivariate rectangle probability: mean must be finite");
  }
#define COV(i, j) cov.data[(ptrdiff_t)(i) * cov.row_stride + (ptrdiff_t)(j) * cov.col_stride]
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const double cij = COV(i, j), aij = fabs(cij);
      if (!isfinite(cij) || fabs(cij - COV(j, i)) > 1e-10 * (1.0 < aij ? aij : 1.0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "multivariate rectangle probability: covariance must be finite and symmetric");
    }
  const size_t dims = d - 1 + (student ? 1 : 0);
  /* a, b, lo, hi, expected, y (d each); covariance, factor (d*d); generator, w, mirrored, shift (dims). */
  double* work = (double*)datamunge_alloc((6 * d + 2 * d * d + 4 * dims) * sizeof(double));
  size_t* prime = (size_t*)datamunge_alloc(dims * sizeof(size_t));
  if (!work || !prime) {
    datamunge_free(work);
    datamunge_free(prime);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "multivariate rectangle probability: out of memory");
  }
  double *a = work, *b = a + d, *lo = b + d, *hi = lo + d, *expected = hi + d, *y = expected + d;
  double *c = y + d, *L = c + d * d, *generator = L + d * d, *w = generator + dims, *mirrored = w + dims;
  double* shift = mirrored + dims;
  datamunge_stats_MvnProbability result = {0, 0, 0, 0};
  datamunge_status s = DATAMUNGE_OK;
  for (size_t j = 0; j < d; ++j) {
    a[j] = lower[j] - mean[j];
    b[j] = upper[j] - mean[j];
  }
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < d; ++j) c[i * d + j] = COV(i, j);
#undef COV
  memcpy(lo, a, d * sizeof(double));
  memcpy(hi, b, d * sizeof(double));
  if ((s = reorder_and_factor(d, lo, hi, c, L, expected)) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < d; ++j)
    if (a[j] == b[j]) {
      result.converged = 1;
      goto done;
    }
  if (d == 1) {
    double x[2] = {hi[0] / L[0], lo[0] / L[0]}, v[2];
    for (int k = 0; k < 2; ++k) {
      if (!student)
        v[k] = phi_cdf(x[k]);
      else if (isinf(x[k]))
        v[k] = x[k] > 0 ? 1.0 : 0.0;
      else if ((s = datamunge_random_student_t_cdf(x[k], df, &v[k])) != DATAMUNGE_OK)
        goto done;
    }
    result.value = v[0] - v[1];
    result.points = 1;
    result.converged = 1;
    goto done;
  }
  {
    size_t found = 0;
    for (size_t cand = 2; found < dims; ++cand) {
      int divisible = 0;
      for (size_t k = 0; k < found && !divisible; ++k) divisible = cand % prime[k] == 0;
      if (!divisible) prime[found++] = cand;
    }
    for (size_t j = 0; j < dims; ++j) generator[j] = fmod(sqrt((double)prime[j]), 1.0);
    datamunge_random_MersenneTwister64 engine;
    datamunge_random_MersenneTwister64_seed(&engine, options->seed);
    datamunge_random_Source random = datamunge_random_MersenneTwister64_source(&engine);
    double weight_sum = 0, weighted_value = 0;
    size_t n = 31;
    for (;;) {
      if (result.points + 2 * n * options->shifts > options->max_points && result.points > 0) break;
      double mean_of_shifts = 0, square = 0;
      for (size_t m = 0; m < options->shifts; ++m) {
        for (size_t j = 0; j < dims; ++j)
          if ((s = datamunge_random_uniform01(&random, &shift[j])) != DATAMUNGE_OK) goto done;
        double total = 0;
        for (size_t k = 1; k <= n; ++k) {
          for (size_t j = 0; j < dims; ++j) {
            const double x = fmod((double)k * generator[j] + shift[j], 1.0);
            w[j] = fabs(2 * x - 1);
            mirrored[j] = 1 - w[j];
          }
          if (student) {
            double s1 = 0, s2 = 0;
            if ((s = chi_scale(w[0], df, &s1)) != DATAMUNGE_OK) goto done;
            const double f1 = integrand(d, L, lo, hi, w + 1, y, s1);
            if ((s = chi_scale(mirrored[0], df, &s2)) != DATAMUNGE_OK) goto done;
            total += .5 * (f1 + integrand(d, L, lo, hi, mirrored + 1, y, s2));
          } else {
            total += .5 * (integrand(d, L, lo, hi, w, y, 1) + integrand(d, L, lo, hi, mirrored, y, 1));
          }
        }
        const double estimate = total / (double)n;
        const double delta = estimate - mean_of_shifts;
        mean_of_shifts += delta / (double)(m + 1);
        square += delta * (estimate - mean_of_shifts);
      }
      result.points += 2 * n * options->shifts;
      const double variance = square / (double)(options->shifts * (options->shifts - 1));
      const double weight = 1 / (variance < 1e-300 ? 1e-300 : variance);
      weight_sum += weight;
      weighted_value += weight * mean_of_shifts;
      result.value = weighted_value / weight_sum;
      result.error = 3 * sqrt(1 / weight_sum);
      if (result.error <= options->abs_tol) {
        result.converged = 1;
        break;
      }
      n = n * 3 / 2;
    }
    result.value = clampd(result.value, 0.0, 1.0);
  }
done:
  datamunge_free(work);
  datamunge_free(prime);
  if (s == DATAMUNGE_OK) *out = result;
  return s;
}

datamunge_status datamunge_stats_mvn_rectangle_probability(const double* lower, size_t nl, const double* upper,
                                                           size_t nu, const double* mean, size_t nm,
                                                           datamunge_cmat_f64 covariance,
                                                           const datamunge_stats_MvnProbabilityOptions* options,
                                                           datamunge_stats_MvnProbability* out) {
  return integrate(lower, nl, upper, nu, mean, nm, covariance, INFINITY, options, out);
}

datamunge_status datamunge_stats_mvt_rectangle_probability(const double* lower, size_t nl, const double* upper,
                                                           size_t nu, const double* location, size_t nm,
                                                           datamunge_cmat_f64 scale, double df,
                                                           const datamunge_stats_MvnProbabilityOptions* options,
                                                           datamunge_stats_MvnProbability* out) {
  if (!(df > 0) || isnan(df))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mvt_rectangle_probability: degrees of freedom must be positive");
  return integrate(lower, nl, upper, nu, location, nm, scale, df, options, out);
}

datamunge_status datamunge_stats_mvn_cdf(const double* upper, size_t nu, const double* mean, size_t nm,
                                         datamunge_cmat_f64 covariance,
                                         const datamunge_stats_MvnProbabilityOptions* options,
                                         datamunge_stats_MvnProbability* out) {
  double* lower = (double*)datamunge_alloc(nu * sizeof(double));
  if (!lower) return datamunge_error(DATAMUNGE_NO_MEMORY, "multivariate rectangle probability: out of memory");
  for (size_t j = 0; j < nu; ++j) lower[j] = -INFINITY;
  const datamunge_status s = integrate(lower, nu, upper, nu, mean, nm, covariance, INFINITY, options, out);
  datamunge_free(lower);
  return s;
}
