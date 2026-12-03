/** @file maximum_likelihood.c
 *  @brief Bound transforms, BFGS maximization and finite-difference information for
 *         datamunge_stats_maximum_likelihood(). */
#include <datamunge/stats/maximum_likelihood.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/dense_matrix.h>

#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "maximum_likelihood: out of memory"); }

static double max1abs(double x) {
  const double a = fabs(x);
  return 1.0 < a ? a : 1.0;
}

typedef struct {
  size_t n, p;
  datamunge_stats_ObservationLogLikelihood loglik;
  datamunge_stats_ObservationScore score;
  void* user;
  double* lower;
  double* upper;
  double relative_step;
  double* s_work;  /* n x p score matrix scratch */
  double* shifted; /* p */
} Problem;

static double to_theta(double u, double lo, double hi) {
  if (isfinite(lo) && isfinite(hi)) return lo + (hi - lo) / (1 + exp(-u));
  if (isfinite(lo)) return lo + exp(u);
  if (isfinite(hi)) return hi - exp(u);
  return u;
}

static double to_u(double theta, double lo, double hi) {
  if (isfinite(lo) && isfinite(hi)) return log((theta - lo) / (hi - theta));
  if (isfinite(lo)) return log(theta - lo);
  if (isfinite(hi)) return log(hi - theta);
  return theta;
}

static double jacobian(double theta, double lo, double hi) {
  if (isfinite(lo) && isfinite(hi)) return (theta - lo) * (hi - theta) / (hi - lo);
  if (isfinite(lo)) return theta - lo;
  if (isfinite(hi)) return -(hi - theta);
  return 1;
}

/* Total log likelihood; NaN or +Inf contributions are errors. */
static datamunge_status total(const Problem* pr, const double* theta, double* out) {
  double sum = 0;
  for (size_t i = 0; i < pr->n; ++i) {
    double v = 0;
    DATAMUNGE_TRY(pr->loglik(pr->user, theta, pr->p, i, &v));
    if (isnan(v) || v == INFINITY)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "maximum_likelihood: log likelihood returned NaN or +infinity");
    sum += v;
  }
  *out = sum;
  return DATAMUNGE_OK;
}

static double step_for(const Problem* pr, const double* theta, size_t j, double scale, int* forward) {
  const double h = scale * pr->relative_step * max1abs(theta[j]);
  const int up = theta[j] + h <= pr->upper[j], down = theta[j] - h >= pr->lower[j];
  *forward = up && down ? 0 : (up ? 1 : -1);
  return h;
}

/* Score contributions (n x p, row i = observation i), analytic or by finite differences. */
static datamunge_status score_matrix(const Problem* pr, const double* theta, double* s) {
  const size_t n = pr->n, p = pr->p;
  if (pr->score) {
    for (size_t i = 0; i < n; ++i) {
      double* row = s + i * p;
      DATAMUNGE_TRY(pr->score(pr->user, theta, p, i, row));
      for (size_t j = 0; j < p; ++j)
        if (isnan(row[j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "maximum_likelihood: score returned NaN");
    }
    return DATAMUNGE_OK;
  }
  double* shifted = pr->shifted;
  memcpy(shifted, theta, p * sizeof(double));
  for (size_t j = 0; j < p; ++j) {
    int forward;
    const double h = step_for(pr, theta, j, 1.0, &forward);
    for (size_t i = 0; i < n; ++i) {
      double centre = 0, above = 0, below = 0;
      DATAMUNGE_TRY(pr->loglik(pr->user, theta, p, i, &centre));
      shifted[j] = forward >= 0 ? theta[j] + h : theta[j];
      if (forward >= 0)
        DATAMUNGE_TRY(pr->loglik(pr->user, shifted, p, i, &above));
      else
        above = centre;
      shifted[j] = forward <= 0 ? theta[j] - h : theta[j];
      if (forward <= 0)
        DATAMUNGE_TRY(pr->loglik(pr->user, shifted, p, i, &below));
      else
        below = centre;
      shifted[j] = theta[j];
      s[i * p + j] = (above - below) / (forward == 0 ? 2 * h : h);
    }
  }
  return DATAMUNGE_OK;
}

/* Column sums of the score matrix into g (p). theta must not alias pr->shifted. */
static datamunge_status total_score(const Problem* pr, const double* theta, double* g) {
  DATAMUNGE_TRY(score_matrix(pr, theta, pr->s_work));
  for (size_t j = 0; j < pr->p; ++j) g[j] = 0.0;
  for (size_t i = 0; i < pr->n; ++i)
    for (size_t j = 0; j < pr->p; ++j) g[j] += pr->s_work[i * pr->p + j];
  return DATAMUNGE_OK;
}

/* Inverse of a (p x p, destroyed) by Gauss–Jordan elimination with partial pivoting into inv;
 * returns 0 when a pivot is negligible. */
static int invert(double* a, double* inv, size_t p) {
  for (size_t i = 0; i < p * p; ++i) inv[i] = 0.0;
  for (size_t j = 0; j < p; ++j) inv[j * p + j] = 1;
  double scale = 0;
  for (size_t i = 0; i < p * p; ++i) {
    const double v = fabs(a[i]);
    scale = scale < v ? v : scale;
  }
  int ok = scale > 0 && isfinite(scale);
  for (size_t c = 0; c < p && ok; ++c) {
    size_t pivot = c;
    for (size_t r = c + 1; r < p; ++r)
      if (fabs(a[r * p + c]) > fabs(a[pivot * p + c])) pivot = r;
    if (fabs(a[pivot * p + c]) <= 1e-12 * scale) {
      ok = 0;
      break;
    }
    for (size_t k = 0; k < p; ++k) {
      double t = a[c * p + k];
      a[c * p + k] = a[pivot * p + k];
      a[pivot * p + k] = t;
      t = inv[c * p + k];
      inv[c * p + k] = inv[pivot * p + k];
      inv[pivot * p + k] = t;
    }
    const double d = a[c * p + c];
    for (size_t k = 0; k < p; ++k) {
      a[c * p + k] /= d;
      inv[c * p + k] /= d;
    }
    for (size_t r = 0; r < p; ++r)
      if (r != c && a[r * p + c] != 0) {
        const double f = a[r * p + c];
        for (size_t k = 0; k < p; ++k) {
          a[r * p + k] -= f * a[c * p + k];
          inv[r * p + k] -= f * inv[c * p + k];
        }
      }
  }
  return ok;
}

void datamunge_stats_MaximumLikelihoodFit_clear(datamunge_stats_MaximumLikelihoodFit* fit) {
  if (!fit) return;
  datamunge_free(fit->estimate);
  datamunge_free(fit->score_contributions);
  datamunge_free(fit->observed_information);
  datamunge_free(fit->outer_product);
  datamunge_free(fit->covariance);
  datamunge_free(fit->robust_covariance);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->at_bound);
  memset(fit, 0, sizeof *fit);
}

static int near_bound(double theta, double b) {
  return isfinite(b) && fabs(theta - b) <= 1e-6 * max1abs(b);
}

/* Fills the estimate-dependent fields of fit (arrays allocated here). */
static datamunge_status complete_fit(const Problem* pr, const double* theta, double log_likelihood,
                                     datamunge_stats_MaximumLikelihoodFit* fit) {
  const size_t n = pr->n, p = pr->p, pp = p * p;
  const int score = pr->score != NULL;
  fit->parameters = p;
  fit->observations = n;
  fit->log_likelihood = log_likelihood;
  fit->estimate = (double*)datamunge_alloc(p * sizeof(double));
  fit->score_contributions = (double*)datamunge_calloc(n * p, sizeof(double));
  fit->observed_information = (double*)datamunge_calloc(pp, sizeof(double));
  fit->outer_product = (double*)datamunge_calloc(pp, sizeof(double));
  fit->covariance = (double*)datamunge_calloc(pp, sizeof(double));
  fit->robust_covariance = (double*)datamunge_calloc(pp, sizeof(double));
  fit->standard_errors = (double*)datamunge_calloc(p, sizeof(double));
  fit->at_bound = (unsigned char*)datamunge_calloc(p, 1);
  double* work = (double*)datamunge_calloc(4 * pp + 3 * p, sizeof(double));
  if (!fit->estimate || !fit->score_contributions || !fit->observed_information || !fit->outer_product ||
      !fit->covariance || !fit->robust_covariance || !fit->standard_errors || !fit->at_bound || !work) {
    datamunge_free(work);
    return no_memory();
  }
  double *info = work, *a = info + pp, *inverse = a + pp, *tmp = inverse + pp;
  double *above = tmp + pp, *below = above + p, *shifted = below + p;
  datamunge_status s = DATAMUNGE_OK;
  memcpy(fit->estimate, theta, p * sizeof(double));
  s = score_matrix(pr, theta, fit->score_contributions);
  if (s != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i)
    for (size_t r = 0; r < p; ++r)
      for (size_t c = 0; c < p; ++c)
        fit->outer_product[r * p + c] += fit->score_contributions[i * p + r] * fit->score_contributions[i * p + c];
  /* Observed information: negated Jacobian of the total score, by (one-sided near bounds) differences. */
  memcpy(shifted, theta, p * sizeof(double));
  for (size_t j = 0; j < p; ++j) {
    int forward;
    const double step = step_for(pr, theta, j, score ? 1.0 : 10.0, &forward);
    shifted[j] = forward >= 0 ? theta[j] + step : theta[j];
    if ((s = total_score(pr, shifted, above)) != DATAMUNGE_OK) goto done;
    shifted[j] = forward <= 0 ? theta[j] - step : theta[j];
    if ((s = total_score(pr, shifted, below)) != DATAMUNGE_OK) goto done;
    shifted[j] = theta[j];
    for (size_t r = 0; r < p; ++r) info[r * p + j] = -(above[r] - below[r]) / (forward == 0 ? 2 * step : step);
  }
  for (size_t r = 0; r < p; ++r)
    for (size_t c = 0; c < p; ++c) fit->observed_information[r * p + c] = .5 * (info[r * p + c] + info[c * p + r]);
  memcpy(a, fit->observed_information, pp * sizeof(double));
  const int ok = invert(a, inverse, p);
  if (ok) {
    memcpy(fit->covariance, inverse, pp * sizeof(double));
    /* (J^-1 K) J^-1 with the dense kernel, as DenseMatrix::operator*. */
    for (size_t i = 0; i < pp; ++i) tmp[i] = 0.0;
    s = datamunge_linalg_dense_matmul_f64(datamunge_cmat_f64_of(inverse, p, p),
                                          datamunge_cmat_f64_of(fit->outer_product, p, p), datamunge_mat_f64_of(tmp, p, p));
    if (s != DATAMUNGE_OK) goto done;
    s = datamunge_linalg_dense_matmul_f64(datamunge_cmat_f64_of(tmp, p, p), datamunge_cmat_f64_of(inverse, p, p),
                                          datamunge_mat_f64_of(fit->robust_covariance, p, p));
    if (s != DATAMUNGE_OK) goto done;
  } else {
    for (size_t i = 0; i < pp; ++i) fit->covariance[i] = fit->robust_covariance[i] = NAN;
  }
  for (size_t j = 0; j < p; ++j) {
    fit->standard_errors[j] = ok && fit->covariance[j * p + j] >= 0 ? sqrt(fit->covariance[j * p + j]) : NAN;
    fit->at_bound[j] = (unsigned char)(near_bound(theta[j], pr->lower[j]) || near_bound(theta[j], pr->upper[j]));
  }
done:
  datamunge_free(work);
  return s;
}

/* Validates the shared inputs and builds the problem (bounds allocated here). */
static datamunge_status make_problem(size_t n, const double* theta, size_t p,
                                     datamunge_stats_ObservationLogLikelihood log_likelihood,
                                     datamunge_stats_ObservationScore score, void* user,
                                     const datamunge_stats_MaximumLikelihoodOptions* options, int strict, Problem* pr) {
  if (n == 0 || p == 0 || !log_likelihood)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "maximum_likelihood: need observations, parameters and a log likelihood");
  if ((options->lower_size != 0 && options->lower_size != p) || (options->upper_size != 0 && options->upper_size != p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "maximum_likelihood: bounds must be empty or have one entry per parameter");
  if (!(options->gradient_tolerance > 0) || !(options->relative_step > 0) || options->relative_step > .1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "maximum_likelihood: tolerance and step must be positive (step at most 0.1)");
  memset(pr, 0, sizeof *pr);
  pr->n = n, pr->p = p, pr->loglik = log_likelihood, pr->score = score, pr->user = user;
  pr->relative_step = options->relative_step;
  pr->lower = (double*)datamunge_alloc((3 * p + n * p) * sizeof(double));
  if (!pr->lower) return no_memory();
  pr->upper = pr->lower + p;
  pr->shifted = pr->upper + p;
  pr->s_work = pr->shifted + p;
  for (size_t j = 0; j < p; ++j) {
    pr->lower[j] = options->lower_size ? options->lower[j] : -INFINITY;
    pr->upper[j] = options->upper_size ? options->upper[j] : INFINITY;
  }
  for (size_t j = 0; j < p; ++j) {
    const double lo = pr->lower[j], hi = pr->upper[j];
    const int inside = strict ? theta[j] > lo && theta[j] < hi : theta[j] >= lo && theta[j] <= hi;
    if (isnan(lo) || isnan(hi) || lo == INFINITY || hi == -INFINITY || !(lo < hi) || !isfinite(theta[j]) || !inside) {
      datamunge_free(pr->lower);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "maximum_likelihood: parameters must be finite and inside lower < upper");
    }
  }
  double t = 0;
  datamunge_status s = total(pr, theta, &t);
  if (s == DATAMUNGE_OK && !isfinite(t))
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                        "maximum_likelihood: log likelihood must be finite at the supplied parameters");
  if (s != DATAMUNGE_OK) datamunge_free(pr->lower);
  return s;
}

static double max_abs(const double* v, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = fabs(v[i]);
    m = m < a ? a : m;
  }
  return m;
}

/* -diag(dtheta/du) * score(theta). */
static datamunge_status gradient_u(const Problem* pr, const double* t, double* g) {
  DATAMUNGE_TRY(total_score(pr, t, g));
  for (size_t j = 0; j < pr->p; ++j) g[j] = -g[j] * jacobian(t[j], pr->lower[j], pr->upper[j]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_maximum_likelihood(size_t n, const double* start, size_t p,
                                                    datamunge_stats_ObservationLogLikelihood log_likelihood,
                                                    datamunge_stats_ObservationScore score, void* user,
                                                    const datamunge_stats_MaximumLikelihoodOptions* options,
                                                    datamunge_stats_MaximumLikelihoodFit* out) {
  Problem pr;
  DATAMUNGE_TRY(make_problem(n, start, p, log_likelihood, score, user, options, 1, &pr));
  datamunge_stats_MaximumLikelihoodFit fit;
  memset(&fit, 0, sizeof fit);
  double* work = (double*)datamunge_alloc((p * p + 11 * p) * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!work) {
    s = no_memory();
    goto done;
  }
  double *h = work, *u = h + p * p, *theta = u + p, *g = theta + p, *d = g + p, *u_new = d + p;
  double *theta_new = u_new + p, *g_new = theta_new + p, *sv = g_new + p, *y = sv + p, *hy = y + p;
  memcpy(theta, start, p * sizeof(double));
  for (size_t j = 0; j < p; ++j) u[j] = to_u(start[j], pr.lower[j], pr.upper[j]);
  /* Minimize f(u) = -loglik(theta(u)) with gradient -diag(dtheta/du) * score(theta). */
  double f = 0;
  if ((s = total(&pr, theta, &f)) != DATAMUNGE_OK) goto done;
  f = -f;
  if ((s = gradient_u(&pr, theta, g)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < p * p; ++i) h[i] = 0.0;
  for (size_t j = 0; j < p; ++j) h[j * p + j] = 1 / max1abs(g[j]);
  for (; fit.iterations < options->max_iterations; ++fit.iterations) {
    if (max_abs(g, p) <= options->gradient_tolerance) {
      fit.converged = 1;
      break;
    }
    double slope = 0;
    for (size_t r = 0; r < p; ++r) {
      d[r] = 0.0;
      for (size_t c = 0; c < p; ++c) d[r] -= h[r * p + c] * g[c];
      slope += d[r] * g[r];
    }
    if (!(slope < 0)) { /* Not a descent direction: restart from steepest descent. */
      for (size_t r = 0; r < p; ++r)
        for (size_t c = 0; c < p; ++c) h[r * p + c] = r == c ? 1 / max1abs(max_abs(g, p)) : 0;
      for (size_t r = 0; r < p; ++r) d[r] = -h[r * p + r] * g[r];
      slope = 0;
      for (size_t r = 0; r < p; ++r) slope += d[r] * g[r];
    }
    double alpha = 1, f_new = INFINITY;
    for (int trial = 0; trial < 60; ++trial, alpha *= .5) {
      for (size_t j = 0; j < p; ++j) u_new[j] = u[j] + alpha * d[j];
      for (size_t j = 0; j < p; ++j) theta_new[j] = to_theta(u_new[j], pr.lower[j], pr.upper[j]);
      int inside = 1;
      for (size_t j = 0; j < p; ++j)
        inside = inside && isfinite(theta_new[j]) && theta_new[j] > pr.lower[j] && theta_new[j] < pr.upper[j];
      if (!inside) continue;
      if ((s = total(&pr, theta_new, &f_new)) != DATAMUNGE_OK) goto done;
      f_new = -f_new;
      if (isfinite(f_new) && f_new <= f + 1e-4 * alpha * slope) break;
      f_new = INFINITY;
    }
    if (!isfinite(f_new)) break; /* Line search failed. */
    if ((s = gradient_u(&pr, theta_new, g_new)) != DATAMUNGE_OK) goto done;
    double sy = 0, yy = 0;
    for (size_t j = 0; j < p; ++j) {
      sv[j] = u_new[j] - u[j];
      y[j] = g_new[j] - g[j];
      sy += sv[j] * y[j];
      yy += y[j] * y[j];
    }
    if (sy > 1e-12 * sqrt(yy) * max_abs(sv, p)) {
      if (fit.iterations == 0)
        for (size_t j = 0; j < p; ++j)
          for (size_t k = 0; k < p; ++k) h[j * p + k] = j == k ? sy / yy : 0;
      double yhy = 0;
      for (size_t r = 0; r < p; ++r) {
        hy[r] = 0.0;
        for (size_t c = 0; c < p; ++c) hy[r] += h[r * p + c] * y[c];
        yhy += y[r] * hy[r];
      }
      const double rho = 1 / sy;
      for (size_t r = 0; r < p; ++r)
        for (size_t c = 0; c < p; ++c)
          h[r * p + c] += -rho * (hy[r] * sv[c] + sv[r] * hy[c]) + (rho * rho * yhy + rho) * sv[r] * sv[c];
    }
    memcpy(u, u_new, p * sizeof(double));
    memcpy(theta, theta_new, p * sizeof(double));
    f = f_new;
    memcpy(g, g_new, p * sizeof(double));
  }
  if (!fit.converged && max_abs(g, p) <= options->gradient_tolerance) fit.converged = 1;
  s = complete_fit(&pr, theta, -f, &fit);
done:
  datamunge_free(work);
  datamunge_free(pr.lower);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_MaximumLikelihoodFit_clear(&fit);
    return s;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_evaluate_likelihood(size_t n, const double* theta, size_t p,
                                                     datamunge_stats_ObservationLogLikelihood log_likelihood,
                                                     datamunge_stats_ObservationScore score, void* user,
                                                     const datamunge_stats_MaximumLikelihoodOptions* options,
                                                     datamunge_stats_MaximumLikelihoodFit* out) {
  Problem pr;
  DATAMUNGE_TRY(make_problem(n, theta, p, log_likelihood, score, user, options, 0, &pr));
  datamunge_stats_MaximumLikelihoodFit fit;
  memset(&fit, 0, sizeof fit);
  double t = 0;
  datamunge_status s = total(&pr, theta, &t);
  if (s == DATAMUNGE_OK) s = complete_fit(&pr, theta, t, &fit);
  datamunge_free(pr.lower);
  if (s != DATAMUNGE_OK) {
    datamunge_stats_MaximumLikelihoodFit_clear(&fit);
    return s;
  }
  *out = fit;
  return DATAMUNGE_OK;
}
